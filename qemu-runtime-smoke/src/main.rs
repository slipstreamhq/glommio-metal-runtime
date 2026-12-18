//! Live bare-metal 4-vCPU SMP x86_64 UEFI smoke binary for `glommio-metal-runtime`.
//!
//! Boots under QEMU + OVMF (`-machine q35 -smp 4 -m 256M`), exits UEFI Boot
//! Services, installs `shardheap` via `glommio-metal-shardheap`, calibrates
//! TSC via 8254 PIT Channel 2, installs the shared 64-bit GDT + IDT and Local
//! APIC TSC-deadline timer, then:
//! 1. Runs `glommio-core` (`MetalExecutor` + `ApicHltIdle` `STI; HLT` +
//!    cooperative `Latency::Matters` preemption) and `actor-core`
//!    (`MetalActorRuntime`) on the BSP.
//! 2. Boots AP cores 1, 2, and 3 via Local APIC INIT-SIPI-SIPI (`x86_64_smp::boot_aps`).
//! 3. Runs independent `MetalExecutor` shards with `ApicHltIdle` on all 4 vCPUs,
//!    exercising live cross-core Dekker wake IPIs (`WAKE_IPI_VECTOR = 0xF0`)
//!    and live cross-core `shardheap::ShardAlloc` remote frees across cores.

#![no_std]
#![no_main]

extern crate alloc;

use alloc::{boxed::Box, rc::Rc, sync::Arc, vec::Vec};
use core::{
    cell::{Cell, UnsafeCell},
    fmt::Write as _,
    future::poll_fn,
    panic::PanicInfo,
    ptr, slice,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    task::{Poll, Waker},
    time::Duration,
};

use actor_core::{
    Actor, ActorConfig, ActorContext, ActorIdGenerator, ExitReason, LocalRef, LocalReplyTo,
    MailboxConfig, NoCatchBoundary, NodeId, PollBoundary, RunnerHooks, RuntimeHandle, ShardId,
    local_mailbox, run_actor_with_handles,
};
use glommio_core::{
    Shares,
    channels::local_channel,
    executor::Latency,
    sync::{RwLock, Semaphore},
    time::MonotonicInstant,
};
use glommio_metal_hal::{
    acpi::{CpuTopology, parse_madt, parse_root_sdt_entries, parse_rsdp, parse_sdt_header},
    addr::{DirectMapOffset, PhysAddr, VirtAddr},
    arch::x86_64::{
        COM1_PORT, LocalApic, LocalApicIpiSender, Serial16550, cpuid_initial_apic_id,
        disable_interrupts, qemu_debug_exit, rdtsc, read_per_cpu_self_ptr, write_gs_base,
    },
    frame_alloc::PhysFrameAllocator,
    ipi::IpiSender,
    per_cpu::PerCpuBlock,
    slab::PageProvider,
    tsc::TscCalibration,
    uefi_abi::{Handle, Status, SystemTable, parse_uefi_memory_map},
};
use glommio_metal_runtime::{
    MetalActorRuntime, MetalClock, MetalExecutor, MetalExecutorConfig,
    arch::{
        x86_64_irq::{
            ApicHltIdle, WAKE_IPI_VECTOR, calibrate_tsc, init_local_apic_timer, install_idt,
            ipi_irq_count, timer_irq_count, using_tsc_deadline,
        },
        x86_64_smp::{ApStartSpec, TRAMPOLINE_PHYS, boot_aps, park_ap_forever},
    },
    create_task_queue, install_ipi_sender, need_preempt, now, remove_task_queue, sleep,
    spawn_local, spawn_local_into, timeout, yield_if_needed, yield_now,
};
use glommio_metal_shardheap::{
    install as install_shardheap, install_clock as install_shardheap_clock, shardheap::ShardAlloc,
    with_frame_provider,
};

#[global_allocator]
static GLOBAL_ALLOC: ShardAlloc = ShardAlloc::new();

const EXIT_SUCCESS_CODE: u32 = 0x10;
const EXIT_FAILURE_CODE: u32 = 0x11;
const MAX_CORES: usize = 4;

static mut UEFI_MMAP_BUF: [u8; 32 * 1024] = [0u8; 32 * 1024];
static mut FRAME_BITMAP: [u64; 2048] = [0u64; 2048];
static PER_CPUS: [PerCpuBlock; MAX_CORES] = [
    PerCpuBlock::new(0, 0, 0),
    PerCpuBlock::new(1, 1, 0),
    PerCpuBlock::new(2, 2, 0),
    PerCpuBlock::new(3, 3, 0),
];

/// Simple spin-locked cross-core slot for handing a `Waker` or `Box` between cores.
struct SyncSlot<T> {
    locked: AtomicBool,
    val: UnsafeCell<Option<T>>,
}

// SAFETY: Synchronized via `locked` Acquire/Release spinlock.
unsafe impl<T: Send> Sync for SyncSlot<T> {}

impl<T> SyncSlot<T> {
    const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
            val: UnsafeCell::new(None),
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Option<T>) -> R) -> R {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: Exclusive access under `locked`.
        let r = f(unsafe { &mut *self.val.get() });
        self.locked.store(false, Ordering::Release);
        r
    }
}

/// Shared SMP test state published by BSP before `boot_aps`.
static SMP_CALIBRATION_HZ: AtomicU64 = AtomicU64::new(0);
static SMP_BOOT_TSC: AtomicU64 = AtomicU64::new(0);
static AP_WAKER_SLOTS: [SyncSlot<Waker>; MAX_CORES] = [
    SyncSlot::new(),
    SyncSlot::new(),
    SyncSlot::new(),
    SyncSlot::new(),
];
static AP_WORK_READY: [AtomicBool; MAX_CORES] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];
static AP_PAYLOAD_SLOTS: [SyncSlot<Box<[u8; 256]>>; MAX_CORES] = [
    SyncSlot::new(),
    SyncSlot::new(),
    SyncSlot::new(),
    SyncSlot::new(),
];
static AP_COMPLETED_COUNT: AtomicUsize = AtomicUsize::new(0);
static AP_SUM_ACCUM: AtomicU64 = AtomicU64::new(0);
static AP_SHARD_PTRS: [AtomicUsize; MAX_CORES] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static BSP_DONE_WAKER: SyncSlot<Waker> = SyncSlot::new();

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: CPL 0 after UEFI handoff with COM1 initialized.
    unsafe {
        disable_interrupts();
        let _ = writeln!(serial, "GLOMMIO_METAL_RUNTIME_SMOKE_PANIC: {info}");
        qemu_debug_exit(EXIT_FAILURE_CODE);
    }
}

unsafe fn read_phys_slice<'a>(phys: PhysAddr, len: usize) -> &'a [u8] {
    let p = ptr::with_exposed_provenance::<u8>(phys.as_u64() as usize);
    // SAFETY: Caller guarantees `phys..phys+len` is valid identity-mapped memory.
    unsafe { slice::from_raw_parts(p, len) }
}

unsafe fn read_acpi_table<'a>(phys: PhysAddr) -> &'a [u8] {
    // SAFETY: Every ACPI SDT starts with a 36-byte header containing its total length.
    let hdr_bytes = unsafe { read_phys_slice(phys, 36) };
    let total_len =
        u32::from_le_bytes([hdr_bytes[4], hdr_bytes[5], hdr_bytes[6], hdr_bytes[7]]) as usize;
    // SAFETY: ACPI firmware guarantees the table spans `total_len` bytes.
    unsafe { read_phys_slice(phys, total_len) }
}

enum MetalCounterMsg {
    Add(u64),
    SleepAndAdd(Duration, u64),
    Get(LocalReplyTo<u64>),
    Stop,
}

struct MetalCounterActor {
    total: u64,
}

impl Actor for MetalCounterActor {
    type Msg = MetalCounterMsg;
    type Error = core::convert::Infallible;

    async fn handle(
        &mut self,
        msg: Self::Msg,
        ctx: &mut ActorContext<Self>,
    ) -> Result<(), Self::Error> {
        match msg {
            MetalCounterMsg::Add(v) => {
                self.total += v;
                Ok(())
            }
            MetalCounterMsg::SleepAndAdd(dur, v) => {
                sleep(dur).await;
                self.total += v;
                Ok(())
            }
            MetalCounterMsg::Get(reply) => {
                let _ = reply.send(self.total);
                Ok(())
            }
            MetalCounterMsg::Stop => {
                ctx.stop();
                Ok(())
            }
        }
    }
}

/// Entry function executed concurrently on AP cores 1, 2, and 3 after
/// `boot_aps` brings each core into 64-bit long mode with its own `PerCpuBlock`,
/// shared GDT/IDT, and Local APIC timer.
fn ap_worker_main(logical_id: u32, apic_id: u32) -> ! {
    let idx = logical_id as usize;
    // Verify our core-local `%gs:0` points to our own `PerCpuBlock`.
    let expected_self = (&PER_CPUS[idx] as *const PerCpuBlock) as usize;
    // SAFETY: `ap_trampoline_entry` bound `PER_CPUS[idx]` into `IA32_GS_BASE`.
    assert_eq!(unsafe { read_per_cpu_self_ptr() }, expected_self);

    let hz = SMP_CALIBRATION_HZ.load(Ordering::Acquire);
    let boot_tsc = SMP_BOOT_TSC.load(Ordering::Acquire);
    let cal = TscCalibration::from_hz(hz).expect("AP TscCalibration");
    let clock = MetalClock::new(cal, boot_tsc, rdtsc);

    // SAFETY: `install_idt` and `init_local_apic_on_ap` completed before `ap_worker_main`.
    let idle = Arc::new(unsafe { ApicHltIdle::new() });
    let cfg = MetalExecutorConfig::spin(apic_id, clock).with_idle_strategy(idle);
    let executor = MetalExecutor::new(cfg);

    executor.run(async move {
        // 1. Allocate locally from THIS AP's own `ShardAlloc` shard.
        let mut local_vec = Vec::with_capacity(64);
        for i in 0..64u64 {
            local_vec.push(i + u64::from(logical_id));
        }
        assert_eq!(local_vec.len(), 64);

        // 2. Sleep briefly using THIS AP's own Local APIC TSC-deadline timer + `STI; HLT`.
        sleep(Duration::from_millis(4)).await;

        // 3. Park inside `STI; HLT` waiting for BSP to deliver a cross-core `Box`
        //    and wake this AP via a real hardware Dekker wake IPI (`WAKE_IPI_VECTOR`).
        poll_fn(|cx| {
            if AP_WORK_READY[idx].load(Ordering::Acquire) {
                Poll::Ready(())
            } else {
                AP_WAKER_SLOTS[idx].with(|slot| *slot = Some(cx.waker().clone()));
                if AP_WORK_READY[idx].load(Ordering::Acquire) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            }
        })
        .await;

        // 4. Consume the `Box<[u8; 256]>` allocated on BSP's `ShardAlloc` shard and
        //    DROP it right here on this AP -> exercises cross-core `RemoteBatch` free!
        let payload = AP_PAYLOAD_SLOTS[idx]
            .with(Option::take)
            .expect("BSP must provide cross-core payload");
        let expected_byte = 0xA0u8 + (logical_id as u8);
        assert!(payload.iter().all(|&b| b == expected_byte));
        let sum: u64 = payload.iter().map(|&b| u64::from(b)).sum();
        drop(payload);

        AP_SHARD_PTRS[idx].store(PER_CPUS[idx].alloc_shard_ptr(), Ordering::Release);
        AP_SUM_ACCUM.fetch_add(sum, Ordering::AcqRel);
        drop(local_vec);
    });

    // Drop executor, flush cross-core remote-free batches back to BSP, and wake BSP via IPI.
    drop(executor);
    ShardAlloc::park_current_core();
    let done = AP_COMPLETED_COUNT.fetch_add(1, Ordering::AcqRel) + 1;
    if done == MAX_CORES - 1
        && let Some(w) = BSP_DONE_WAKER.with(Option::take)
    {
        w.wake();
    }
    park_ap_forever()
}

/// UEFI firmware entry point.
///
/// # Safety
/// Must only be invoked by UEFI firmware with valid `image_handle` and `system_table`.
#[unsafe(no_mangle)]
pub unsafe extern "efiapi" fn efi_main(
    image_handle: Handle,
    system_table: *const SystemTable,
) -> Status {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: CPL 0 on x86_64.
    unsafe { serial.init() };
    let _ = writeln!(serial, "[runtime-smoke] entered efi_main");

    // SAFETY: Firmware passes a valid `SystemTable` and `BootServices`.
    let st = unsafe { &*system_table };
    let bs = unsafe { &*st.boot_services };

    // SAFETY: Configuration table is valid during Boot Services.
    let rsdp_phys =
        unsafe { st.find_acpi_rsdp() }.expect("UEFI configuration table missing ACPI RSDP");

    // 1. Exit UEFI Boot Services.
    let (mmap_len, desc_size) = loop {
        // SAFETY: Single-threaded BSP startup owns `UEFI_MMAP_BUF`.
        let mut map_size = core::mem::size_of_val(unsafe { &*ptr::addr_of!(UEFI_MMAP_BUF) });
        let mut map_key = 0usize;
        let mut desc_size = 0usize;
        let mut desc_ver = 0u32;
        let buf_ptr = ptr::addr_of_mut!(UEFI_MMAP_BUF).cast::<u8>();
        // SAFETY: Valid BootServices::get_memory_map call.
        let s = unsafe {
            (bs.get_memory_map)(
                &mut map_size,
                buf_ptr,
                &mut map_key,
                &mut desc_size,
                &mut desc_ver,
            )
        };
        assert!(s.is_success(), "GetMemoryMap failed: {s:?}");
        // SAFETY: Valid BootServices::exit_boot_services call with current `map_key`.
        let exit_status = unsafe { (bs.exit_boot_services)(image_handle, map_key) };
        if exit_status.is_success() {
            break (map_size, desc_size);
        }
    };
    // SAFETY: CPL 0 immediately after ExitBootServices.
    unsafe { disable_interrupts() };

    // SAFETY: `UEFI_MMAP_BUF[..mmap_len]` was written by `GetMemoryMap`.
    let mmap_bytes =
        unsafe { slice::from_raw_parts(ptr::addr_of!(UEFI_MMAP_BUF).cast::<u8>(), mmap_len) };
    let memory_map = parse_uefi_memory_map(mmap_bytes, desc_size).expect("parse UEFI memory map");

    // 2. Discover Local APIC + SMP CPU topology from ACPI MADT.
    // SAFETY: Identity-mapped ACPI RSDP.
    let rsdp = parse_rsdp(unsafe { read_phys_slice(rsdp_phys, 36) }).expect("parse RSDP");
    let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
    // SAFETY: Identity-mapped RSDT/XSDT.
    let root_bytes = unsafe { read_acpi_table(root_sdt_phys) };
    let mut table_addrs = [PhysAddr::ZERO; 64];
    let table_count = parse_root_sdt_entries(root_bytes, &mut table_addrs).expect("parse root");
    let mut madt = None;
    for &addr in &table_addrs[..table_count] {
        // SAFETY: Identity-mapped ACPI table.
        let bytes = unsafe { read_acpi_table(addr) };
        if let Ok((hdr, _)) = parse_sdt_header(bytes)
            && &hdr.signature == b"APIC"
        {
            madt = Some(parse_madt(bytes).expect("parse MADT"));
        }
    }
    let madt = madt.expect("ACPI MADT missing");
    let bsp_apic_id = cpuid_initial_apic_id();
    let topology = CpuTopology::from_acpi(&madt, None, bsp_apic_id);
    let lapic_phys = madt.local_apic_addr;

    // 3. Bind BSP PerCpuBlock in IA32_GS_BASE, reserve trampoline page 0x8000,
    //    and install `shardheap` global allocator.
    PER_CPUS[0].bind_self_ptr();
    let expected_self = (&PER_CPUS[0] as *const PerCpuBlock) as usize;
    // SAFETY: CPL 0, pinned `'static` `PER_CPUS[0]`.
    unsafe {
        write_gs_base(expected_self as u64);
        assert_eq!(read_per_cpu_self_ptr(), expected_self);
    }

    // SAFETY: Single-threaded BSP owns `FRAME_BITMAP`.
    let bitmap = unsafe { &mut *ptr::addr_of_mut!(FRAME_BITMAP) };
    let mut frames = PhysFrameAllocator::from_memory_map(&memory_map, &mut bitmap[..]);
    // Reserve the 4 KiB SMP trampoline page at 0x8000 so `shardheap` never allocates it.
    frames.mark_allocated(PhysAddr::new(TRAMPOLINE_PHYS), 1);

    let direct_map = DirectMapOffset::identity(4 * 1024 * 1024 * 1024);
    // SAFETY: UEFI identity-maps RAM below 4 GiB writable, `PER_CPUS[0]` is bound.
    unsafe {
        install_shardheap(frames, direct_map, None);
    }

    // 4. Calibrate TSC via CPUID or 8254 PIT Channel 2, then install shared GDT,
    //    64-bit IDT, Local APIC timer, and global LocalApicIpiSender.
    // SAFETY: CPL 0 with interrupts disabled.
    let cal = unsafe { calibrate_tsc() }.expect("calibrate TSC via CPUID or PIT");
    let boot_tsc = rdtsc();
    SMP_CALIBRATION_HZ.store(cal.freq_hz(), Ordering::Release);
    SMP_BOOT_TSC.store(boot_tsc, Ordering::Release);
    let _ = install_shardheap_clock(cal, boot_tsc);

    let lapic_virt = lapic_phys.as_u64() as usize;
    // SAFETY: CPL 0 single-threaded BSP setup; LAPIC is identity-mapped at `lapic_phys`.
    unsafe {
        install_idt();
        init_local_apic_timer(lapic_virt);
    }
    // SAFETY: Identity-mapped Local APIC MMIO page.
    let lapic = unsafe { LocalApic::new(VirtAddr::new(lapic_phys.as_u64())) };
    // SAFETY: `WAKE_IPI_VECTOR` is installed in the shared IDT.
    let ipi_sender = unsafe { LocalApicIpiSender::new(lapic, WAKE_IPI_VECTOR) };
    install_ipi_sender(Arc::new(ipi_sender) as Arc<dyn IpiSender + Send + Sync>);

    let _ = writeln!(
        serial,
        "[runtime-smoke] TSC={} MHz, LAPIC={lapic_phys:?}, cpus={}, tsc_deadline={}",
        cal.freq_hz() / 1_000_000,
        topology.cores().len(),
        using_tsc_deadline()
    );

    // 5. Boot `MetalExecutor` on BSP with real `ApicHltIdle` (`STI; HLT` + APIC timer IRQ).
    let clock = MetalClock::new(cal, boot_tsc, rdtsc);
    // SAFETY: `install_idt` and `init_local_apic_timer` completed above.
    let idle = Arc::new(unsafe { ApicHltIdle::new() });
    let cfg = MetalExecutorConfig::spin(bsp_apic_id, clock)
        .with_preempt_timer(Duration::from_millis(20))
        .with_idle_strategy(idle);
    let executor = MetalExecutor::new(cfg);

    let (sleep_ms, irqs, bg_preemptions, actor_total, aps_online, smp_sum) = executor.run(async {
        // 5a. Core async tasks + local_channel + Semaphore + RwLock.
        let (tx, rx) = local_channel::new_bounded(8);
        let sem = Rc::new(Semaphore::new(1));
        let rw = Rc::new(RwLock::new(0u64));
        let sem_c = Rc::clone(&sem);
        let rw_c = Rc::clone(&rw);
        let prod = spawn_local(async move {
            for i in 1..=10u64 {
                let _p = sem_c.acquire_permit(1).await.unwrap();
                *rw_c.write().await.unwrap() += i;
                tx.send(i).await.unwrap();
                yield_now().await;
            }
        });
        let mut sum = 0u64;
        for _ in 0..10 {
            sum += rx.recv().await.unwrap();
        }
        prod.await;
        assert_eq!(sum, 55);
        assert_eq!(*rw.read().await.unwrap(), 55);

        // 5b. Hardware interrupt sleep (`STI; HLT` woken by Local APIC TSC-deadline IRQ).
        let irqs_before = timer_irq_count();
        let t0 = now();
        sleep(Duration::from_millis(15)).await;
        let elapsed_ms = now().saturating_duration_since(t0).as_millis() as u64;
        let irqs_fired = timer_irq_count().saturating_sub(irqs_before);
        assert!(elapsed_ms >= 13, "sleep too short: {elapsed_ms}ms");
        assert!(irqs_fired >= 1, "expected >= 1 APIC timer IRQ");

        let timed = timeout(Duration::from_millis(5), sleep(Duration::from_millis(80))).await;
        assert!(timed.is_err(), "expected timeout to trigger");

        // 5c. Cooperative preemption across `Latency::Matters(2ms)` and background queues.
        let bg_tq = create_task_queue(Shares::Static(100), Latency::NotImportant, "bg");
        let lat_tq = create_task_queue(
            Shares::Static(1000),
            Latency::Matters(Duration::from_millis(2)),
            "lat",
        );
        let bg_done = Rc::new(Cell::new(false));
        let lat_preempted_bg = Rc::new(Cell::new(false));
        let preempts = Rc::new(Cell::new(0usize));

        let bg_done_c = Rc::clone(&bg_done);
        let preempts_c = Rc::clone(&preempts);
        let bg_task = spawn_local_into(
            async move {
                let start = now();
                while now().saturating_duration_since(start) < Duration::from_millis(10) {
                    if need_preempt() {
                        preempts_c.set(preempts_c.get() + 1);
                    }
                    yield_if_needed().await;
                }
                bg_done_c.set(true);
            },
            bg_tq,
        )
        .unwrap();

        let bg_done_l = Rc::clone(&bg_done);
        let lat_saw_l = Rc::clone(&lat_preempted_bg);
        let lat_task = spawn_local_into(
            async move {
                sleep(Duration::from_millis(3)).await;
                lat_saw_l.set(!bg_done_l.get());
            },
            lat_tq,
        )
        .unwrap();

        lat_task.await;
        bg_task.await;
        remove_task_queue(lat_tq).unwrap();
        remove_task_queue(bg_tq).unwrap();
        assert!(lat_preempted_bg.get());
        assert!(preempts.get() > 0);

        // 5d. Live `actor-core` actor system on `MetalActorRuntime` + `shardheap`.
        let id_gen = Rc::new(ActorIdGenerator::new(NodeId(0), ShardId(0)));
        let actor_id = id_gen.next_id();
        let (actor_tx, actor_rx) =
            local_mailbox::<MetalCounterMsg>(actor_id, MailboxConfig::bounded(32));
        let actor_ref = LocalRef::new(actor_tx);
        let runtime_handle = RuntimeHandle::new(MetalActorRuntime, Rc::clone(&id_gen));
        let dyn_boundary: Rc<dyn PollBoundary> = Rc::new(NoCatchBoundary);

        let actor_task = spawn_local({
            let self_ref = actor_ref.clone();
            let id_gen = Rc::clone(&id_gen);
            async move {
                run_actor_with_handles(
                    actor_id,
                    || MetalCounterActor { total: 0 },
                    actor_rx,
                    None,
                    Some(self_ref),
                    ActorConfig::default(),
                    MetalActorRuntime,
                    NoCatchBoundary,
                    runtime_handle,
                    dyn_boundary,
                    RunnerHooks {
                        id_gen: Some(id_gen),
                        ..RunnerHooks::default()
                    },
                )
                .await
            }
        });

        for i in 1..=20u64 {
            actor_ref.tell(MetalCounterMsg::Add(i)).await.unwrap();
        }
        actor_ref
            .tell(MetalCounterMsg::SleepAndAdd(Duration::from_millis(5), 100))
            .await
            .unwrap();
        let got = actor_ref.ask(MetalCounterMsg::Get).await.unwrap();
        assert_eq!(got, 310);
        actor_ref.tell(MetalCounterMsg::Stop).await.unwrap();
        assert_eq!(actor_task.await, ExitReason::Normal);

        // 5e. Boot AP cores 1, 2, and 3 via INIT-SIPI-SIPI and test live 4-vCPU
        //     cross-core Dekker wake IPIs + cross-core `ShardAlloc` remote frees!
        let mut ap_specs: Vec<ApStartSpec<'static>> = Vec::new();
        let mut next_logical = 1u32;
        for cpu in topology.cores() {
            if cpu.apic_id == bsp_apic_id {
                continue;
            }
            if (next_logical as usize) >= MAX_CORES {
                break;
            }
            let stack_pages = 16usize; // 64 KiB dedicated stack per AP
            let stack_base = with_frame_provider(|p| p.alloc_pages(stack_pages))
                .flatten()
                .expect("alloc AP stack")
                .0;
            let stack_top = (stack_base.as_ptr() as u64) + ((stack_pages * 4096) as u64);
            ap_specs.push(ApStartSpec::new(
                next_logical,
                cpu.apic_id,
                &PER_CPUS[next_logical as usize],
                stack_top,
            ));
            next_logical += 1;
        }
        assert_eq!(ap_specs.len(), MAX_CORES - 1, "expected 3 APs under -smp 4");

        // SAFETY: Trampoline page 0x8000 is reserved, GDT/IDT/LAPIC initialized,
        // stacks are 64 KiB exclusively owned physical mappings.
        let online = unsafe { boot_aps(&lapic, lapic_virt, &clock, &ap_specs, ap_worker_main) }
            .expect("boot_aps INIT-SIPI-SIPI");
        assert_eq!(online, MAX_CORES - 1);

        // Wait until all 3 APs have slept, registered their wakers, and parked in `STI; HLT`.
        loop {
            let all_ready = (1..MAX_CORES).all(|i| AP_WAKER_SLOTS[i].with(|s| s.is_some()));
            if all_ready {
                break;
            }
            sleep(Duration::from_millis(1)).await;
        }
        // Give APs 3 ms to complete parking in `STI; HLT` so BSP's wakes fire real hardware IPIs.
        sleep(Duration::from_millis(3)).await;

        // Allocate 3 `Box<[u8; 256]>` on BSP's shard, hand them to APs 1..3, and
        // wake each parked AP via cross-core `ForeignWake` + hardware Dekker IPI!
        for i in 1..MAX_CORES {
            let fill = 0xA0u8 + (i as u8);
            let boxed = Box::new([fill; 256]);
            AP_PAYLOAD_SLOTS[i].with(|slot| *slot = Some(boxed));
            AP_WORK_READY[i].store(true, Ordering::Release);
            let waker = AP_WAKER_SLOTS[i]
                .with(Option::take)
                .expect("AP waker registered");
            waker.wake();
        }

        // Park BSP in `STI; HLT` until the last AP finishes and wakes BSP back via IPI!
        poll_fn(|cx| {
            if AP_COMPLETED_COUNT.load(Ordering::Acquire) == MAX_CORES - 1 {
                Poll::Ready(())
            } else {
                BSP_DONE_WAKER.with(|slot| *slot = Some(cx.waker().clone()));
                if AP_COMPLETED_COUNT.load(Ordering::Acquire) == MAX_CORES - 1 {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            }
        })
        .await;

        let expected_sum: u64 = (1..MAX_CORES)
            .map(|i| 256u64 * u64::from(0xA0u8 + (i as u8)))
            .sum();
        let actual_sum = AP_SUM_ACCUM.load(Ordering::Acquire);
        assert_eq!(actual_sum, expected_sum, "SMP payload checksum mismatch");

        (
            elapsed_ms,
            irqs_fired,
            preempts.get(),
            got,
            online,
            actual_sum,
        )
    });

    // Drain cross-core `RemoteBatch` frees returned from APs 1..3 back to BSP's shard.
    ShardAlloc::maintain();
    ShardAlloc::trim();

    // Verify all 4 cores used distinct non-zero per-CPU `ShardAlloc` shard records.
    AP_SHARD_PTRS[0].store(PER_CPUS[0].alloc_shard_ptr(), Ordering::Release);
    let shards = [
        AP_SHARD_PTRS[0].load(Ordering::Acquire),
        AP_SHARD_PTRS[1].load(Ordering::Acquire),
        AP_SHARD_PTRS[2].load(Ordering::Acquire),
        AP_SHARD_PTRS[3].load(Ordering::Acquire),
    ];
    for i in 0..MAX_CORES {
        assert_ne!(shards[i], 0, "core {i} shard pointer must be non-zero");
        for j in (i + 1)..MAX_CORES {
            assert_ne!(
                shards[i], shards[j],
                "cores {i} and {j} must have distinct shardheap records"
            );
        }
    }
    let wake_ipis = ipi_irq_count();
    assert!(
        wake_ipis >= 3,
        "expected >= 3 cross-core hardware wake IPIs, got {wake_ipis}"
    );

    let _ = writeln!(
        serial,
        "[runtime-smoke] glommio-core + ApicHltIdle OK (sleep={sleep_ms}ms, apic_irqs={irqs}, total_timer_irqs={}, bg_preemptions={bg_preemptions})",
        timer_irq_count()
    );
    let _ = writeln!(
        serial,
        "[runtime-smoke] actor-core MetalActorRuntime OK (counter={actor_total})"
    );
    let _ = writeln!(
        serial,
        "[runtime-smoke] SMP 4-vCPU OK (aps_online={aps_online}, wake_ipis={wake_ipis}, sum={smp_sum}, shards=[{:#x}, {:#x}, {:#x}, {:#x}])",
        shards[0], shards[1], shards[2], shards[3]
    );
    let _ = writeln!(serial, "GLOMMIO_METAL_RUNTIME_SMOKE_PASS");

    // SAFETY: Exit QEMU cleanly with status 33 (`(0x10 << 1) | 1`).
    unsafe { qemu_debug_exit(EXIT_SUCCESS_CODE) }
}
