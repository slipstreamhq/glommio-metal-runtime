//! Live bare-metal x86_64 UEFI smoke binary for `glommio-metal-runtime`.
//!
//! Boots under QEMU + OVMF (`-machine q35 -smp 4 -m 256M`), exits UEFI Boot
//! Services, installs `shardheap` via `glommio-metal-shardheap`, calibrates
//! TSC via 8254 PIT Channel 2, installs the 64-bit IDT and Local APIC
//! TSC-deadline timer, and runs a real `glommio-core` `MetalExecutor` with
//! `ApicHltIdle` (`STI; HLT`), cooperative preemption across task queues, and
//! a live `actor-core` actor system on raw bare-metal RAM.

#![no_std]
#![no_main]

extern crate alloc;

use alloc::{rc::Rc, sync::Arc};
use core::{cell::Cell, fmt::Write as _, panic::PanicInfo, ptr, slice, time::Duration};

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
    acpi::{parse_madt, parse_root_sdt_entries, parse_rsdp, parse_sdt_header},
    addr::{DirectMapOffset, PhysAddr},
    arch::x86_64::{
        COM1_PORT, Serial16550, cpuid_initial_apic_id, disable_interrupts, qemu_debug_exit, rdtsc,
        read_per_cpu_self_ptr, write_gs_base,
    },
    frame_alloc::PhysFrameAllocator,
    per_cpu::PerCpuBlock,
    uefi_abi::{Handle, Status, SystemTable, parse_uefi_memory_map},
};
use glommio_metal_runtime::{
    MetalActorRuntime, MetalClock, MetalExecutor, MetalExecutorConfig,
    arch::x86_64_irq::{
        ApicHltIdle, calibrate_tsc, init_local_apic_timer, install_idt, timer_irq_count,
        using_tsc_deadline,
    },
    create_task_queue, need_preempt, now, remove_task_queue, sleep, spawn_local, spawn_local_into,
    timeout, yield_if_needed, yield_now,
};
use glommio_metal_shardheap::{
    install as install_shardheap, install_clock as install_shardheap_clock, shardheap::ShardAlloc,
};

#[global_allocator]
static GLOBAL_ALLOC: ShardAlloc = ShardAlloc::new();

const EXIT_SUCCESS_CODE: u32 = 0x10;
const EXIT_FAILURE_CODE: u32 = 0x11;

static mut UEFI_MMAP_BUF: [u8; 32 * 1024] = [0u8; 32 * 1024];
static mut FRAME_BITMAP: [u64; 2048] = [0u64; 2048];
static BSP_PER_CPU: PerCpuBlock = PerCpuBlock::new(0, 0, 0);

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

    // 2. Discover Local APIC physical address from ACPI MADT.
    // SAFETY: Identity-mapped ACPI RSDP.
    let rsdp = parse_rsdp(unsafe { read_phys_slice(rsdp_phys, 36) }).expect("parse RSDP");
    let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
    // SAFETY: Identity-mapped RSDT/XSDT.
    let root_bytes = unsafe { read_acpi_table(root_sdt_phys) };
    let mut table_addrs = [PhysAddr::ZERO; 64];
    let table_count = parse_root_sdt_entries(root_bytes, &mut table_addrs).expect("parse root");
    let mut lapic_phys = PhysAddr::new(0xFEE0_0000);
    for &addr in &table_addrs[..table_count] {
        // SAFETY: Identity-mapped ACPI table.
        let bytes = unsafe { read_acpi_table(addr) };
        if let Ok((hdr, _)) = parse_sdt_header(bytes)
            && &hdr.signature == b"APIC"
        {
            let madt = parse_madt(bytes).expect("parse MADT");
            lapic_phys = madt.local_apic_addr;
        }
    }

    // 3. Bind PerCpuBlock in IA32_GS_BASE and install `shardheap` global allocator.
    BSP_PER_CPU.bind_self_ptr();
    let expected_self = (&BSP_PER_CPU as *const PerCpuBlock) as usize;
    // SAFETY: CPL 0, pinned `'static` `BSP_PER_CPU`.
    unsafe {
        write_gs_base(expected_self as u64);
        assert_eq!(read_per_cpu_self_ptr(), expected_self);
    }

    // SAFETY: Single-threaded BSP owns `FRAME_BITMAP`.
    let bitmap = unsafe { &mut *ptr::addr_of_mut!(FRAME_BITMAP) };
    let frames = PhysFrameAllocator::from_memory_map(&memory_map, &mut bitmap[..]);
    let direct_map = DirectMapOffset::identity(4 * 1024 * 1024 * 1024);
    // SAFETY: UEFI identity-maps RAM below 4 GiB writable, `BSP_PER_CPU` is bound.
    unsafe {
        install_shardheap(frames, direct_map, None);
    }

    // 4. Calibrate TSC via CPUID or 8254 PIT Channel 2, then install IDT + Local APIC timer.
    // SAFETY: CPL 0 with interrupts disabled.
    let cal = unsafe { calibrate_tsc() }.expect("calibrate TSC via CPUID or PIT");
    let boot_tsc = rdtsc();
    let _ = install_shardheap_clock(cal, boot_tsc);
    // SAFETY: CPL 0 single-threaded BSP setup; LAPIC is identity-mapped at `lapic_phys`.
    unsafe {
        install_idt();
        init_local_apic_timer(lapic_phys.as_u64() as usize);
    }
    let _ = writeln!(
        serial,
        "[runtime-smoke] TSC={} MHz, LAPIC={lapic_phys:?}, tsc_deadline={}",
        cal.freq_hz() / 1_000_000,
        using_tsc_deadline()
    );

    // 5. Boot `MetalExecutor` with real `ApicHltIdle` (`STI; HLT` + APIC timer IRQ).
    let clock = MetalClock::new(cal, boot_tsc, rdtsc);
    // SAFETY: `install_idt` and `init_local_apic_timer` completed above.
    let idle = Arc::new(unsafe { ApicHltIdle::new() });
    let cfg = MetalExecutorConfig::spin(cpuid_initial_apic_id(), clock)
        .with_preempt_timer(Duration::from_millis(20))
        .with_idle_strategy(idle);
    let executor = MetalExecutor::new(cfg);

    let (sleep_ms, irqs, bg_preemptions, actor_total) = executor.run(async {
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
        assert!(
            elapsed_ms >= 13,
            "hardware sleep returned too early: {elapsed_ms} ms"
        );
        assert!(
            irqs_fired >= 1,
            "expected at least 1 hardware Local APIC timer IRQ, got {irqs_fired}"
        );

        // Verify timeout combinator on real hardware timers.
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
        assert!(
            lat_preempted_bg.get(),
            "latency queue should preempt background queue"
        );
        assert!(
            preempts.get() > 0,
            "background queue should observe preemption"
        );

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
        let exit = actor_task.await;
        assert_eq!(exit, ExitReason::Normal);

        (elapsed_ms, irqs_fired, preempts.get(), got)
    });

    ShardAlloc::maintain();
    ShardAlloc::trim();
    let _ = writeln!(
        serial,
        "[runtime-smoke] glommio-core + ApicHltIdle OK (sleep={sleep_ms}ms, apic_irqs={irqs}, total_irqs={}, bg_preemptions={bg_preemptions})",
        timer_irq_count()
    );
    let _ = writeln!(
        serial,
        "[runtime-smoke] actor-core MetalActorRuntime OK (counter={actor_total}, gs_shard={:#x})",
        BSP_PER_CPU.alloc_shard_ptr()
    );
    let _ = writeln!(serial, "GLOMMIO_METAL_RUNTIME_SMOKE_PASS");

    // SAFETY: Exit QEMU cleanly with status 33 (`(0x10 << 1) | 1`).
    unsafe { qemu_debug_exit(EXIT_SUCCESS_CODE) }
}
