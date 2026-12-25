//! Reusable `x86_64` UEFI boot, ACPI discovery, hardened W^X paging, dynamic
//! N-core MADT SMP bring-up, and sharded [`MetalExecutor`] orchestration.
//!
//! This module encapsulates the entire Layer 0/Layer 1 bare-metal bootstrap
//! sequence so unikernel applications can boot from `efi_main` into a live
//! N-core sharded async runtime in a handful of safe calls:
//!
//! 1. [`MetalEarlyBoot::enter_uefi`] exits UEFI Boot Services, parses the
//!    firmware memory map and ACPI (`MADT`, `SRAT`, `MCFG`), binds the BSP's
//!    `%gs:0` [`PerCpuBlock`], bootstraps the dynamic multi-GB
//!    [`PhysFrameAllocator`], reserves SMP trampoline page `0x8000`, and
//!    installs the caller's global allocator via [`MetalHeapHooks`].
//! 2. The caller optionally enumerates PCIe ECAM devices and collects their
//!    32/64-bit MMIO BAR ranges.
//! 3. [`MetalEarlyBoot::harden_and_boot_smp`] allocates per-AP stacks with 4 KiB
//!    unmapped hardware guard pages, builds and activates hardened W^X PE32+
//!    identity page tables (`CR0.WP`, `CR4.PGE`, `IA32_EFER.NXE`), calibrates
//!    TSC, installs the shared GDT/IDT and Local APIC + [`LocalApicIpiSender`],
//!    boots all discovered AP cores via INIT-SIPI-SIPI, locks trampoline page
//!    `0x8000` back to `RW + NX`, and returns a live [`MetalKernel`].
//! 4. [`MetalKernel::run_bsp_and_aps`] or [`MetalKernel::run_sharded`] launches
//!    one [`MetalExecutor`] + [`ApicHltIdle`] per online core and waits cleanly
//!    for all cores to finish before returning.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::{
    fmt::{self, Write as _},
    future::Future,
    panic::PanicInfo,
    ptr, slice,
    sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU64, AtomicUsize, Ordering},
};

use glommio_metal_hal::{
    DirectMapFrameProvider,
    acpi::{
        ACPI_PM1_CNT_SCI_EN, ACPI_PM1_EN_PWRBTN, ACPI_PM1_STS_PWRBTN, CpuTopology, FadtPowerInfo,
        MadtInfo, McfgInfo, SratInfo, parse_dsdt_s5_sleep_types, parse_fadt_power, parse_madt,
        parse_mcfg, parse_root_sdt_entries, parse_rsdp, parse_sdt_header, parse_srat,
    },
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr, VirtAddr},
    arch::x86_64::{
        COM1_PORT, LocalApic, LocalApicIpiSender, Serial16550, acpi_s5_power_off,
        activate_hardened_page_tables, cpuid_initial_apic_id, disable_interrupts,
        enable_nx_and_write_protect, enable_simd_xsave, halt, has_1gib_pages, invlpg, inw, outb,
        outw, qemu_debug_exit, rdtsc, read_per_cpu_self_ptr, read_rbp, write_gs_base,
    },
    backtrace::capture_stack_backtrace,
    bootstrap_frame_allocator,
    frame_alloc::PhysFrameAllocator,
    ipi::IpiSender,
    memory_map::MemoryMap,
    paging::{
        HardenedTableReport, PageFlags, PageTableMapper, PeImageMap, build_hardened_identity_tables,
    },
    pe::{MAX_PE_SECTIONS, PeSection, parse_pe_build_id, parse_pe_sections},
    per_cpu::PerCpuBlock,
    slab::PageProvider,
    tsc::TscCalibration,
    uefi_abi::{Handle, SystemTable, parse_uefi_memory_map},
};

use crate::{
    MetalClock, MetalExecutor, MetalExecutorConfig,
    arch::{
        x86_64_irq::{
            ApicHltIdle, WAKE_IPI_VECTOR, calibrate_tsc, init_local_apic_timer, install_idt,
            ipi_irq_count as arch_ipi_irq_count, timer_irq_count as arch_timer_irq_count,
        },
        x86_64_smp::{ApStartSpec, TRAMPOLINE_PHYS, boot_aps, park_ap_forever},
    },
    crash::{
        CrashEvent, CrashKind, StackString, format_crash_build_and_backtrace, image_build_info,
        invoke_crash_hook, register_image_build_info, serial_ring,
    },
    install_ipi_sender,
};

/// Architecture-neutral bare-metal serial console (`COM1` on `x86_64`, `PL011`
/// on `aarch64`).
#[derive(Debug, Clone, Copy)]
pub struct MetalSerial(Serial16550);

impl MetalSerial {
    /// Opens the active COM1 (`0x3F8`) serial console.
    #[inline]
    pub const fn new() -> Self {
        Self(Serial16550::new(COM1_PORT))
    }

    /// Appends `s` into the non-blocking in-RAM serial ring buffer without
    /// spinning on UART TX FIFO readiness.
    #[inline]
    pub fn write_buffered(s: &str) -> usize {
        serial_ring().push_str(s)
    }

    /// Drains up to `max_bytes` from the non-blocking serial ring buffer to
    /// COM1 using `try_write_byte`, stopping immediately if the FIFO is full.
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 on x86_64 with COM1 initialized.
    #[inline]
    pub unsafe fn drain_buffered(&self, max_bytes: usize) -> usize {
        serial_ring().drain_to(
            |b| {
                // SAFETY: Caller guarantees initialized COM1 at CPL 0.
                unsafe { self.0.try_write_byte(b) }
            },
            max_bytes,
        )
    }
}

impl Default for MetalSerial {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Write for MetalSerial {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.write_str(s)
    }
}

/// Returns the total number of timer IRQs serviced (`TIMER_VECTOR` on `x86_64`).
#[inline]
pub fn timer_irq_count() -> u64 {
    arch_timer_irq_count()
}

/// Returns the total number of cross-core wake IPIs serviced (`WAKE_IPI_VECTOR` on `x86_64`).
#[inline]
pub fn ipi_irq_count() -> u64 {
    arch_ipi_irq_count()
}

/// Default upper limit on discovered SMP cores (`1..=64`).
pub const DEFAULT_MAX_CORES: usize = 64;

/// Default total 4 KiB pages allocated per AP stack (`1` unmapped guard page +
/// `16` usable pages = `64 KiB` stack).
pub const DEFAULT_AP_STACK_PAGES: usize = 17;

/// Static scratch buffer for UEFI `GetMemoryMap` (guarded by `UEFI_BOOT_ENTERED`).
static mut UEFI_MMAP_BUF: [u8; 32 * 1024] = [0u8; 32 * 1024];

/// BSP per-CPU control block pinned at `%gs:0`.
static BSP_PER_CPU: PerCpuBlock = PerCpuBlock::new(0, 0, 0);

static UEFI_BOOT_ENTERED: AtomicBool = AtomicBool::new(false);
static SMP_RUN_STARTED: AtomicBool = AtomicBool::new(false);
static SMP_CALIBRATION_HZ: AtomicU64 = AtomicU64::new(0);
static SMP_BOOT_TSC: AtomicU64 = AtomicU64::new(0);
static SMP_APS_HARDENED: AtomicUsize = AtomicUsize::new(0);
static SMP_LAUNCH_READY: AtomicBool = AtomicBool::new(false);
static SMP_ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
static SMP_RUNNER_FN: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static SMP_PAYLOAD_PTR: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static SMP_SHARED_PTRS: AtomicPtr<*const ()> = AtomicPtr::new(ptr::null_mut());
static SMP_APS_DONE: AtomicUsize = AtomicUsize::new(0);
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
static ACPI_POWER_VALID: AtomicBool = AtomicBool::new(false);
static ACPI_PM1A_EVT_BLK: AtomicU16 = AtomicU16::new(0);
static ACPI_PM1B_EVT_BLK: AtomicU16 = AtomicU16::new(0);
static ACPI_PM1_EVT_LEN: AtomicU8 = AtomicU8::new(4);
static ACPI_PM1A_CNT_BLK: AtomicU16 = AtomicU16::new(0);
static ACPI_PM1B_CNT_BLK: AtomicU16 = AtomicU16::new(0);
static ACPI_SMI_CMD: AtomicU16 = AtomicU16::new(0);
static ACPI_ENABLE_VAL: AtomicU8 = AtomicU8::new(0);
static ACPI_SLP_TYPA: AtomicU8 = AtomicU8::new(0xFF);
static ACPI_SLP_TYPB: AtomicU8 = AtomicU8::new(0xFF);
static ACPI_FIXED_PWRBTN: AtomicBool = AtomicBool::new(false);

type ApRunnerFn = fn(u32, u32, usize, *const (), *const ()) -> !;

/// Adapter connecting [`MetalEarlyBoot`] and [`MetalKernel`] to the unikernel's
/// global physical-frame and heap allocator (for example `glommio-metal-shardheap`).
///
/// Keeping this interface allocator-agnostic preserves `glommio-metal-runtime`'s
/// MSRV `1.92` and allows any `#![no_std]` global allocator to plug in cleanly.
pub trait MetalHeapHooks: Copy + Send + Sync + 'static {
    /// Installs the global allocator backed by `frames` and `direct_map`.
    ///
    /// # Safety
    ///
    /// Invoked once on the BSP immediately after UEFI `ExitBootServices` while
    /// all usable physical RAM is identity-mapped writable.
    unsafe fn install_heap(
        self,
        frames: PhysFrameAllocator<&'static mut [u64]>,
        direct_map: DirectMapOffset,
    );

    /// Invokes `f` with exclusive access to the installed
    /// [`DirectMapFrameProvider`].
    fn with_frame_provider<R>(
        self,
        f: impl FnOnce(&mut DirectMapFrameProvider<'_, &'static mut [u64]>) -> R,
    ) -> R;

    /// Optionally binds the calibrated monotonic TSC clock for heap maintenance.
    fn install_clock(self, _cal: TscCalibration, _boot_tsc: u64) {}

    /// Invoked on each AP core after its [`MetalExecutor`] finishes and drops,
    /// right before halting the AP (for example `ShardAlloc::park_current_core`).
    fn park_current_core(self) {}
}

/// Configuration for [`MetalEarlyBoot::enter_uefi`] and SMP bring-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalBootConfig {
    /// Upper cap on brought-up CPU cores (including BSP). Defaults to `64`.
    pub max_cores: usize,
    /// Total 4 KiB pages allocated per AP stack (`1` unmapped guard page plus
    /// `ap_stack_pages - 1` usable stack pages). Defaults to `17` (64 KiB).
    pub ap_stack_pages: usize,
    /// Whether to initialize COM1 (`0x3F8`) serial output on entry. Defaults to `true`.
    pub init_com1: bool,
    /// Direct-map identity limit passed to [`DirectMapOffset::identity`].
    /// Defaults to `1 << 46` (64 TiB).
    pub direct_map_limit: u64,
}

impl Default for MetalBootConfig {
    fn default() -> Self {
        Self {
            max_cores: DEFAULT_MAX_CORES,
            ap_stack_pages: DEFAULT_AP_STACK_PAGES,
            init_com1: true,
            direct_map_limit: 1u64 << 46,
        }
    }
}

impl MetalBootConfig {
    /// Sets the maximum number of online CPU cores (clamped to `>= 1`).
    #[inline]
    pub const fn with_max_cores(mut self, max_cores: usize) -> Self {
        self.max_cores = if max_cores == 0 { 1 } else { max_cores };
        self
    }

    /// Sets the number of 4 KiB pages per AP stack (including 1 guard page,
    /// clamped to `>= 2`).
    #[inline]
    pub const fn with_ap_stack_pages(mut self, pages: usize) -> Self {
        self.ap_stack_pages = if pages < 2 { 2 } else { pages };
        self
    }

    /// Controls whether COM1 (`0x3F8`) serial UART is initialized on entry.
    #[inline]
    pub const fn with_serial_init(mut self, init_com1: bool) -> Self {
        self.init_com1 = init_com1;
        self
    }
}

struct EarlyBootTables {
    memory_map: Box<MemoryMap>,
    madt: Box<MadtInfo>,
    srat: Option<Box<SratInfo>>,
    mcfg: Option<McfgInfo>,
    topology: Box<CpuTopology>,
}

/// Stage-1 UEFI boot context immediately after `ExitBootServices`, ACPI
/// discovery, and global heap installation, **before** switching to hardened
/// W^X page tables and booting SMP Application Processors.
///
/// Use this stage to enumerate PCIe ECAM devices and collect their 32/64-bit
/// MMIO BAR ranges before calling [`Self::harden_and_boot_smp`].
pub struct MetalEarlyBoot<H: MetalHeapHooks> {
    heap: H,
    config: MetalBootConfig,
    tables: Box<EarlyBootTables>,
    bsp_apic_id: u32,
    direct_map: DirectMapOffset,
    free_bytes: u64,
    loaded_image: Option<(PhysAddr, u64)>,
}

impl<H: MetalHeapHooks> fmt::Debug for MetalEarlyBoot<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalEarlyBoot")
            .field("bsp_apic_id", &self.bsp_apic_id)
            .field("madt_cores", &self.tables.topology.num_cores())
            .field("free_bytes", &self.free_bytes)
            .field("has_mcfg", &self.tables.mcfg.is_some())
            .finish_non_exhaustive()
    }
}

unsafe fn read_phys_slice<'a>(phys: PhysAddr, len: usize) -> &'a [u8] {
    let p = ptr::with_exposed_provenance::<u8>(phys.as_u64() as usize);
    // SAFETY: Caller guarantees `phys..phys + len` is identity-mapped readable memory.
    unsafe { slice::from_raw_parts(p, len) }
}

unsafe fn read_acpi_table<'a>(phys: PhysAddr) -> &'a [u8] {
    // SAFETY: Every ACPI SDT starts with a 36-byte header containing its total length.
    let hdr = unsafe { read_phys_slice(phys, 36) };
    let total_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    // SAFETY: Firmware guarantees the ACPI table spans `total_len` bytes.
    unsafe { read_phys_slice(phys, total_len) }
}

impl<H: MetalHeapHooks> MetalEarlyBoot<H> {
    /// Exits UEFI Boot Services, parses the firmware memory map and ACPI tables
    /// (`MADT`, `SRAT`, `MCFG`), binds `%gs:0` for the BSP, bootstraps the
    /// dynamic multi-GB physical frame allocator, reserves SMP trampoline page
    /// `0x8000`, and installs the global heap allocator via `heap`.
    ///
    /// # Safety
    ///
    /// Must be called exactly once from `efi_main` on the x86_64 BSP at CPL 0
    /// with valid UEFI `image_handle` and `system_table` pointers.
    pub unsafe fn enter_uefi(
        image_handle: Handle,
        system_table: *const SystemTable,
        heap: H,
        config: MetalBootConfig,
    ) -> Self {
        assert!(
            !UEFI_BOOT_ENTERED.swap(true, Ordering::AcqRel),
            "MetalEarlyBoot::enter_uefi may only be called once"
        );

        if config.init_com1 {
            let serial = Serial16550::new(COM1_PORT);
            // SAFETY: CPL 0 on x86_64.
            unsafe { serial.init() };
        }

        // SAFETY: Valid UEFI `SystemTable` passed by firmware.
        let st = unsafe { &*system_table };
        let bs = unsafe { &*st.boot_services };
        // SAFETY: Configuration tables and LoadedImageProtocol are valid during Boot Services.
        let rsdp_phys =
            unsafe { st.find_acpi_rsdp() }.expect("ACPI RSDP missing from UEFI config tables");
        let loaded_image = unsafe { bs.loaded_image(image_handle) };

        let (mmap_len, desc_size) = loop {
            // SAFETY: Guarded single-call BSP startup owns `UEFI_MMAP_BUF`.
            let mut map_size = core::mem::size_of_val(unsafe { &*ptr::addr_of!(UEFI_MMAP_BUF) });
            let mut map_key = 0usize;
            let mut desc_size = 0usize;
            let mut desc_ver = 0u32;
            let buf_ptr = ptr::addr_of_mut!(UEFI_MMAP_BUF).cast::<u8>();
            // SAFETY: Valid BootServices::get_memory_map call.
            let status = unsafe {
                (bs.get_memory_map)(
                    &mut map_size,
                    buf_ptr,
                    &mut map_key,
                    &mut desc_size,
                    &mut desc_ver,
                )
            };
            assert!(status.is_success(), "GetMemoryMap failed: {status:?}");
            // SAFETY: Valid BootServices::exit_boot_services call.
            let exit_status = unsafe { (bs.exit_boot_services)(image_handle, map_key) };
            if exit_status.is_success() {
                break (map_size, desc_size);
            }
        };

        // SAFETY: CPL 0 immediately after ExitBootServices.
        unsafe {
            disable_interrupts();
            let _ = enable_simd_xsave();
        }

        // SAFETY: `UEFI_MMAP_BUF[..mmap_len]` was written by `GetMemoryMap`.
        let mmap_bytes =
            unsafe { slice::from_raw_parts(ptr::addr_of!(UEFI_MMAP_BUF).cast::<u8>(), mmap_len) };
        let memory_map =
            parse_uefi_memory_map(mmap_bytes, desc_size).expect("parse UEFI memory map");

        BSP_PER_CPU.bind_self_ptr();
        let expected_self = (&BSP_PER_CPU as *const PerCpuBlock) as usize;
        // SAFETY: CPL 0 pinned `'static` `BSP_PER_CPU`.
        unsafe {
            write_gs_base(expected_self as u64);
            assert_eq!(read_per_cpu_self_ptr(), expected_self);
        }

        let direct_map = DirectMapOffset::identity(config.direct_map_limit);
        // SAFETY: UEFI identity-maps all usable physical RAM writable.
        let mut frames = unsafe { bootstrap_frame_allocator(&memory_map, direct_map) }
            .expect("bootstrap dynamic multi-GB frame allocator");
        frames.mark_allocated(PhysAddr::new(TRAMPOLINE_PHYS), 1);
        let free_bytes = (frames.free_frames() as u64) * PAGE_SIZE_4K;

        // SAFETY: UEFI identity-maps usable RAM writable during initialization.
        unsafe {
            heap.install_heap(frames, direct_map);
        }

        let bsp_apic_id = cpuid_initial_apic_id();
        let memory_map = Box::new(memory_map);
        // Parse ACPI tables into heap storage so UEFI's boot stack stays tiny.
        // SAFETY: Identity-mapped ACPI firmware tables.
        let tables = unsafe { Self::parse_acpi_boxed(rsdp_phys, memory_map, bsp_apic_id) };

        Self {
            heap,
            config,
            tables,
            bsp_apic_id,
            direct_map,
            free_bytes,
            loaded_image,
        }
    }

    #[inline(never)]
    unsafe fn parse_acpi_boxed(
        rsdp_phys: PhysAddr,
        memory_map: Box<MemoryMap>,
        bsp_apic_id: u32,
    ) -> Box<EarlyBootTables> {
        // SAFETY: Identity-mapped ACPI firmware tables.
        let rsdp = parse_rsdp(unsafe { read_phys_slice(rsdp_phys, 36) }).expect("parse RSDP");
        let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
        // SAFETY: Identity-mapped ACPI root SDT.
        let root_bytes = unsafe { read_acpi_table(root_sdt_phys) };
        let mut table_addrs = [PhysAddr::ZERO; 64];
        let table_count =
            parse_root_sdt_entries(root_bytes, &mut table_addrs).expect("parse ACPI root SDT");

        let mut madt: Option<Box<MadtInfo>> = None;
        let mut srat: Option<Box<SratInfo>> = None;
        let mut mcfg: Option<McfgInfo> = None;
        for &addr in &table_addrs[..table_count] {
            // SAFETY: Identity-mapped ACPI table.
            let bytes = unsafe { read_acpi_table(addr) };
            if let Ok((hdr, _)) = parse_sdt_header(bytes) {
                match &hdr.signature {
                    b"APIC" => madt = Some(Box::new(parse_madt(bytes).expect("parse ACPI MADT"))),
                    b"SRAT" => srat = Some(Box::new(parse_srat(bytes).expect("parse ACPI SRAT"))),
                    b"MCFG" => mcfg = Some(parse_mcfg(bytes).expect("parse ACPI MCFG")),
                    b"FACP" => {
                        if let Ok(mut pwr) = parse_fadt_power(bytes) {
                            if let Some(dsdt_phys) = pwr.dsdt_addr {
                                // SAFETY: Identity-mapped ACPI DSDT firmware table.
                                let dsdt_bytes = unsafe { read_acpi_table(dsdt_phys) };
                                if let Some((typa, typb)) = parse_dsdt_s5_sleep_types(dsdt_bytes) {
                                    pwr.slp_typa = Some(typa);
                                    pwr.slp_typb = Some(typb);
                                }
                            }
                            // SAFETY: CPL 0 early boot with valid ACPI FADT PM1 I/O ports.
                            unsafe { install_acpi_power_info(pwr) };
                        }
                    }
                    _ => {}
                }
            }
        }
        let madt = madt.expect("ACPI MADT missing");
        let topology = Box::new(CpuTopology::from_acpi(&madt, srat.as_deref(), bsp_apic_id));
        Box::new(EarlyBootTables {
            memory_map,
            madt,
            srat,
            mcfg,
            topology,
        })
    }

    /// Parsed ACPI MADT table.
    #[inline]
    pub fn madt(&self) -> &MadtInfo {
        &self.tables.madt
    }

    /// Optional parsed ACPI SRAT NUMA table.
    #[inline]
    pub fn srat(&self) -> Option<&SratInfo> {
        self.tables.srat.as_deref()
    }

    /// Optional parsed ACPI MCFG (PCIe ECAM) table.
    #[inline]
    pub fn mcfg(&self) -> Option<&McfgInfo> {
        self.tables.mcfg.as_ref()
    }

    /// Discovered CPU and NUMA topology.
    #[inline]
    pub fn topology(&self) -> &CpuTopology {
        &self.tables.topology
    }

    /// Bootstrap Processor (Core 0) hardware Local APIC ID.
    #[inline]
    pub const fn bsp_apic_id(&self) -> u32 {
        self.bsp_apic_id
    }

    /// Identity direct-map translation offset.
    #[inline]
    pub const fn direct_map(&self) -> DirectMapOffset {
        self.direct_map
    }

    /// Free physical RAM bytes discovered at boot.
    #[inline]
    pub const fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// Runs `f` with exclusive access to the installed [`DirectMapFrameProvider`].
    #[inline]
    pub fn with_frame_provider<R>(
        &self,
        f: impl FnOnce(&mut DirectMapFrameProvider<'_, &'static mut [u64]>) -> R,
    ) -> R {
        self.heap.with_frame_provider(f)
    }

    /// Builds and activates hardened W^X PE32+ page tables (including Local
    /// APIC, IO-APICs, MCFG ECAM windows, and caller-supplied `extra_mmio` such
    /// as PCIe BARs), calibrates TSC, installs the shared GDT/IDT and
    /// [`LocalApicIpiSender`], boots all discovered MADT AP cores via
    /// INIT-SIPI-SIPI, locks trampoline page `0x8000` back to `RW + NX`, and
    /// returns a live [`MetalKernel`].
    pub fn harden_and_boot_smp(self, extra_mmio: &[(PhysAddr, u64)]) -> MetalKernel<H> {
        let lapic_phys = self.tables.topology.local_apic_addr();
        let max_cores = self.config.max_cores.max(1);
        let stack_pages = self.config.ap_stack_pages.max(2);

        let mut ap_cores: Vec<(u32, u32, u16)> = Vec::new();
        for core in self.tables.topology.cores() {
            if core.apic_id != self.bsp_apic_id && ap_cores.len() + 1 < max_cores {
                let logical_id = (ap_cores.len() + 1) as u32;
                ap_cores.push((logical_id, core.apic_id, core.numa_node));
            }
        }

        let mut guard_pages: Vec<VirtAddr> = Vec::with_capacity(ap_cores.len());
        let mut ap_stack_tops: Vec<u64> = Vec::with_capacity(ap_cores.len());
        for _ in &ap_cores {
            let (_, base_phys) = self
                .heap
                .with_frame_provider(|p| p.alloc_pages(stack_pages))
                .expect("alloc AP guard + stack pages");
            guard_pages.push(VirtAddr::new(base_phys.as_u64()));
            ap_stack_tops.push(base_phys.as_u64() + (stack_pages as u64) * PAGE_SIZE_4K);
        }

        let mut all_mmio: Vec<(PhysAddr, u64)> = Vec::with_capacity(extra_mmio.len() + 16);
        all_mmio.push((lapic_phys, PAGE_SIZE_4K));
        for ioapic in self.tables.madt.io_apics() {
            all_mmio.push((ioapic.address, PAGE_SIZE_4K));
        }
        if let Some(mcfg) = &self.tables.mcfg {
            for r in mcfg.regions() {
                let buses = u64::from(r.end_bus - r.start_bus) + 1;
                all_mmio.push((r.base_addr, buses << 20));
            }
        }
        all_mmio.extend_from_slice(extra_mmio);

        let mut pe_sections = [PeSection {
            name: [0; 8],
            virtual_address: 0,
            virtual_size: 0,
            characteristics: 0,
        }; MAX_PE_SECTIONS];
        let pe_map = self.loaded_image.and_then(|(image_base, image_size)| {
            // SAFETY: Loaded UEFI image is identity-mapped readable.
            let image_slice = unsafe { read_phys_slice(image_base, image_size as usize) };
            if let Ok(build_id) = parse_pe_build_id(image_slice) {
                register_image_build_info(image_base.as_u64(), build_id);
            }
            let info = parse_pe_sections(image_slice, &mut pe_sections).ok()?;
            Some(PeImageMap {
                image_base,
                size_of_headers: info.size_of_headers,
                sections: &pe_sections[..info.section_count],
            })
        });

        let hardened = self.heap.with_frame_provider(|prov| {
            let report = build_hardened_identity_tables(
                prov,
                &self.tables.memory_map,
                &all_mmio,
                pe_map,
                &guard_pages,
                has_1gib_pages(),
            )
            .expect("build hardened W^X page tables");
            if !ap_cores.is_empty() {
                // Temporarily permit instruction fetch on `TRAMPOLINE_PHYS` (`0x8000`) ONLY
                // during `boot_aps`; immediately revoked back to `RW + NX` once APs are online.
                let mut mapper = PageTableMapper::new(report.pml4_phys, prov);
                mapper
                    .map_identity_range_idempotent(
                        PhysAddr::new(TRAMPOLINE_PHYS),
                        PAGE_SIZE_4K,
                        PageFlags::PRESENT.union(PageFlags::WRITABLE),
                        false,
                    )
                    .expect("map AP trampoline executable during SMP bring-up");
            }
            report
        });

        // SAFETY: Hardened PML4 maps `.text` RX, `.rdata` RO+NX, RAM RW+NX, and MMIO UC.
        let nx_active = unsafe { activate_hardened_page_tables(hardened.pml4_phys) };

        // SAFETY: CPL 0 with interrupts disabled.
        let cal = unsafe { calibrate_tsc() }.expect("calibrate TSC");
        let boot_tsc = rdtsc();
        SMP_CALIBRATION_HZ.store(cal.freq_hz(), Ordering::Release);
        SMP_BOOT_TSC.store(boot_tsc, Ordering::Release);
        self.heap.install_clock(cal, boot_tsc);

        let lapic_virt = lapic_phys.as_u64() as usize;
        // SAFETY: CPL 0 BSP setup; Local APIC mapped uncacheable at `lapic_phys`.
        unsafe {
            install_idt();
            init_local_apic_timer(lapic_virt);
        }
        // SAFETY: Identity-mapped Local APIC MMIO page.
        let lapic = unsafe { LocalApic::new(VirtAddr::new(lapic_phys.as_u64())) };
        // SAFETY: `WAKE_IPI_VECTOR` is installed in the shared IDT.
        let ipi_sender = unsafe { LocalApicIpiSender::new(lapic, WAKE_IPI_VECTOR) };
        install_ipi_sender(Arc::new(ipi_sender) as Arc<dyn IpiSender + Send + Sync>);

        let mut ap_specs: Vec<ApStartSpec<'_>> = Vec::with_capacity(ap_cores.len());
        for (i, &(logical_id, apic_id, numa_node)) in ap_cores.iter().enumerate() {
            let per_cpu: &'static PerCpuBlock =
                Box::leak(Box::new(PerCpuBlock::new(logical_id, apic_id, numa_node)));
            ap_specs.push(ApStartSpec::new(
                logical_id,
                apic_id,
                per_cpu,
                ap_stack_tops[i],
            ));
        }

        let clock = MetalClock::new(cal, boot_tsc, rdtsc);
        let aps_online = if !ap_specs.is_empty() {
            // SAFETY: `TRAMPOLINE_PHYS` reserved and executable, shared GDT/IDT and LAPIC active.
            let n = unsafe { boot_aps(&lapic, lapic_virt, &clock, &ap_specs, ap_boot_entry) }
                .expect("boot SMP Application Processors");
            // Immediately lock trampoline page `0x8000` back to strict `RW + NX`.
            self.heap.with_frame_provider(|prov| {
                let mut mapper = PageTableMapper::new(hardened.pml4_phys, prov);
                let _ = mapper
                    .update_flags_4k(VirtAddr::new(TRAMPOLINE_PHYS), PageFlags::kernel_data());
            });
            // SAFETY: Invalidate BSP TLB entry for `TRAMPOLINE_PHYS` after NX restore.
            unsafe { invlpg(VirtAddr::new(TRAMPOLINE_PHYS)) };
            while SMP_APS_HARDENED.load(Ordering::Acquire) < n {
                core::hint::spin_loop();
            }
            n
        } else {
            0
        };

        let online_cores = 1 + aps_online;
        let mut apic_ids = Vec::with_capacity(online_cores);
        apic_ids.push(self.bsp_apic_id);
        for &(_, apic_id, _) in ap_cores.iter().take(aps_online) {
            apic_ids.push(apic_id);
        }

        let EarlyBootTables { mcfg, topology, .. } = *self.tables;
        MetalKernel {
            heap: self.heap,
            mcfg,
            topology,
            bsp_apic_id: self.bsp_apic_id,
            apic_ids,
            online_cores,
            aps_online,
            hardened,
            nx_active,
            free_bytes: self.free_bytes,
            direct_map: self.direct_map,
            clock,
            boot_tsc,
        }
    }
}

/// Initial AP landing routine invoked by `boot_aps`.
///
/// Enforces `CR0.WP` + `CR4.PGE` + `IA32_EFER.NXE` immediately, signals
/// readiness, then waits until [`MetalKernel::run_bsp_and_aps`] publishes the
/// shard entry function.
fn ap_boot_entry(logical_id: u32, apic_id: u32) -> ! {
    // SAFETY: Running at CPL 0 on our hardened W^X PML4.
    unsafe {
        enable_nx_and_write_protect();
    }
    SMP_APS_HARDENED.fetch_add(1, Ordering::AcqRel);

    while !SMP_LAUNCH_READY.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    // Flush any stale TLB entry for `TRAMPOLINE_PHYS` (`0x8000`) now that BSP
    // has reverted it to `RW + NX`.
    // SAFETY: CPL 0 `invlpg` on canonical address `TRAMPOLINE_PHYS`.
    unsafe {
        invlpg(VirtAddr::new(TRAMPOLINE_PHYS));
    }

    let runner_raw = SMP_RUNNER_FN.load(Ordering::Acquire);
    let payload_ptr = SMP_PAYLOAD_PTR.load(Ordering::Acquire) as *const ();
    let shared_base = SMP_SHARED_PTRS.load(Ordering::Acquire);
    let online_cores = SMP_ONLINE_CORES.load(Ordering::Acquire);
    debug_assert!(!runner_raw.is_null() && !shared_base.is_null());

    // SAFETY: BSP published a valid `ApRunnerFn` and a `shared_ptrs` array of
    // length `aps_online` holding one owned `Arc<S>` per AP (`logical_id >= 1`).
    let runner: ApRunnerFn = unsafe { core::mem::transmute(runner_raw) };
    // SAFETY: `logical_id - 1 < aps_online`.
    let shared_ptr = unsafe { *shared_base.add((logical_id as usize) - 1) };

    runner(logical_id, apic_id, online_cores, payload_ptr, shared_ptr)
}

struct ApPayload<ApF, H> {
    ap_fn: ApF,
    heap: H,
}

fn ap_runner<S, ApF, ApFut, H>(
    logical_id: u32,
    apic_id: u32,
    online_cores: usize,
    payload_ptr: *const (),
    shared_ptr: *const (),
) -> !
where
    S: Send + Sync + 'static,
    ApF: Fn(ShardContext, Arc<S>) -> ApFut + Send + Sync + Copy + 'static,
    ApFut: Future<Output = ()>,
    H: MetalHeapHooks,
{
    // SAFETY: `payload_ptr` points to a live `ApPayload<ApF, H>` kept valid by
    // the BSP until `SMP_APS_DONE == aps_online`. Both `ApF` and `H` are `Copy`.
    let (ap_fn, heap) = unsafe {
        let p = &*(payload_ptr as *const ApPayload<ApF, H>);
        (p.ap_fn, p.heap)
    };
    // SAFETY: BSP transferred exactly one owned `Arc<S>` strong count to this AP.
    let shared = unsafe { Arc::from_raw(shared_ptr as *const S) };

    let hz = SMP_CALIBRATION_HZ.load(Ordering::Acquire);
    let boot_tsc = SMP_BOOT_TSC.load(Ordering::Acquire);
    let cal = TscCalibration::from_hz(hz).expect("AP TscCalibration");
    let clock = MetalClock::new(cal, boot_tsc, rdtsc);

    // SAFETY: Shared IDT and AP Local APIC timer initialized during `boot_aps`.
    let idle = Arc::new(unsafe { ApicHltIdle::new() });
    let cfg = MetalExecutorConfig::spin(apic_id, clock).with_idle_strategy(idle);
    let executor = MetalExecutor::new(cfg);

    let ctx = ShardContext {
        logical_id,
        apic_id,
        online_cores,
    };
    executor.run(ap_fn(ctx, shared));

    drop(executor);
    heap.park_current_core();
    SMP_APS_DONE.fetch_add(1, Ordering::AcqRel);
    park_ap_forever()
}

/// Per-core metadata handed to each shard task inside
/// [`MetalKernel::run_bsp_and_aps`] and [`MetalKernel::run_sharded`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardContext {
    logical_id: u32,
    apic_id: u32,
    online_cores: usize,
}

impl ShardContext {
    /// Contiguous logical core ID (`0` = BSP, `1..online_cores` = APs).
    #[inline]
    pub const fn logical_id(&self) -> u32 {
        self.logical_id
    }

    /// Contiguous logical shard index (`0..online_cores`).
    #[inline]
    pub const fn shard_index(&self) -> usize {
        self.logical_id as usize
    }

    /// Hardware Local APIC ID of this core.
    #[inline]
    pub const fn apic_id(&self) -> u32 {
        self.apic_id
    }

    /// Returns `true` if this task is running on Core 0 (the BSP).
    #[inline]
    pub const fn is_bsp(&self) -> bool {
        self.logical_id == 0
    }

    /// Total number of online SMP cores participating in this run.
    #[inline]
    pub const fn online_cores(&self) -> usize {
        self.online_cores
    }

    /// Reads this core's per-CPU allocator shard pointer (`PerCpuBlock::alloc_shard_ptr`)
    /// from `%gs:0` (returns `0` on host targets or before first allocation).
    #[inline]
    pub fn alloc_shard_ptr(&self) -> usize {
        #[cfg(any(target_os = "none", target_os = "uefi"))]
        {
            // SAFETY: Bare-metal cores always have a pinned `PerCpuBlock` in `IA32_GS_BASE`.
            let per_cpu_addr = unsafe { read_per_cpu_self_ptr() };
            if per_cpu_addr == 0 {
                return 0;
            }
            let block = ptr::with_exposed_provenance::<PerCpuBlock>(per_cpu_addr);
            // SAFETY: Valid pinned `PerCpuBlock` bound to this core.
            unsafe { (*block).alloc_shard_ptr() }
        }
        #[cfg(not(any(target_os = "none", target_os = "uefi")))]
        {
            0
        }
    }
}

/// Live bare-metal x86_64 kernel after hardened W^X paging, TSC calibration,
/// IDT/LAPIC setup, and dynamic N-core MADT SMP bring-up.
pub struct MetalKernel<H: MetalHeapHooks> {
    heap: H,
    mcfg: Option<McfgInfo>,
    topology: Box<CpuTopology>,
    bsp_apic_id: u32,
    apic_ids: Vec<u32>,
    online_cores: usize,
    aps_online: usize,
    hardened: HardenedTableReport,
    nx_active: bool,
    free_bytes: u64,
    direct_map: DirectMapOffset,
    clock: MetalClock,
    boot_tsc: u64,
}

impl<H: MetalHeapHooks> fmt::Debug for MetalKernel<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalKernel")
            .field("online_cores", &self.online_cores)
            .field("bsp_apic_id", &self.bsp_apic_id)
            .field("nx_active", &self.nx_active)
            .field("free_bytes", &self.free_bytes)
            .finish_non_exhaustive()
    }
}

impl<H: MetalHeapHooks> MetalKernel<H> {
    /// Total number of online cores (`1 + aps_online`).
    #[inline]
    pub const fn online_cores(&self) -> usize {
        self.online_cores
    }

    /// Number of online Application Processors (`online_cores - 1`).
    #[inline]
    pub const fn aps_online(&self) -> usize {
        self.aps_online
    }

    /// Hardware Local APIC ID of Core 0 (BSP).
    #[inline]
    pub const fn bsp_apic_id(&self) -> u32 {
        self.bsp_apic_id
    }

    /// Hardware Local APIC IDs of all online cores (`index == logical_id`).
    #[inline]
    pub fn apic_ids(&self) -> &[u32] {
        &self.apic_ids
    }

    /// Hardened W^X page-table summary returned by `build_hardened_identity_tables`.
    #[inline]
    pub const fn hardened_report(&self) -> HardenedTableReport {
        self.hardened
    }

    /// Whether hardware `IA32_EFER.NXE` is active on this CPU.
    #[inline]
    pub const fn nx_active(&self) -> bool {
        self.nx_active
    }

    /// Free physical RAM bytes discovered at boot.
    #[inline]
    pub const fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// Identity direct-map translation offset.
    #[inline]
    pub const fn direct_map(&self) -> DirectMapOffset {
        self.direct_map
    }

    /// Optional parsed ACPI MCFG table.
    #[inline]
    pub const fn mcfg(&self) -> Option<&McfgInfo> {
        self.mcfg.as_ref()
    }

    /// Full ACPI CPU/NUMA topology.
    #[inline]
    pub fn topology(&self) -> &CpuTopology {
        &self.topology
    }

    /// Calibrated monotonic [`MetalClock`].
    #[inline]
    pub const fn clock(&self) -> MetalClock {
        self.clock
    }

    /// Initial `RDTSC` snapshot captured at boot.
    #[inline]
    pub const fn boot_tsc(&self) -> u64 {
        self.boot_tsc
    }

    /// Runs `f` with exclusive access to the installed [`DirectMapFrameProvider`].
    #[inline]
    pub fn with_frame_provider<R>(
        &self,
        f: impl FnOnce(&mut DirectMapFrameProvider<'_, &'static mut [u64]>) -> R,
    ) -> R {
        self.heap.with_frame_provider(f)
    }

    /// Launches `ap_entry` concurrently on every online AP (`1..online_cores`)
    /// and runs `bsp_entry` on Core 0 inside each core's dedicated
    /// [`MetalExecutor`] + [`ApicHltIdle`].
    ///
    /// Notice that `bsp_entry` is `FnOnce` and does **not** require `Send` or
    /// `'static`, so BSP-owned hardware peripherals (such as a NIC, network
    /// stack, or WAL block device) move cleanly into Core 0's async task.
    ///
    /// After `bsp_entry` finishes and drops Core 0's `MetalExecutor`, this
    /// method waits for all online AP cores to finish `ap_entry`, drop their
    /// executors, and invoke [`MetalHeapHooks::park_current_core`] before
    /// returning `R`. Ensure `bsp_entry` signals APs to stop (for example by
    /// closing their channels or sending a stop message) before returning.
    pub fn run_bsp_and_aps<S, ApF, ApFut, BspF, BspFut, R>(
        self,
        shared: Arc<S>,
        ap_entry: ApF,
        bsp_entry: BspF,
    ) -> R
    where
        S: Send + Sync + 'static,
        ApF: Fn(ShardContext, Arc<S>) -> ApFut + Send + Sync + Copy + 'static,
        ApFut: Future<Output = ()>,
        BspF: FnOnce(ShardContext, Arc<S>) -> BspFut,
        BspFut: Future<Output = R>,
    {
        assert!(
            !SMP_RUN_STARTED.swap(true, Ordering::AcqRel),
            "MetalKernel::run_bsp_and_aps may only be invoked once"
        );

        let mut payload_box_raw: *mut ApPayload<ApF, H> = ptr::null_mut();
        let mut shared_ptrs: Vec<*const ()> = Vec::new();

        if self.aps_online > 0 {
            payload_box_raw = Box::into_raw(Box::new(ApPayload {
                ap_fn: ap_entry,
                heap: self.heap,
            }));
            shared_ptrs.reserve_exact(self.aps_online);
            for _ in 0..self.aps_online {
                shared_ptrs.push(Arc::into_raw(Arc::clone(&shared)) as *const ());
            }

            let runner: ApRunnerFn = ap_runner::<S, ApF, ApFut, H>;
            SMP_ONLINE_CORES.store(self.online_cores, Ordering::Release);
            SMP_RUNNER_FN.store(runner as *mut (), Ordering::Release);
            SMP_PAYLOAD_PTR.store(payload_box_raw.cast::<()>(), Ordering::Release);
            SMP_SHARED_PTRS.store(shared_ptrs.as_mut_ptr(), Ordering::Release);
            SMP_LAUNCH_READY.store(true, Ordering::Release);
        }

        // SAFETY: Shared IDT and BSP Local APIC timer are active.
        let idle = Arc::new(unsafe { ApicHltIdle::new() });
        let cfg = MetalExecutorConfig::spin(self.bsp_apic_id, self.clock).with_idle_strategy(idle);
        let bsp_executor = MetalExecutor::new(cfg);
        let bsp_ctx = ShardContext {
            logical_id: 0,
            apic_id: self.bsp_apic_id,
            online_cores: self.online_cores,
        };

        let result = bsp_executor.run(bsp_entry(bsp_ctx, shared));
        drop(bsp_executor);

        if self.aps_online > 0 {
            while SMP_APS_DONE.load(Ordering::Acquire) < self.aps_online {
                core::hint::spin_loop();
            }
            // SAFETY: Every AP has finished `ap_runner` and parked permanently;
            // `payload_box_raw` is no longer referenced by any core.
            unsafe {
                drop(Box::from_raw(payload_box_raw));
            }
            drop(shared_ptrs);
        }

        result
    }

    /// Runs the same symmetric shard entry function `entry` on every online
    /// core (`0..online_cores`), returning Core 0's result once all APs finish.
    pub fn run_sharded<S, F, Fut, R>(self, shared: Arc<S>, entry: F) -> R
    where
        S: Send + Sync + 'static,
        F: Fn(ShardContext, Arc<S>) -> Fut + Send + Sync + Copy + 'static,
        Fut: Future<Output = R>,
    {
        self.run_bsp_and_aps(
            shared,
            move |ctx, s| async move {
                let _ = entry(ctx, s).await;
            },
            entry,
        )
    }
}

fn emit_panic_crash_event(info: &PanicInfo<'_>, tag: &str) {
    let mut msg = StackString::<512>::new();
    let _ = write!(msg, "[{tag}] PANIC: {info}");
    let (image_base, build_id) = image_build_info();
    let fp = read_rbp();
    // SAFETY: Current stack frame above `fp` is mapped readable within 64 KiB.
    let backtrace =
        unsafe { capture_stack_backtrace(fp, fp, fp.saturating_add(64 * 1024)) };
    let mut serial = Serial16550::new(COM1_PORT);
    let _ = format_crash_build_and_backtrace(image_base, build_id, &backtrace, &mut serial);
    let event = CrashEvent {
        kind: CrashKind::Panic,
        vector: 0xFF,
        error_code: 0,
        apic_id: cpuid_initial_apic_id(),
        rip: 0,
        rsp: fp,
        rflags: 0,
        cr2: 0,
        cr3: 0,
        regs: [0; 15],
        image_base,
        build_id,
        backtrace,
        message: msg.as_str(),
    };
    invoke_crash_hook(&event);
}

/// Writes `info` to COM1 serial (`0x3F8`), invokes any registered
/// [`crate::CrashHook`], disables interrupts, and halts permanently. Suitable
/// as a one-line body for a bare-metal `#[panic_handler]`.
///
/// # Safety
///
/// Must only be called at CPL 0 on x86_64 with COM1 I/O ports accessible.
pub unsafe fn panic_to_com1_and_halt(info: &PanicInfo<'_>, tag: &str) -> ! {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: Caller guarantees CPL 0 x86_64 execution.
    unsafe {
        disable_interrupts();
    }
    let _ = writeln!(serial, "[{tag}] PANIC: {info}");
    emit_panic_crash_event(info, tag);
    // SAFETY: CPL 0 permanent halt.
    unsafe { halt_forever() }
}

/// Writes `info` to COM1 serial (`0x3F8`), invokes any registered
/// [`crate::CrashHook`], disables interrupts, and terminates QEMU via
/// `isa-debug-exit` (`exit_code`).
///
/// # Safety
///
/// Must only be called at CPL 0 inside QEMU configured with
/// `-device isa-debug-exit,iobase=0xf4,iosize=0x04`.
pub unsafe fn panic_to_com1_and_qemu_exit(info: &PanicInfo<'_>, tag: &str, exit_code: u32) -> ! {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: Caller guarantees CPL 0 QEMU execution with `isa-debug-exit`.
    unsafe {
        disable_interrupts();
    }
    let _ = writeln!(serial, "[{tag}] PANIC: {info}");
    emit_panic_crash_event(info, tag);
    // SAFETY: Caller guarantees CPL 0 QEMU execution with `isa-debug-exit`.
    unsafe {
        qemu_debug_exit(exit_code);
    }
}

/// Architecture-neutral alias for [`panic_to_com1_and_halt`].
///
/// # Safety
///
/// Must only be called at CPL 0 on x86_64 with COM1 I/O ports accessible.
#[inline]
pub unsafe fn panic_to_serial_and_halt(info: &PanicInfo<'_>, tag: &str) -> ! {
    // SAFETY: Caller satisfies `panic_to_com1_and_halt` contract.
    unsafe { panic_to_com1_and_halt(info, tag) }
}

/// Architecture-neutral alias for [`panic_to_com1_and_qemu_exit`].
///
/// # Safety
///
/// Must only be called at CPL 0 inside QEMU configured with `isa-debug-exit`.
#[inline]
pub unsafe fn panic_to_serial_and_exit(info: &PanicInfo<'_>, tag: &str, exit_code: u32) -> ! {
    // SAFETY: Caller satisfies `panic_to_com1_and_qemu_exit` contract.
    unsafe { panic_to_com1_and_qemu_exit(info, tag, exit_code) }
}

/// Disables interrupts and halts the current core permanently.
///
/// # Safety
///
/// Must only be called at CPL 0 on x86_64.
pub unsafe fn halt_forever() -> ! {
    loop {
        // SAFETY: Caller guarantees CPL 0 execution.
        unsafe {
            disable_interrupts();
            halt();
        }
    }
}

/// Exits QEMU via `isa-debug-exit` (`0xF4`) with `exit_code`.
///
/// # Safety
///
/// Must only be called at CPL 0 inside QEMU configured with
/// `-device isa-debug-exit,iobase=0xf4,iosize=0x04`.
pub unsafe fn qemu_exit(exit_code: u32) -> ! {
    // SAFETY: Caller guarantees CPL 0 QEMU execution with `isa-debug-exit`.
    unsafe { qemu_debug_exit(exit_code) }
}

unsafe fn install_acpi_power_info(pwr: FadtPowerInfo) {
    let evt_len = pwr.pm1_evt_len.max(4);
    let en_offset = u16::from(evt_len / 2);

    ACPI_PM1A_EVT_BLK.store(pwr.pm1a_evt_blk, Ordering::Relaxed);
    ACPI_PM1B_EVT_BLK.store(pwr.pm1b_evt_blk, Ordering::Relaxed);
    ACPI_PM1_EVT_LEN.store(evt_len, Ordering::Relaxed);
    ACPI_PM1A_CNT_BLK.store(pwr.pm1a_cnt_blk, Ordering::Relaxed);
    ACPI_PM1B_CNT_BLK.store(pwr.pm1b_cnt_blk, Ordering::Relaxed);
    ACPI_SMI_CMD.store(pwr.smi_cmd, Ordering::Relaxed);
    ACPI_ENABLE_VAL.store(pwr.acpi_enable, Ordering::Relaxed);
    ACPI_SLP_TYPA.store(pwr.slp_typa.unwrap_or(0xFF), Ordering::Relaxed);
    ACPI_SLP_TYPB.store(pwr.slp_typb.unwrap_or(0xFF), Ordering::Relaxed);
    ACPI_FIXED_PWRBTN.store(pwr.fixed_power_button, Ordering::Relaxed);

    // Transition chipset/hypervisor into ACPI mode (ACPI 6.5 §4.8.2.5) if not
    // already enabled so hypervisors (QEMU ICH9/PIIX4, AWS Nitro) deliver
    // power-button events to `PM1_STS`. Legacy 8259 PIC and IO-APIC IRQ 9 stay
    // masked so SCI never raises an unhandled interrupt.
    if pwr.smi_cmd != 0 && pwr.acpi_enable != 0 && pwr.pm1a_cnt_blk != 0 {
        // SAFETY: Valid ACPI FADT PM1a_CNT and SMI_CMD I/O ports at CPL 0 with CLI.
        let cnt = unsafe { inw(pwr.pm1a_cnt_blk) };
        if (cnt & ACPI_PM1_CNT_SCI_EN) == 0 {
            // SAFETY: Standard ACPI handoff write to FADT.SMI_CMD at CPL 0.
            unsafe { outb(pwr.smi_cmd, pwr.acpi_enable) };
        }
    }

    // Clear any stale power-button status bit (W1C) and arm `PM1_EN.PWRBTN_EN`
    // so QEMU `system_powerdown` and AWS EC2 Nitro stop/terminate latch
    // `PM1_STS.PWRBTN_STS`.
    if pwr.pm1a_evt_blk != 0 {
        // SAFETY: Valid ACPI FADT PM1a_STS / PM1a_EN I/O ports at CPL 0.
        unsafe {
            outw(pwr.pm1a_evt_blk, ACPI_PM1_STS_PWRBTN);
            let en_port = pwr.pm1a_evt_blk.wrapping_add(en_offset);
            let cur_en = inw(en_port);
            outw(en_port, cur_en | ACPI_PM1_EN_PWRBTN);
        }
    }
    if pwr.pm1b_evt_blk != 0 {
        // SAFETY: Valid ACPI FADT PM1b_STS / PM1b_EN I/O ports at CPL 0.
        unsafe {
            outw(pwr.pm1b_evt_blk, ACPI_PM1_STS_PWRBTN);
            let en_port = pwr.pm1b_evt_blk.wrapping_add(en_offset);
            let cur_en = inw(en_port);
            outw(en_port, cur_en | ACPI_PM1_EN_PWRBTN);
        }
    }
    ACPI_POWER_VALID.store(true, Ordering::Release);
}

/// Returns the ACPI FADT/DSDT power-management registers discovered at boot,
/// if present.
#[must_use]
pub fn acpi_power_info() -> Option<FadtPowerInfo> {
    if !ACPI_POWER_VALID.load(Ordering::Acquire) {
        return None;
    }
    let typa = ACPI_SLP_TYPA.load(Ordering::Relaxed);
    let typb = ACPI_SLP_TYPB.load(Ordering::Relaxed);
    Some(FadtPowerInfo {
        pm1a_evt_blk: ACPI_PM1A_EVT_BLK.load(Ordering::Relaxed),
        pm1b_evt_blk: ACPI_PM1B_EVT_BLK.load(Ordering::Relaxed),
        pm1_evt_len: ACPI_PM1_EVT_LEN.load(Ordering::Relaxed),
        pm1a_cnt_blk: ACPI_PM1A_CNT_BLK.load(Ordering::Relaxed),
        pm1b_cnt_blk: ACPI_PM1B_CNT_BLK.load(Ordering::Relaxed),
        smi_cmd: ACPI_SMI_CMD.load(Ordering::Relaxed),
        acpi_enable: ACPI_ENABLE_VAL.load(Ordering::Relaxed),
        dsdt_addr: None,
        slp_typa: (typa <= 7).then_some(typa),
        slp_typb: (typb <= 7).then_some(typb),
        fixed_power_button: ACPI_FIXED_PWRBTN.load(Ordering::Relaxed),
        hw_reduced: false,
    })
}

/// Latches a graceful shutdown request observable via [`power_button_pressed`].
#[inline]
pub fn request_graceful_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::Release);
}

/// Returns `true` if a graceful shutdown was requested either programmatically
/// ([`request_graceful_shutdown`]) or by the hypervisor/firmware pressing the
/// virtual ACPI power button (`PM1a_STS.PWRBTN_STS` / `PM1b_STS.PWRBTN_STS`,
/// as triggered by QEMU `system_powerdown` and AWS EC2 Nitro `stop-instances`
/// / `terminate-instances`).
#[inline]
pub fn power_button_pressed() -> bool {
    if SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
        return true;
    }
    if !ACPI_POWER_VALID.load(Ordering::Acquire) {
        return false;
    }
    let evt_a = ACPI_PM1A_EVT_BLK.load(Ordering::Relaxed);
    if evt_a != 0 {
        // SAFETY: Validated ACPI FADT PM1a_STS I/O port at CPL 0.
        let sts = unsafe { inw(evt_a) };
        if (sts & ACPI_PM1_STS_PWRBTN) != 0 {
            // SAFETY: Write-1-to-clear `PWRBTN_STS`.
            unsafe { outw(evt_a, ACPI_PM1_STS_PWRBTN) };
            SHUTDOWN_REQUESTED.store(true, Ordering::Release);
            return true;
        }
    }
    let evt_b = ACPI_PM1B_EVT_BLK.load(Ordering::Relaxed);
    if evt_b != 0 {
        // SAFETY: Validated ACPI FADT PM1b_STS I/O port at CPL 0.
        let sts = unsafe { inw(evt_b) };
        if (sts & ACPI_PM1_STS_PWRBTN) != 0 {
            // SAFETY: Write-1-to-clear `PWRBTN_STS`.
            unsafe { outw(evt_b, ACPI_PM1_STS_PWRBTN) };
            SHUTDOWN_REQUESTED.store(true, Ordering::Release);
            return true;
        }
    }
    false
}

/// Powers off the machine cleanly via ACPI S5 (`PM1a_CNT_BLK` / `PM1b_CNT_BLK`
/// with DSDT `\_S5_` sleep type), allowing QEMU and AWS EC2 Nitro to terminate
/// in seconds instead of waiting for the hypervisor ACPI timeout.
///
/// # Safety
///
/// Must only be called at CPL 0 on Core 0 after AP cores have parked and all
/// durable state (NVMe WAL) has been flushed.
pub unsafe fn system_power_off() -> ! {
    use glommio_metal_hal::acpi::ACPI_PM1_CNT_SLP_EN;

    let cnt_a = ACPI_PM1A_CNT_BLK.load(Ordering::Relaxed);
    let cnt_b = ACPI_PM1B_CNT_BLK.load(Ordering::Relaxed);
    let typa = ACPI_SLP_TYPA.load(Ordering::Relaxed);
    let typb = ACPI_SLP_TYPB.load(Ordering::Relaxed);

    if cnt_a != 0 || cnt_b != 0 {
        if typa <= 7 {
            let eff_b = if typb <= 7 { typb } else { typa };
            // SAFETY: Valid ACPI FADT PM1 control ports and DSDT S5 sleep types.
            unsafe { acpi_s5_power_off(cnt_a, cnt_b, typa, eff_b) };
        }
        // Fallback when DSDT `_S5_` was absent: try Q35 (`0`) then i440fx/Nitro (`5`).
        // SAFETY: Valid ACPI FADT PM1 control ports at CPL 0.
        unsafe {
            disable_interrupts();
            for candidate in [0u8, 5u8] {
                if cnt_a != 0 {
                    outw(cnt_a, (u16::from(candidate) << 10) | ACPI_PM1_CNT_SLP_EN);
                }
                if cnt_b != 0 {
                    outw(cnt_b, (u16::from(candidate) << 10) | ACPI_PM1_CNT_SLP_EN);
                }
            }
        }
    }
    // SAFETY: Permanent halt fallback if ACPI S5 did not cut power.
    unsafe { halt_forever() }
}

/// Read-only `.rdata` canary used by [`trigger_wx_rodata_fault`] to verify
/// hardware `CR0.WP` + W^X `#PF` enforcement on hardened identity page tables.
static RODATA_CANARY: [u8; 64] = [0x5A; 64];

/// Deliberately writes to a read-only `.rdata` page to prove hardware `CR0.WP`
/// W^X page-table enforcement traps with a Page Fault (`#PF`).
///
/// # Safety
///
/// Intentionally triggers a fatal hardware fault and never returns; invoke
/// only from explicit W^X diagnostic/verification hooks.
pub unsafe fn trigger_wx_rodata_fault() -> ! {
    let addr = core::hint::black_box(RODATA_CANARY.as_ptr() as usize);
    // SAFETY: Caller explicitly requested a fatal W^X verification fault.
    unsafe {
        core::arch::asm!("mov byte ptr [{}], 0", in(reg) addr, options(nostack));
    }
    panic!("expected W^X fault on .rdata write did not trap");
}
