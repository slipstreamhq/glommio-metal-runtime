//! Reusable `aarch64` UEFI boot, ACPI discovery (`MADT` GICC/GICD/GICR, `SRAT`,
//! `MCFG`, `SPCR`, `FADT`), hardened W^X 4-level `TTBR0_EL1` paging, GICv3 +
//! `CNTVCT_EL0` EL1 Virtual Timer setup, dynamic N-core PSCI `CPU_ON` SMP
//! bring-up, and sharded [`MetalExecutor`] orchestration.
//!
//! Mirrors the exact public API of the `x86_64` `boot` module so bare-metal
//! unikernel applications boot and scale identically across x86_64 and ARM64.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::{
    fmt::{self, Write as _},
    future::Future,
    panic::PanicInfo,
    ptr, slice,
    sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering},
};

use glommio_metal_hal::{
    DirectMapFrameProvider,
    acpi::{
        CpuTopology, FadtPowerInfo, MadtInfo, McfgInfo, SratInfo, parse_fadt_arm, parse_madt,
        parse_mcfg, parse_root_sdt_entries, parse_rsdp, parse_sdt_header, parse_spcr, parse_srat,
    },
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr, VirtAddr},
    arch::aarch64::{
        Arm64Uart, DEFAULT_QEMU_PL011_BASE, GicV3, GicV3IpiSender, GicV3Its, WAKE_SGI_ID,
        activate_hardened_page_tables, calibrate_generic_timer, cntvct_el0,
        current_mpidr_affinity_u32, disable_interrupts, disarm_physical_timer,
        disarm_virtual_timer, enable_fp_simd, psci_system_off, read_fp_x29,
        read_per_cpu_self_ptr, reserve_active_ttbr0_tables, wfi, write_tpidr_el1,
    },
    backtrace::capture_stack_backtrace,
    bootstrap_frame_allocator,
    frame_alloc::PhysFrameAllocator,
    ipi::IpiSender,
    memory_map::MemoryMap,
    paging::{HardenedTableReport, PeImageMap},
    paging_aarch64::build_aarch64_hardened_identity_tables,
    pe::{MAX_PE_SECTIONS, PeSection, parse_pe_build_id, parse_pe_sections},
    per_cpu::PerCpuBlock,
    slab::PageProvider,
    tsc::TscCalibration,
    uefi_abi::{Handle, SystemTable, parse_uefi_memory_map},
};

use crate::{
    MetalClock, MetalExecutor, MetalExecutorConfig,
    arch::{
        aarch64_irq::{
            GicWfiIdle, active_arm64_uart, install_exception_vectors, install_gic_its,
            ipi_irq_count as arch_ipi_irq_count, set_arm64_uart,
            timer_irq_count as arch_timer_irq_count,
        },
        aarch64_smp::{ApArm64StartSpec, boot_aps_psci, park_ap_forever},
    },
    crash::{
        CrashEvent, CrashKind, StackString, format_crash_build_and_backtrace, image_build_info,
        invoke_crash_hook, register_image_build_info, serial_ring,
    },
    install_ipi_sender,
};

/// Default upper limit on discovered SMP cores (`1..=64`).
pub const DEFAULT_MAX_CORES: usize = 64;

/// Default total 4 KiB pages allocated per AP stack (`1` unmapped guard page +
/// `16` usable pages = `64 KiB` stack).
pub const DEFAULT_AP_STACK_PAGES: usize = 17;

/// Static scratch buffer for UEFI `GetMemoryMap` (guarded by `UEFI_BOOT_ENTERED`).
static mut UEFI_MMAP_BUF: [u8; 32 * 1024] = [0u8; 32 * 1024];

/// BSP per-CPU control block pinned in `TPIDR_EL1`.
static BSP_PER_CPU: PerCpuBlock = PerCpuBlock::new(0, 0, 0);

static UEFI_BOOT_ENTERED: AtomicBool = AtomicBool::new(false);
static PSCI_USE_HVC: AtomicBool = AtomicBool::new(true);
static SMP_RUN_STARTED: AtomicBool = AtomicBool::new(false);
static SMP_CALIBRATION_HZ: AtomicU64 = AtomicU64::new(0);
static SMP_BOOT_TSC: AtomicU64 = AtomicU64::new(0);
static SMP_LAUNCH_READY: AtomicBool = AtomicBool::new(false);
static SMP_ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
static SMP_RUNNER_FN: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static SMP_PAYLOAD_PTR: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static SMP_SHARED_PTRS: AtomicPtr<*const ()> = AtomicPtr::new(ptr::null_mut());
static SMP_APS_DONE: AtomicUsize = AtomicUsize::new(0);
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

type ApRunnerFn = fn(u32, u32, usize, *const (), *const ()) -> !;

/// Architecture-neutral bare-metal serial console (`PL011` or `16550 MMIO` via
/// ACPI `SPCR` on `aarch64`, `COM1` on `x86_64`).
#[derive(Debug, Clone, Copy)]
pub struct MetalSerial(Arm64Uart);

impl MetalSerial {
    /// Opens the active ARM64 serial console (PL011 or 16550 MMIO from ACPI
    /// `SPCR`, or QEMU `virt` PL011 default).
    #[inline]
    pub fn new() -> Self {
        // SAFETY: Identity-mapped UART MMIO base configured during early boot.
        Self(unsafe { active_arm64_uart() })
    }

    /// Appends `s` into the non-blocking in-RAM serial ring buffer without
    /// spinning on UART TX FIFO readiness.
    #[inline]
    pub fn write_buffered(s: &str) -> usize {
        serial_ring().push_str(s)
    }

    /// Drains up to `max_bytes` from the non-blocking serial ring buffer to
    /// the active ARM64 UART using `try_write_byte`, stopping immediately if
    /// the TX FIFO is full.
    ///
    /// # Safety
    ///
    /// Must execute at EL1 with the active UART MMIO mapped.
    #[inline]
    pub unsafe fn drain_buffered(&self, max_bytes: usize) -> usize {
        serial_ring().drain_to(
            |b| {
                // SAFETY: Caller guarantees mapped active ARM64 UART MMIO.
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

/// Returns the total number of timer IRQs serviced (`PPI 27` on `aarch64`).
#[inline]
pub fn timer_irq_count() -> u64 {
    arch_timer_irq_count()
}

/// Returns the total number of cross-core wake IPIs serviced (`SGI 0` on `aarch64`).
#[inline]
pub fn ipi_irq_count() -> u64 {
    arch_ipi_irq_count()
}

/// Adapter connecting [`MetalEarlyBoot`] and [`MetalKernel`] to the unikernel's
/// global physical-frame and heap allocator (for example `glommio-metal-shardheap`).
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

    /// Optionally binds the calibrated monotonic clock for heap maintenance.
    fn install_clock(self, _cal: TscCalibration, _boot_tsc: u64) {}

    /// Invoked on each AP core after its [`MetalExecutor`] finishes and drops,
    /// right before halting the AP.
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
    /// Whether to initialize serial UART output on entry. Defaults to `true`.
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

    /// Controls whether the serial UART is initialized on entry.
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
/// W^X `TTBR0_EL1` page tables and booting SMP Application Processors via PSCI.
pub struct MetalEarlyBoot<H: MetalHeapHooks> {
    heap: H,
    config: MetalBootConfig,
    tables: Box<EarlyBootTables>,
    bsp_apic_id: u32,
    pl011_phys: PhysAddr,
    psci_use_hvc: bool,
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
            .field("psci_use_hvc", &self.psci_use_hvc)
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
    /// (`MADT`, `SRAT`, `MCFG`, `SPCR`, `FADT`), binds `TPIDR_EL1` for the BSP,
    /// bootstraps the dynamic physical frame allocator (preserving active UEFI
    /// page tables until Stage 2), and installs the global heap allocator.
    ///
    /// # Safety
    ///
    /// Must be called exactly once from `efi_main` on the ARM64 BSP at EL1 with
    /// valid UEFI `image_handle` and `system_table` pointers.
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

        // SAFETY: EL1 immediately after ExitBootServices.
        unsafe {
            disable_interrupts();
            enable_fp_simd();
            disarm_physical_timer();
            disarm_virtual_timer();
        }

        // Discover ACPI SPCR before heap/frame setup so any early panic prints
        // cleanly on both QEMU PL011 and AWS Graviton 16550 MMIO consoles.
        // SAFETY: UEFI identity-maps ACPI tables across ExitBootServices.
        let (uart_phys, uart_is_pl011, uart_stride) =
            unsafe { Self::discover_early_spcr(rsdp_phys) };
        set_arm64_uart(uart_phys, uart_is_pl011, uart_stride);
        if config.init_com1 {
            // SAFETY: Identity-mapped UART MMIO base discovered via SPCR or QEMU default.
            unsafe { active_arm64_uart().init_if_disabled() };
        }

        // SAFETY: `UEFI_MMAP_BUF[..mmap_len]` was written by `GetMemoryMap`.
        let mmap_bytes =
            unsafe { slice::from_raw_parts(ptr::addr_of!(UEFI_MMAP_BUF).cast::<u8>(), mmap_len) };
        let memory_map =
            parse_uefi_memory_map(mmap_bytes, desc_size).expect("parse UEFI memory map");

        BSP_PER_CPU.bind_self_ptr();
        let expected_self = (&BSP_PER_CPU as *const PerCpuBlock) as usize;
        // SAFETY: EL1 pinned `'static` `BSP_PER_CPU` in `TPIDR_EL1`.
        unsafe {
            write_tpidr_el1(expected_self);
            assert_eq!(read_per_cpu_self_ptr(), expected_self);
        }

        let direct_map = DirectMapOffset::identity(config.direct_map_limit);
        // SAFETY: UEFI identity-maps all usable physical RAM writable.
        let mut frames = unsafe { bootstrap_frame_allocator(&memory_map, direct_map) }
            .expect("bootstrap dynamic frame allocator");
        // Protect UEFI's currently active TTBR0_EL1 page-table frames from
        // Stage-1 heap allocations before Stage 2 switches to our hardened tables.
        // SAFETY: Active `TTBR0_EL1` tables are identity-mapped readable.
        unsafe {
            let _ = reserve_active_ttbr0_tables(&mut frames);
        }
        let free_bytes = (frames.free_frames() as u64) * PAGE_SIZE_4K;

        // SAFETY: UEFI identity-maps usable RAM writable during initialization.
        unsafe {
            heap.install_heap(frames, direct_map);
        }

        // SAFETY: Executing at EL1.
        let bsp_apic_id = unsafe { current_mpidr_affinity_u32() };
        let memory_map = Box::new(memory_map);
        // Parse ACPI tables into heap storage so ARM64 UEFI's 128 KiB boot stack stays tiny.
        // SAFETY: Identity-mapped ACPI firmware tables.
        let (tables, psci_use_hvc) =
            unsafe { Self::parse_acpi_boxed(rsdp_phys, memory_map, bsp_apic_id) };
        PSCI_USE_HVC.store(psci_use_hvc, Ordering::Release);

        Self {
            heap,
            config,
            tables,
            bsp_apic_id,
            pl011_phys: uart_phys,
            psci_use_hvc,
            direct_map,
            free_bytes,
            loaded_image,
        }
    }

    #[inline(never)]
    unsafe fn discover_early_spcr(rsdp_phys: PhysAddr) -> (PhysAddr, bool, usize) {
        let default_uart = (PhysAddr::new(DEFAULT_QEMU_PL011_BASE), true, 4usize);
        // SAFETY: Identity-mapped ACPI RSDP.
        let Ok(rsdp) = parse_rsdp(unsafe { read_phys_slice(rsdp_phys, 36) }) else {
            return default_uart;
        };
        let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
        // SAFETY: Identity-mapped ACPI root SDT.
        let root_bytes = unsafe { read_acpi_table(root_sdt_phys) };
        let mut table_addrs = [PhysAddr::ZERO; 128];
        let Ok(table_count) = parse_root_sdt_entries(root_bytes, &mut table_addrs) else {
            return default_uart;
        };
        for &addr in &table_addrs[..table_count] {
            // SAFETY: Identity-mapped ACPI table.
            let bytes = unsafe { read_acpi_table(addr) };
            if let Ok((hdr, _)) = parse_sdt_header(bytes)
                && &hdr.signature == b"SPCR"
                && let Ok(spcr) = parse_spcr(bytes)
                && let Some(base) = spcr.mmio_base
            {
                return (base, spcr.is_pl011(), spcr.mmio_reg_stride());
            }
        }
        default_uart
    }

    #[inline(never)]
    unsafe fn parse_acpi_boxed(
        rsdp_phys: PhysAddr,
        memory_map: Box<MemoryMap>,
        bsp_apic_id: u32,
    ) -> (Box<EarlyBootTables>, bool) {
        // SAFETY: Identity-mapped ACPI firmware tables.
        let rsdp = parse_rsdp(unsafe { read_phys_slice(rsdp_phys, 36) }).expect("parse RSDP");
        let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
        // SAFETY: Identity-mapped ACPI root SDT.
        let root_bytes = unsafe { read_acpi_table(root_sdt_phys) };
        let mut table_addrs = [PhysAddr::ZERO; 128];
        let table_count =
            parse_root_sdt_entries(root_bytes, &mut table_addrs).expect("parse ACPI root SDT");

        let mut madt: Option<Box<MadtInfo>> = None;
        let mut srat: Option<Box<SratInfo>> = None;
        let mut mcfg: Option<McfgInfo> = None;
        let mut fadt_arm = None;
        for &addr in &table_addrs[..table_count] {
            // SAFETY: Identity-mapped ACPI table.
            let bytes = unsafe { read_acpi_table(addr) };
            if let Ok((hdr, _)) = parse_sdt_header(bytes) {
                match &hdr.signature {
                    b"APIC" => madt = Some(Box::new(parse_madt(bytes).expect("parse ACPI MADT"))),
                    b"SRAT" => srat = Some(Box::new(parse_srat(bytes).expect("parse ACPI SRAT"))),
                    b"MCFG" => mcfg = Some(parse_mcfg(bytes).expect("parse ACPI MCFG")),
                    b"FACP" => fadt_arm = parse_fadt_arm(bytes).ok(),
                    _ => {}
                }
            }
        }

        let psci_use_hvc = fadt_arm.is_none_or(|f| !f.psci_compliant || f.psci_use_hvc);
        let madt = madt.expect("ACPI MADT missing");
        let topology = Box::new(CpuTopology::from_acpi(&madt, srat.as_deref(), bsp_apic_id));
        let tables = Box::new(EarlyBootTables {
            memory_map,
            madt,
            srat,
            mcfg,
            topology,
        });
        (tables, psci_use_hvc)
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

    /// Bootstrap Processor (Core 0) packed 32-bit MPIDR affinity ID.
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

    /// Builds and activates hardened W^X 4-level AArch64 `TTBR0_EL1` page
    /// tables (including PL011 UART, GICD, GICR ranges, MCFG ECAM windows, and
    /// caller-supplied `extra_mmio` PCIe BARs), calibrates the ARM Generic
    /// Timer (`CNTFRQ_EL0`), installs `VBAR_EL1` and GICv3 + [`GicV3IpiSender`],
    /// boots all discovered MADT GICC AP cores via PSCI `CPU_ON`, and returns a
    /// live [`MetalKernel`].
    pub fn harden_and_boot_smp(self, extra_mmio: &[(PhysAddr, u64)]) -> MetalKernel<H> {
        let gicd_phys = self.tables.madt.gicd_addr.expect("ACPI MADT GICD missing");
        let max_cores = self.config.max_cores.max(1);
        let stack_pages = self.config.ap_stack_pages.max(2);

        let bsp_fallback_gicr = self
            .tables
            .topology
            .cores()
            .iter()
            .find(|c| c.apic_id == self.bsp_apic_id)
            .and_then(|c| c.gicr_base_addr);

        let mut ap_cores: Vec<(u32, u32, u64, Option<PhysAddr>, u16)> = Vec::new();
        for core in self.tables.topology.cores() {
            if core.apic_id != self.bsp_apic_id && ap_cores.len() + 1 < max_cores {
                let logical_id = (ap_cores.len() + 1) as u32;
                ap_cores.push((
                    logical_id,
                    core.apic_id,
                    core.mpidr,
                    core.gicr_base_addr,
                    core.numa_node,
                ));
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

        let mut all_mmio: Vec<(PhysAddr, u64)> = Vec::with_capacity(extra_mmio.len() + 24);
        all_mmio.push((self.pl011_phys, PAGE_SIZE_4K));
        all_mmio.push((gicd_phys, 0x1_0000));
        for r in self.tables.madt.gicr_ranges() {
            all_mmio.push((r.base_addr, u64::from(r.len)));
        }
        for its in self.tables.madt.gic_its() {
            all_mmio.push((its.base_addr, 0x2_0000));
        }
        for core in self.tables.topology.cores() {
            if let Some(gicr) = core.gicr_base_addr {
                all_mmio.push((gicr, 0x2_0000));
            }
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
            build_aarch64_hardened_identity_tables(
                prov,
                &self.tables.memory_map,
                &all_mmio,
                pe_map,
                &guard_pages,
                true,
            )
            .expect("build hardened AArch64 W^X page tables")
        });

        // SAFETY: EL1 with interrupts masked; `hardened.pml4_phys` identity-maps
        // `.text` RO+Exec, `.rdata` RO+PXN, RAM RW+PXN, and MMIO Device-nGnRnE.
        let nx_active = unsafe { activate_hardened_page_tables(hardened.pml4_phys) };

        let cal = calibrate_generic_timer().expect("read ARM Generic Timer CNTFRQ_EL0");
        let boot_tsc = cntvct_el0();
        SMP_CALIBRATION_HZ.store(cal.freq_hz(), Ordering::Release);
        SMP_BOOT_TSC.store(boot_tsc, Ordering::Release);
        self.heap.install_clock(cal, boot_tsc);

        // SAFETY: EL1 BSP setup; GICD, GICR, and optional GIC ITS ranges are mapped Device-nGnRnE.
        let bsp_rd_phys = unsafe {
            install_exception_vectors();
            GicV3::init_distributor(gicd_phys);
            let rd = GicV3::init_redistributor_for_current_core(
                self.tables.madt.gicr_ranges(),
                bsp_fallback_gicr,
            );
            GicV3::init_cpu_interface();
            rd
        };
        if let (Some(its_info), Some(rd_phys)) =
            (self.tables.madt.gic_its().first().copied(), bsp_rd_phys)
        {
            let its = self.heap.with_frame_provider(|prov| {
                // SAFETY: `its_info.base_addr` and `rd_phys` are mapped Device-nGnRnE;
                // frame allocator hands out identity-mapped Normal RAM pages.
                unsafe { GicV3Its::init(its_info.base_addr, rd_phys, prov.frames_mut()) }
            });
            if let Some(its_drv) = its {
                install_gic_its(its_drv);
            }
        }
        // SAFETY: GICv3 Distributor, Redistributor, and CPU interface are live.
        let ipi_sender = unsafe { GicV3IpiSender::new(WAKE_SGI_ID) };
        install_ipi_sender(Arc::new(ipi_sender) as Arc<dyn IpiSender + Send + Sync>);

        let mut ap_specs: Vec<ApArm64StartSpec<'_>> = Vec::with_capacity(ap_cores.len());
        for (i, &(logical_id, apic_id, mpidr, fallback_gicr, numa_node)) in
            ap_cores.iter().enumerate()
        {
            let per_cpu: &'static PerCpuBlock =
                Box::leak(Box::new(PerCpuBlock::new(logical_id, apic_id, numa_node)));
            ap_specs.push(ApArm64StartSpec {
                logical_id,
                apic_id,
                mpidr,
                fallback_gicr,
                per_cpu,
                stack_top: ap_stack_tops[i],
            });
        }

        let clock = MetalClock::new(cal, boot_tsc, cntvct_el0);
        let aps_online = if !ap_specs.is_empty() {
            // SAFETY: Hardened TTBR0_EL1, VBAR_EL1, and GICv3 Distributor are active.
            unsafe {
                boot_aps_psci(
                    self.psci_use_hvc,
                    self.tables.madt.gicr_ranges(),
                    &clock,
                    &ap_specs,
                    ap_boot_entry,
                )
            }
            .expect("boot ARM64 SMP Application Processors via PSCI")
        } else {
            0
        };

        let online_cores = 1 + aps_online;
        let mut apic_ids = Vec::with_capacity(online_cores);
        apic_ids.push(self.bsp_apic_id);
        for &(_, apic_id, _, _, _) in ap_cores.iter().take(aps_online) {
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

fn ap_boot_entry(logical_id: u32, apic_id: u32) -> ! {
    while !SMP_LAUNCH_READY.load(Ordering::Acquire) {
        core::hint::spin_loop();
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
    let cal = TscCalibration::from_hz(hz).expect("AP Generic Timer calibration");
    let clock = MetalClock::new(cal, boot_tsc, cntvct_el0);

    // SAFETY: Shared `VBAR_EL1` and this AP's GICv3 interface were initialized in `ap_stage2_init`.
    let idle = Arc::new(unsafe { GicWfiIdle::new() });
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

    /// Hardware core ID (packed 32-bit MPIDR affinity on `aarch64`).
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
    /// from `TPIDR_EL1` (returns `0` on host targets or before first allocation).
    #[inline]
    pub fn alloc_shard_ptr(&self) -> usize {
        #[cfg(any(target_os = "none", target_os = "uefi"))]
        {
            // SAFETY: Bare-metal ARM64 cores always have a pinned `PerCpuBlock` in `TPIDR_EL1`.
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

/// Live bare-metal `aarch64` kernel after hardened W^X `TTBR0_EL1` paging,
/// Generic Timer calibration, `VBAR_EL1`/GICv3 setup, and dynamic N-core PSCI
/// SMP bring-up.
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

    /// Hardware packed MPIDR affinity ID of Core 0 (BSP).
    #[inline]
    pub const fn bsp_apic_id(&self) -> u32 {
        self.bsp_apic_id
    }

    /// Hardware packed MPIDR affinity IDs of all online cores (`index == logical_id`).
    #[inline]
    pub fn apic_ids(&self) -> &[u32] {
        &self.apic_ids
    }

    /// Hardened W^X page-table summary returned by `build_aarch64_hardened_identity_tables`.
    #[inline]
    pub const fn hardened_report(&self) -> HardenedTableReport {
        self.hardened
    }

    /// Whether hardware `PXN`/`AP` W^X enforcement is active on this CPU.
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

    /// Calibrated monotonic [`MetalClock`] (`CNTVCT_EL0`).
    #[inline]
    pub const fn clock(&self) -> MetalClock {
        self.clock
    }

    /// Initial `CNTVCT_EL0` snapshot captured at boot.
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
    /// [`MetalExecutor`] + [`GicWfiIdle`].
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

        // SAFETY: Shared `VBAR_EL1` and BSP GICv3 interface are active.
        let idle = Arc::new(unsafe { GicWfiIdle::new() });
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
            // SAFETY: Every AP has finished `ap_runner` and parked permanently.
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
    // SAFETY: Executing at EL1.
    let apic_id = unsafe { current_mpidr_affinity_u32() };
    let (image_base, build_id) = image_build_info();
    let fp = read_fp_x29();
    // SAFETY: Current stack frame above `fp` is mapped readable within 64 KiB.
    let backtrace =
        unsafe { capture_stack_backtrace(fp, fp, fp.saturating_add(64 * 1024)) };
    let mut serial = MetalSerial::new();
    let _ = format_crash_build_and_backtrace(image_base, build_id, &backtrace, &mut serial);
    let event = CrashEvent {
        kind: CrashKind::Panic,
        vector: 0xFF,
        error_code: 0,
        apic_id,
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

/// Writes `info` to the PL011 serial console, invokes any registered
/// [`crate::CrashHook`], disables interrupts, and halts permanently.
///
/// # Safety
///
/// Must only be called at EL1 on `aarch64` with PL011 MMIO mapped.
pub unsafe fn panic_to_serial_and_halt(info: &PanicInfo<'_>, tag: &str) -> ! {
    // SAFETY: Caller guarantees EL1 execution.
    unsafe { disable_interrupts() };
    let mut serial = MetalSerial::new();
    let _ = writeln!(serial, "[{tag}] PANIC: {info}");
    emit_panic_crash_event(info, tag);
    // SAFETY: EL1 permanent halt.
    unsafe { halt_forever() }
}

/// Writes `info` to the PL011 serial console, invokes any registered
/// [`crate::CrashHook`], disables interrupts, and powers off cleanly via PSCI
/// `SYSTEM_OFF`.
///
/// # Safety
///
/// Must only be called at EL1 under PSCI-capable firmware/QEMU.
pub unsafe fn panic_to_serial_and_exit(info: &PanicInfo<'_>, tag: &str, exit_code: u32) -> ! {
    // SAFETY: Caller guarantees EL1 execution.
    unsafe { disable_interrupts() };
    let mut serial = MetalSerial::new();
    let _ = writeln!(serial, "[{tag}] PANIC: {info} (exit_code={exit_code:#x})");
    emit_panic_crash_event(info, tag);
    // SAFETY: PSCI SYSTEM_OFF terminates QEMU cleanly.
    unsafe { qemu_exit(exit_code) }
}

/// Disables interrupts and halts the current ARM64 core permanently (`WFI`).
///
/// # Safety
///
/// Must only be called at EL1 on `aarch64`.
pub unsafe fn halt_forever() -> ! {
    loop {
        // SAFETY: Caller guarantees EL1 execution.
        unsafe { disable_interrupts() };
        wfi();
    }
}

/// Powers off the ARM64 VM/machine via PSCI `SYSTEM_OFF` (terminating QEMU
/// `aarch64` cleanly with exit code `0`).
///
/// # Safety
///
/// Must only be called at EL1 under PSCI-capable firmware/QEMU.
pub unsafe fn qemu_exit(_exit_code: u32) -> ! {
    // SAFETY: Caller guarantees EL1 execution with PSCI available.
    unsafe { psci_system_off(PSCI_USE_HVC.load(Ordering::Acquire)) }
}

/// Returns `None` on hardware-reduced ARM64 platforms (which use PSCI
/// `SYSTEM_OFF` rather than x86 FADT PM1 I/O ports).
#[inline]
#[must_use]
pub fn acpi_power_info() -> Option<FadtPowerInfo> {
    None
}

/// Latches a graceful shutdown request observable via [`power_button_pressed`].
#[inline]
pub fn request_graceful_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::Release);
}

/// Returns `true` if a graceful shutdown was requested via
/// [`request_graceful_shutdown`].
#[inline]
pub fn power_button_pressed() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::Acquire)
}

/// Powers off the ARM64 VM/machine cleanly via PSCI `SYSTEM_OFF`.
///
/// # Safety
///
/// Must only be called at EL1 on Core 0 after AP cores have parked and all
/// durable state has been flushed.
pub unsafe fn system_power_off() -> ! {
    // SAFETY: Caller guarantees EL1 execution with PSCI available.
    unsafe { psci_system_off(PSCI_USE_HVC.load(Ordering::Acquire)) }
}

/// Read-only `.rdata` canary used by [`trigger_wx_rodata_fault`] to verify
/// hardware EL1 W^X Data Abort Permission Fault enforcement on `TTBR0_EL1`.
static RODATA_CANARY: [u8; 64] = [0x5A; 64];

/// Deliberately writes to a read-only `.rdata` page to prove hardware EL1 W^X
/// page-table enforcement traps with a Data Abort Permission Fault.
///
/// # Safety
///
/// Intentionally triggers a fatal hardware fault and never returns; invoke
/// only from explicit W^X diagnostic/verification hooks.
pub unsafe fn trigger_wx_rodata_fault() -> ! {
    let addr = core::hint::black_box(RODATA_CANARY.as_ptr() as usize);
    // SAFETY: Caller explicitly requested a fatal W^X verification fault.
    unsafe {
        core::arch::asm!("strb wzr, [{}]", in(reg) addr, options(nostack));
    }
    panic!("expected W^X fault on .rdata write did not trap");
}
