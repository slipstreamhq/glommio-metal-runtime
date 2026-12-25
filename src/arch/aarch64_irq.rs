//! Bare-metal `aarch64` EL1 exception vector table (`VBAR_EL1`), GICv3 fast
//! naked IRQ handler (`VIRTUAL_TIMER_PPI = 27`, `WAKE_SGI_ID = 0`), full
//! synchronous/FIQ/SError crash diagnostics, and race-free `WFI` idle parking
//! ([`GicWfiIdle`]).

use core::{
    arch::global_asm,
    fmt::Write as _,
    sync::atomic::{AtomicU8, AtomicU64, Ordering},
};

use glommio_core::time::{Clock, MonotonicInstant, NanosInstant};
use glommio_metal_hal::{
    addr::PhysAddr,
    arch::aarch64::{
        Arm64Uart, DEFAULT_QEMU_PL011_BASE, GicV3Its, Mmio16550Uart, Pl011Uart, arm_virtual_timer,
        current_mpidr_affinity_u32, disable_interrupts, disarm_virtual_timer, enable_interrupts,
        read_ttbr0_el1, wfi, write_vbar_el1,
    },
    backtrace::capture_stack_backtrace,
};

use crate::{
    clock::MetalClock,
    crash::{
        CrashEvent, CrashKind, StackString, aarch64_exception_class_name, format_aarch64_esr,
        format_crash_build_and_backtrace, image_build_info, invoke_crash_hook,
        maybe_invoke_exception_exit,
    },
    driver::IdleStrategy,
    foreign_wake::ForeignWakeInbox,
    sync::SpinLock,
};

/// Active ARM64 GICv3 Interrupt Translation Service (when advertised in ACPI MADT Type 15).
static ARM64_GIC_ITS: SpinLock<Option<GicV3Its>> = SpinLock::new(None);

/// Installs an initialized [`GicV3Its`] controller for hardware PCIe MSI-X LPI routing.
pub fn install_gic_its(its: GicV3Its) {
    *ARM64_GIC_ITS.lock() = Some(its);
}

/// Returns `true` if a hardware GICv3 ITS controller is initialized and active.
#[inline]
#[must_use]
pub fn has_gic_its() -> bool {
    ARM64_GIC_ITS.lock().is_some()
}

/// Maps a PCIe MSI-X `(device_id, event_id)` onto bare-metal IRQ `slot` (`0..64`,
/// LPI `8192 + slot`) via the active GICv3 ITS, returning `(msix_addr, msix_data)`.
///
/// Returns `None` if no GICv3 ITS is present (allowing callers to fall back cleanly
/// to poll mode or timer-assisted waking). Uses pre-allocated boot ITT pages so it
/// can be called safely from PCIe drivers while holding any frame-allocator lock.
///
/// # Safety
///
/// Must execute at EL1 after [`install_gic_its`] with mapped ITS MMIO.
pub unsafe fn map_arm64_msix_lpi(
    device_id: u32,
    event_id: u32,
    slot: u8,
) -> Option<(u64, u32)> {
    let mut guard = ARM64_GIC_ITS.lock();
    let its = guard.as_mut()?;
    // SAFETY: Active GICv3 ITS initialized at boot with pre-allocated ITT pool.
    unsafe { its.map_msix_slot(device_id, event_id, slot) }
}

/// Number of ARMv8 EL1 Virtual Timer interrupts (`PPI 27`) serviced.
static TIMER_IRQ_COUNT: AtomicU64 = AtomicU64::new(0);
/// Number of GICv3 cross-core wake SGI IPIs (`SGI 0`) serviced.
static IPI_IRQ_COUNT: AtomicU64 = AtomicU64::new(0);
/// Physical MMIO base address of the active ARM64 UART used by exception and
/// serial diagnostics (`0x0900_0000` QEMU PL011 default, overridden by SPCR).
static UART_BASE: AtomicU64 = AtomicU64::new(DEFAULT_QEMU_PL011_BASE);
/// Active ARM64 UART programming model (`0` = PL011, `1`/`2`/`4` = 16550 MMIO
/// register byte stride).
static UART_KIND: AtomicU8 = AtomicU8::new(0);

/// Updates the active ARM64 UART to a PL011 at `phys`.
#[inline]
pub fn set_pl011_base(phys: PhysAddr) {
    set_arm64_uart(phys, true, 4);
}

/// Configures the active ARM64 serial UART from ACPI `SPCR` discovery
/// (`is_pl011 == true` selects PL011; `false` selects 16550 MMIO with `stride`
/// byte register spacing `1`, `2`, or `4`).
#[inline]
pub fn set_arm64_uart(phys: PhysAddr, is_pl011: bool, stride: usize) {
    let kind = if is_pl011 {
        0u8
    } else {
        match stride {
            2 => 2,
            4 => 4,
            _ => 1,
        }
    };
    UART_BASE.store(phys.as_u64(), Ordering::Release);
    UART_KIND.store(kind, Ordering::Release);
}

/// Returns the active ARM64 UART MMIO physical base address.
#[inline]
pub fn pl011_base() -> PhysAddr {
    PhysAddr::new(UART_BASE.load(Ordering::Acquire))
}

/// Opens the active ARM64 serial console (PL011 or 16550 MMIO).
///
/// # Safety
///
/// The active UART physical base address must be identity-mapped as Device MMIO.
#[inline]
pub unsafe fn active_arm64_uart() -> Arm64Uart {
    let base = PhysAddr::new(UART_BASE.load(Ordering::Acquire));
    let kind = UART_KIND.load(Ordering::Acquire);
    match kind {
        // SAFETY: Caller guarantees active UART MMIO is identity-mapped.
        0 => Arm64Uart::Pl011(unsafe { Pl011Uart::from_phys(base) }),
        // SAFETY: Caller guarantees active UART MMIO is identity-mapped.
        stride => {
            Arm64Uart::Mmio16550(unsafe { Mmio16550Uart::from_phys(base, usize::from(stride)) })
        }
    }
}

/// Returns the total number of EL1 Virtual Timer IRQs (`PPI 27`) handled so far.
#[inline]
pub fn timer_irq_count() -> u64 {
    TIMER_IRQ_COUNT.load(Ordering::Relaxed)
}

/// Returns the total number of cross-core GICv3 wake SGI IPIs (`SGI 0`) handled so far.
#[inline]
pub fn ipi_irq_count() -> u64 {
    IPI_IRQ_COUNT.load(Ordering::Relaxed)
}

/// Register frame saved on the stack by the assembly fatal exception stubs.
#[repr(C)]
struct Aarch64ExceptionFrame {
    x: [u64; 31],
    sp: u64,
    elr_el1: u64,
    spsr_el1: u64,
    esr_el1: u64,
    far_el1: u64,
    kind: u64,
    _pad: u64,
}

global_asm!(
    ".section .text",
    ".balign 2048",
    ".global __glommio_arm64_vectors",
    "__glommio_arm64_vectors:",
    // 0x000: Current EL with SP0
    "b __glommio_arm64_sync_entry",
    ".balign 128",
    "b __glommio_arm64_irq_entry",
    ".balign 128",
    "b __glommio_arm64_fiq_entry",
    ".balign 128",
    "b __glommio_arm64_serror_entry",
    ".balign 128",
    // 0x200: Current EL with SPx (EL1h)
    "b __glommio_arm64_sync_entry",
    ".balign 128",
    "b __glommio_arm64_irq_entry",
    ".balign 128",
    "b __glommio_arm64_fiq_entry",
    ".balign 128",
    "b __glommio_arm64_serror_entry",
    ".balign 128",
    // 0x400: Lower EL using AArch64
    "b __glommio_arm64_sync_entry",
    ".balign 128",
    "b __glommio_arm64_irq_entry",
    ".balign 128",
    "b __glommio_arm64_fiq_entry",
    ".balign 128",
    "b __glommio_arm64_serror_entry",
    ".balign 128",
    // 0x600: Lower EL using AArch32
    "b __glommio_arm64_sync_entry",
    ".balign 128",
    "b __glommio_arm64_irq_entry",
    ".balign 128",
    "b __glommio_arm64_fiq_entry",
    ".balign 128",
    "b __glommio_arm64_serror_entry",
    ".balign 128",

    // Fast hot-path IRQ stub: saves ONLY x0..x5 (zero NEON/FP state touched).
    // Handles:
    //   - Special/spurious INTIDs 1020..=1023 (return without EOI)
    //   - EL1 Virtual Timer PPI (INTID 27)
    //   - Wake SGI IPI (INTID 0)
    //   - GICv3 ITS PCIe MSI-X LPIs 8192..8256 -> device IRQ slots 0..64
    "__glommio_arm64_irq_entry:",
    "sub sp, sp, #48",
    "stp x0, x1, [sp, #0]",
    "stp x2, x3, [sp, #16]",
    "stp x4, x5, [sp, #32]",
    // Acknowledge interrupt via ICC_IAR1_EL1 (S3_0_C12_C12_0)
    "mrs x0, S3_0_C12_C12_0",
    "dsb sy",
    // Special/spurious INTIDs 1020..=1023 -> return without EOI (LPIs start at 8192).
    "sub x1, x0, #1020",
    "cmp x1, #4",
    "b.lo 9f",
    // EL1 Virtual Timer PPI (INTID 27)
    "cmp x0, #27",
    "b.ne 2f",
    "msr cntv_ctl_el0, xzr",
    "isb",
    "adrp x1, {timer_cnt}",
    "add x1, x1, :lo12:{timer_cnt}",
    "1:",
    "ldxr x2, [x1]",
    "add x2, x2, #1",
    "stxr w3, x2, [x1]",
    "cbnz w3, 1b",
    "b 8f",
    // Wake SGI IPI (INTID 0)
    "2:",
    "cmp x0, #0",
    "b.ne 4f",
    "adrp x1, {ipi_cnt}",
    "add x1, x1, :lo12:{ipi_cnt}",
    "3:",
    "ldxr x2, [x1]",
    "add x2, x2, #1",
    "stxr w3, x2, [x1]",
    "cbnz w3, 3b",
    "b 8f",
    // GICv3 ITS LPI device IRQ slots (INTID 8192..8256 -> slot 0..64)
    "4:",
    "sub x1, x0, #8192",
    "cmp x1, #64",
    "b.hs 8f",
    // 1. Increment DEVICE_IRQ_COUNTS[slot] before setting pending bit.
    "adrp x2, {dev_counts}",
    "add x2, x2, :lo12:{dev_counts}",
    "add x2, x2, x1, lsl #3",
    "5:",
    "ldaxr x3, [x2]",
    "add x3, x3, #1",
    "stlxr w4, x3, [x2]",
    "cbnz w4, 5b",
    // 2. Set bit (1 << slot) in DEVICE_IRQ_PENDING.
    "mov x3, #1",
    "lsl x3, x3, x1",
    "adrp x2, {dev_pending}",
    "add x2, x2, :lo12:{dev_pending}",
    "6:",
    "ldaxr x4, [x2]",
    "orr x4, x4, x3",
    "stlxr w5, x4, [x2]",
    "cbnz w5, 6b",
    // End-of-Interrupt via ICC_EOIR1_EL1 (S3_0_C12_C12_1)
    "8:",
    "msr S3_0_C12_C12_1, x0",
    "isb",
    "9:",
    "ldp x4, x5, [sp, #32]",
    "ldp x2, x3, [sp, #16]",
    "ldp x0, x1, [sp, #0]",
    "add sp, sp, #48",
    "eret",

    // Fatal Synchronous / FIQ / SError stubs saving full 304-byte frame.
    "__glommio_arm64_sync_entry:",
    "sub sp, sp, #304",
    "stp x0, x1, [sp, #0]",
    "mov x0, #0",
    "b __glommio_arm64_fatal_common",

    "__glommio_arm64_fiq_entry:",
    "sub sp, sp, #304",
    "stp x0, x1, [sp, #0]",
    "mov x0, #1",
    "b __glommio_arm64_fatal_common",

    "__glommio_arm64_serror_entry:",
    "sub sp, sp, #304",
    "stp x0, x1, [sp, #0]",
    "mov x0, #2",
    "b __glommio_arm64_fatal_common",

    "__glommio_arm64_fatal_common:",
    "stp x2, x3, [sp, #16]",
    "stp x4, x5, [sp, #32]",
    "stp x6, x7, [sp, #48]",
    "stp x8, x9, [sp, #64]",
    "stp x10, x11, [sp, #80]",
    "stp x12, x13, [sp, #96]",
    "stp x14, x15, [sp, #112]",
    "stp x16, x17, [sp, #128]",
    "stp x18, x19, [sp, #144]",
    "stp x20, x21, [sp, #160]",
    "stp x22, x23, [sp, #176]",
    "stp x24, x25, [sp, #192]",
    "stp x26, x27, [sp, #208]",
    "stp x28, x29, [sp, #224]",
    "add x1, sp, #304",
    "stp x30, x1, [sp, #240]",
    "mrs x2, elr_el1",
    "mrs x3, spsr_el1",
    "stp x2, x3, [sp, #256]",
    "mrs x4, esr_el1",
    "mrs x5, far_el1",
    "stp x4, x5, [sp, #272]",
    "stp x0, xzr, [sp, #288]",
    "mov x0, sp",
    "bl {fatal_rust}",
    "10:",
    "wfi",
    "b 10b",
    timer_cnt = sym TIMER_IRQ_COUNT,
    ipi_cnt = sym IPI_IRQ_COUNT,
    dev_counts = sym crate::irq::DEVICE_IRQ_COUNTS,
    dev_pending = sym crate::irq::DEVICE_IRQ_PENDING,
    fatal_rust = sym aarch64_fatal_exception_rust,
);

unsafe extern "C" {
    static __glommio_arm64_vectors: u8;
}

/// Installs the shared 2048-byte-aligned EL1 exception vector table into
/// `VBAR_EL1` on the current core.
///
/// # Safety
///
/// Must execute at EL1 or higher.
pub unsafe fn install_exception_vectors() {
    let addr = core::ptr::addr_of!(__glommio_arm64_vectors) as usize as u64;
    assert_eq!(
        addr & 0x7FF,
        0,
        "VBAR_EL1 vector table must be 2048-byte aligned"
    );
    // SAFETY: `__glommio_arm64_vectors` is a valid 2048-byte-aligned vector table.
    unsafe { write_vbar_el1(addr) };
}

extern "C" fn aarch64_fatal_exception_rust(frame: &Aarch64ExceptionFrame) -> ! {
    // SAFETY: Executing in EL1 fatal exception context.
    unsafe { disable_interrupts() };

    let ec = ((frame.esr_el1 >> 26) & 0x3F) as u8;
    // SAFETY: EL1 read of `MPIDR_EL1` and `TTBR0_EL1`.
    let apic_id = unsafe { current_mpidr_affinity_u32() };
    let ttbr0 = unsafe { read_ttbr0_el1() };

    let kind_str = match frame.kind {
        0 => "SYNC",
        1 => "FIQ",
        _ => "SERROR",
    };

    let mut summary = StackString::<256>::new();
    let _ = write!(
        summary,
        "AArch64 {kind_str} {}: ",
        aarch64_exception_class_name(ec)
    );
    let _ = format_aarch64_esr(frame.esr_el1, &mut summary);

    // SAFETY: Identity-mapped UART MMIO base configured from ACPI SPCR during early boot.
    let mut serial = unsafe { active_arm64_uart() };
    let _ = writeln!(
        serial,
        "\n[glommio-metal] FATAL CPU EXCEPTION: {}",
        summary.as_str()
    );
    let _ = writeln!(
        serial,
        "  core={apic_id:#x} ELR_EL1={:#018x} SP={:#018x} SPSR={:#010x}",
        frame.elr_el1, frame.sp, frame.spsr_el1
    );
    let _ = writeln!(
        serial,
        "  ESR_EL1={:#018x} FAR_EL1={:#018x} TTBR0_EL1={:#018x}",
        frame.esr_el1, frame.far_el1, ttbr0
    );
    let _ = writeln!(
        serial,
        "  x0={:#018x} x1={:#018x} x2={:#018x} x3={:#018x}",
        frame.x[0], frame.x[1], frame.x[2], frame.x[3]
    );
    let _ = writeln!(
        serial,
        "  x28={:#018x} x29(fp)={:#018x} x30(lr)={:#018x}",
        frame.x[28], frame.x[29], frame.x[30]
    );

    let (image_base, build_id) = image_build_info();
    // SAFETY: Stack region `[frame.sp, frame.sp + 64 KiB)` is bounded and
    // `capture_stack_backtrace` validates alignment + strict upward progression.
    let backtrace =
        unsafe { capture_stack_backtrace(frame.x[29], frame.sp, frame.sp.saturating_add(64 * 1024)) };
    let _ = format_crash_build_and_backtrace(image_base, build_id, &backtrace, &mut serial);

    let mut regs = [0u64; 15];
    regs.copy_from_slice(&frame.x[0..15]);
    let event = CrashEvent {
        kind: CrashKind::CpuException,
        vector: ec,
        error_code: frame.esr_el1,
        apic_id,
        rip: frame.elr_el1,
        rsp: frame.sp,
        rflags: frame.spsr_el1,
        cr2: frame.far_el1,
        cr3: ttbr0,
        regs,
        image_base,
        build_id,
        backtrace,
        message: summary.as_str(),
    };
    invoke_crash_hook(&event);
    maybe_invoke_exception_exit(0x20 + u32::from(ec));

    loop {
        wfi();
    }
}

/// Race-free ARM64 [`IdleStrategy`] combining `DAIFSet #2`, EL1 Virtual Timer
/// (`CNTV_CVAL_EL0` -> `PPI 27`), GICv3 wake SGI (`SGI 0`), and `WFI`.
///
/// Per the ARMv8 Architecture Reference Manual, `WFI` wakes immediately on any
/// enabled pending GIC interrupt even while `PSTATE.I == 1`, eliminating any
/// lost-wakeup window between the pending-inbox check and halting.
#[derive(Debug, Clone, Copy)]
pub struct GicWfiIdle;

impl GicWfiIdle {
    /// Creates a [`GicWfiIdle`] strategy for the current core.
    ///
    /// # Safety
    ///
    /// `VBAR_EL1`, GICv3 Distributor/Redistributor, and `ICC_*_EL1` CPU
    /// interface must be initialized on this core with `PPI 27` and `SGI 0`
    /// enabled.
    #[inline]
    pub const unsafe fn new() -> Self {
        Self
    }
}

impl IdleStrategy for GicWfiIdle {
    fn park(
        &self,
        clock: &MetalClock,
        deadline: Option<NanosInstant>,
        inbox: &ForeignWakeInbox,
    ) -> bool {
        // SAFETY: `GicWfiIdle::new` guarantees EL1 with valid `VBAR_EL1` and GICv3.
        unsafe { disable_interrupts() };

        if inbox.has_pending() || inbox.has_pending_device_irq() {
            // SAFETY: Re-enable IRQs before returning.
            unsafe { enable_interrupts() };
            return false;
        }

        let mut armed_timer = false;
        if let Some(dl) = deadline {
            let now = clock.now();
            if dl <= now {
                // SAFETY: Deadline already expired; re-enable IRQs and return immediately.
                unsafe { enable_interrupts() };
                return false;
            }
            let remaining = dl.saturating_duration_since(now);
            let target_ticks = clock.hardware_deadline_after(remaining);
            // SAFETY: EL1 Virtual Timer PPI 27 is enabled in this core's GICR.
            unsafe { arm_virtual_timer(target_ticks) };
            armed_timer = true;
        }

        // SAFETY: `WFI` completes even when `DAIF.I == 1` as soon as an enabled
        // GICv3 SGI or PPI becomes pending, eliminating any lost-wake race.
        unsafe {
            core::arch::asm!("dsb sy", options(nomem, nostack, preserves_flags));
        }
        wfi();

        // SAFETY: Immediately service whichever GICv3 interrupt woke `WFI`.
        unsafe {
            enable_interrupts();
            if armed_timer {
                disarm_virtual_timer();
            }
        }
        true
    }
}
