//! Bare-metal `aarch64` Symmetric Multi-Processing (SMP) Application Processor
//! (AP) bring-up via PSCI `CPU_ON` (`HVC #0` or `SMC #0`).
//!
//! Secondary cores enter [`aarch64_ap_entry`] at EL1 with MMU and D-cache
//! disabled and `x0 = &ApArm64BootBlock`. The naked trampoline enables FP/SIMD
//! (`CPACR_EL1.FPEN`), loads the BSP's hardened W^X `MAIR_EL1`/`TCR_EL1`/
//! `TTBR0_EL1`/`VBAR_EL1`/`SCTLR_EL1`, switches to the AP's guarded 64 KiB
//! stack, binds `TPIDR_EL1` to the AP's pinned [`PerCpuBlock`], initializes the
//! AP's GICv3 Redistributor and CPU System Register Interface, and hands off to
//! the Rust shard entry function.

use core::{
    arch::naked_asm,
    mem::size_of,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use glommio_core::time::{Clock, MonotonicInstant};
use glommio_metal_hal::{
    acpi::GicRedistributorRange,
    addr::PhysAddr,
    arch::aarch64::{
        GicV3, clean_dcache_range, disable_interrupts, disarm_physical_timer, disarm_virtual_timer,
        psci_cpu_on, read_mair_el1, read_sctlr_el1, read_tcr_el1, read_ttbr0_el1, read_vbar_el1,
        wfi,
    },
    per_cpu::PerCpuBlock,
};

use crate::clock::MetalClock;

/// Descriptor for one ARM64 Application Processor passed to [`boot_aps_psci`].
#[derive(Debug)]
pub struct ApArm64StartSpec<'a> {
    /// Contiguous logical core ID (`1..`).
    pub logical_id: u32,
    /// Packed 32-bit MPIDR affinity identifier (`pack_mpidr_u32(mpidr)`).
    pub apic_id: u32,
    /// Full 64-bit `MPIDR` affinity target passed to PSCI `CPU_ON`.
    pub mpidr: u64,
    /// Optional per-CPU GICv3/v4 Redistributor base from MADT GICC.
    pub fallback_gicr: Option<PhysAddr>,
    /// Pinned per-CPU control block installed into `TPIDR_EL1`.
    pub per_cpu: &'a PerCpuBlock,
    /// 16-byte-aligned top of this AP's dedicated stack (with guard page below).
    pub stack_top: u64,
}

/// Errors returned by [`boot_aps_psci`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm64SmpError {
    /// PSCI `CPU_ON` returned a non-zero error code for the given AP MPIDR.
    PsciFailed {
        /// Target core MPIDR.
        mpidr: u64,
        /// Raw PSCI status code.
        code: i64,
    },
    /// Secondary core did not signal online within the boot timeout.
    ApTimeout {
        /// Target core MPIDR.
        mpidr: u64,
    },
}

/// Cache-line-aligned bootstrap record passed in `x0` via PSCI `CPU_ON`.
///
/// Field offsets `0..64` are read directly by [`aarch64_ap_entry`] before the
/// AP enables its MMU and caches.
#[repr(C, align(64))]
struct ApArm64BootBlock {
    mair_el1: u64,        // +0
    tcr_el1: u64,         // +8
    ttbr0_el1: u64,       // +16
    sctlr_el1: u64,       // +24
    vbar_el1: u64,        // +32
    stack_top: u64,       // +40
    per_cpu_ptr: u64,     // +48
    stage2_fn: u64,       // +56
    logical_id: u32,      // +64
    apic_id: u32,         // +68
    gicr_ranges_ptr: u64, // +72
    gicr_ranges_len: usize,
    fallback_gicr: u64,
    online: AtomicBool,
    rust_entry: fn(u32, u32) -> !,
}

#[unsafe(naked)]
extern "C" fn aarch64_ap_entry(_block_phys: u64) -> ! {
    naked_asm!(
        // Mask DAIF interrupts and ensure EL1h (SP_EL1) stack selection.
        "msr daifset, #0xF",
        "msr spsel, #1",
        "isb",
        // Enable EL1/EL0 FP and Advanced SIMD (NEON) before executing any Rust code.
        "mrs x1, cpacr_el1",
        "orr x1, x1, #(3 << 20)",
        "msr cpacr_el1, x1",
        "isb",
        // Load BSP's hardened MMU, VBAR, stack, TPIDR_EL1, and Rust stage-2 pointer.
        "ldr x1, [x0, #0]",
        "ldr x2, [x0, #8]",
        "ldr x3, [x0, #16]",
        "ldr x4, [x0, #24]",
        "ldr x5, [x0, #32]",
        "ldr x6, [x0, #40]",
        "ldr x7, [x0, #48]",
        "ldr x8, [x0, #56]",
        "msr mair_el1, x1",
        "msr tcr_el1, x2",
        "msr ttbr0_el1, x3",
        "msr vbar_el1, x5",
        "isb",
        "tlbi vmalle1",
        "dsb sy",
        "isb",
        // Enable MMU + I/D caches identically to BSP.
        "msr sctlr_el1, x4",
        "isb",
        // Switch to this AP's guarded stack and install TPIDR_EL1 PerCpuBlock.
        "mov sp, x6",
        "msr tpidr_el1, x7",
        "isb",
        // Jump into Rust `ap_stage2_init(x0 = block_ptr)`.
        "br x8",
    );
}

extern "C" fn ap_stage2_init(block_ptr: *const ApArm64BootBlock) -> ! {
    // SAFETY: `block_ptr` remains pinned on BSP's stack until we store `online = true` below.
    let (logical_id, apic_id, rust_entry, gicr_ranges_ptr, gicr_ranges_len, fallback_gicr) = unsafe {
        let b = &*block_ptr;
        (
            b.logical_id,
            b.apic_id,
            b.rust_entry,
            b.gicr_ranges_ptr,
            b.gicr_ranges_len,
            b.fallback_gicr,
        )
    };

    // SAFETY: Executing at EL1 with hardened W^X identity map and `VBAR_EL1` active.
    unsafe {
        disarm_physical_timer();
        disarm_virtual_timer();
        let ranges = if gicr_ranges_len > 0 && gicr_ranges_ptr != 0 {
            core::slice::from_raw_parts(
                ptr::with_exposed_provenance::<GicRedistributorRange>(gicr_ranges_ptr as usize),
                gicr_ranges_len,
            )
        } else {
            &[]
        };
        let fallback = if fallback_gicr != 0 {
            PhysAddr::try_new(fallback_gicr)
        } else {
            None
        };
        let _ = GicV3::init_redistributor_for_current_core(ranges, fallback);
        GicV3::init_cpu_interface();
        // Signal BSP ONLY after every field of `block_ptr` has been read and
        // this AP's GICv3 interface is live!
        (*block_ptr).online.store(true, Ordering::Release);
    }

    rust_entry(logical_id, apic_id)
}

/// Boots every ARM64 Application Processor in `specs` sequentially via PSCI
/// `CPU_ON` (`HVC #0` when `use_hvc == true`, otherwise `SMC #0`) and waits for
/// each AP to initialize its MMU, `TPIDR_EL1`, `VBAR_EL1`, and GICv3 interface.
///
/// # Safety
///
/// BSP must already be running on the shared hardened W^X `TTBR0_EL1` tables
/// with `VBAR_EL1` and GICv3 Distributor initialized. Each `spec.stack_top`
/// must point to a 16-byte-aligned exclusive stack with a guard page below.
pub unsafe fn boot_aps_psci(
    use_hvc: bool,
    gicr_ranges: &[GicRedistributorRange],
    clock: &MetalClock,
    specs: &[ApArm64StartSpec<'_>],
    entry: fn(u32, u32) -> !,
) -> Result<usize, Arm64SmpError> {
    // SAFETY: Executing at EL1 on BSP after hardened page-table and VBAR setup.
    let (mair_el1, tcr_el1, ttbr0_el1, sctlr_el1, vbar_el1) = unsafe {
        (
            read_mair_el1(),
            read_tcr_el1(),
            read_ttbr0_el1(),
            read_sctlr_el1(),
            read_vbar_el1(),
        )
    };

    let entry_phys = (aarch64_ap_entry as *const () as usize) as u64;
    let stage2_fn = (ap_stage2_init as *const () as usize) as u64;
    let mut online_count = 0usize;

    for spec in specs {
        spec.per_cpu.bind_self_ptr();
        let per_cpu_ptr = (spec.per_cpu as *const PerCpuBlock as usize) as u64;
        let block = ApArm64BootBlock {
            mair_el1,
            tcr_el1,
            ttbr0_el1,
            sctlr_el1,
            vbar_el1,
            stack_top: spec.stack_top & !0xFu64,
            per_cpu_ptr,
            stage2_fn,
            logical_id: spec.logical_id,
            apic_id: spec.apic_id,
            gicr_ranges_ptr: gicr_ranges.as_ptr() as usize as u64,
            gicr_ranges_len: gicr_ranges.len(),
            fallback_gicr: spec.fallback_gicr.map_or(0, PhysAddr::as_u64),
            online: AtomicBool::new(false),
            rust_entry: entry,
        };

        let block_addr = (&block as *const ApArm64BootBlock) as usize;
        // SAFETY: Clean `ApArm64BootBlock` to PoC so the MMU-off AP sees coherent
        // values in DRAM before turning its MMU and caches on.
        unsafe { clean_dcache_range(block_addr, size_of::<ApArm64BootBlock>()) };

        // SAFETY: `entry_phys` is `aarch64_ap_entry` in identity-mapped `.text`,
        // `block_addr` is identity-mapped and cleaned to PoC.
        let rc = unsafe { psci_cpu_on(use_hvc, spec.mpidr, entry_phys, block_addr as u64) };
        if rc != 0 {
            return Err(Arm64SmpError::PsciFailed {
                mpidr: spec.mpidr,
                code: rc,
            });
        }

        let start = clock.now();
        let timeout = Duration::from_secs(2);
        while !block.online.load(Ordering::Acquire) {
            if clock.now().saturating_duration_since(start) >= timeout {
                return Err(Arm64SmpError::ApTimeout { mpidr: spec.mpidr });
            }
            core::hint::spin_loop();
        }
        online_count += 1;
    }

    Ok(online_count)
}

/// Permanently parks an ARM64 Application Processor with interrupts masked.
pub fn park_ap_forever() -> ! {
    loop {
        // SAFETY: EL1 permanent halt.
        unsafe { disable_interrupts() };
        wfi();
    }
}
