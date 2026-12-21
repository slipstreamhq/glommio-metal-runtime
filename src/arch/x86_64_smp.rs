//! Bare-metal `x86_64` Symmetric Multi-Processing (SMP) Application Processor
//! (AP) bring-up via Local APIC INIT-SIPI-SIPI and a 16-bit -> 32-bit -> 64-bit
//! real-mode startup trampoline.
//!
//! ## Trampoline Page Layout (`0x8000..0x8FFF`)
//!
//! - `0x8000..0x81FF`: 16-bit real-mode -> 32-bit protected-mode -> 64-bit
//!   long-mode entry code (copied verbatim from `__glommio_ap_trampoline_start`).
//! - `0x8200..0x8205`: Temporary 6-byte `GDTR` (`limit = 39`, `base = 0x8210`).
//! - `0x8210..0x8237`: Temporary 5-entry GDT (null, 32-bit code/data, 64-bit code/data).
//! - `0x8300..0x831F`: Startup mailbox (`TrampolineMailbox`) written by the BSP before each AP's
//!   `INIT -> SIPI -> SIPI` sequence.

use core::{
    arch::global_asm,
    ptr,
    sync::atomic::{AtomicBool, Ordering, fence},
    time::Duration,
};

use glommio_core::time::{Clock, MonotonicInstant};
use glommio_metal_hal::{
    arch::x86_64::{
        LocalApic, disable_interrupts, enable_simd_xsave, halt, rdmsr, read_cr3, write_gs_base,
    },
    per_cpu::PerCpuBlock,
};

use crate::{
    arch::x86_64_irq::{init_local_apic_on_ap, load_idt_on_current_core, load_kernel_gdt},
    clock::MetalClock,
};

/// Physical address below 1 MiB where the 4 KiB SMP startup trampoline is copied.
///
/// Must be 4 KiB-aligned (`0x8000` => SIPI startup page `0x08`).
pub const TRAMPOLINE_PHYS: u64 = 0x8000;
/// 8-bit SIPI page vector (`TRAMPOLINE_PHYS / 4096 = 0x08`).
pub const TRAMPOLINE_SIPI_PAGE: u8 = (TRAMPOLINE_PHYS >> 12) as u8;

const TRAMP_GDTR_PHYS: usize = 0x8200;
const TRAMP_GDT_PHYS: usize = 0x8210;
const TRAMP_MAILBOX_PHYS: usize = 0x8300;
const TRAMP_CODE_MAX_LEN: usize = TRAMP_GDTR_PHYS - (TRAMPOLINE_PHYS as usize);

/// `IA32_EFER` MSR index.
const MSR_IA32_EFER: u32 = 0xC000_0080;

/// 6-byte 32-bit GDTR written at `0x8200` for the 16-bit `lgdt` instruction.
#[repr(C, packed)]
struct TrampolineGdtr {
    limit: u16,
    base: u32,
}

/// Startup mailbox written at `0x8300` inside the 4 KiB trampoline page.
#[repr(C)]
struct TrampolineMailbox {
    cr3: u32,
    efer_lo: u32,
    stack_top: u64,
    arg_ptr: u64,
    entry_fn: u64,
}

/// Temporary 5-entry GDT copied to `0x8210` for the 16->32->64-bit transition.
const TRAMPOLINE_GDT: [u64; 5] = [
    0x0000_0000_0000_0000, // 0x00: null
    0x00CF_9A00_0000_FFFF, // 0x08: 32-bit code
    0x00CF_9200_0000_FFFF, // 0x10: 32-bit data
    0x00AF_9A00_0000_FFFF, // 0x18: 64-bit code
    0x00CF_9200_0000_FFFF, // 0x20: 64-bit data
];

// Position-independent trampoline code copied verbatim to physical `0x8000`.
// Data structures reside at fixed addresses `0x8200` (GDTR), `0x8210` (GDT),
// and `0x8300` (TrampolineMailbox), producing zero runtime relocations on both
// ELF (`x86_64-unknown-none`) and PE/COFF (`x86_64-unknown-uefi`).
global_asm!(
    ".code16",
    ".balign 16",
    ".global __glommio_ap_trampoline_start",
    "__glommio_ap_trampoline_start:",
    "cli",
    "cld",
    "xor ax, ax",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    // Load temporary GDT (32-bit + 64-bit descriptors) from 0x8200.
    "lgdt [0x8200]",
    // Enter 32-bit protected mode (CR0.PE = 1).
    "mov eax, cr0",
    "or al, 1",
    "mov cr0, eax",
    // Far jump to 32-bit code segment 0x08.
    ".byte 0x66, 0xEA",
    ".long 0x8000 + (__glommio_ap_tramp_pm32 - __glommio_ap_trampoline_start)",
    ".word 0x0008",
    ".code32",
    ".balign 16",
    "__glommio_ap_tramp_pm32:",
    "mov ax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov fs, ax",
    "mov gs, ax",
    // Enable PAE (bit 5), OSFXSR (bit 9), and OSXMMEXCPT (bit 10) for long mode + SSE2.
    "mov eax, cr4",
    "or eax, (1 << 5) | (1 << 9) | (1 << 10)",
    "mov cr4, eax",
    // Load BSP's PML4 into CR3 from mailbox+0 (0x8300).
    "mov ebx, 0x8300",
    "mov eax, dword ptr [ebx]",
    "mov cr3, eax",
    // Program IA32_EFER matching BSP's EFER (LME | NXE | SCE) from mailbox+4.
    "mov ecx, 0xC0000080",
    "rdmsr",
    "or eax, dword ptr [ebx + 4]",
    "or eax, (1 << 8)",
    "wrmsr",
    // Enable paging (PG=31), monitor coprocessor (MP=1), clear emulation (EM=2).
    "mov eax, cr0",
    "and eax, ~(1 << 2)",
    "or eax, (1 << 31) | (1 << 1) | 1",
    "mov cr0, eax",
    // Far jump to 64-bit long mode code segment 0x18.
    ".byte 0xEA",
    ".long 0x8000 + (__glommio_ap_tramp_lm64 - __glommio_ap_trampoline_start)",
    ".word 0x0018",
    ".code64",
    ".balign 16",
    "__glommio_ap_tramp_lm64:",
    "mov ax, 0x20",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov fs, ax",
    "mov gs, ax",
    "mov ebp, 0x8300",
    "mov rsp, qword ptr [rbp + 8]",
    "mov rdi, qword ptr [rbp + 16]",
    "mov rax, qword ptr [rbp + 24]",
    "and rsp, -16",
    "call rax",
    "2:",
    "cli",
    "hlt",
    "jmp 2b",
    ".global __glommio_ap_trampoline_end",
    "__glommio_ap_trampoline_end:",
);

unsafe extern "C" {
    static __glommio_ap_trampoline_start: u8;
    static __glommio_ap_trampoline_end: u8;
}

/// Per-AP launch context passed from BSP to [`ap_trampoline_entry`].
#[repr(C)]
struct ApLaunchContext {
    logical_id: u32,
    apic_id: u32,
    lapic_virt_base: usize,
    per_cpu: *const PerCpuBlock,
    online: AtomicBool,
    user_entry: fn(logical_id: u32, apic_id: u32) -> !,
}

/// 64-bit Rust entry point invoked by the AP startup trampoline on each AP's
/// dedicated stack.
extern "sysv64" fn ap_trampoline_entry(ctx_ptr: *const ApLaunchContext) -> ! {
    // SAFETY: `ctx_ptr` points to the live `ApLaunchContext` on the BSP until
    // we flip `online = true`, so read all fields BEFORE signaling `online`.
    let (logical_id, apic_id, lapic_virt_base, per_cpu, user_entry) = unsafe {
        let ctx = &*ctx_ptr;
        (
            ctx.logical_id,
            ctx.apic_id,
            ctx.lapic_virt_base,
            ctx.per_cpu,
            ctx.user_entry,
        )
    };

    // SAFETY: Running at CPL 0 with interrupts disabled on the new AP.
    unsafe {
        disable_interrupts();
        let _ = enable_simd_xsave();
        load_kernel_gdt();
        load_idt_on_current_core();
        (*per_cpu).bind_self_ptr();
        write_gs_base((per_cpu as usize) as u64);
        init_local_apic_on_ap(lapic_virt_base);
    }

    // Signal BSP that this AP has fully initialized and no longer needs the
    // trampoline mailbox or `ApLaunchContext`.
    // SAFETY: `ctx_ptr` remains valid until BSP observes `online == true`.
    unsafe {
        (*ctx_ptr).online.store(true, Ordering::Release);
    }

    user_entry(logical_id, apic_id)
}

/// Specification for launching a single Application Processor (AP).
#[derive(Debug)]
pub struct ApStartSpec<'a> {
    /// Contiguous logical core ID (`1`, `2`, `3`, ...).
    pub logical_id: u32,
    /// Hardware Local APIC ID from ACPI MADT.
    pub apic_id: u32,
    /// Pinned, `'static` [`PerCpuBlock`] dedicated to this AP.
    pub per_cpu: &'static PerCpuBlock,
    /// Dedicated stack memory for this AP (must remain valid `'static`,
    /// typically 64 KiB or 128 KiB).
    pub stack_top: u64,
    _marker: core::marker::PhantomData<&'a ()>,
}

impl<'a> ApStartSpec<'a> {
    /// Constructs an [`ApStartSpec`] from a `'static` [`PerCpuBlock`] and a
    /// 16-byte-aligned stack top pointer.
    #[inline]
    pub const fn new(
        logical_id: u32,
        apic_id: u32,
        per_cpu: &'static PerCpuBlock,
        stack_top: u64,
    ) -> Self {
        Self {
            logical_id,
            apic_id,
            per_cpu,
            stack_top: stack_top & !0xF,
            _marker: core::marker::PhantomData,
        }
    }
}

/// Error returned if an Application Processor fails to come online.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmpBootError {
    /// Trampoline image exceeded the reserved 512-byte code slot.
    TrampolineTooLarge,
    /// Active PML4 (`CR3`) resides above 4 GiB, unreachable from 32-bit startup code.
    Cr3Above4GiB,
    /// Target AP did not signal online within the startup timeout.
    ApTimeout {
        /// Hardware APIC ID that failed to respond.
        apic_id: u32,
    },
}

fn spin_wait(clock: &MetalClock, duration: Duration) {
    let start = clock.now();
    while clock.now().saturating_duration_since(start) < duration {
        core::hint::spin_loop();
    }
}

/// Copies the 16->32->64-bit AP startup trampoline to physical [`TRAMPOLINE_PHYS`]
/// (`0x8000`) and boots each AP in `aps` sequentially via INIT-SIPI-SIPI.
///
/// Returns the number of APs that came online.
///
/// # Safety
///
/// - Must run on the BSP at CPL 0 after [`install_idt`](crate::arch::x86_64_irq::install_idt)
///   and [`init_local_apic_timer`](crate::arch::x86_64_irq::init_local_apic_timer).
/// - Physical page [`TRAMPOLINE_PHYS`] (`0x8000..0x9000`) must be identity-mapped
///   writable and reserved so no allocator can overwrite it while APs boot.
/// - Every `ApStartSpec::stack_top` must point to the top of a valid, exclusive,
///   `'static` writable stack mapped in the active `CR3` page tables.
/// - `lapic_virt_base` must be the mapped Local APIC MMIO page (identical virtual
///   address across BSP and APs).
pub unsafe fn boot_aps(
    lapic: &LocalApic,
    lapic_virt_base: usize,
    clock: &MetalClock,
    aps: &[ApStartSpec<'_>],
    ap_main: fn(logical_id: u32, apic_id: u32) -> !,
) -> Result<usize, SmpBootError> {
    if aps.is_empty() {
        return Ok(0);
    }

    let start_ptr = ptr::addr_of!(__glommio_ap_trampoline_start);
    let end_ptr = ptr::addr_of!(__glommio_ap_trampoline_end);
    let tramp_len = (end_ptr as usize) - (start_ptr as usize);
    if tramp_len > TRAMP_CODE_MAX_LEN {
        return Err(SmpBootError::TrampolineTooLarge);
    }

    // SAFETY: CPL 0 read of active CR3 and IA32_EFER.
    let cr3_u64 = unsafe { read_cr3().as_u64() };
    let Ok(cr3) = u32::try_from(cr3_u64) else {
        return Err(SmpBootError::Cr3Above4GiB);
    };
    // SAFETY: CPL 0 read of IA32_EFER.
    let efer_lo = unsafe { rdmsr(MSR_IA32_EFER) as u32 };

    // Copy trampoline code, temporary GDTR, and temporary 5-entry GDT to `0x8000`.
    let code_dst = ptr::with_exposed_provenance_mut::<u8>(TRAMPOLINE_PHYS as usize);
    let gdtr_dst = ptr::with_exposed_provenance_mut::<TrampolineGdtr>(TRAMP_GDTR_PHYS);
    let gdt_dst = ptr::with_exposed_provenance_mut::<[u64; 5]>(TRAMP_GDT_PHYS);
    // SAFETY: Caller guarantees `TRAMPOLINE_PHYS..+4096` is identity-mapped writable RAM.
    unsafe {
        ptr::write_bytes(code_dst, 0, 4096);
        ptr::copy_nonoverlapping(start_ptr, code_dst, tramp_len);
        ptr::write_volatile(
            gdtr_dst,
            TrampolineGdtr {
                limit: (core::mem::size_of::<[u64; 5]>() - 1) as u16,
                base: TRAMP_GDT_PHYS as u32,
            },
        );
        ptr::write_volatile(gdt_dst, TRAMPOLINE_GDT);
    }

    let mut online_count = 0usize;
    for spec in aps {
        let launch_ctx = ApLaunchContext {
            logical_id: spec.logical_id,
            apic_id: spec.apic_id,
            lapic_virt_base,
            per_cpu: spec.per_cpu as *const PerCpuBlock,
            online: AtomicBool::new(false),
            user_entry: ap_main,
        };

        let mb = TrampolineMailbox {
            cr3,
            efer_lo,
            stack_top: spec.stack_top,
            arg_ptr: (&launch_ctx as *const ApLaunchContext) as u64,
            entry_fn: ap_trampoline_entry as *const () as u64,
        };

        let mb_dst = ptr::with_exposed_provenance_mut::<TrampolineMailbox>(TRAMP_MAILBOX_PHYS);
        // SAFETY: `mb_dst` lies inside the reserved 4 KiB trampoline page; sequential
        // bring-up ensures no previous AP reads the mailbox once `online == true`.
        unsafe {
            ptr::write_volatile(mb_dst, mb);
        }
        fence(Ordering::SeqCst);

        // Intel MP Spec: INIT -> 10 ms -> SIPI -> wait -> optional 2nd SIPI.
        // SAFETY: CPL 0 INIT and SIPI delivery to valid ACPI MADT APIC ID.
        unsafe {
            lapic.send_init_ipi(spec.apic_id);
        }
        spin_wait(clock, Duration::from_millis(10));

        // SAFETY: Valid trampoline resides at `TRAMPOLINE_SIPI_PAGE * 4096`.
        unsafe {
            lapic.send_startup_ipi(spec.apic_id, TRAMPOLINE_SIPI_PAGE);
        }

        let wait_for_online = |budget: Duration| -> bool {
            let t0 = clock.now();
            while clock.now().saturating_duration_since(t0) < budget {
                if launch_ctx.online.load(Ordering::Acquire) {
                    return true;
                }
                core::hint::spin_loop();
            }
            launch_ctx.online.load(Ordering::Acquire)
        };

        if !wait_for_online(Duration::from_millis(5)) {
            // Second SIPI per Intel MP Spec.
            // SAFETY: Valid trampoline at `TRAMPOLINE_SIPI_PAGE * 4096`.
            unsafe {
                lapic.send_startup_ipi(spec.apic_id, TRAMPOLINE_SIPI_PAGE);
            }
            if !wait_for_online(Duration::from_millis(500)) {
                return Err(SmpBootError::ApTimeout {
                    apic_id: spec.apic_id,
                });
            }
        }
        online_count += 1;
    }

    Ok(online_count)
}

/// Halts the calling AP permanently with interrupts disabled (helper for AP
/// workers that finish finite test workloads).
#[inline]
pub fn park_ap_forever() -> ! {
    loop {
        // SAFETY: CPL 0 halt loop on an AP.
        unsafe {
            disable_interrupts();
            halt();
        }
    }
}
