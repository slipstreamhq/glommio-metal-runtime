//! Bare-metal `x86_64` interrupt descriptor table (IDT), 8254 PIT TSC
//! calibration, Local APIC timer setup (TSC-deadline and one-shot fallback),
//! and race-free `STI; HLT` idle parking ([`ApicHltIdle`]).
//!
//! All hot interrupt service routines (`TIMER_VECTOR`, `WAKE_IPI_VECTOR`,
//! `SPURIOUS_VECTOR`) are implemented via stable `#[unsafe(naked)]` stubs that
//! save only `rax` and never touch SSE/XMM/x87 state, avoiding FPU corruption
//! and Win64/SysV ABI divergence across `x86_64-unknown-none` and
//! `x86_64-unknown-uefi`.

use core::{
    arch::{asm, naked_asm},
    fmt::Write as _,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};

use glommio_core::time::{Clock, MonotonicInstant, NanosInstant};
use glommio_metal_hal::{
    arch::x86_64::{
        COM1_PORT, Serial16550, calibrate_tsc_from_cpuid, cpuid_initial_apic_id,
        disable_interrupts, enable_interrupts, enable_interrupts_and_halt, halt, has_tsc_deadline,
        inb, outb, rdtsc, read_gs_base, write_gs_base, wrmsr,
    },
    backtrace::capture_stack_backtrace,
    tsc::TscCalibration,
};

use crate::{
    clock::MetalClock,
    crash::{
        CrashEvent, CrashKind, StackString, format_crash_build_and_backtrace,
        format_page_fault_flags, image_build_info, invoke_crash_hook, maybe_invoke_exception_exit,
        x86_exception_name,
    },
    driver::IdleStrategy,
    foreign_wake::ForeignWakeInbox,
};

/// Interrupt vector used for Local APIC timer wakeups.
pub const TIMER_VECTOR: u8 = 0xEF;
/// Interrupt vector used for cross-core Dekker wake IPIs.
pub const WAKE_IPI_VECTOR: u8 = 0xF0;
/// Local APIC spurious interrupt vector (no EOI issued).
pub const SPURIOUS_VECTOR: u8 = 0xFF;
/// First IDT vector reserved for PCIe MSI-X device interrupts (`0x40..=0x7F`).
pub use crate::irq::{DEVICE_IRQ_SLOTS, DEVICE_IRQ_VECTOR_BASE};

/// Intel/AMD `IA32_TSC_DEADLINE` MSR index.
const MSR_IA32_TSC_DEADLINE: u32 = 0x0000_06E0;

/// Local APIC MMIO register offsets.
const LAPIC_REG_EOI: usize = 0x0B0;
const LAPIC_REG_SVR: usize = 0x0F0;
const LAPIC_REG_LVT_TIMER: usize = 0x320;
const LAPIC_REG_TIMER_INIT: usize = 0x380;
const LAPIC_REG_TIMER_CURR: usize = 0x390;
const LAPIC_REG_TIMER_DIV: usize = 0x3E0;

/// 8254 PIT oscillator frequency in Hz.
const PIT_FREQ_HZ: u64 = 1_193_182;

/// Number of Local APIC timer interrupts serviced since [`install_idt`].
static TIMER_IRQ_COUNT: AtomicU64 = AtomicU64::new(0);
/// Number of cross-core wake IPIs serviced since [`install_idt`].
static IPI_IRQ_COUNT: AtomicU64 = AtomicU64::new(0);
/// Virtual base address of the Local APIC MMIO page (for ISR EOI writes).
static LAPIC_VIRT_BASE: AtomicUsize = AtomicUsize::new(0);
/// Whether Local APIC TSC-deadline mode is active (`false` = one-shot fallback).
static USING_TSC_DEADLINE: AtomicBool = AtomicBool::new(false);
/// Calibrated Local APIC timer frequency in Hz (used when `USING_TSC_DEADLINE == false`).
static LAPIC_TIMER_HZ: AtomicU64 = AtomicU64::new(0);

/// Returns the total number of Local APIC timer IRQs handled so far.
#[inline]
pub fn timer_irq_count() -> u64 {
    TIMER_IRQ_COUNT.load(Ordering::Relaxed)
}

/// Returns the total number of cross-core wake IPIs handled so far.
#[inline]
pub fn ipi_irq_count() -> u64 {
    IPI_IRQ_COUNT.load(Ordering::Relaxed)
}

/// Returns whether the Local APIC timer is running in hardware TSC-deadline mode.
#[inline]
pub fn using_tsc_deadline() -> bool {
    USING_TSC_DEADLINE.load(Ordering::Acquire)
}

/// 64-bit IDT gate descriptor (16 bytes).
#[derive(Clone, Copy)]
#[repr(C)]
struct IdtEntry {
    offset_lo: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_hi: u32,
    zero: u32,
}

impl IdtEntry {
    const MISSING: Self = Self {
        offset_lo: 0,
        selector: 0,
        ist: 0,
        type_attr: 0,
        offset_mid: 0,
        offset_hi: 0,
        zero: 0,
    };

    const fn interrupt_gate(handler_addr: u64, code_selector: u16) -> Self {
        Self {
            offset_lo: handler_addr as u16,
            selector: code_selector,
            ist: 0,
            // Present (0x80) | DPL 0 (0x00) | 64-bit Interrupt Gate (0x0E)
            type_attr: 0x8E,
            offset_mid: (handler_addr >> 16) as u16,
            offset_hi: (handler_addr >> 32) as u32,
            zero: 0,
        }
    }
}

/// 64-bit code segment selector in the shared kernel GDT.
pub const KERNEL_CODE_SELECTOR: u16 = 0x08;
/// 64-bit data segment selector in the shared kernel GDT.
pub const KERNEL_DATA_SELECTOR: u16 = 0x10;

/// Minimal permanent 64-bit GDT shared identically by the BSP and every AP:
/// - `0x00`: Null descriptor
/// - `0x08`: 64-bit CPL 0 code (`L=1, P=1, DPL=0, S=1, Type=0xB` Execute/Read/Accessed)
/// - `0x10`: 64-bit CPL 0 data (`P=1, DPL=0, S=1, Type=0x3` Read/Write/Accessed)
///
/// The Accessed bit (bit 40) is pre-set so hardware segment loads never attempt
/// a write into `.rdata` when Ring-0 `CR0.WP` + W^X page tables are active.
#[repr(C, align(16))]
struct KernelGdt {
    entries: [u64; 3],
}

static KERNEL_GDT: KernelGdt = KernelGdt {
    entries: [
        0x0000_0000_0000_0000,
        0x00AF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
    ],
};

/// 10-byte `GDTR` / `IDTR` operand passed to `lgdt` / `lidt`.
#[repr(C, packed)]
struct DescriptorTablePointer {
    limit: u16,
    base: u64,
}

/// Loads the shared 64-bit kernel GDT onto the calling CPU core, reloads `CS = 0x08` and
/// `DS/ES/SS = 0x10`, and preserves `IA32_GS_BASE` across the segment reload.
///
/// Installing one permanent GDT on both the BSP and all APs guarantees every
/// core uses the exact same code selector (`0x08`) referenced by the shared IDT.
///
/// # Safety
///
/// Must execute at CPL 0 with interrupts disabled.
pub unsafe fn load_kernel_gdt() {
    // SAFETY: Caller guarantees CPL 0 with interrupts disabled.
    unsafe {
        let saved_gs_base = read_gs_base();
        let gdtr = DescriptorTablePointer {
            limit: (core::mem::size_of::<KernelGdt>() - 1) as u16,
            base: core::ptr::addr_of!(KERNEL_GDT) as u64,
        };
        asm!(
            "lgdt [{gdtr}]",
            "push {cs}",
            "lea {tmp}, [rip + 2f]",
            "push {tmp}",
            "retfq",
            "2:",
            "mov ds, {ds:x}",
            "mov es, {ds:x}",
            "mov ss, {ds:x}",
            "xor {tmp:e}, {tmp:e}",
            "mov fs, {tmp:x}",
            "mov gs, {tmp:x}",
            gdtr = in(reg) &gdtr,
            cs = const KERNEL_CODE_SELECTOR as u64,
            ds = in(reg) KERNEL_DATA_SELECTOR as u64,
            tmp = out(reg) _,
            options(preserves_flags),
        );
        // Reloading `gs` clears `IA32_GS_BASE`; restore it immediately.
        if saved_gs_base != 0 {
            write_gs_base(saved_gs_base);
        }
    }
}

/// Aligned 256-entry 64-bit IDT shared across cores (immutable after setup).
#[repr(C, align(16))]
struct IdtTable {
    entries: [IdtEntry; 256],
}

static mut IDT: IdtTable = IdtTable {
    entries: [IdtEntry::MISSING; 256],
};

/// Hot Local APIC Timer IRQ stub (`TIMER_VECTOR = 0xEF`).
///
/// Saves only `rax`, increments `TIMER_IRQ_COUNT`, issues Local APIC EOI, and
/// returns via `iretq`. Touches zero SSE/XMM/x87 state.
#[unsafe(naked)]
unsafe extern "C" fn timer_irq_stub() {
    naked_asm!(
        "push rax",
        "lock inc qword ptr [rip + {count}]",
        "mov rax, qword ptr [rip + {lapic}]",
        "test rax, rax",
        "jz 2f",
        "mov dword ptr [rax + {eoi}], 0",
        "2:",
        "pop rax",
        "iretq",
        count = sym TIMER_IRQ_COUNT,
        lapic = sym LAPIC_VIRT_BASE,
        eoi = const LAPIC_REG_EOI,
    );
}

/// Hot cross-core Wake IPI stub (`WAKE_IPI_VECTOR = 0xF0`).
#[unsafe(naked)]
unsafe extern "C" fn ipi_irq_stub() {
    naked_asm!(
        "push rax",
        "lock inc qword ptr [rip + {count}]",
        "mov rax, qword ptr [rip + {lapic}]",
        "test rax, rax",
        "jz 2f",
        "mov dword ptr [rax + {eoi}], 0",
        "2:",
        "pop rax",
        "iretq",
        count = sym IPI_IRQ_COUNT,
        lapic = sym LAPIC_VIRT_BASE,
        eoi = const LAPIC_REG_EOI,
    );
}

/// Spurious interrupt stub (`SPURIOUS_VECTOR = 0xFF`). Per Intel SDM, no EOI is sent.
#[unsafe(naked)]
unsafe extern "C" fn spurious_irq_stub() {
    naked_asm!("iretq");
}

const _: () = assert!(core::mem::size_of::<AtomicU64>() == 8);

/// Generates a zero-FPU, lock-free `#[unsafe(naked)]` MSI-X device IRQ stub for
/// slot `$slot` (`0..64`, IDT vector `DEVICE_IRQ_VECTOR_BASE + $slot`).
///
/// Atomically increments `DEVICE_IRQ_COUNTS[$slot]` before setting bit `$slot`
/// in `DEVICE_IRQ_PENDING` via `lock bts`, issues Local APIC EOI, and returns
/// via `iretq`.
macro_rules! device_irq_stub {
    ($name:ident, $slot:expr) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            naked_asm!(
                "push rax",
                "lea rax, [rip + {counts}]",
                "lock inc qword ptr [rax + {off}]",
                "lock bts qword ptr [rip + {pending}], {slot}",
                "mov rax, qword ptr [rip + {lapic}]",
                "test rax, rax",
                "jz 2f",
                "mov dword ptr [rax + {eoi}], 0",
                "2:",
                "pop rax",
                "iretq",
                counts = sym crate::irq::DEVICE_IRQ_COUNTS,
                pending = sym crate::irq::DEVICE_IRQ_PENDING,
                off = const ($slot * 8),
                slot = const $slot,
                lapic = sym LAPIC_VIRT_BASE,
                eoi = const LAPIC_REG_EOI,
            );
        }
    };
}

macro_rules! define_device_irq_stubs {
    ($($name:ident => $slot:expr),* $(,)?) => {
        $(device_irq_stub!($name, $slot);)*
        const DEVICE_IRQ_STUBS: [unsafe extern "C" fn(); DEVICE_IRQ_SLOTS] = [
            $($name),*
        ];
    };
}

define_device_irq_stubs! {
    device_irq_stub_0 => 0usize,
    device_irq_stub_1 => 1usize,
    device_irq_stub_2 => 2usize,
    device_irq_stub_3 => 3usize,
    device_irq_stub_4 => 4usize,
    device_irq_stub_5 => 5usize,
    device_irq_stub_6 => 6usize,
    device_irq_stub_7 => 7usize,
    device_irq_stub_8 => 8usize,
    device_irq_stub_9 => 9usize,
    device_irq_stub_10 => 10usize,
    device_irq_stub_11 => 11usize,
    device_irq_stub_12 => 12usize,
    device_irq_stub_13 => 13usize,
    device_irq_stub_14 => 14usize,
    device_irq_stub_15 => 15usize,
    device_irq_stub_16 => 16usize,
    device_irq_stub_17 => 17usize,
    device_irq_stub_18 => 18usize,
    device_irq_stub_19 => 19usize,
    device_irq_stub_20 => 20usize,
    device_irq_stub_21 => 21usize,
    device_irq_stub_22 => 22usize,
    device_irq_stub_23 => 23usize,
    device_irq_stub_24 => 24usize,
    device_irq_stub_25 => 25usize,
    device_irq_stub_26 => 26usize,
    device_irq_stub_27 => 27usize,
    device_irq_stub_28 => 28usize,
    device_irq_stub_29 => 29usize,
    device_irq_stub_30 => 30usize,
    device_irq_stub_31 => 31usize,
    device_irq_stub_32 => 32usize,
    device_irq_stub_33 => 33usize,
    device_irq_stub_34 => 34usize,
    device_irq_stub_35 => 35usize,
    device_irq_stub_36 => 36usize,
    device_irq_stub_37 => 37usize,
    device_irq_stub_38 => 38usize,
    device_irq_stub_39 => 39usize,
    device_irq_stub_40 => 40usize,
    device_irq_stub_41 => 41usize,
    device_irq_stub_42 => 42usize,
    device_irq_stub_43 => 43usize,
    device_irq_stub_44 => 44usize,
    device_irq_stub_45 => 45usize,
    device_irq_stub_46 => 46usize,
    device_irq_stub_47 => 47usize,
    device_irq_stub_48 => 48usize,
    device_irq_stub_49 => 49usize,
    device_irq_stub_50 => 50usize,
    device_irq_stub_51 => 51usize,
    device_irq_stub_52 => 52usize,
    device_irq_stub_53 => 53usize,
    device_irq_stub_54 => 54usize,
    device_irq_stub_55 => 55usize,
    device_irq_stub_56 => 56usize,
    device_irq_stub_57 => 57usize,
    device_irq_stub_58 => 58usize,
    device_irq_stub_59 => 59usize,
    device_irq_stub_60 => 60usize,
    device_irq_stub_61 => 61usize,
    device_irq_stub_62 => 62usize,
    device_irq_stub_63 => 63usize,
}

#[repr(C)]
struct RawExceptionFrame {
    rax: u64,
    rbx: u64,
    rcx: u64,
    rdx: u64,
    rsi: u64,
    rdi: u64,
    rbp: u64,
    r8: u64,
    r9: u64,
    r10: u64,
    r11: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    vector: u64,
    error_code: u64,
    rip: u64,
    cs: u64,
    rflags: u64,
    rsp: u64,
    ss: u64,
}

#[unsafe(naked)]
unsafe extern "C" fn exception_common_stub() {
    naked_asm!(
        "push r15",
        "push r14",
        "push r13",
        "push r12",
        "push r11",
        "push r10",
        "push r9",
        "push r8",
        "push rbp",
        "push rdi",
        "push rsi",
        "push rdx",
        "push rcx",
        "push rbx",
        "push rax",
        "mov rdi, rsp",
        "and rsp, -16",
        "call {handler}",
        handler = sym fatal_exception_handler,
    );
}

macro_rules! exception_stub_no_err {
    ($name:ident, $vec:expr) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            naked_asm!(
                "push 0",
                "push {vec}",
                "jmp {common}",
                vec = const $vec,
                common = sym exception_common_stub,
            );
        }
    };
}

macro_rules! exception_stub_with_err {
    ($name:ident, $vec:expr) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            naked_asm!(
                "push {vec}",
                "jmp {common}",
                vec = const $vec,
                common = sym exception_common_stub,
            );
        }
    };
}

exception_stub_no_err!(exc_stub_0, 0u64);
exception_stub_no_err!(exc_stub_1, 1u64);
exception_stub_no_err!(exc_stub_2, 2u64);
exception_stub_no_err!(exc_stub_3, 3u64);
exception_stub_no_err!(exc_stub_4, 4u64);
exception_stub_no_err!(exc_stub_5, 5u64);
exception_stub_no_err!(exc_stub_6, 6u64);
exception_stub_no_err!(exc_stub_7, 7u64);
exception_stub_with_err!(exc_stub_8, 8u64);
exception_stub_no_err!(exc_stub_9, 9u64);
exception_stub_with_err!(exc_stub_10, 10u64);
exception_stub_with_err!(exc_stub_11, 11u64);
exception_stub_with_err!(exc_stub_12, 12u64);
exception_stub_with_err!(exc_stub_13, 13u64);
exception_stub_with_err!(exc_stub_14, 14u64);
exception_stub_no_err!(exc_stub_15, 15u64);
exception_stub_no_err!(exc_stub_16, 16u64);
exception_stub_with_err!(exc_stub_17, 17u64);
exception_stub_no_err!(exc_stub_18, 18u64);
exception_stub_no_err!(exc_stub_19, 19u64);
exception_stub_no_err!(exc_stub_20, 20u64);
exception_stub_with_err!(exc_stub_21, 21u64);
exception_stub_no_err!(exc_stub_22, 22u64);
exception_stub_no_err!(exc_stub_23, 23u64);
exception_stub_no_err!(exc_stub_24, 24u64);
exception_stub_no_err!(exc_stub_25, 25u64);
exception_stub_no_err!(exc_stub_26, 26u64);
exception_stub_no_err!(exc_stub_27, 27u64);
exception_stub_no_err!(exc_stub_28, 28u64);
exception_stub_with_err!(exc_stub_29, 29u64);
exception_stub_with_err!(exc_stub_30, 30u64);
exception_stub_no_err!(exc_stub_31, 31u64);

const EXCEPTION_STUBS: [unsafe extern "C" fn(); 32] = [
    exc_stub_0,
    exc_stub_1,
    exc_stub_2,
    exc_stub_3,
    exc_stub_4,
    exc_stub_5,
    exc_stub_6,
    exc_stub_7,
    exc_stub_8,
    exc_stub_9,
    exc_stub_10,
    exc_stub_11,
    exc_stub_12,
    exc_stub_13,
    exc_stub_14,
    exc_stub_15,
    exc_stub_16,
    exc_stub_17,
    exc_stub_18,
    exc_stub_19,
    exc_stub_20,
    exc_stub_21,
    exc_stub_22,
    exc_stub_23,
    exc_stub_24,
    exc_stub_25,
    exc_stub_26,
    exc_stub_27,
    exc_stub_28,
    exc_stub_29,
    exc_stub_30,
    exc_stub_31,
];

extern "sysv64" fn fatal_exception_handler(frame: &RawExceptionFrame) -> ! {
    // SAFETY: CPL 0 fatal exception handler reading control registers.
    let (cr2, cr3) = unsafe {
        disable_interrupts();
        let cr2: u64;
        let cr3: u64;
        asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        (cr2, cr3)
    };
    let vector = frame.vector as u8;
    let name = x86_exception_name(vector);
    let apic_id = cpuid_initial_apic_id();

    let mut summary = StackString::<256>::new();
    let _ = write!(
        summary,
        "{name} (vec={vector}, err={:#x}, rip={:#018x}, cr2={:#018x}, apic={apic_id})",
        frame.error_code, frame.rip, cr2
    );
    if vector == 14 {
        let _ = summary.write_str(" [");
        let _ = format_page_fault_flags(frame.error_code, &mut summary);
        let _ = summary.write_str("]");
    }

    let mut serial = Serial16550::new(COM1_PORT);
    let _ = writeln!(
        serial,
        "\n[glommio-metal-runtime] FATAL CPU EXCEPTION: {}",
        summary.as_str()
    );
    let _ = writeln!(
        serial,
        "  RIP={:#018x} RSP={:#018x} RFLAGS={:#018x} CS={:#06x} SS={:#06x}",
        frame.rip, frame.rsp, frame.rflags, frame.cs, frame.ss
    );
    let _ = writeln!(
        serial,
        "  CR2={:#018x} CR3={:#018x} APIC={apic_id}",
        cr2, cr3
    );
    let _ = writeln!(
        serial,
        "  RAX={:#018x} RBX={:#018x} RCX={:#018x} RDX={:#018x}",
        frame.rax, frame.rbx, frame.rcx, frame.rdx
    );
    let _ = writeln!(
        serial,
        "  RSI={:#018x} RDI={:#018x} RBP={:#018x} R8 ={:#018x}",
        frame.rsi, frame.rdi, frame.rbp, frame.r8
    );
    let _ = writeln!(
        serial,
        "  R9 ={:#018x} R10={:#018x} R11={:#018x} R12={:#018x}",
        frame.r9, frame.r10, frame.r11, frame.r12
    );
    let _ = writeln!(
        serial,
        "  R13={:#018x} R14={:#018x} R15={:#018x}",
        frame.r13, frame.r14, frame.r15
    );

    let (image_base, build_id) = image_build_info();
    // SAFETY: Stack region `[frame.rsp, frame.rsp + 64 KiB)` is bounded and
    // `capture_stack_backtrace` validates alignment + strict upward progression.
    let backtrace =
        unsafe { capture_stack_backtrace(frame.rbp, frame.rsp, frame.rsp.saturating_add(64 * 1024)) };
    let _ = format_crash_build_and_backtrace(image_base, build_id, &backtrace, &mut serial);

    let event = CrashEvent {
        kind: CrashKind::CpuException,
        vector,
        error_code: frame.error_code,
        apic_id,
        rip: frame.rip,
        rsp: frame.rsp,
        rflags: frame.rflags,
        cr2,
        cr3,
        regs: [
            frame.rax, frame.rbx, frame.rcx, frame.rdx, frame.rsi, frame.rdi, frame.rbp, frame.r8,
            frame.r9, frame.r10, frame.r11, frame.r12, frame.r13, frame.r14, frame.r15,
        ],
        image_base,
        build_id,
        backtrace,
        message: summary.as_str(),
    };
    invoke_crash_hook(&event);
    maybe_invoke_exception_exit(0x11);

    loop {
        // SAFETY: Fatal CPL 0 halt loop.
        unsafe {
            disable_interrupts();
            halt();
        }
    }
}

/// Loads the shared 64-bit kernel GDT, populates the shared 64-bit IDT targeting
/// [`KERNEL_CODE_SELECTOR`] (`0x08`) across all 32 CPU exception vectors
/// (`0..=31`), APIC timer/IPI/spurious vectors, and 64 MSI-X device IRQ vectors
/// (`0x40..=0x7F`), and loads it via `lidt`.
///
/// # Safety
///
/// Must be called once during early CPL 0 single-threaded BSP startup (with
/// interrupts disabled) before enabling interrupts or initializing APs.
pub unsafe fn install_idt() {
    let cs = KERNEL_CODE_SELECTOR;
    // SAFETY: Caller guarantees single-threaded BSP setup before `sti`.
    unsafe {
        load_kernel_gdt();
        let idt = &mut *core::ptr::addr_of_mut!(IDT);
        for (vec, stub) in EXCEPTION_STUBS.iter().enumerate() {
            idt.entries[vec] = IdtEntry::interrupt_gate(*stub as *const () as u64, cs);
        }
        idt.entries[TIMER_VECTOR as usize] =
            IdtEntry::interrupt_gate(timer_irq_stub as *const () as u64, cs);
        idt.entries[WAKE_IPI_VECTOR as usize] =
            IdtEntry::interrupt_gate(ipi_irq_stub as *const () as u64, cs);
        idt.entries[SPURIOUS_VECTOR as usize] =
            IdtEntry::interrupt_gate(spurious_irq_stub as *const () as u64, cs);
        for (slot, stub) in DEVICE_IRQ_STUBS.iter().enumerate() {
            let vec = usize::from(DEVICE_IRQ_VECTOR_BASE) + slot;
            idt.entries[vec] = IdtEntry::interrupt_gate(*stub as *const () as u64, cs);
        }
        load_idt_on_current_core();
    }
}

/// Loads the already-populated shared 64-bit IDT onto the calling CPU core
/// (for Application Processor bring-up).
///
/// # Safety
///
/// [`install_idt`] must have already completed on the BSP and execution must be
/// at CPL 0.
pub unsafe fn load_idt_on_current_core() {
    let idtr = DescriptorTablePointer {
        limit: (core::mem::size_of::<IdtTable>() - 1) as u16,
        base: core::ptr::addr_of!(IDT) as u64,
    };
    // SAFETY: `IDT` is `'static`, 16-byte aligned, and populated with valid 64-bit gates.
    unsafe {
        asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack, preserves_flags));
    }
}

/// Masks all legacy 8259 PIC IRQs so only Local APIC interrupts can fire.
///
/// # Safety
///
/// Must execute at CPL 0 on x86_64 hardware with standard PIC I/O ports `0x21`/`0xA1`.
pub unsafe fn mask_legacy_pic() {
    // SAFETY: Standard PC/AT 8259A IMR ports.
    unsafe {
        outb(0xA1, 0xFF);
        outb(0x21, 0xFF);
    }
}

/// Runs a 10 ms reference window against 8254 PIT Channel 2 (ports `0x61`,
/// `0x43`, `0x42`) and invokes `measure(start_window)` / `end_window`.
///
/// # Safety
///
/// Must execute at CPL 0 with interrupts disabled so the window is not stretched.
unsafe fn wait_pit_ch2_ticks(pit_ticks: u16) {
    // SAFETY: Standard PC/AT 8254 PIT Channel 2 ports.
    unsafe {
        // Disable speaker data (bit 1) and gate 2 (bit 0).
        let ctrl = inb(0x61) & !0x03;
        outb(0x61, ctrl);
        // Channel 2, lobyte/hibyte, mode 0 (interrupt on terminal count), binary.
        outb(0x43, 0xB0);
        outb(0x42, (pit_ticks & 0xFF) as u8);
        outb(0x42, (pit_ticks >> 8) as u8);
        // Enable gate 2 to start countdown.
        outb(0x61, ctrl | 0x01);
        // Wait for OUT2 (bit 5) to latch high.
        while (inb(0x61) & 0x20) == 0 {
            core::hint::spin_loop();
        }
        // Turn gate 2 back off.
        outb(0x61, ctrl);
    }
}

/// Calibrates the x86_64 TSC frequency, preferring instant `CPUID 0x15`/`0x16`
/// and falling back to a 10 ms 8254 PIT Channel 2 measurement when CPUID leaves
/// are absent (such as on KVM/QEMU guests).
///
/// # Safety
///
/// Must execute at CPL 0 (interrupts should be disabled during the 10 ms PIT
/// fallback window for clean accuracy).
pub unsafe fn calibrate_tsc() -> Option<TscCalibration> {
    if let Some(cal) = calibrate_tsc_from_cpuid() {
        return Some(cal);
    }
    // 11,932 PIT ticks ~= 10.000 ms (fits well inside 16-bit PIT counter).
    const SAMPLE_TICKS: u16 = 11_932;
    let ref_nanos = (SAMPLE_TICKS as u64) * 1_000_000_000 / PIT_FREQ_HZ;
    // SAFETY: CPL 0 serialized TSC read + PIT Ch2 gate wait.
    let delta_tsc = unsafe {
        asm!("lfence", options(nomem, nostack, preserves_flags));
        let t0 = rdtsc();
        wait_pit_ch2_ticks(SAMPLE_TICKS);
        asm!("lfence", options(nomem, nostack, preserves_flags));
        let t1 = rdtsc();
        t1.wrapping_sub(t0)
    };
    TscCalibration::from_reference_sample(delta_tsc, ref_nanos)
}

#[inline]
unsafe fn lapic_write(base: usize, offset: usize, val: u32) {
    let ptr = core::ptr::with_exposed_provenance_mut::<u32>(base + offset);
    // SAFETY: Caller guarantees `base` is the mapped Local APIC MMIO page.
    unsafe { core::ptr::write_volatile(ptr, val) };
}

#[inline]
unsafe fn lapic_read(base: usize, offset: usize) -> u32 {
    let ptr = core::ptr::with_exposed_provenance::<u32>(base + offset);
    // SAFETY: Caller guarantees `base` is the mapped Local APIC MMIO page.
    unsafe { core::ptr::read_volatile(ptr) }
}

/// Initializes the Local APIC software-enable (`SVR`), masks legacy 8259 PIC,
/// and configures the Local APIC timer on the current core (preferring
/// `IA32_TSC_DEADLINE` mode when advertised by `CPUID`, otherwise calibrating
/// one-shot LAPIC bus ticks against PIT Channel 2).
///
/// # Safety
///
/// - Must execute at CPL 0 with `lapic_virt_base` pointing to the uncacheable
///   4 KiB Local APIC MMIO page (e.g. `0xFEE0_0000` under identity mapping).
/// - [`install_idt`] must have been called before enabling interrupts.
pub unsafe fn init_local_apic_timer(lapic_virt_base: usize) {
    LAPIC_VIRT_BASE.store(lapic_virt_base, Ordering::Release);
    // SAFETY: Caller guarantees CPL 0 and valid Local APIC MMIO mapping.
    unsafe {
        mask_legacy_pic();
        // Software-enable Local APIC (bit 8) with SPURIOUS_VECTOR (0xFF).
        lapic_write(
            lapic_virt_base,
            LAPIC_REG_SVR,
            0x100 | u32::from(SPURIOUS_VECTOR),
        );

        if has_tsc_deadline() {
            // LVT Timer: mode = 0b10 (TSC-deadline, bits 18:17), unmasked, TIMER_VECTOR.
            lapic_write(
                lapic_virt_base,
                LAPIC_REG_LVT_TIMER,
                (0b10 << 17) | u32::from(TIMER_VECTOR),
            );
            // Intel SDM Vol. 3A 10.5.4.1: serialize LVT write before IA32_TSC_DEADLINE WRMSR.
            asm!("mfence", options(nostack, preserves_flags));
            wrmsr(MSR_IA32_TSC_DEADLINE, 0);
            USING_TSC_DEADLINE.store(true, Ordering::Release);
        } else {
            // Calibrate LAPIC one-shot timer (divide by 16) over 10 ms via PIT Ch2.
            lapic_write(lapic_virt_base, LAPIC_REG_TIMER_DIV, 0x3);
            // Masked one-shot mode while measuring.
            lapic_write(
                lapic_virt_base,
                LAPIC_REG_LVT_TIMER,
                (1 << 16) | u32::from(TIMER_VECTOR),
            );
            lapic_write(lapic_virt_base, LAPIC_REG_TIMER_INIT, u32::MAX);
            const SAMPLE_TICKS: u16 = 11_932;
            wait_pit_ch2_ticks(SAMPLE_TICKS);
            let remaining = lapic_read(lapic_virt_base, LAPIC_REG_TIMER_CURR);
            lapic_write(lapic_virt_base, LAPIC_REG_TIMER_INIT, 0);
            let elapsed = u32::MAX.wrapping_sub(remaining) as u64;
            let hz = elapsed.saturating_mul(PIT_FREQ_HZ) / (SAMPLE_TICKS as u64);
            LAPIC_TIMER_HZ.store(hz.max(1), Ordering::Release);
            // Unmasked one-shot mode with TIMER_VECTOR.
            lapic_write(
                lapic_virt_base,
                LAPIC_REG_LVT_TIMER,
                u32::from(TIMER_VECTOR),
            );
            USING_TSC_DEADLINE.store(false, Ordering::Release);
        }
    }
}

/// Enables the Local APIC and configures the Local APIC timer on an Application
/// Processor (AP), reusing the timer mode and calibration established by the
/// BSP in [`init_local_apic_timer`].
///
/// # Safety
///
/// Must execute at CPL 0 on an AP after the BSP has completed [`install_idt`]
/// and [`init_local_apic_timer`].
pub unsafe fn init_local_apic_on_ap(lapic_virt_base: usize) {
    // SAFETY: Caller guarantees CPL 0 and valid mapped Local APIC MMIO page.
    unsafe {
        lapic_write(
            lapic_virt_base,
            LAPIC_REG_SVR,
            0x100 | u32::from(SPURIOUS_VECTOR),
        );
        if USING_TSC_DEADLINE.load(Ordering::Acquire) {
            lapic_write(
                lapic_virt_base,
                LAPIC_REG_LVT_TIMER,
                (0b10 << 17) | u32::from(TIMER_VECTOR),
            );
            asm!("mfence", options(nostack, preserves_flags));
            wrmsr(MSR_IA32_TSC_DEADLINE, 0);
        } else {
            lapic_write(lapic_virt_base, LAPIC_REG_TIMER_DIV, 0x3);
            lapic_write(lapic_virt_base, LAPIC_REG_TIMER_INIT, 0);
            lapic_write(
                lapic_virt_base,
                LAPIC_REG_LVT_TIMER,
                u32::from(TIMER_VECTOR),
            );
        }
    }
}

/// Arms the Local APIC hardware timer to fire after `duration`.
///
/// # Safety
///
/// [`init_local_apic_timer`] must have already initialized the Local APIC on
/// this core, and execution must be at CPL 0.
#[inline]
pub unsafe fn arm_apic_timer(clock: &MetalClock, duration: Duration) {
    if USING_TSC_DEADLINE.load(Ordering::Acquire) {
        let target = clock.hardware_deadline_after(duration).max(1);
        // SAFETY: `IA32_TSC_DEADLINE` is armed in TSC-deadline mode at CPL 0.
        unsafe { wrmsr(MSR_IA32_TSC_DEADLINE, target) };
    } else {
        let base = LAPIC_VIRT_BASE.load(Ordering::Acquire);
        let hz = LAPIC_TIMER_HZ.load(Ordering::Acquire);
        if base != 0 && hz != 0 {
            let nanos = u128::from(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
            let ticks =
                ((nanos * u128::from(hz)) / 1_000_000_000).clamp(1, u128::from(u32::MAX)) as u32;
            // SAFETY: Valid Local APIC MMIO base at CPL 0.
            unsafe { lapic_write(base, LAPIC_REG_TIMER_INIT, ticks) };
        }
    }
}

/// Disarms any pending Local APIC hardware timer on this core.
///
/// # Safety
///
/// [`init_local_apic_timer`] must have initialized the Local APIC on this core.
#[inline]
pub unsafe fn disarm_apic_timer() {
    if USING_TSC_DEADLINE.load(Ordering::Acquire) {
        // SAFETY: Writing 0 to `IA32_TSC_DEADLINE` disarms the hardware deadline.
        unsafe { wrmsr(MSR_IA32_TSC_DEADLINE, 0) };
    } else {
        let base = LAPIC_VIRT_BASE.load(Ordering::Acquire);
        if base != 0 {
            // SAFETY: Writing 0 to Initial Count stops the one-shot APIC timer.
            unsafe { lapic_write(base, LAPIC_REG_TIMER_INIT, 0) };
        }
    }
}

/// Hardware interrupt-driven idle strategy executing race-free `CLI -> check ->
/// arm APIC timer -> STI; HLT` on bare-metal `x86_64`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ApicHltIdle;

impl ApicHltIdle {
    /// Creates an [`ApicHltIdle`] strategy.
    ///
    /// # Safety
    ///
    /// [`install_idt`] and [`init_local_apic_timer`] must have been called at
    /// CPL 0 before an executor using [`ApicHltIdle`] parks.
    #[inline]
    pub const unsafe fn new() -> Self {
        Self
    }
}

impl IdleStrategy for ApicHltIdle {
    fn park(
        &self,
        clock: &MetalClock,
        deadline: Option<NanosInstant>,
        inbox: &ForeignWakeInbox,
    ) -> bool {
        // SAFETY: Constructed via `ApicHltIdle::new()`, guaranteeing CPL 0,
        // valid IDT, and initialized Local APIC timer.
        unsafe {
            disable_interrupts();
            if inbox.has_pending() || inbox.has_pending_device_irq() {
                enable_interrupts();
                return false;
            }
            if let Some(dl) = deadline {
                let now = clock.now();
                if now >= dl {
                    enable_interrupts();
                    return false;
                }
                let rem = dl.saturating_duration_since(now);
                arm_apic_timer(clock, rem);
            }
            // Atomically re-enable interrupts and halt: x86 guarantees the
            // interrupt shadow of `sti` covers `hlt`, closing the lost-IRQ race.
            enable_interrupts_and_halt();
            disarm_apic_timer();
        }
        true
    }
}
