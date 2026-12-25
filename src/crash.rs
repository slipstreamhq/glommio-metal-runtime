//! Bare-metal crash and CPU exception reporting hooks (`CrashEvent`,
//! `set_crash_hook`, `set_exception_exit_hook`) with zero heap allocation and
//! atomic re-entrancy protection.

use core::{
    fmt, ptr,
    sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering},
};

use glommio_metal_hal::{
    backtrace::BacktraceFrames,
    pe::PeBuildId,
    serial_ring::{DEFAULT_SERIAL_RING_CAPACITY, SerialRingBuffer},
};

/// Global lock-free / non-blocking buffered serial log ring shared across cores.
static BUFFERED_SERIAL_RING: SerialRingBuffer<DEFAULT_SERIAL_RING_CAPACITY> =
    SerialRingBuffer::new();

/// Returns a reference to the global non-blocking serial log ring buffer.
#[inline]
#[must_use]
pub fn serial_ring() -> &'static SerialRingBuffer<DEFAULT_SERIAL_RING_CAPACITY> {
    &BUFFERED_SERIAL_RING
}

static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static BUILD_TIMESTAMP: AtomicU32 = AtomicU32::new(0);
static BUILD_IMAGE_SIZE: AtomicU32 = AtomicU32::new(0);
static BUILD_HEADER_HASH: AtomicU64 = AtomicU64::new(0);
static BUILD_RSDS_LO: AtomicU64 = AtomicU64::new(0);
static BUILD_RSDS_HI: AtomicU64 = AtomicU64::new(0);
static BUILD_RSDS_AGE: AtomicU32 = AtomicU32::new(0);
static BUILD_HAS_RSDS: AtomicBool = AtomicBool::new(false);

/// Records the loaded UEFI PE32+ image base and build fingerprint once during
/// early boot so fatal panics and CPU exceptions include symbolizable relative
/// backtraces and build IDs.
pub fn register_image_build_info(image_base: u64, build_id: PeBuildId) {
    IMAGE_BASE.store(image_base, Ordering::Release);
    BUILD_TIMESTAMP.store(build_id.timestamp, Ordering::Release);
    BUILD_IMAGE_SIZE.store(build_id.size_of_image, Ordering::Release);
    BUILD_HEADER_HASH.store(build_id.header_hash, Ordering::Release);
    if let Some(guid) = build_id.rsds_guid {
        let lo = u64::from_le_bytes([
            guid[0], guid[1], guid[2], guid[3], guid[4], guid[5], guid[6], guid[7],
        ]);
        let hi = u64::from_le_bytes([
            guid[8], guid[9], guid[10], guid[11], guid[12], guid[13], guid[14], guid[15],
        ]);
        BUILD_RSDS_LO.store(lo, Ordering::Release);
        BUILD_RSDS_HI.store(hi, Ordering::Release);
        BUILD_RSDS_AGE.store(build_id.rsds_age, Ordering::Release);
        BUILD_HAS_RSDS.store(true, Ordering::Release);
    } else {
        BUILD_HAS_RSDS.store(false, Ordering::Release);
    }
}

/// Returns the recorded `(image_base, PeBuildId)` registered at boot.
#[must_use]
pub fn image_build_info() -> (u64, PeBuildId) {
    let image_base = IMAGE_BASE.load(Ordering::Acquire);
    let rsds_guid = if BUILD_HAS_RSDS.load(Ordering::Acquire) {
        let lo = BUILD_RSDS_LO.load(Ordering::Acquire).to_le_bytes();
        let hi = BUILD_RSDS_HI.load(Ordering::Acquire).to_le_bytes();
        let mut g = [0u8; 16];
        g[..8].copy_from_slice(&lo);
        g[8..].copy_from_slice(&hi);
        Some(g)
    } else {
        None
    };
    (
        image_base,
        PeBuildId {
            timestamp: BUILD_TIMESTAMP.load(Ordering::Acquire),
            size_of_image: BUILD_IMAGE_SIZE.load(Ordering::Acquire),
            header_hash: BUILD_HEADER_HASH.load(Ordering::Acquire),
            rsds_guid,
            rsds_age: BUILD_RSDS_AGE.load(Ordering::Acquire),
        },
    )
}

/// Formats `image_base`, `build_id`, and frame-pointer `backtrace` into `out`
/// with zero heap allocation.
pub fn format_crash_build_and_backtrace(
    image_base: u64,
    build_id: PeBuildId,
    backtrace: &BacktraceFrames,
    out: &mut impl fmt::Write,
) -> fmt::Result {
    writeln!(
        out,
        "  image_base={image_base:#018x} build_hash={:#018x} ts={:#010x} img_size={:#x}",
        build_id.header_hash, build_id.timestamp, build_id.size_of_image
    )?;
    if let Some(g) = build_id.rsds_guid {
        write!(out, "  rsds_guid=")?;
        for b in g {
            write!(out, "{b:02x}")?;
        }
        writeln!(out, " age={}", build_id.rsds_age)?;
    }
    if !backtrace.as_slice().is_empty() {
        writeln!(out, "  backtrace ({} frames):", backtrace.len)?;
        backtrace.format_relative(image_base, out)?;
    }
    Ok(())
}

/// Category of fatal crash delivered to a registered [`CrashHook`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CrashKind {
    /// Rust panic (`#[panic_handler]`).
    Panic = 1,
    /// Hardware CPU exception (x86_64 IDT vectors `0..=31`).
    CpuException = 2,
}

/// Complete register and fault context captured on a fatal panic or CPU
/// exception with zero heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrashEvent<'a> {
    /// Whether this event originated from a Rust panic or a CPU exception.
    pub kind: CrashKind,
    /// Hardware exception vector (`0..=31`), or `0xFF` for a Rust panic.
    pub vector: u8,
    /// Hardware exception error code (`0` when not applicable).
    pub error_code: u64,
    /// Hardware Local APIC ID of the faulting core.
    pub apic_id: u32,
    /// Faulting instruction pointer (`RIP` on x86_64, `0` for panic).
    pub rip: u64,
    /// Stack pointer at the time of the fault (`RSP` on x86_64, `0` for panic).
    pub rsp: u64,
    /// CPU flags (`RFLAGS` on x86_64, `0` for panic).
    pub rflags: u64,
    /// Page-fault linear address (`CR2` on x86_64, `0` when not applicable).
    pub cr2: u64,
    /// Active page-table root (`CR3` on x86_64, `0` when not applicable).
    pub cr3: u64,
    /// Saved general-purpose registers (`[rax, rbx, rcx, rdx, rsi, rdi, rbp, r8..r15]`).
    pub regs: [u64; 15],
    /// Loaded PE32+ image base address (`0` if unknown).
    pub image_base: u64,
    /// Loaded PE32+ build fingerprint for offline symbolization.
    pub build_id: PeBuildId,
    /// Captured frame-pointer return-address backtrace (zero heap allocation).
    pub backtrace: BacktraceFrames,
    /// Human-readable fault summary or panic message (UTF-8, stack-formatted).
    pub message: &'a str,
}

/// Callback invoked once on fatal panic or CPU exception before halting or exiting.
///
/// Implementations must not allocate heap memory or acquire locks that may be
/// held by the faulting code path (for example, write directly to a dedicated
/// pre-allocated NVMe crash-dump queue).
pub type CrashHook = fn(&CrashEvent<'_>);

/// Optional termination callback invoked after a fatal CPU exception has been
/// logged to COM1 and passed to [`CrashHook`] (for example QEMU `isa-debug-exit`
/// during automated fault-injection tests).
pub type ExceptionExitHook = fn(u32) -> !;

static CRASH_HOOK: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static EXCEPTION_EXIT_HOOK: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static CRASH_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

/// Registers a global zero-allocation callback executed on fatal panics and
/// CPU exceptions before halting.
pub fn set_crash_hook(hook: CrashHook) {
    CRASH_HOOK.store(hook as *mut (), Ordering::Release);
}

/// Clears any registered [`CrashHook`].
pub fn clear_crash_hook() {
    CRASH_HOOK.store(ptr::null_mut(), Ordering::Release);
}

/// Registers an optional exit callback invoked at the end of a fatal CPU
/// exception instead of halting forever (useful for QEMU fault-injection tests).
pub fn set_exception_exit_hook(hook: ExceptionExitHook) {
    EXCEPTION_EXIT_HOOK.store(hook as *mut (), Ordering::Release);
}

/// Clears any registered [`ExceptionExitHook`].
pub fn clear_exception_exit_hook() {
    EXCEPTION_EXIT_HOOK.store(ptr::null_mut(), Ordering::Release);
}

/// Invokes the registered [`CrashHook`] at most once (re-entrancy guarded so a
/// nested fault inside the crash writer never recurses infinitely).
pub fn invoke_crash_hook(event: &CrashEvent<'_>) {
    if CRASH_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        return;
    }
    let raw = CRASH_HOOK.load(Ordering::Acquire);
    if !raw.is_null() {
        // SAFETY: `CRASH_HOOK` is only ever populated by `set_crash_hook` with a valid `CrashHook`.
        let hook: CrashHook = unsafe { core::mem::transmute(raw) };
        hook(event);
    }
}

/// Resets the crash re-entrancy guard (intended for host unit tests only).
#[cfg(test)]
pub(crate) fn reset_crash_guard_for_test() {
    CRASH_IN_PROGRESS.store(false, Ordering::Release);
}

/// Invokes the registered [`ExceptionExitHook`] if one is installed.
pub fn maybe_invoke_exception_exit(exit_code: u32) {
    let raw = EXCEPTION_EXIT_HOOK.load(Ordering::Acquire);
    if !raw.is_null() {
        // SAFETY: `EXCEPTION_EXIT_HOOK` is only populated by `set_exception_exit_hook`.
        let hook: ExceptionExitHook = unsafe { core::mem::transmute(raw) };
        hook(exit_code);
    }
}

/// Returns the standard Intel/AMD mnemonic for an x86_64 exception vector (`0..=31`).
pub const fn x86_exception_name(vector: u8) -> &'static str {
    match vector {
        0 => "#DE Divide Error",
        1 => "#DB Debug",
        2 => "#NMI Non-Maskable Interrupt",
        3 => "#BP Breakpoint",
        4 => "#OF Overflow",
        5 => "#BR BOUND Range Exceeded",
        6 => "#UD Invalid Opcode",
        7 => "#NM Device Not Available",
        8 => "#DF Double Fault",
        9 => "Coprocessor Segment Overrun",
        10 => "#TS Invalid TSS",
        11 => "#NP Segment Not Present",
        12 => "#SS Stack-Segment Fault",
        13 => "#GP General Protection",
        14 => "#PF Page Fault",
        16 => "#MF x87 Floating-Point",
        17 => "#AC Alignment Check",
        18 => "#MC Machine Check",
        19 => "#XM SIMD Floating-Point",
        20 => "#VE Virtualization Exception",
        21 => "#CP Control Protection",
        28 => "#HV Hypervisor Injection",
        29 => "#VC VMM Communication",
        30 => "#SX Security Exception",
        _ => "Reserved CPU Exception",
    }
}

/// Fixed-capacity stack string buffer for zero-allocation panic/exception
/// formatting.
pub struct StackString<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> fmt::Debug for StackString<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("StackString").field(&self.as_str()).finish()
    }
}

impl<const N: usize> Default for StackString<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackString<N> {
    /// Creates an empty fixed-capacity UTF-8 buffer on the stack.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    /// Returns the written UTF-8 prefix.
    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl<const N: usize> fmt::Write for StackString<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let remaining = N.saturating_sub(self.len);
        if remaining == 0 {
            return Ok(());
        }
        let mut take = s.len().min(remaining);
        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

/// Formats x86_64 `#PF` (vector `14`) error-code bits into a human-readable
/// summary (for example `"PRESENT WRITE KERNEL"` for a W^X violation).
pub fn format_page_fault_flags(error_code: u64, out: &mut impl fmt::Write) -> fmt::Result {
    let present = if (error_code & (1 << 0)) != 0 {
        "PRESENT"
    } else {
        "NOT_PRESENT"
    };
    let access = if (error_code & (1 << 4)) != 0 {
        "INSN_FETCH"
    } else if (error_code & (1 << 1)) != 0 {
        "WRITE"
    } else {
        "READ"
    };
    let mode = if (error_code & (1 << 2)) != 0 {
        "USER"
    } else {
        "KERNEL"
    };
    write!(out, "{present} {access} {mode}")?;
    if (error_code & (1 << 3)) != 0 {
        out.write_str(" RSVD")?;
    }
    if (error_code & (1 << 5)) != 0 {
        out.write_str(" PK")?;
    }
    if (error_code & (1 << 6)) != 0 {
        out.write_str(" SS")?;
    }
    Ok(())
}

/// Returns the ARMv8-A architectural name for an `ESR_EL1.EC` Exception Class
/// (`bits 31:26`, `0x00..=0x3F`).
pub const fn aarch64_exception_class_name(ec: u8) -> &'static str {
    match ec {
        0x00 => "Unknown Reason",
        0x01 => "Trapped WFI/WFE",
        0x07 => "FP/SIMD Access Trap",
        0x0E => "Illegal Execution State",
        0x15 => "SVC (AArch64)",
        0x16 => "HVC (AArch64)",
        0x17 => "SMC (AArch64)",
        0x18 => "Trapped MSR/MRS/System",
        0x20 => "Instruction Abort (Lower EL)",
        0x21 => "Instruction Abort (Same EL)",
        0x22 => "PC Alignment Fault",
        0x24 => "Data Abort (Lower EL)",
        0x25 => "Data Abort (Same EL)",
        0x26 => "SP Alignment Fault",
        0x2C => "Trapped Floating-Point",
        0x2F => "SError Interrupt",
        0x30 => "Breakpoint (Lower EL)",
        0x31 => "Breakpoint (Same EL)",
        0x34 => "Watchpoint (Lower EL)",
        0x35 => "Watchpoint (Same EL)",
        0x3C => "BRK Instruction",
        _ => "AArch64 Synchronous Exception",
    }
}

/// Formats an ARMv8 `ESR_EL1` syndrome register into a concise human-readable
/// summary (including `READ`/`WRITE` and Data/Instruction Fault Status Code).
pub fn format_aarch64_esr(esr: u64, out: &mut impl fmt::Write) -> fmt::Result {
    let ec = ((esr >> 26) & 0x3F) as u8;
    let iss = esr & 0x01FF_FFFF;
    write!(out, "EC={ec:#04x} ({})", aarch64_exception_class_name(ec))?;
    if matches!(ec, 0x20 | 0x21 | 0x24 | 0x25) {
        if matches!(ec, 0x24 | 0x25) {
            let rw = if (iss & (1 << 6)) != 0 {
                "WRITE"
            } else {
                "READ"
            };
            write!(out, " {rw}")?;
        }
        let fsc = (iss & 0x3F) as u8;
        let fsc_name = match fsc {
            0x04..=0x07 => "TRANSLATION_FAULT",
            0x08..=0x0B => "ACCESS_FLAG_FAULT",
            0x0C..=0x0F => "PERMISSION_FAULT",
            0x21 => "ALIGNMENT_FAULT",
            _ => "ABORT",
        };
        let level = fsc & 0x3;
        write!(out, " {fsc_name}(L{level}, FSC={fsc:#04x})")?;
    } else {
        write!(out, " ISS={iss:#08x}")?;
    }
    Ok(())
}
