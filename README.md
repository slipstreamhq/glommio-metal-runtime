# `glommio-metal-runtime`

Pure-Rust `#![no_std]` + `alloc` bare-metal Glommio runtime (Layer 1) implementing `glommio-core` (`ExecutorBackend`, `ReactorDriver`, `LocalContextSlot`, `ForeignWake`) and optional `actor-core` (`ActorRuntime`) over `glommio-metal-hal`.

## Components

- **`clock`** (`#![forbid(unsafe_code)]`): `MetalClock` adapting `glommio_metal_hal::tsc::TscCalibration` to `glommio_core::time::Clock` (`NanosInstant`) with overflow-safe ceiling tick conversion for hardware deadlines.
- **`foreign_wake`** (`#![forbid(unsafe_code)]`): Cross-core `ForeignWakeInbox` registry coupled to `glommio_metal_hal::ipi::IpiWakeNotifier` (C++20/RC11 Dekker protocol) and `MetalForeignWake`.
- **`driver`** (`#![forbid(unsafe_code)]`): `MetalReactorDriver` implementing `glommio_core::reactor::ReactorDriver` with lazy userspace TSC preemption checks, `Latency::Matters` preemption tightening, foreign wake draining, and pluggable `IdleStrategy` (`SpinIdle` or hardware `ApicHltIdle`).
- **`backend`**: `MetalContextSlot` (`%gs:0` / `TPIDR_EL1` on bare metal, `thread_local!` on host), `MetalBackend`, `MetalExecutor`, and async helpers (`spawn_local`, `sleep`, `timeout`, `yield_if_needed`, `create_task_queue`).
- **`actor`** (`#![forbid(unsafe_code)]`, feature `actor-core`): Zero-sized `MetalActorRuntime` implementing `actor_core::ActorRuntime`.
- **`arch::x86_64_irq`**: Shared permanent 64-bit GDT (`load_kernel_gdt`), 64-bit IDT with stable `#[unsafe(naked)]` XMM-safe IRQ stubs (`TIMER_VECTOR`, `WAKE_IPI_VECTOR`, `SPURIOUS_VECTOR`, CPU fault diagnostics), 8254 PIT Channel 2 TSC calibration fallback, Local APIC TSC-deadline and one-shot timer setup (BSP and AP), and race-free `CLI -> check -> arm timer -> STI; HLT` (`ApicHltIdle`).
- **`arch::x86_64_smp`**: 16-bit -> 32-bit -> 64-bit AP startup trampoline (`TRAMPOLINE_PHYS = 0x8000`) and Intel MP Spec `INIT -> SIPI -> SIPI` multi-core bring-up (`boot_aps`), binding per-core `PerCpuBlock`s (`IA32_GS_BASE`), shared GDT/IDT, and Local APIC timers across all CPUs.

## Verification

```bash
# Host unit, preemption, Dekker IPI, and actor-core tests
cargo test

# Bare-metal target checks
cargo check --no-default-features
cargo check --target x86_64-unknown-none
cargo check --target x86_64-unknown-uefi
cargo check --target aarch64-unknown-none

# Live QEMU + OVMF bare-metal boot (glommio-core + actor-core + shardheap + APIC TSC-deadline IRQs)
./scripts/run-qemu-smoke.sh

# Lints and docs
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## License

Dual-licensed under Apache-2.0 OR MIT.
