//! # `glommio-metal-runtime`
//!
//! Pure-Rust `#![no_std]` + `alloc` bare-metal Glommio runtime (Layer 1)
//! implementing `glommio-core` (`ExecutorBackend`, `ReactorDriver`,
//! `LocalContextSlot`, `ForeignWake`) and optional `actor-core`
//! (`ActorRuntime`) over [`glommio_metal_hal`].
//!
//! ## Safety & Architecture Boundary
//!
//! Algorithmic and runtime orchestration modules (`clock`, `foreign_wake`,
//! `driver`, `irq`, `channel`, `actor`) use `#![forbid(unsafe_code)]`.
//! Hardware-facing `unsafe` is confined to `sync` (`SpinLock`), `backend`
//! (`LocalContextSlot` `%gs:0` / `TPIDR_EL1` binding), `boot` (UEFI/ACPI/W^X
//! SMP bootstrap), and `arch::x86_64_irq` / `arch::x86_64_smp` (64-bit IDT,
//! PIT TSC calibration, AP trampoline, and Local APIC `STI`/`HLT` idle parking).

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

#[cfg(not(any(target_os = "none", target_os = "uefi")))]
extern crate std;

#[cfg(feature = "actor-core")]
pub mod actor;
pub mod arch;
pub mod backend;
#[cfg(target_arch = "x86_64")]
pub mod boot;
#[cfg(target_arch = "aarch64")]
#[path = "boot_aarch64.rs"]
pub mod boot;
pub mod channel;
pub mod clock;
pub mod crash;
pub mod driver;
pub mod foreign_wake;
pub mod irq;
#[cfg(feature = "shardheap")]
pub mod shardheap_hooks;
mod sync;
#[cfg(test)]
mod tests;

#[cfg(feature = "actor-core")]
pub use crate::actor::{
    MetalActorRef, MetalActorRuntime, MetalActorSystem, MetalAmbient, MetalEventBus,
    MetalGroupRouter, MetalPoolRouter, MetalReceptionist, MetalRecipient, MetalShardRegion,
    MetalShardedCore, MetalSleep, MetalSystemRuntime, spawn_local_actor,
};
#[cfg(feature = "shardheap")]
pub use crate::shardheap_hooks::ShardHeapHooks;
pub use crate::{
    backend::{
        MetalBackend, MetalContextSlot, MetalExecutor, MetalExecutorConfig, MetalForeignWake,
        MetalReactor, MetalTimer, WeakMetalBackend, create_task_queue, current_executor_id,
        current_reactor, executor_stats, need_preempt, now, remove_task_queue, sleep, spawn_local,
        spawn_local_into, task_queue_stats, timeout, timer, yield_if_needed, yield_now,
    },
    channel::{
        MetalOneshotReceiver, MetalOneshotSender, MetalReceiver, MetalRecvBatchFuture,
        MetalRecvFuture, MetalSendFuture, MetalSender, MetalTakeCell, RecvError, SendError,
        TryRecvError, TrySendError, metal_channel, metal_oneshot, metal_unbounded_channel,
    },
    clock::{MetalClock, hardware_tick_reader},
    crash::{
        CrashEvent, CrashHook, CrashKind, ExceptionExitHook, StackString,
        aarch64_exception_class_name, clear_crash_hook, clear_exception_exit_hook,
        format_aarch64_esr, format_crash_build_and_backtrace, format_page_fault_flags,
        image_build_info, invoke_crash_hook, maybe_invoke_exception_exit,
        register_image_build_info, serial_ring, set_crash_hook, set_exception_exit_hook,
        x86_exception_name,
    },
    driver::{HardwarePreemptHook, IdleStrategy, MetalReactorDriver, NoHardwarePreempt, SpinIdle},
    foreign_wake::{ForeignWakeInbox, install_ipi_sender},
    irq::{
        DEVICE_IRQ_SLOTS, DEVICE_IRQ_VECTOR_BASE, DeviceIrqWait, IrqWaitOutcome, device_irq_count,
        device_irq_vector, signal_device_irq, total_device_irq_count, wait_for_device_irq,
    },
};

pub use glommio_core;
pub use glommio_metal_hal;
#[cfg(feature = "shardheap")]
pub use glommio_metal_shardheap;
