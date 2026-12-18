//! Architecture-specific bare-metal interrupt, timer, SMP, and idle-sleep drivers.

#[cfg(target_arch = "aarch64")]
pub mod aarch64_irq;
#[cfg(target_arch = "aarch64")]
pub mod aarch64_smp;
#[cfg(target_arch = "x86_64")]
pub mod x86_64_irq;
#[cfg(target_arch = "x86_64")]
pub mod x86_64_smp;
