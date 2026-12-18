//! Architecture-specific bare-metal interrupt, timer, SMP, and idle-sleep drivers.

#[cfg(target_arch = "x86_64")]
pub mod x86_64_irq;
#[cfg(target_arch = "x86_64")]
pub mod x86_64_smp;
