//! Architecture-specific bare-metal interrupt, timer, and idle-sleep drivers.

#[cfg(target_arch = "x86_64")]
pub mod x86_64_irq;
