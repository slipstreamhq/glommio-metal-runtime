//! Monotonic hardware clock bridging [`glommio_metal_hal::tsc::TscCalibration`]
//! to [`glommio_core::time::Clock`] and [`glommio_core::time::NanosInstant`].

#![forbid(unsafe_code)]

use core::time::Duration;

use glommio_core::time::{Clock, NanosInstant};
use glommio_metal_hal::tsc::TscCalibration;

/// Monotonic bare-metal clock backed by a calibrated hardware counter
/// (`RDTSC` on `x86_64`, `CNTVCT_EL0` on `aarch64`, or a caller-provided
/// tick reader for deterministic host tests).
///
/// All clones read the exact same underlying monotonic tick source anchored at
/// the same `boot_ticks`, satisfying [`glommio_core::reactor::ReactorDriver::Clock`].
#[derive(Clone, Copy, Debug)]
pub struct MetalClock {
    calibration: TscCalibration,
    boot_ticks: u64,
    read_ticks: fn() -> u64,
}

impl MetalClock {
    /// Creates a [`MetalClock`] from a calibrated tick source anchored at
    /// `boot_ticks`.
    #[inline]
    pub const fn new(
        calibration: TscCalibration,
        boot_ticks: u64,
        read_ticks: fn() -> u64,
    ) -> Self {
        Self {
            calibration,
            boot_ticks,
            read_ticks,
        }
    }

    /// Creates a [`MetalClock`] anchored at the current hardware counter
    /// reading (`RDTSC` on `x86_64`, `CNTVCT_EL0` on `aarch64`).
    #[inline]
    pub fn from_hardware(calibration: TscCalibration) -> Self {
        let reader = hardware_tick_reader();
        let boot_ticks = reader();
        Self::new(calibration, boot_ticks, reader)
    }

    /// Returns the underlying [`TscCalibration`].
    #[inline]
    pub const fn calibration(&self) -> TscCalibration {
        self.calibration
    }

    /// Returns the raw hardware counter reading at clock anchor time.
    #[inline]
    pub const fn boot_ticks(&self) -> u64 {
        self.boot_ticks
    }

    /// Reads the raw hardware counter ticks right now.
    #[inline(always)]
    pub fn raw_ticks(&self) -> u64 {
        (self.read_ticks)()
    }

    /// Converts a [`Duration`] into raw counter ticks (rounding up to at least
    /// 1 tick for any non-zero duration so hardware deadlines never fire early).
    #[inline]
    pub fn duration_to_ticks_ceil(&self, duration: Duration) -> u64 {
        if duration.is_zero() {
            return 0;
        }
        self.calibration
            .duration_to_ticks(duration)
            .unwrap_or(u64::MAX)
            .max(1)
    }

    /// Computes a raw hardware deadline `duration` ahead of now (for
    /// `IA32_TSC_DEADLINE` programming).
    #[inline]
    pub fn hardware_deadline_after(&self, duration: Duration) -> u64 {
        self.raw_ticks()
            .wrapping_add(self.duration_to_ticks_ceil(duration))
    }
}

impl Clock for MetalClock {
    type Instant = NanosInstant;

    #[inline(always)]
    fn now(&self) -> NanosInstant {
        let delta = (self.read_ticks)().wrapping_sub(self.boot_ticks);
        NanosInstant::from_nanos(self.calibration.ticks_to_nanos(delta))
    }
}

/// Default hardware counter reader for the active CPU architecture.
#[inline]
pub fn hardware_tick_reader() -> fn() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        glommio_metal_hal::arch::x86_64::rdtsc
    }
    #[cfg(target_arch = "aarch64")]
    {
        glommio_metal_hal::arch::aarch64::cntvct_el0
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fn zero_ticks() -> u64 {
            0
        }
        zero_ticks
    }
}
