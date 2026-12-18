//! [`glommio_core::reactor::ReactorDriver`] implementation for bare metal.

#![forbid(unsafe_code)]

use alloc::{sync::Arc, vec::Vec};
use core::{
    cell::{Cell, RefCell},
    convert::Infallible,
    fmt,
    task::Waker,
    time::Duration,
};

use glommio_core::{
    reactor::ReactorDriver,
    time::{Clock, MonotonicInstant, NanosInstant},
};

use crate::{
    clock::MetalClock,
    foreign_wake::ForeignWakeInbox,
    irq::{DeviceIrqRegistry, take_pending_device_irqs},
};

/// Strategy executed by [`MetalReactorDriver`] when the core has no runnable
/// tasks and enters idle sleep (`may_sleep == true`).
pub trait IdleStrategy: fmt::Debug + Send + Sync + 'static {
    /// Parks the calling core until either `deadline` is reached, a foreign
    /// wake arrives in `inbox`, or a hardware interrupt fires.
    ///
    /// Called inside the core's Dekker
    /// [`glommio_metal_hal::ipi::IpiWakeNotifier::sleep_unless_woken`] guard
    /// after verifying `!inbox.has_pending()`.
    ///
    /// Returns `true` if the core actually parked or waited.
    fn park(
        &self,
        clock: &MetalClock,
        deadline: Option<NanosInstant>,
        inbox: &ForeignWakeInbox,
    ) -> bool;
}

/// Pure busy-poll idle strategy (`core::hint::spin_loop`) for poll-mode cores
/// and host unit tests without hardware APIC interrupts.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpinIdle;

impl IdleStrategy for SpinIdle {
    fn park(
        &self,
        clock: &MetalClock,
        deadline: Option<NanosInstant>,
        inbox: &ForeignWakeInbox,
    ) -> bool {
        loop {
            if inbox.has_pending() || inbox.has_pending_device_irq() {
                return true;
            }
            if let Some(dl) = deadline
                && clock.now() >= dl
            {
                return true;
            }
            #[cfg(test)]
            std::thread::yield_now();
            #[cfg(not(test))]
            core::hint::spin_loop();
        }
    }
}

/// Optional callback invoked on each slice/pass to query and clear an
/// architecture-level ISR preemption flag (for example `PerCpuBlock::need_preempt()`).
pub trait HardwarePreemptHook: fmt::Debug + Send + Sync + 'static {
    /// Returns `true` if a hardware timer ISR requested preemption on this core.
    fn is_preempt_flagged(&self) -> bool;

    /// Clears the hardware ISR preemption flag at the start of a new reactor pass.
    fn clear_preempt_flag(&self);
}

/// No-op [`HardwarePreemptHook`] relying purely on lazy userspace TSC deadline checks.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoHardwarePreempt;

impl HardwarePreemptHook for NoHardwarePreempt {
    #[inline(always)]
    fn is_preempt_flagged(&self) -> bool {
        false
    }

    #[inline(always)]
    fn clear_preempt_flag(&self) {}
}

/// Bare-metal [`ReactorDriver`] driving [`glommio_core::reactor::CoreReactor`].
///
/// Combines:
/// - Lazy userspace TSC preemption checks (zero hardware timer writes during
///   busy slices).
/// - Optional hardware ISR preemption flags via [`HardwarePreemptHook`].
/// - Cross-core foreign wake draining via [`ForeignWakeInbox`].
/// - Pluggable idle parking via [`IdleStrategy`] (`SpinIdle` or `ApicHltIdle`).
pub struct MetalReactorDriver {
    clock: MetalClock,
    inbox: Arc<ForeignWakeInbox>,
    idle: Arc<dyn IdleStrategy>,
    hw_preempt: Arc<dyn HardwarePreemptHook>,
    waker_scratch: RefCell<Vec<Waker>>,
    irq_waiters: RefCell<DeviceIrqRegistry>,
    /// Currently active slice latency sensitivity (`None` outside a slice).
    slice_latency_sensitive: Cell<Option<bool>>,
    /// Lazy userspace preemption deadline for the current round.
    preempt_deadline: Cell<Option<NanosInstant>>,
    /// Earliest armed latency timer deadline for the current round.
    latency_deadline: Cell<Option<NanosInstant>>,
    /// Latched preemption flag (cleared only inside `wait`, preserving `window_model`).
    preempted: Cell<bool>,
    /// Set when a latency timer was already due during `wait`.
    latency_fired: Cell<bool>,
}

impl fmt::Debug for MetalReactorDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalReactorDriver")
            .field("clock", &self.clock)
            .field("inbox", &self.inbox)
            .field("idle", &self.idle)
            .field("preempted", &self.preempted.get())
            .field("preempt_deadline", &self.preempt_deadline.get())
            .field("latency_deadline", &self.latency_deadline.get())
            .finish_non_exhaustive()
    }
}

impl MetalReactorDriver {
    /// Creates a new [`MetalReactorDriver`].
    pub(crate) fn new(
        clock: MetalClock,
        inbox: Arc<ForeignWakeInbox>,
        idle: Arc<dyn IdleStrategy>,
        hw_preempt: Arc<dyn HardwarePreemptHook>,
    ) -> Self {
        Self {
            clock,
            inbox,
            idle,
            hw_preempt,
            waker_scratch: RefCell::new(Vec::new()),
            irq_waiters: RefCell::new(DeviceIrqRegistry::new()),
            slice_latency_sensitive: Cell::new(None),
            preempt_deadline: Cell::new(None),
            latency_deadline: Cell::new(None),
            preempted: Cell::new(false),
            latency_fired: Cell::new(false),
        }
    }

    /// Returns a reference to this core's [`ForeignWakeInbox`].
    #[inline]
    pub fn inbox(&self) -> &Arc<ForeignWakeInbox> {
        &self.inbox
    }

    /// Updates the current slice's latency-sensitivity state, returning the
    /// previous state for restoration.
    #[inline]
    pub(crate) fn swap_slice_latency_sensitive(&self, next: Option<bool>) -> Option<bool> {
        self.slice_latency_sensitive.replace(next)
    }

    /// Closes the foreign-wake inbox and drops any parked device-IRQ waiters
    /// during executor shutdown (outside all `RefCell` borrows).
    pub(crate) fn close_foreign_wakes(&self) {
        let mut leftover = Vec::new();
        self.irq_waiters.borrow_mut().clear_all(&mut leftover);
        self.inbox.set_watched_irq_mask(0);
        drop(leftover);
        self.inbox.close_and_drain();
    }

    #[inline]
    pub(crate) fn is_irq_slot_empty(&self, slot: u8) -> bool {
        self.irq_waiters.borrow().is_slot_empty(slot)
    }

    pub(crate) fn register_irq_waiter(&self, slot: u8, waker: Waker) -> u64 {
        let (id, mask) = self.irq_waiters.borrow_mut().register(slot, waker);
        self.inbox.set_watched_irq_mask(mask);
        id
    }

    pub(crate) fn refresh_irq_waiter(&self, slot: u8, id: u64, waker: &Waker) -> bool {
        self.irq_waiters.borrow_mut().refresh_waker(slot, id, waker)
    }

    pub(crate) fn cancel_irq_waiter(&self, slot: u8, id: u64) {
        let mask = self.irq_waiters.borrow_mut().cancel(slot, id);
        self.inbox.set_watched_irq_mask(mask);
    }

    fn drain_device_irqs(&self) -> usize {
        let watched = self.irq_waiters.borrow().active_mask();
        let fired = take_pending_device_irqs(watched);
        if fired == 0 {
            return 0;
        }
        let mut scratch = core::mem::take(&mut *self.waker_scratch.borrow_mut());
        let new_mask = self
            .irq_waiters
            .borrow_mut()
            .drain_fired(fired, &mut scratch);
        self.inbox.set_watched_irq_mask(new_mask);

        let woke = scratch.len();
        for waker in scratch.drain(..) {
            waker.wake();
        }
        let mut slot = self.waker_scratch.borrow_mut();
        if scratch.capacity() > slot.capacity() {
            *slot = scratch;
        }
        woke
    }
}

impl ReactorDriver for MetalReactorDriver {
    type Clock = MetalClock;
    type Error = Infallible;

    #[inline(always)]
    fn clock(&self) -> &MetalClock {
        &self.clock
    }

    #[inline(always)]
    fn need_preempt(&self) -> bool {
        if self.preempted.get() {
            return true;
        }
        if self.inbox.has_latency_wake() || self.hw_preempt.is_preempt_flagged() {
            self.preempted.set(true);
            return true;
        }
        let earliest = match (self.preempt_deadline.get(), self.latency_deadline.get()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(deadline) = earliest
            && self.clock.now() >= deadline
        {
            self.preempted.set(true);
            return true;
        }
        false
    }

    #[inline(always)]
    fn current_slice_is_latency_sensitive(&self) -> Option<bool> {
        self.slice_latency_sensitive.get()
    }

    #[inline]
    fn begin_pass(&self) {
        self.latency_fired.set(false);
    }

    #[inline]
    fn process_remote_events(&self) -> usize {
        let mut scratch = core::mem::take(&mut *self.waker_scratch.borrow_mut());
        let mut woke = self.inbox.drain_and_wake(&mut scratch);
        let mut slot = self.waker_scratch.borrow_mut();
        if scratch.capacity() > slot.capacity() {
            *slot = scratch;
        }
        drop(slot);
        woke += self.drain_device_irqs();
        woke
    }

    fn wait(
        &self,
        preempt_timer: impl Fn() -> Option<Duration>,
        next_user_timer: impl FnOnce() -> Option<Duration>,
        latency_timer: Option<(NanosInstant, Duration)>,
        may_sleep: bool,
        _recheck_throttles: bool,
        woke: usize,
    ) -> Result<bool, Infallible> {
        // Clear latched preemption state ONLY inside `wait` (after `CoreReactor::react`
        // has already dispatched due timer wakers and foreign wakes).
        self.preempted.set(false);
        self.hw_preempt.clear_preempt_flag();

        // Record earliest latency timer deadline; if already zero, signal immediate wakeup.
        match latency_timer {
            Some((at, rem)) => {
                self.latency_deadline.set(Some(at));
                if rem.is_zero() {
                    self.latency_fired.set(true);
                    self.preempted.set(true);
                    return Ok(false);
                }
            }
            None => self.latency_deadline.set(None),
        }

        // Arm lazy userspace preemption deadline for the upcoming round.
        let now = self.clock.now();
        let next_preempt = preempt_timer().and_then(|dur| now.checked_add(dur));
        self.preempt_deadline.set(next_preempt);

        // Strictly uphold `ReactorDriver::wait`: never block when `!may_sleep` or `woke > 0`.
        if !may_sleep || woke > 0 {
            return Ok(false);
        }

        // Publish Dekker `should_notify = true` + `SeqCst` fence before checking
        // foreign wakes and invoking `idle.park`.
        let mut parked = false;
        let Ok(_) = self.inbox.sleep_unless_woken::<Infallible>(|| {
            let next_dur = next_user_timer();
            if next_dur == Some(Duration::ZERO) {
                return Ok(());
            }
            let sleep_deadline = next_dur.and_then(|d| self.clock.now().checked_add(d));
            parked = self.idle.park(&self.clock, sleep_deadline, &self.inbox);
            Ok(())
        });
        // Clear any hardware timer ISR flag that just woke us out of `hlt` so the
        // upcoming non-sleeping pass handles due timers cleanly without premature preemption.
        self.hw_preempt.clear_preempt_flag();
        self.preempted.set(false);
        if !parked {
            // If a device IRQ raced in right before `cli; hlt` and caused `park`
            // to return `false`, wake its task immediately without an extra pass.
            let _ = self.drain_device_irqs();
        }
        Ok(parked)
    }

    #[inline]
    fn tighten_preempt_timer(&self, latency: Duration) {
        let now = self.clock.now();
        if let Some(candidate) = now.checked_add(latency) {
            let tighter = match self.preempt_deadline.get() {
                Some(cur) => cur.min(candidate),
                None => candidate,
            };
            self.preempt_deadline.set(Some(tighter));
        }
    }

    #[inline]
    fn hasten_latency_timer(&self, deadline: NanosInstant) {
        let tighter = match self.latency_deadline.get() {
            Some(cur) => cur.min(deadline),
            None => deadline,
        };
        self.latency_deadline.set(Some(tighter));
    }

    #[inline]
    fn latency_timer_fired(&self) -> bool {
        self.latency_fired.replace(false)
    }
}
