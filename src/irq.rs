//! Lock-free bare-metal device IRQ notification slots and async waiters.
//!
//! Architecture interrupt stubs (for example `x86_64` MSI-X vectors
//! `0x40..=0x4F`) atomically increment per-slot interrupt counters and set the
//! corresponding pending bit without acquiring any locks, allocating memory,
//! or touching FPU/SSE state.
//!
//! Each core's [`MetalReactorDriver`](crate::driver::MetalReactorDriver)
//! maintains a local registry of waiting tasks and publishes its
//! watched slot bitmask into [`ForeignWakeInbox`](crate::foreign_wake::ForeignWakeInbox),
//! allowing both [`SpinIdle`](crate::driver::SpinIdle) and bare-metal
//! `CLI -> check -> STI; HLT` (`ApicHltIdle`) to wake race-free in microseconds
//! when a PCIe MSI-X interrupt arrives.

#![forbid(unsafe_code)]

use alloc::{rc::Rc, vec::Vec};
use core::{
    future::Future,
    pin::Pin,
    sync::atomic::{AtomicU64, Ordering},
    task::{Context, Poll, Waker},
};

use crate::backend::{MetalReactor, current_reactor};

/// Base x86_64 IDT interrupt vector reserved for PCIe MSI-X device interrupts.
///
/// Vectors `0x40..=0x4F` map 1:1 onto device IRQ slots `0..16`.
pub const DEVICE_IRQ_VECTOR_BASE: u8 = 0x40;

/// Number of lock-free device IRQ slots (`0..16`, vectors `0x40..=0x4F`).
pub const DEVICE_IRQ_SLOTS: usize = 16;

/// Bitmask of device IRQ slots that have fired and not yet been drained.
///
/// Written by hardware ISR stubs (`lock or`) or [`signal_device_irq`], and
/// cleared per-core only for slots currently watched by that core.
pub(crate) static DEVICE_IRQ_PENDING: AtomicU64 = AtomicU64::new(0);

/// Monotonic per-slot hardware interrupt counters (incremented before
/// [`DEVICE_IRQ_PENDING`] is set, providing a race-free generation counter).
pub(crate) static DEVICE_IRQ_COUNTS: [AtomicU64; DEVICE_IRQ_SLOTS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Converts a device IRQ slot index (`0..16`) into its x86_64 IDT vector
/// (`0x40..=0x4F`), returning `None` if `slot >= DEVICE_IRQ_SLOTS`.
#[inline]
pub const fn device_irq_vector(slot: u8) -> Option<u8> {
    if (slot as usize) < DEVICE_IRQ_SLOTS {
        Some(DEVICE_IRQ_VECTOR_BASE + slot)
    } else {
        None
    }
}

/// Signals device IRQ `slot` from software or a platform interrupt handler.
///
/// Increments the slot's monotonic counter before setting its pending bit,
/// matching the exact ordering of the bare-metal x86_64 naked ISR stubs.
/// Out-of-range slots are ignored.
#[inline]
pub fn signal_device_irq(slot: u8) {
    let idx = usize::from(slot);
    if idx < DEVICE_IRQ_SLOTS {
        DEVICE_IRQ_COUNTS[idx].fetch_add(1, Ordering::SeqCst);
        DEVICE_IRQ_PENDING.fetch_or(1u64 << slot, Ordering::SeqCst);
    }
}

/// Returns the total number of interrupts delivered to device IRQ `slot`.
#[inline]
pub fn device_irq_count(slot: u8) -> u64 {
    let idx = usize::from(slot);
    if idx < DEVICE_IRQ_SLOTS {
        DEVICE_IRQ_COUNTS[idx].load(Ordering::Acquire)
    } else {
        0
    }
}

/// Returns the sum of hardware interrupts delivered across all device IRQ slots.
#[inline]
pub fn total_device_irq_count() -> u64 {
    let mut sum = 0u64;
    for c in &DEVICE_IRQ_COUNTS {
        sum = sum.saturating_add(c.load(Ordering::Relaxed));
    }
    sum
}

/// Clears a single pending device IRQ bit when transitioning an empty slot to armed.
#[inline]
pub(crate) fn clear_pending_slot(slot: u8) {
    if usize::from(slot) < DEVICE_IRQ_SLOTS {
        DEVICE_IRQ_PENDING.fetch_and(!(1u64 << slot), Ordering::AcqRel);
    }
}

/// Returns `true` if any bit in `mask` is currently pending in [`DEVICE_IRQ_PENDING`].
#[inline(always)]
pub(crate) fn has_pending_device_irqs(mask: u64) -> bool {
    mask != 0 && (DEVICE_IRQ_PENDING.load(Ordering::Acquire) & mask) != 0
}

/// Atomically claims and clears all pending bits intersecting `mask`.
///
/// Uses a fast-path `Acquire` load when no bit in `mask` is set to avoid
/// cross-core cacheline invalidations on idle cores.
#[inline]
pub(crate) fn take_pending_device_irqs(mask: u64) -> u64 {
    if mask == 0 {
        return 0;
    }
    if (DEVICE_IRQ_PENDING.load(Ordering::Acquire) & mask) == 0 {
        return 0;
    }
    DEVICE_IRQ_PENDING.fetch_and(!mask, Ordering::AcqRel) & mask
}

/// Per-core local registry of tasks currently parked on device IRQ slots.
#[derive(Debug)]
pub(crate) struct DeviceIrqRegistry {
    next_id: u64,
    slots: [Vec<(u64, Waker)>; DEVICE_IRQ_SLOTS],
    active_mask: u64,
}

impl Default for DeviceIrqRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceIrqRegistry {
    pub(crate) const fn new() -> Self {
        Self {
            next_id: 1,
            slots: [const { Vec::new() }; DEVICE_IRQ_SLOTS],
            active_mask: 0,
        }
    }

    #[inline]
    pub(crate) fn is_slot_empty(&self, slot: u8) -> bool {
        self.slots.get(usize::from(slot)).is_none_or(Vec::is_empty)
    }

    #[inline]
    pub(crate) fn active_mask(&self) -> u64 {
        self.active_mask
    }

    pub(crate) fn register(&mut self, slot: u8, waker: Waker) -> (u64, u64) {
        let idx = usize::from(slot);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.slots[idx].push((id, waker));
        self.active_mask |= 1u64 << slot;
        (id, self.active_mask)
    }

    /// Updates the stored waker for `(slot, id)` if still registered, returning
    /// `true` if still waiting or `false` if an IRQ already fired and consumed it.
    pub(crate) fn refresh_waker(&mut self, slot: u8, id: u64, waker: &Waker) -> bool {
        let Some(entries) = self.slots.get_mut(usize::from(slot)) else {
            return false;
        };
        for (entry_id, entry_waker) in entries.iter_mut() {
            if *entry_id == id {
                if !entry_waker.will_wake(waker) {
                    entry_waker.clone_from(waker);
                }
                return true;
            }
        }
        false
    }

    /// Removes waiter `(slot, id)` on cancellation/drop and returns the updated
    /// active watch bitmask.
    pub(crate) fn cancel(&mut self, slot: u8, id: u64) -> u64 {
        let idx = usize::from(slot);
        if let Some(entries) = self.slots.get_mut(idx) {
            if let Some(pos) = entries.iter().position(|(eid, _)| *eid == id) {
                entries.swap_remove(pos);
            }
            if entries.is_empty() {
                self.active_mask &= !(1u64 << slot);
            }
        }
        self.active_mask
    }

    /// Moves all wakers registered on slots in `fired_mask` into `out_wakers`
    /// and returns the updated active watch bitmask.
    pub(crate) fn drain_fired(&mut self, mut fired_mask: u64, out_wakers: &mut Vec<Waker>) -> u64 {
        while fired_mask != 0 {
            let slot = fired_mask.trailing_zeros() as usize;
            fired_mask &= fired_mask - 1;
            if slot < DEVICE_IRQ_SLOTS {
                for (_, waker) in self.slots[slot].drain(..) {
                    out_wakers.push(waker);
                }
                self.active_mask &= !(1u64 << slot);
            }
        }
        self.active_mask
    }

    /// Drains all remaining waiters on executor shutdown so wakers can be
    /// dropped outside any `RefCell` borrow.
    pub(crate) fn clear_all(&mut self, out_wakers: &mut Vec<Waker>) {
        for slot in &mut self.slots {
            for (_, waker) in slot.drain(..) {
                out_wakers.push(waker);
            }
        }
        self.active_mask = 0;
    }
}

/// Outcome returned by [`wait_for_device_irq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrqWaitOutcome {
    /// The caller's `arm_and_check` closure reported device work was already
    /// pending after arming interrupts, so no parking occurred.
    Ready,
    /// A hardware interrupt (or [`signal_device_irq`]) arrived on the watched slot.
    Irq,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitState {
    Unarmed,
    Armed { waiter_id: u64, start_gen: u64 },
    Done,
}

/// Future returned by [`wait_for_device_irq`] that parks until either
/// `arm_and_check` returns `true` or an interrupt arrives on `slot`.
#[derive(Debug)]
pub struct DeviceIrqWait<F> {
    reactor: Rc<MetalReactor>,
    slot: u8,
    arm_and_check: F,
    state: WaitState,
}

impl<F: FnMut() -> bool + Unpin> Future for DeviceIrqWait<F> {
    type Output = IrqWaitOutcome;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if usize::from(this.slot) >= DEVICE_IRQ_SLOTS {
            this.state = WaitState::Done;
            return Poll::Ready(IrqWaitOutcome::Ready);
        }

        let driver = this.reactor.driver();
        match this.state {
            WaitState::Done => Poll::Ready(IrqWaitOutcome::Irq),
            WaitState::Unarmed => {
                // 1. Snapshot monotonic IRQ counter before clearing any stale bit.
                let start_gen = device_irq_count(this.slot);
                // 2. Only clear a leftover pending bit if no sibling waiter is
                //    already listening on this slot.
                if driver.is_irq_slot_empty(this.slot) {
                    clear_pending_slot(this.slot);
                }
                // 3. Arm device interrupts and re-check the device's DMA ring.
                if (this.arm_and_check)() {
                    this.state = WaitState::Done;
                    return Poll::Ready(IrqWaitOutcome::Ready);
                }
                // 4. Register our waker and publish the watch bit to IdleStrategy.
                let waiter_id = driver.register_irq_waiter(this.slot, cx.waker().clone());
                // 5. Re-check generation counter: catches any IRQ that fired
                //    between step 1 and step 4 (even if step 2 cleared its bit).
                if device_irq_count(this.slot) != start_gen {
                    driver.cancel_irq_waiter(this.slot, waiter_id);
                    this.state = WaitState::Done;
                    return Poll::Ready(IrqWaitOutcome::Irq);
                }
                this.state = WaitState::Armed {
                    waiter_id,
                    start_gen,
                };
                Poll::Pending
            }
            WaitState::Armed {
                waiter_id,
                start_gen,
            } => {
                if !driver.refresh_irq_waiter(this.slot, waiter_id, cx.waker()) {
                    this.state = WaitState::Done;
                    return Poll::Ready(IrqWaitOutcome::Irq);
                }
                if device_irq_count(this.slot) != start_gen {
                    driver.cancel_irq_waiter(this.slot, waiter_id);
                    this.state = WaitState::Done;
                    return Poll::Ready(IrqWaitOutcome::Irq);
                }
                if (this.arm_and_check)() {
                    driver.cancel_irq_waiter(this.slot, waiter_id);
                    this.state = WaitState::Done;
                    return Poll::Ready(IrqWaitOutcome::Ready);
                }
                Poll::Pending
            }
        }
    }
}

impl<F> Drop for DeviceIrqWait<F> {
    fn drop(&mut self) {
        if let WaitState::Armed { waiter_id, .. } = self.state {
            self.reactor
                .driver()
                .cancel_irq_waiter(self.slot, waiter_id);
        }
    }
}

/// Waits asynchronously until either `arm_and_check()` returns `true` or a
/// hardware interrupt fires on device IRQ `slot` (`0..16`, x86_64 vectors
/// `0x40..=0x4F`).
///
/// The `arm_and_check` closure should enable the device's interrupt delivery
/// (for example clearing VirtIO `VRING_AVAIL_F_NO_INTERRUPT` or unmasking an
/// ENA CQ interrupt) and then check whether the device ring already has pending
/// completions.
///
/// Combine with [`timeout`](crate::timeout) to sleep race-free in `STI; HLT`
/// until either a packet/completion IRQ arrives or the next timer deadline hits.
///
/// # Panics
///
/// Panics if called outside [`MetalExecutor::run`](crate::MetalExecutor::run).
#[inline]
pub fn wait_for_device_irq<F>(slot: u8, arm_and_check: F) -> DeviceIrqWait<F>
where
    F: FnMut() -> bool + Unpin,
{
    DeviceIrqWait {
        reactor: current_reactor(),
        slot,
        arm_and_check,
        state: WaitState::Unarmed,
    }
}
