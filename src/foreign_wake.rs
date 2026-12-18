//! Cross-core foreign wake registry and Dekker IPI wakeup inbox.
//!
//! Upholds all four [`glommio_core::task::ForeignWake`] safety invariants:
//!
//! 1. `current_executor_id()` delegates to `CoreContext::<MetalBackend>::current_id()`,
//!    backed strictly by core-local storage (`%gs:0` / `TPIDR_EL1` on bare metal,
//!    `thread_local!` on host).
//! 2. `queue_foreign_wake()` checks `open == true` under the target inbox lock
//!    before invoking `make_waker()` at most once.
//! 3. `close_and_drain()` removes the executor from the registry and marks
//!    `open = false` **before** dropping any queued wakers outside all locks, so
//!    re-entrant waker drops can never recurse into `queue_foreign_wake()`.
//! 4. `current_executor_id()` performs a pure slot load with zero reentrancy.

#![forbid(unsafe_code)]

use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use core::{
    fmt,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    task::Waker,
};

use glommio_metal_hal::ipi::{IpiSender, IpiWakeNotifier};

use crate::{irq::has_pending_device_irqs, sync::SpinLock};

/// Optional global IPI sender used by foreign wakes to interrupt parked cores.
static GLOBAL_IPI_SENDER: SpinLock<Option<Arc<dyn IpiSender + Send + Sync>>> = SpinLock::new(None);

/// Active executor foreign-wake inboxes keyed by `glommio_core::executor::ExecutorId`.
static INBOX_REGISTRY: SpinLock<BTreeMap<usize, Arc<ForeignWakeInbox>>> =
    SpinLock::new(BTreeMap::new());

/// Installs the platform [`IpiSender`] (for example `LocalApicIpiSender`) used
/// by [`ForeignWakeInbox`] to interrupt sleeping target cores when cross-core
/// wakes arrive.
pub fn install_ipi_sender(sender: Arc<dyn IpiSender + Send + Sync>) {
    *GLOBAL_IPI_SENDER.lock() = Some(sender);
}

/// Clears the global [`IpiSender`] (primarily for host tests).
#[cfg(test)]
pub(crate) fn clear_ipi_sender() {
    *GLOBAL_IPI_SENDER.lock() = None;
}

/// Zero-sized [`IpiSender`] forwarding to the globally registered IPI transport.
#[derive(Clone, Copy, Debug, Default)]
struct GlobalIpiDispatcher;

impl IpiSender for GlobalIpiDispatcher {
    fn send_wake_ipi(&self, target_apic_id: u32) {
        let sender = GLOBAL_IPI_SENDER.lock().clone();
        if let Some(sender) = sender {
            sender.send_wake_ipi(target_apic_id);
        }
    }
}

struct InboxState {
    open: bool,
    wakers: Vec<Waker>,
}

/// Per-executor cross-core wake queue coupled with a Dekker [`IpiWakeNotifier`].
pub struct ForeignWakeInbox {
    executor_id: usize,
    has_pending: AtomicBool,
    latency_wake: AtomicBool,
    watched_irq_mask: AtomicU64,
    notifier: IpiWakeNotifier<GlobalIpiDispatcher>,
    state: SpinLock<InboxState>,
}

impl fmt::Debug for ForeignWakeInbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForeignWakeInbox")
            .field("executor_id", &self.executor_id)
            .field("target_apic_id", &self.notifier.target_apic_id())
            .field("has_pending", &self.has_pending.load(Ordering::Relaxed))
            .field("latency_wake", &self.latency_wake.load(Ordering::Relaxed))
            .field(
                "watched_irq_mask",
                &self.watched_irq_mask.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl ForeignWakeInbox {
    /// Creates and registers a new foreign-wake inbox for `executor_id` on
    /// hardware core `target_apic_id`.
    pub(crate) fn register(executor_id: usize, target_apic_id: u32) -> Arc<Self> {
        let inbox = Arc::new(Self {
            executor_id,
            has_pending: AtomicBool::new(false),
            latency_wake: AtomicBool::new(false),
            watched_irq_mask: AtomicU64::new(0),
            notifier: IpiWakeNotifier::new(target_apic_id, GlobalIpiDispatcher),
            state: SpinLock::new(InboxState {
                open: true,
                wakers: Vec::new(),
            }),
        });
        INBOX_REGISTRY
            .lock()
            .insert(executor_id, Arc::clone(&inbox));
        inbox
    }

    /// Returns this inbox's owning executor ID.
    #[inline]
    pub fn executor_id(&self) -> usize {
        self.executor_id
    }

    /// Returns the target hardware APIC/core ID for wake IPIs.
    #[inline]
    pub fn target_apic_id(&self) -> u32 {
        self.notifier.target_apic_id()
    }

    /// Fast-path Dekker check: returns `true` if foreign wakers are queued.
    #[inline(always)]
    pub fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Returns `true` if a latency-sensitive foreign wake arrived since the
    /// last drain.
    #[inline(always)]
    pub fn has_latency_wake(&self) -> bool {
        self.latency_wake.load(Ordering::Acquire)
    }

    /// Updates the bitmask of device IRQ slots currently watched by this core.
    #[inline]
    pub(crate) fn set_watched_irq_mask(&self, mask: u64) {
        self.watched_irq_mask.store(mask, Ordering::SeqCst);
    }

    /// Returns the bitmask of device IRQ slots currently watched by this core.
    #[inline(always)]
    pub fn watched_irq_mask(&self) -> u64 {
        self.watched_irq_mask.load(Ordering::Acquire)
    }

    /// Returns `true` if any hardware device IRQ watched by this core is pending.
    #[inline(always)]
    pub fn has_pending_device_irq(&self) -> bool {
        has_pending_device_irqs(self.watched_irq_mask.load(Ordering::Acquire))
    }

    /// Executes the Dekker `sleep_unless_woken` handshake: sets
    /// `should_notify = true`, issues a `SeqCst` fence, checks `has_pending()`
    /// and `has_pending_device_irq()`, and invokes `halt` only if no wake or
    /// device IRQ arrived beforehand.
    #[inline]
    pub fn sleep_unless_woken<E>(&self, halt: impl FnOnce() -> Result<(), E>) -> Result<bool, E> {
        let mut parked = false;
        let _ = self.notifier.sleep_unless_woken(
            || {
                usize::from(
                    self.has_pending.load(Ordering::Acquire) || self.has_pending_device_irq(),
                )
            },
            || {
                parked = true;
                halt()
            },
        )?;
        Ok(parked)
    }

    /// Enqueues a foreign wake produced by `make_waker` if the inbox is open,
    /// firing an IPI if the owning core is parked.
    pub(crate) fn enqueue(&self, latency_matters: bool, make_waker: impl FnOnce() -> Waker) {
        let pushed = {
            let mut st = self.state.lock();
            if !st.open {
                false
            } else {
                let waker = make_waker();
                st.wakers.push(waker);
                // Publish `has_pending` with `Release` before `notifier.notify`'s
                // `SeqCst` fence, pairing symmetrically with `sleep_unless_woken`.
                self.has_pending.store(true, Ordering::Release);
                if latency_matters {
                    self.latency_wake.store(true, Ordering::Release);
                }
                true
            }
        };
        if pushed {
            self.notifier.notify(false);
        }
    }

    /// Drains all queued foreign wakers and invokes them, returning how many
    /// wakers were dispatched.
    pub(crate) fn drain_and_wake(&self, scratch: &mut Vec<Waker>) -> usize {
        if !self.has_pending.load(Ordering::Acquire) {
            return 0;
        }
        {
            let mut st = self.state.lock();
            scratch.append(&mut st.wakers);
            self.has_pending.store(false, Ordering::Release);
            self.latency_wake.store(false, Ordering::Release);
        }
        let woke = scratch.len();
        for waker in scratch.drain(..) {
            waker.wake();
        }
        woke
    }

    /// Unregisters this inbox, rejects all future `queue_foreign_wake` calls,
    /// and drops any remaining wakers outside all locks.
    pub(crate) fn close_and_drain(&self) {
        INBOX_REGISTRY.lock().remove(&self.executor_id);
        let leftover = {
            let mut st = self.state.lock();
            st.open = false;
            self.has_pending.store(false, Ordering::Release);
            self.latency_wake.store(false, Ordering::Release);
            self.watched_irq_mask.store(0, Ordering::Release);
            core::mem::take(&mut st.wakers)
        };
        self.notifier.wake_up();
        drop(leftover);
    }
}

/// Dispatches a foreign wake to `executor_id` if that executor is still active.
pub(crate) fn dispatch_foreign_wake(
    executor_id: usize,
    latency_matters: bool,
    make_waker: impl FnOnce() -> Waker,
) {
    let inbox = INBOX_REGISTRY.lock().get(&executor_id).cloned();
    if let Some(inbox) = inbox {
        inbox.enqueue(latency_matters, make_waker);
    }
}
