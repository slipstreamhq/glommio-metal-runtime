//! Safe, `#![forbid(unsafe_code)]` cross-core async channels and oneshot
//! request/reply primitives backed by [`crate::MetalForeignWake`] and Dekker
//! wake IPIs.
//!
//! Both [`metal_channel`] / [`metal_unbounded_channel`] and [`metal_oneshot`]
//! work identically across bare-metal SMP cores (waking parked cores out of
//! `STI`/`HLT` via wake IPIs) and multi-threaded host unit tests.
//!
//! ## Synchronization & Cancellation Invariants
//!
//! - Every `Waker::wake()` call executes strictly **outside** the internal
//!   spinlock so foreign wake dispatch and IPI delivery never nest locks.
//! - Leftover values and stale wakers dropped on channel close/cancellation are
//!   also dropped strictly **outside** the internal spinlock.
//! - Waker slots use [`Waker::clone_from`] to avoid redundant refcount bumps on
//!   repeated polls from the same task while always tracking task migration.
//! - Bounded sender backpressure wakes all currently waiting senders whenever
//!   capacity frees up or the receiver closes, preventing deadlocks if one
//!   waiting sender future is cancelled before sending.

#![forbid(unsafe_code)]

use alloc::{collections::VecDeque, sync::Arc, vec::Vec};
use core::{
    error::Error,
    fmt,
    future::Future,
    pin::Pin,
    sync::atomic::{AtomicUsize, Ordering},
    task::{Context, Poll, Waker},
};

use crate::sync::SpinLock;

/// Error returned when a [`MetalOneshotReceiver`] is awaited after its
/// [`MetalOneshotSender`] was dropped without delivering a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecvError;

impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("channel closed before a value was delivered")
    }
}

impl Error for RecvError {}

/// Error returned by non-blocking receive operations (`try_recv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryRecvError {
    /// No message is currently buffered, but at least one sender is still alive.
    Empty,
    /// All senders have been dropped and no buffered messages remain.
    Closed,
}

impl fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("channel is empty"),
            Self::Closed => f.write_str("channel is closed"),
        }
    }
}

impl Error for TryRecvError {}

/// Error returned when sending onto a channel whose receiver has closed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SendError<T>(pub T);

impl<T> SendError<T> {
    /// Recovers the unsent value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> fmt::Debug for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SendError").finish_non_exhaustive()
    }
}

impl<T> fmt::Display for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("channel receiver closed")
    }
}

impl<T> Error for SendError<T> {}

/// Error returned by [`MetalSender::try_send`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TrySendError<T> {
    /// The bounded channel has reached its configured capacity.
    Full(T),
    /// The receiving end has been closed or dropped.
    Closed(T),
}

impl<T> TrySendError<T> {
    /// Recovers the unsent value.
    #[inline]
    pub fn into_inner(self) -> T {
        match self {
            Self::Full(v) | Self::Closed(v) => v,
        }
    }

    /// Returns `true` if the send failed because the channel is full.
    #[inline]
    pub const fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }

    /// Returns `true` if the send failed because the receiver closed.
    #[inline]
    pub const fn is_closed(&self) -> bool {
        matches!(self, Self::Closed(_))
    }
}

impl<T> fmt::Debug for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.debug_tuple("TrySendError::Full").finish_non_exhaustive(),
            Self::Closed(_) => f
                .debug_tuple("TrySendError::Closed")
                .finish_non_exhaustive(),
        }
    }
}

impl<T> fmt::Display for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("channel is full"),
            Self::Closed(_) => f.write_str("channel receiver closed"),
        }
    }
}

impl<T> Error for TrySendError<T> {}

// ---------------------------------------------------------------------------
// Cross-core Oneshot (request/reply)
// ---------------------------------------------------------------------------

struct OneshotState<T> {
    value: Option<T>,
    closed: bool,
    waker: Option<Waker>,
}

/// Sending half of a cross-core [`metal_oneshot`] channel.
pub struct MetalOneshotSender<T> {
    state: Arc<SpinLock<OneshotState<T>>>,
    sent: bool,
}

impl<T> fmt::Debug for MetalOneshotSender<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalOneshotSender")
            .field("sent", &self.sent)
            .finish_non_exhaustive()
    }
}

impl<T> MetalOneshotSender<T> {
    /// Delivers `value` to the paired [`MetalOneshotReceiver`], waking the
    /// waiting core via Dekker wake IPI if parked.
    ///
    /// Returns `Err(value)` if the receiver was already dropped.
    pub fn send(mut self, value: T) -> Result<(), T> {
        self.sent = true;
        let (result, waker) = {
            let mut st = self.state.lock();
            if st.closed {
                (Err(value), None)
            } else {
                st.value = Some(value);
                st.closed = true;
                (Ok(()), st.waker.take())
            }
        };
        if let Some(w) = waker {
            w.wake();
        }
        result
    }

    /// Returns `true` if the paired [`MetalOneshotReceiver`] has been dropped.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.state.lock().closed
    }
}

impl<T> Drop for MetalOneshotSender<T> {
    fn drop(&mut self) {
        if self.sent {
            return;
        }
        let waker = {
            let mut st = self.state.lock();
            st.closed = true;
            st.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// Receiving half of a cross-core [`metal_oneshot`] channel.
///
/// Implements [`Future`] resolving to `Ok(T)` when the sender delivers a value
/// or `Err(RecvError)` if the sender drops without sending.
pub struct MetalOneshotReceiver<T> {
    state: Arc<SpinLock<OneshotState<T>>>,
}

impl<T> fmt::Debug for MetalOneshotReceiver<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalOneshotReceiver")
            .finish_non_exhaustive()
    }
}

impl<T> MetalOneshotReceiver<T> {
    /// Attempts to receive the value without waiting.
    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        let mut st = self.state.lock();
        if let Some(val) = st.value.take() {
            st.closed = true;
            Ok(val)
        } else if st.closed {
            Err(TryRecvError::Closed)
        } else {
            Err(TryRecvError::Empty)
        }
    }
}

impl<T> Future for MetalOneshotReceiver<T> {
    type Output = Result<T, RecvError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut st = self.state.lock();
        if let Some(val) = st.value.take() {
            st.closed = true;
            return Poll::Ready(Ok(val));
        }
        if st.closed {
            return Poll::Ready(Err(RecvError));
        }
        match &mut st.waker {
            Some(existing) => existing.clone_from(cx.waker()),
            None => st.waker = Some(cx.waker().clone()),
        }
        Poll::Pending
    }
}

impl<T> Drop for MetalOneshotReceiver<T> {
    fn drop(&mut self) {
        let (leftover_val, leftover_waker) = {
            let mut st = self.state.lock();
            st.closed = true;
            (st.value.take(), st.waker.take())
        };
        drop(leftover_val);
        drop(leftover_waker);
    }
}

/// Creates a single-use cross-core oneshot channel suitable for request/reply
/// fan-out across SMP shards.
pub fn metal_oneshot<T>() -> (MetalOneshotSender<T>, MetalOneshotReceiver<T>) {
    let state = Arc::new(SpinLock::new(OneshotState {
        value: None,
        closed: false,
        waker: None,
    }));
    (
        MetalOneshotSender {
            state: Arc::clone(&state),
            sent: false,
        },
        MetalOneshotReceiver { state },
    )
}

// ---------------------------------------------------------------------------
// Cross-core MPSC Channel (bounded & unbounded, batch-draining)
// ---------------------------------------------------------------------------

struct ChannelState<T> {
    queue: VecDeque<T>,
    tx_closed: bool,
    rx_closed: bool,
    rx_waker: Option<Waker>,
    tx_wakers: VecDeque<Waker>,
}

/// Cacheline-aligned shared channel core avoiding false sharing across per-core
/// shard inboxes.
#[repr(C, align(64))]
struct ChannelInner<T> {
    state: SpinLock<ChannelState<T>>,
    capacity: Option<usize>,
    senders: AtomicUsize,
}

/// Cloneable multi-producer sending half of a cross-core [`metal_channel`] or
/// [`metal_unbounded_channel`].
pub struct MetalSender<T> {
    inner: Arc<ChannelInner<T>>,
}

impl<T> fmt::Debug for MetalSender<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalSender")
            .field("capacity", &self.inner.capacity)
            .field("senders", &self.inner.senders.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl<T> Clone for MetalSender<T> {
    fn clone(&self) -> Self {
        self.inner.senders.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Drop for MetalSender<T> {
    fn drop(&mut self) {
        if self.inner.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            let rx_waker = {
                let mut st = self.inner.state.lock();
                st.tx_closed = true;
                st.rx_waker.take()
            };
            if let Some(w) = rx_waker {
                w.wake();
            }
        }
    }
}

impl<T> MetalSender<T> {
    /// Attempts to enqueue `value` without blocking, waking the receiving core
    /// via Dekker wake IPI if parked.
    pub fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
        let (result, rx_waker) = {
            let mut st = self.inner.state.lock();
            if st.rx_closed {
                (Err(TrySendError::Closed(value)), None)
            } else if let Some(cap) = self.inner.capacity
                && st.queue.len() >= cap
            {
                (Err(TrySendError::Full(value)), None)
            } else {
                st.queue.push_back(value);
                (Ok(()), st.rx_waker.take())
            }
        };
        if let Some(w) = rx_waker {
            w.wake();
        }
        result
    }

    /// Asynchronously sends `value`, waiting for buffer space on bounded
    /// channels if currently full.
    pub fn send(&self, value: T) -> MetalSendFuture<'_, T> {
        MetalSendFuture {
            inner: &self.inner,
            value: Some(value),
        }
    }

    /// Returns `true` if the receiving half has closed or been dropped.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.state.lock().rx_closed
    }

    /// Returns the number of currently buffered messages.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.state.lock().queue.len()
    }

    /// Returns `true` if no messages are currently buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.state.lock().queue.is_empty()
    }
}

/// Future returned by [`MetalSender::send`].
pub struct MetalSendFuture<'a, T> {
    inner: &'a ChannelInner<T>,
    value: Option<T>,
}

impl<T> Unpin for MetalSendFuture<'_, T> {}

impl<T> fmt::Debug for MetalSendFuture<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalSendFuture")
            .field("has_value", &self.value.is_some())
            .finish_non_exhaustive()
    }
}

impl<T> Future for MetalSendFuture<'_, T> {
    type Output = Result<(), SendError<T>>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let (outcome, rx_waker) = {
            let mut st = self.inner.state.lock();
            if st.rx_closed {
                let v = self
                    .value
                    .take()
                    .expect("MetalSendFuture polled after completion");
                (Poll::Ready(Err(SendError(v))), None)
            } else if self.inner.capacity.is_none_or(|cap| st.queue.len() < cap) {
                let v = self
                    .value
                    .take()
                    .expect("MetalSendFuture polled after completion");
                st.queue.push_back(v);
                (Poll::Ready(Ok(())), st.rx_waker.take())
            } else {
                if !st.tx_wakers.iter().any(|w| w.will_wake(cx.waker())) {
                    st.tx_wakers.push_back(cx.waker().clone());
                }
                (Poll::Pending, None)
            }
        };
        if let Some(w) = rx_waker {
            w.wake();
        }
        outcome
    }
}

/// Single-consumer receiving half of a cross-core [`metal_channel`] or
/// [`metal_unbounded_channel`].
pub struct MetalReceiver<T> {
    inner: Arc<ChannelInner<T>>,
}

impl<T> fmt::Debug for MetalReceiver<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalReceiver")
            .field("capacity", &self.inner.capacity)
            .finish_non_exhaustive()
    }
}

impl<T> MetalReceiver<T> {
    /// Attempts to dequeue a single message without waiting.
    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        let (res, tx_wakers) = {
            let mut st = self.inner.state.lock();
            if let Some(item) = st.queue.pop_front() {
                let wakers = if self.inner.capacity.is_some() && !st.tx_wakers.is_empty() {
                    core::mem::take(&mut st.tx_wakers)
                } else {
                    VecDeque::new()
                };
                (Ok(item), wakers)
            } else if st.tx_closed {
                (Err(TryRecvError::Closed), VecDeque::new())
            } else {
                (Err(TryRecvError::Empty), VecDeque::new())
            }
        };
        for w in tx_wakers {
            w.wake();
        }
        res
    }

    /// Asynchronously waits for and receives the next message, returning `None`
    /// once all senders have dropped and all buffered messages have been drained.
    pub fn recv(&mut self) -> MetalRecvFuture<'_, T> {
        MetalRecvFuture { inner: &self.inner }
    }

    /// Asynchronously waits until at least one message arrives (or the channel
    /// closes), then drains **all** currently buffered messages into `out` in a
    /// single lock acquisition.
    ///
    /// Returns the number of messages appended to `out`, or `0` if and only if
    /// all senders have dropped and no buffered messages remain.
    pub fn recv_batch<'a>(&'a mut self, out: &'a mut Vec<T>) -> MetalRecvBatchFuture<'a, T> {
        MetalRecvBatchFuture {
            inner: &self.inner,
            out,
            max_items: usize::MAX,
        }
    }

    /// Like [`Self::recv_batch`], but drains at most `max_items.max(1)` items
    /// per wakeup.
    pub fn recv_batch_max<'a>(
        &'a mut self,
        out: &'a mut Vec<T>,
        max_items: usize,
    ) -> MetalRecvBatchFuture<'a, T> {
        MetalRecvBatchFuture {
            inner: &self.inner,
            out,
            max_items: max_items.max(1),
        }
    }

    /// Prevents new messages from being sent while allowing any already
    /// buffered messages to be drained by subsequent receive calls.
    pub fn close(&mut self) {
        let tx_wakers = {
            let mut st = self.inner.state.lock();
            st.rx_closed = true;
            core::mem::take(&mut st.tx_wakers)
        };
        for w in tx_wakers {
            w.wake();
        }
    }

    /// Returns the number of currently buffered messages.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.state.lock().queue.len()
    }

    /// Returns `true` if no messages are currently buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.state.lock().queue.is_empty()
    }
}

impl<T> Drop for MetalReceiver<T> {
    fn drop(&mut self) {
        let (leftover_items, leftover_rx_waker, tx_wakers) = {
            let mut st = self.inner.state.lock();
            st.rx_closed = true;
            (
                core::mem::take(&mut st.queue),
                st.rx_waker.take(),
                core::mem::take(&mut st.tx_wakers),
            )
        };
        for w in tx_wakers {
            w.wake();
        }
        drop(leftover_rx_waker);
        drop(leftover_items);
    }
}

/// Future returned by [`MetalReceiver::recv`].
pub struct MetalRecvFuture<'a, T> {
    inner: &'a ChannelInner<T>,
}

impl<T> fmt::Debug for MetalRecvFuture<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRecvFuture").finish_non_exhaustive()
    }
}

impl<T> Future for MetalRecvFuture<'_, T> {
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let (outcome, tx_wakers) = {
            let mut st = self.inner.state.lock();
            if let Some(item) = st.queue.pop_front() {
                let wakers = if self.inner.capacity.is_some() && !st.tx_wakers.is_empty() {
                    core::mem::take(&mut st.tx_wakers)
                } else {
                    VecDeque::new()
                };
                (Poll::Ready(Some(item)), wakers)
            } else if st.tx_closed {
                (Poll::Ready(None), VecDeque::new())
            } else {
                match &mut st.rx_waker {
                    Some(existing) => existing.clone_from(cx.waker()),
                    None => st.rx_waker = Some(cx.waker().clone()),
                }
                (Poll::Pending, VecDeque::new())
            }
        };
        for w in tx_wakers {
            w.wake();
        }
        outcome
    }
}

/// Future returned by [`MetalReceiver::recv_batch`] and
/// [`MetalReceiver::recv_batch_max`].
pub struct MetalRecvBatchFuture<'a, T> {
    inner: &'a ChannelInner<T>,
    out: &'a mut Vec<T>,
    max_items: usize,
}

impl<T> Unpin for MetalRecvBatchFuture<'_, T> {}

impl<T> fmt::Debug for MetalRecvBatchFuture<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRecvBatchFuture")
            .field("max_items", &self.max_items)
            .finish_non_exhaustive()
    }
}

impl<T> Future for MetalRecvBatchFuture<'_, T> {
    type Output = usize;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let (outcome, tx_wakers) = {
            let mut st = this.inner.state.lock();
            if !st.queue.is_empty() {
                let count = st.queue.len().min(this.max_items);
                this.out.reserve(count);
                for _ in 0..count {
                    if let Some(item) = st.queue.pop_front() {
                        this.out.push(item);
                    }
                }
                let wakers = if this.inner.capacity.is_some() && !st.tx_wakers.is_empty() {
                    core::mem::take(&mut st.tx_wakers)
                } else {
                    VecDeque::new()
                };
                (Poll::Ready(count), wakers)
            } else if st.tx_closed {
                (Poll::Ready(0), VecDeque::new())
            } else {
                match &mut st.rx_waker {
                    Some(existing) => existing.clone_from(cx.waker()),
                    None => st.rx_waker = Some(cx.waker().clone()),
                }
                (Poll::Pending, VecDeque::new())
            }
        };
        for w in tx_wakers {
            w.wake();
        }
        outcome
    }
}

/// Creates a bounded cross-core MPSC async channel with capacity `capacity.max(1)`.
pub fn metal_channel<T>(capacity: usize) -> (MetalSender<T>, MetalReceiver<T>) {
    let cap = capacity.max(1);
    let inner = Arc::new(ChannelInner {
        state: SpinLock::new(ChannelState {
            queue: VecDeque::with_capacity(cap.min(64)),
            tx_closed: false,
            rx_closed: false,
            rx_waker: None,
            tx_wakers: VecDeque::new(),
        }),
        capacity: Some(cap),
        senders: AtomicUsize::new(1),
    });
    (
        MetalSender {
            inner: Arc::clone(&inner),
        },
        MetalReceiver { inner },
    )
}

/// Creates an unbounded cross-core MPSC async channel optimized for bursty
/// batch draining via [`MetalReceiver::recv_batch`].
pub fn metal_unbounded_channel<T>() -> (MetalSender<T>, MetalReceiver<T>) {
    let inner = Arc::new(ChannelInner {
        state: SpinLock::new(ChannelState {
            queue: VecDeque::new(),
            tx_closed: false,
            rx_closed: false,
            rx_waker: None,
            tx_wakers: VecDeque::new(),
        }),
        capacity: None,
        senders: AtomicUsize::new(1),
    });
    (
        MetalSender {
            inner: Arc::clone(&inner),
        },
        MetalReceiver { inner },
    )
}

/// Thread-safe take-once cell for transferring non-`Clone` per-core resources
/// (such as a [`MetalReceiver`] or per-core NVMe I/O queue) through a shared
/// `Arc<S>` into [`crate::boot::MetalKernel::run_bsp_and_aps`] or
/// [`crate::boot::MetalKernel::run_sharded`].
pub struct MetalTakeCell<T> {
    slot: SpinLock<Option<T>>,
}

impl<T> fmt::Debug for MetalTakeCell<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTakeCell")
            .field("present", &self.slot.lock().is_some())
            .finish()
    }
}

impl<T> MetalTakeCell<T> {
    /// Creates a [`MetalTakeCell`] holding `value`.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            slot: SpinLock::new(Some(value)),
        }
    }

    /// Creates an empty [`MetalTakeCell`].
    #[inline]
    pub const fn empty() -> Self {
        Self {
            slot: SpinLock::new(None),
        }
    }

    /// Takes ownership of the stored value at most once, returning `None` if
    /// already taken.
    #[inline]
    pub fn take(&self) -> Option<T> {
        self.slot.lock().take()
    }

    /// Returns `true` if a value is still present.
    #[inline]
    pub fn is_some(&self) -> bool {
        self.slot.lock().is_some()
    }
}
