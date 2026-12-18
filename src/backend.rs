//! [`glommio_core::executor::ExecutorBackend`], [`LocalContextSlot`],
//! [`ForeignWake`], and high-level [`MetalExecutor`] facade.

use alloc::{
    rc::{Rc, Weak},
    string::String,
    sync::Arc,
};
use core::{
    convert::Infallible,
    fmt,
    future::{Future, poll_fn},
    task::{Poll, Waker},
    time::Duration,
};

use glommio_core::{
    Shares,
    error::{QueueErrorKind, TimedOut},
    executor::{
        CoreContext, CoreExecutor, ExecutorBackend, ExecutorId, ExecutorStats, Latency,
        LocalContextSlot, Task, TaskQueueHandle, TaskQueueStats, WeakExecutorBackend,
    },
    reactor::CoreReactor,
    task::{DefaultHooks, ForeignWake},
    time::{Clock, NanosInstant},
    timer::Timer,
};

use crate::{
    clock::MetalClock,
    driver::{HardwarePreemptHook, IdleStrategy, MetalReactorDriver, NoHardwarePreempt, SpinIdle},
    foreign_wake::{ForeignWakeInbox, dispatch_foreign_wake},
};

/// Type alias for the bare-metal [`CoreReactor`].
pub type MetalReactor = CoreReactor<MetalReactorDriver>;

/// Type alias for a bare-metal [`Timer`].
pub type MetalTimer = Timer<MetalReactor>;

/// Core-local slot storing `*const CoreContext<MetalBackend>`.
///
/// - On bare-metal `x86_64` (`target_os = "none" | "uefi"`), stored in
///   `PerCpuBlock::executor_context` and accessed via single-instruction `%gs:0`.
/// - On bare-metal `aarch64` (`target_os = "none" | "uefi"`), stored in
///   `PerCpuBlock::executor_context` via `TPIDR_EL1`.
/// - On host targets (Linux/macOS unit tests), backed by a dedicated
///   `std::thread_local!` `Cell`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalContextSlot;

#[cfg(not(any(target_os = "none", target_os = "uefi")))]
mod slot_imp {
    use core::cell::Cell;
    use core::ptr;
    use glommio_core::executor::CoreContext;

    use super::MetalBackend;

    std::thread_local! {
        static HOST_SLOT: Cell<*const CoreContext<MetalBackend>> = const { Cell::new(ptr::null()) };
    }

    #[inline(always)]
    pub(super) fn current_ptr() -> *const CoreContext<MetalBackend> {
        HOST_SLOT.with(Cell::get)
    }

    #[inline(always)]
    pub(super) fn swap_current_ptr(
        next: *const CoreContext<MetalBackend>,
    ) -> *const CoreContext<MetalBackend> {
        HOST_SLOT.with(|c| c.replace(next))
    }
}

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "uefi")))]
mod slot_imp {
    use core::ptr;
    use glommio_core::executor::CoreContext;
    use glommio_metal_hal::per_cpu::PerCpuBlock;

    use super::MetalBackend;

    #[inline(always)]
    fn per_cpu() -> *const PerCpuBlock {
        // SAFETY: Bare-metal kernels install a bound `PerCpuBlock` in
        // `IA32_GS_BASE` before starting `MetalExecutor`.
        let addr = unsafe { glommio_metal_hal::arch::x86_64::read_per_cpu_self_ptr() };
        ptr::with_exposed_provenance(addr)
    }

    #[inline(always)]
    pub(super) fn current_ptr() -> *const CoreContext<MetalBackend> {
        let block = per_cpu();
        if block.is_null() {
            return ptr::null();
        }
        // SAFETY: `IA32_GS_BASE` points to this core's pinned `PerCpuBlock`.
        let raw = unsafe { (*block).executor_context() };
        ptr::with_exposed_provenance(raw)
    }

    #[inline(always)]
    pub(super) fn swap_current_ptr(
        next: *const CoreContext<MetalBackend>,
    ) -> *const CoreContext<MetalBackend> {
        let block = per_cpu();
        debug_assert!(
            !block.is_null(),
            "PerCpuBlock must be installed in IA32_GS_BASE before running MetalExecutor"
        );
        if block.is_null() {
            return ptr::null();
        }
        // SAFETY: `IA32_GS_BASE` points to this core's pinned `PerCpuBlock`, and
        // `swap_executor_context` uses an atomic `swap` on this core's dedicated slot.
        let prev = unsafe { (*block).swap_executor_context(next.expose_provenance()) };
        ptr::with_exposed_provenance(prev)
    }
}

#[cfg(all(target_arch = "aarch64", any(target_os = "none", target_os = "uefi")))]
mod slot_imp {
    use core::ptr;
    use glommio_core::executor::CoreContext;
    use glommio_metal_hal::per_cpu::PerCpuBlock;

    use super::MetalBackend;

    #[inline(always)]
    fn per_cpu() -> *const PerCpuBlock {
        // SAFETY: Bare-metal kernels install a bound `PerCpuBlock` in
        // `TPIDR_EL1` before starting `MetalExecutor`.
        let addr = unsafe { glommio_metal_hal::arch::aarch64::read_tpidr_el1() };
        ptr::with_exposed_provenance(addr)
    }

    #[inline(always)]
    pub(super) fn current_ptr() -> *const CoreContext<MetalBackend> {
        let block = per_cpu();
        if block.is_null() {
            return ptr::null();
        }
        // SAFETY: `TPIDR_EL1` points to this core's pinned `PerCpuBlock`.
        let raw = unsafe { (*block).executor_context() };
        ptr::with_exposed_provenance(raw)
    }

    #[inline(always)]
    pub(super) fn swap_current_ptr(
        next: *const CoreContext<MetalBackend>,
    ) -> *const CoreContext<MetalBackend> {
        let block = per_cpu();
        if block.is_null() {
            return ptr::null();
        }
        // SAFETY: `TPIDR_EL1` points to this core's pinned `PerCpuBlock`.
        let prev = unsafe { (*block).swap_executor_context(next.expose_provenance()) };
        ptr::with_exposed_provenance(prev)
    }
}

// SAFETY:
// 1. Storage is strictly core-local (`%gs:0` / `TPIDR_EL1` on bare metal) or
//    thread-local (`HOST_SLOT` on host).
// 2. Storage is dedicated exclusively to `MetalBackend`.
// 3. Initial value is `0` (`null`) and every swap returns the exact previous pointer.
// 4. `PerCpuBlock::swap_executor_context` is an atomic swap; `HOST_SLOT` is thread-local.
// 5. Neither method reenters executor or task operations.
unsafe impl LocalContextSlot<MetalBackend> for MetalContextSlot {
    #[inline(always)]
    fn current_ptr() -> *const CoreContext<MetalBackend> {
        slot_imp::current_ptr()
    }

    #[inline(always)]
    unsafe fn swap_current_ptr(
        next: *const CoreContext<MetalBackend>,
    ) -> *const CoreContext<MetalBackend> {
        slot_imp::swap_current_ptr(next)
    }
}

/// Zero-sized [`ForeignWake`] marker erased into every bare-metal task vtable.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalForeignWake;

// SAFETY:
// 1. `current_executor_id` reads strictly from `MetalContextSlot` (core/thread-local).
// 2. `dispatch_foreign_wake` checks `open == true` under the inbox lock and invokes
//    `make_waker` at most once.
// 3. `close_and_drain` unregisters and sets `open = false` before dropping leftover wakers.
// 4. `current_executor_id` performs a pure slot load with zero reentrancy.
unsafe impl ForeignWake for MetalForeignWake {
    #[inline(always)]
    fn current_executor_id() -> Option<usize> {
        CoreContext::<MetalBackend>::current_id()
    }

    #[inline]
    fn queue_foreign_wake(
        executor_id: usize,
        latency_matters: bool,
        make_waker: impl FnOnce() -> Waker,
    ) {
        dispatch_foreign_wake(executor_id, latency_matters, make_waker);
    }
}

/// Weak handle to [`MetalBackend`] stored inside `glommio-core`'s task registry.
#[derive(Clone, Default)]
pub struct WeakMetalBackend {
    reactor: Weak<MetalReactor>,
}

impl fmt::Debug for WeakMetalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeakMetalBackend")
            .field("alive", &self.reactor.strong_count().gt(&0))
            .finish()
    }
}

impl WeakExecutorBackend<MetalBackend> for WeakMetalBackend {
    #[inline]
    fn upgrade(&self) -> Option<MetalBackend> {
        self.reactor
            .upgrade()
            .map(|reactor| MetalBackend { reactor })
    }
}

/// Bare-metal [`ExecutorBackend`] driving [`CoreExecutor`].
#[derive(Clone, Debug)]
pub struct MetalBackend {
    reactor: Rc<MetalReactor>,
}

impl MetalBackend {
    /// Returns a shared reference to this executor's [`MetalReactor`].
    #[inline]
    pub fn reactor(&self) -> &Rc<MetalReactor> {
        &self.reactor
    }
}

impl ExecutorBackend for MetalBackend {
    type Clock = MetalClock;
    type Slot = MetalContextSlot;
    type TaskHooks = DefaultHooks<MetalForeignWake>;
    type Weak = WeakMetalBackend;
    type Error = Infallible;
    type QueueContext = Option<bool>;
    type SliceGuard = ();

    #[inline(always)]
    fn clock(&self) -> &MetalClock {
        self.reactor.clock()
    }

    #[inline]
    fn downgrade(&self) -> WeakMetalBackend {
        WeakMetalBackend {
            reactor: Rc::downgrade(&self.reactor),
        }
    }

    #[inline(always)]
    fn need_preempt(&self) -> bool {
        self.reactor.need_preempt()
    }

    #[inline]
    fn react(
        &self,
        timeout: impl Fn() -> Option<Duration>,
        may_sleep: bool,
    ) -> Result<bool, Infallible> {
        self.reactor.react(timeout, may_sleep)
    }

    #[inline]
    fn spin_poll(&self) -> Result<bool, Infallible> {
        self.reactor.spin_poll()
    }

    #[inline]
    fn inform_latency_queues(&self, exist: bool) {
        self.reactor.inform_latency_queues(exist);
    }

    #[inline]
    fn tighten_preempt_timer(&self, latency: Duration) {
        self.reactor.tighten_preempt_timer(latency);
    }

    #[inline(always)]
    fn enter_queue(&self, _handle: TaskQueueHandle, latency: Latency) -> Option<bool> {
        let sensitive = matches!(latency, Latency::Matters(_));
        self.reactor
            .driver()
            .swap_slice_latency_sensitive(Some(sensitive))
    }

    #[inline(always)]
    fn restore_queue(&self, prev: Option<bool>) {
        self.reactor.driver().swap_slice_latency_sensitive(prev);
    }

    fn on_shutdown(&self) {
        self.reactor.driver().close_foreign_wakes();
    }
}

/// Configuration for creating a [`MetalExecutor`].
#[derive(Clone, Debug)]
pub struct MetalExecutorConfig {
    /// Hardware Local APIC / core ID used for cross-core wake IPIs.
    pub apic_id: u32,
    /// Calibrated monotonic clock for timers and preemption accounting.
    pub clock: MetalClock,
    /// Cooperative preemption slice quantum (default `10 ms`).
    pub preempt_timer: Duration,
    /// Optional busy-spin window before invoking [`IdleStrategy::park`].
    pub spin_before_park: Option<Duration>,
    /// Idle parking implementation (`SpinIdle` or bare-metal `ApicHltIdle`).
    pub idle: Arc<dyn IdleStrategy>,
    /// Optional hardware ISR preemption flag hook.
    pub hw_preempt: Arc<dyn HardwarePreemptHook>,
}

impl MetalExecutorConfig {
    /// Creates a poll-mode configuration using [`SpinIdle`] and
    /// [`NoHardwarePreempt`].
    pub fn spin(apic_id: u32, clock: MetalClock) -> Self {
        Self {
            apic_id,
            clock,
            preempt_timer: Duration::from_millis(10),
            spin_before_park: None,
            idle: Arc::new(SpinIdle),
            hw_preempt: Arc::new(NoHardwarePreempt),
        }
    }

    /// Sets the cooperative preemption slice duration.
    pub fn with_preempt_timer(mut self, duration: Duration) -> Self {
        self.preempt_timer = duration;
        self
    }

    /// Sets the optional spin-before-park window.
    pub fn with_spin_before_park(mut self, duration: Option<Duration>) -> Self {
        self.spin_before_park = duration;
        self
    }

    /// Sets a custom [`IdleStrategy`] (for example `ApicHltIdle`).
    pub fn with_idle_strategy(mut self, idle: Arc<dyn IdleStrategy>) -> Self {
        self.idle = idle;
        self
    }

    /// Sets a custom [`HardwarePreemptHook`] (for example `PerCpuPreemptHook`).
    pub fn with_hardware_preempt(mut self, hook: Arc<dyn HardwarePreemptHook>) -> Self {
        self.hw_preempt = hook;
        self
    }
}

/// High-level bare-metal Glommio thread-per-core executor wrapping
/// [`CoreExecutor<MetalBackend>`].
#[derive(Debug)]
pub struct MetalExecutor {
    inner: CoreExecutor<MetalBackend>,
}

impl MetalExecutor {
    /// Creates a new [`MetalExecutor`] on the current CPU core.
    ///
    /// On bare metal, the caller must have already bound this core's
    /// [`PerCpuBlock`](glommio_metal_hal::per_cpu::PerCpuBlock) in
    /// `IA32_GS_BASE` (x86_64) or `TPIDR_EL1` (aarch64) before calling
    /// [`Self::run`].
    pub fn new(config: MetalExecutorConfig) -> Self {
        let id = ExecutorId::allocate();
        let inbox = ForeignWakeInbox::register(id.as_usize(), config.apic_id);
        let driver = MetalReactorDriver::new(config.clock, inbox, config.idle, config.hw_preempt);
        let reactor = Rc::new(CoreReactor::new(driver));
        let backend = MetalBackend { reactor };
        let inner = CoreExecutor::new(id, config.preempt_timer, config.spin_before_park, backend);
        Self { inner }
    }

    /// Returns this executor's globally unique ID.
    #[inline]
    pub fn id(&self) -> usize {
        self.inner.id()
    }

    /// Returns a reference to this executor's [`MetalReactor`].
    #[inline]
    pub fn reactor(&self) -> &Rc<MetalReactor> {
        self.inner.backend().reactor()
    }

    /// Returns a reference to this executor's [`ForeignWakeInbox`].
    #[inline]
    pub fn foreign_wake_inbox(&self) -> &Arc<ForeignWakeInbox> {
        self.reactor().driver().inbox()
    }

    /// Creates a new task queue with the given scheduling shares and latency class.
    pub fn create_task_queue<S>(&self, shares: Shares, latency: Latency, name: S) -> TaskQueueHandle
    where
        S: Into<String>,
    {
        self.inner.create_task_queue(shares, latency, name)
    }

    /// Removes an idle non-default task queue.
    pub fn remove_task_queue(&self, handle: TaskQueueHandle) -> Result<(), QueueErrorKind> {
        self.inner.remove_task_queue(handle)
    }

    /// Runs `future` to completion on this core.
    pub fn run<T>(&self, future: impl Future<Output = T>) -> T {
        self.inner.run(future)
    }
}

/// Returns the ID of the [`MetalExecutor`] currently running on this core, if any.
#[inline(always)]
pub fn current_executor_id() -> Option<usize> {
    CoreContext::<MetalBackend>::current_id()
}

/// Returns a cloned handle to the active core's [`MetalReactor`].
///
/// # Panics
/// Panics if called outside [`MetalExecutor::run`].
#[inline]
pub fn current_reactor() -> Rc<MetalReactor> {
    CoreContext::<MetalBackend>::with_current(|ctx| Rc::clone(ctx.backend().reactor()))
}

/// Returns the current monotonic timestamp from the active core's [`MetalClock`].
///
/// # Panics
/// Panics if called outside [`MetalExecutor::run`].
#[inline(always)]
pub fn now() -> NanosInstant {
    CoreContext::<MetalBackend>::with_current(|ctx| ctx.backend().clock().now())
}

/// Spawns a `!Send` `'static` task onto the active core's current task queue
/// and polls it once inline.
///
/// # Panics
/// Panics if called outside [`MetalExecutor::run`].
#[inline]
pub fn spawn_local<T: 'static>(future: impl Future<Output = T> + 'static) -> Task<T> {
    CoreContext::<MetalBackend>::with_current(|ctx| ctx.spawn_internal(future))
}

/// Spawns a `!Send` `'static` task into a specific task queue without polling
/// inline.
///
/// # Panics
/// Panics if called outside [`MetalExecutor::run`].
#[inline]
pub fn spawn_local_into<T: 'static>(
    future: impl Future<Output = T> + 'static,
    handle: TaskQueueHandle,
) -> Result<Task<T>, QueueErrorKind> {
    CoreContext::<MetalBackend>::with_current(|ctx| ctx.spawn_into(future, handle))
}

/// Creates a new task queue on the currently running [`MetalExecutor`].
///
/// # Panics
/// Panics if called outside [`MetalExecutor::run`].
#[inline]
pub fn create_task_queue<S: Into<String>>(
    shares: Shares,
    latency: Latency,
    name: S,
) -> TaskQueueHandle {
    CoreContext::<MetalBackend>::with_current(|ctx| ctx.create_task_queue(shares, latency, name))
}

/// Removes an idle non-default task queue from the currently running [`MetalExecutor`].
///
/// # Panics
/// Panics if called outside [`MetalExecutor::run`].
#[inline]
pub fn remove_task_queue(handle: TaskQueueHandle) -> Result<(), QueueErrorKind> {
    CoreContext::<MetalBackend>::with_current(|ctx| ctx.remove_task_queue(handle))
}

/// Returns `true` if the active core's scheduler advises cooperative preemption.
#[inline(always)]
pub fn need_preempt() -> bool {
    CoreContext::<MetalBackend>::try_with_current(CoreContext::need_preempt).unwrap_or(false)
}

/// Unconditionally yields the current task and marks its task queue for
/// rescheduling so sibling queues can run.
pub async fn yield_now() {
    let mut yielded = false;
    poll_fn(|cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            CoreContext::<MetalBackend>::with_current(CoreContext::mark_me_for_yield);
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

/// Cooperatively yields if [`need_preempt`] is currently true.
#[inline]
pub async fn yield_if_needed() {
    if need_preempt() {
        yield_now().await;
    }
}

/// Creates a [`MetalTimer`] firing after `duration` on the active core's reactor.
#[inline]
pub fn timer(duration: Duration) -> MetalTimer {
    let reactor = current_reactor();
    Timer::new(&reactor, duration)
}

/// Sleeps asynchronously for `duration` on the active core's reactor.
#[inline]
pub async fn sleep(duration: Duration) {
    let _ = timer(duration).await;
}

/// Races `future` against a `duration` timeout on the active core's reactor.
#[inline]
pub async fn timeout<F: Future>(duration: Duration, future: F) -> Result<F::Output, TimedOut> {
    let reactor = current_reactor();
    glommio_core::timer::timeout(&reactor, duration, future).await
}

/// Reads and resets executor-wide scheduling statistics for the active core.
#[inline]
pub fn executor_stats() -> ExecutorStats {
    CoreContext::<MetalBackend>::with_current(CoreContext::executor_stats)
}

/// Reads and resets scheduling statistics for a specific task queue.
#[inline]
pub fn task_queue_stats(handle: TaskQueueHandle) -> Result<TaskQueueStats, QueueErrorKind> {
    CoreContext::<MetalBackend>::with_current(|ctx| ctx.task_queue_stats(handle))
}
