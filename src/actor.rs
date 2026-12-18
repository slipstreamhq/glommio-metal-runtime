//! [`actor_core::ActorRuntime`] implementation over [`crate::MetalExecutor`].

#![forbid(unsafe_code)]

use core::{future::Future, time::Duration};

use actor_core::runtime::{ActorRuntime, Instant};

use crate::backend::{MetalTimer, need_preempt, now, spawn_local, timer, yield_if_needed};

/// Zero-sized [`ActorRuntime`] handle connecting `actor-core` to the active
/// bare-metal [`crate::MetalExecutor`] on the current CPU core.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalActorRuntime;

/// Sleep future returned by [`MetalActorRuntime::sleep`].
#[derive(Debug)]
pub struct MetalSleep(MetalTimer);

impl Future for MetalSleep {
    type Output = ();

    #[inline]
    fn poll(
        mut self: core::pin::Pin<&mut Self>,
        cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<()> {
        match core::pin::Pin::new(&mut self.0).poll(cx) {
            core::task::Poll::Ready(_) => core::task::Poll::Ready(()),
            core::task::Poll::Pending => core::task::Poll::Pending,
        }
    }
}

impl ActorRuntime for MetalActorRuntime {
    type SleepFuture = MetalSleep;

    #[inline]
    fn spawn_local<F>(&self, future: F)
    where
        F: Future<Output = ()> + 'static,
    {
        spawn_local(future).detach();
    }

    #[inline(always)]
    fn need_preempt(&self) -> bool {
        need_preempt()
    }

    #[inline]
    fn yield_if_needed(&self) -> impl Future<Output = ()> {
        yield_if_needed()
    }

    #[inline(always)]
    fn now(&self) -> Instant {
        Instant::from_nanos(now().as_nanos())
    }

    #[inline]
    fn sleep(&self, duration: Duration) -> Self::SleepFuture {
        MetalSleep(timer(duration))
    }
}
