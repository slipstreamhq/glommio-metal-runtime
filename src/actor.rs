//! [`actor_core::ActorRuntime`] and [`actor_core::GatedActorRuntime`]
//! implementations over [`crate::MetalExecutor`], giving bare-metal unikernels
//! full `actor-core` orchestration parity (`MetalActorSystem`, `MetalActorRef`,
//! `MetalEventBus`, `MetalReceptionist`, `MetalGroupRouter`, `MetalPoolRouter`,
//! `MetalShardRegion`, `MetalShardedCore`) with Linux Glommio and Tokio.

#![forbid(unsafe_code)]

use alloc::rc::Rc;
use core::{future::Future, time::Duration};

use actor_core::{
    Actor, ActorConfig, ActorIdGenerator, ActorRef, ActorSystem, EventBus, ExitReason, GroupRouter,
    LocalRef, MailboxConfig, NoCatchBoundary, NodeId, PanicPolicy, PollBoundary, PoolRouter,
    Receptionist, Recipient, RunnerHooks, RuntimeHandle, ShardId, ShardRegion, ShardedCore,
    local_mailbox, run_actor_with_handles,
    runtime::{ActorRuntime, AmbientTimer, GateGuard, GatedActorRuntime, Instant, TaskGate},
};
use glommio_core::executor::Task;

use crate::backend::{MetalTimer, need_preempt, now, spawn_local, timer, yield_if_needed};

/// Zero-sized [`ActorRuntime`] handle connecting `actor-core` to the active
/// bare-metal [`crate::MetalExecutor`] on the current CPU core.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalActorRuntime;

/// Zero-sized [`AmbientTimer`] marker using the current core's [`MetalTimer`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalAmbient;

impl AmbientTimer for MetalAmbient {
    type SleepFuture = MetalSleep;

    #[inline]
    fn sleep(duration: Duration) -> Self::SleepFuture {
        MetalSleep(timer(duration))
    }
}

/// Gate-tracked bare-metal [`GatedActorRuntime`] backing [`MetalActorSystem`]
/// and [`MetalShardedCore`].
#[derive(Clone, Debug, Default)]
pub struct MetalSystemRuntime {
    gate: Option<TaskGate>,
}

impl MetalSystemRuntime {
    /// Creates an ungated bare-metal system runtime.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { gate: None }
    }

    /// Creates a bare-metal system runtime bound to shutdown `gate`.
    #[inline]
    #[must_use]
    pub const fn with_gate(gate: TaskGate) -> Self {
        Self { gate: Some(gate) }
    }
}

/// Sleep future returned by [`MetalActorRuntime::sleep`] and [`MetalAmbient::sleep`].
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

impl ActorRuntime for MetalSystemRuntime {
    type SleepFuture = MetalSleep;

    #[inline]
    fn spawn_local<F>(&self, future: F)
    where
        F: Future<Output = ()> + 'static,
    {
        if let Some(gate) = &self.gate {
            let Some(guard) = gate.try_acquire_guard() else {
                return;
            };
            spawn_local(async move {
                let _guard = guard;
                future.await;
            })
            .detach();
        } else {
            spawn_local(future).detach();
        }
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

impl GatedActorRuntime for MetalSystemRuntime {
    type Gate = TaskGate;
    type Guard = GateGuard;
    type Timer = MetalAmbient;
    type Boundary = NoCatchBoundary;

    #[inline]
    fn new_gated() -> (Self, Self::Gate) {
        let gate = TaskGate::new();
        (Self::with_gate(gate.clone()), gate)
    }

    #[inline]
    fn try_acquire_guard(&self) -> Option<Self::Guard> {
        match &self.gate {
            Some(gate) => gate.try_acquire_guard(),
            None => TaskGate::new().try_acquire_guard(),
        }
    }

    #[inline]
    fn spawn_unguarded<F>(&self, future: F)
    where
        F: Future<Output = ()> + 'static,
    {
        spawn_local(future).detach();
    }

    #[inline]
    fn boundary(&self, _policy: PanicPolicy) -> Self::Boundary {
        NoCatchBoundary
    }
}

/// Full per-core bare-metal actor system backed by [`MetalSystemRuntime`].
pub type MetalActorSystem = ActorSystem<MetalSystemRuntime>;

/// Bare-metal cross-shard actor reference with [`MetalAmbient`] timeouts.
pub type MetalActorRef<M> = ActorRef<M, MetalAmbient>;

/// Type-erased bare-metal actor recipient with [`MetalAmbient`] timeouts.
pub type MetalRecipient<M> = Recipient<M, MetalAmbient>;

/// Bare-metal pub/sub event bus with [`MetalAmbient`] timeouts.
pub type MetalEventBus = EventBus<MetalAmbient>;

/// Bare-metal service discovery receptionist with [`MetalAmbient`] timeouts.
pub type MetalReceptionist = Receptionist<MetalAmbient>;

/// Bare-metal receptionist-backed group router with [`MetalAmbient`] timeouts.
pub type MetalGroupRouter<M> = GroupRouter<M, MetalAmbient>;

/// Bare-metal supervised worker pool router with [`MetalAmbient`] timeouts.
pub type MetalPoolRouter<M> = PoolRouter<M, MetalAmbient>;

/// Bare-metal partitioned entity shard region with [`MetalAmbient`] timeouts.
pub type MetalShardRegion<Id, M> = ShardRegion<Id, M, MetalAmbient>;

/// Bare-metal multi-shard actor coordinator backed by [`MetalSystemRuntime`].
pub type MetalShardedCore = ShardedCore<MetalSystemRuntime>;

/// Spawns a local [`Actor`] onto the current core's [`crate::MetalExecutor`]
/// with a bounded local mailbox, returning its [`LocalRef`] and join [`Task`].
///
/// Eliminates the standard `ActorIdGenerator` / `RuntimeHandle` /
/// `NoCatchBoundary` / `local_mailbox` / `run_actor_with_handles` ceremony for
/// single-actor and per-shard actor startup on bare metal.
pub fn spawn_local_actor<A, F>(
    shard_id: u16,
    mailbox_capacity: usize,
    factory: F,
) -> (LocalRef<A::Msg>, Task<ExitReason>)
where
    A: Actor + 'static,
    F: Fn() -> A + 'static,
{
    let id_gen = Rc::new(ActorIdGenerator::new(NodeId(0), ShardId(shard_id)));
    let runtime_handle = RuntimeHandle::new(MetalActorRuntime, Rc::clone(&id_gen));
    let dyn_boundary: Rc<dyn PollBoundary> = Rc::new(NoCatchBoundary);
    let actor_id = id_gen.next_id();
    let (tx, rx) = local_mailbox::<A::Msg>(actor_id, MailboxConfig::bounded(mailbox_capacity));
    let actor_ref = LocalRef::new(tx);
    let self_ref = actor_ref.clone();
    let task = spawn_local(async move {
        run_actor_with_handles(
            actor_id,
            factory,
            rx,
            None,
            Some(self_ref),
            ActorConfig::default(),
            MetalActorRuntime,
            NoCatchBoundary,
            runtime_handle,
            dyn_boundary,
            RunnerHooks {
                id_gen: Some(id_gen),
                ..RunnerHooks::default()
            },
        )
        .await
    });
    (actor_ref, task)
}
