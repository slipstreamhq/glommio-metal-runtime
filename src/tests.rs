//! Host unit and multi-threaded concurrency tests for `glommio-metal-runtime`.

use alloc::{rc::Rc, sync::Arc};
use core::{
    cell::Cell,
    future::poll_fn,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    task::{Poll, Waker},
    time::Duration,
};

use glommio_core::{
    Shares,
    channels::local_channel,
    executor::Latency,
    sync::{RwLock, Semaphore},
    time::MonotonicInstant,
};
use glommio_metal_hal::{ipi::IpiSender, tsc::TscCalibration};

use crate::{
    MetalClock, MetalExecutor, MetalExecutorConfig, create_task_queue, foreign_wake, need_preempt,
    now, remove_task_queue, sleep, spawn_local, spawn_local_into, timeout, yield_if_needed,
    yield_now,
};

/// Host monotonic nanosecond clock backed by `std::time::Instant` so host
/// tests run deterministically at real wall-clock speed on any CPU.
fn host_monotonic_nanos() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

fn host_test_clock() -> MetalClock {
    let cal = TscCalibration::from_hz(1_000_000_000).unwrap();
    MetalClock::new(cal, host_monotonic_nanos(), host_monotonic_nanos)
}

#[test]
fn executor_runs_tasks_channels_sync_and_timers() {
    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    let result = ex.run(async {
        let (tx, rx) = local_channel::new_bounded(8);
        let sem = Rc::new(Semaphore::new(1));
        let rw = Rc::new(RwLock::new(0u64));

        let sem_c = Rc::clone(&sem);
        let rw_c = Rc::clone(&rw);
        let producer = spawn_local(async move {
            for i in 1..=10u64 {
                let _permit = sem_c.acquire_permit(1).await.unwrap();
                *rw_c.write().await.unwrap() += i;
                tx.send(i).await.unwrap();
                yield_now().await;
            }
        });

        let mut received = 0u64;
        for _ in 0..10 {
            received += rx.recv().await.unwrap();
        }
        producer.await;
        assert_eq!(received, 55);
        assert_eq!(*rw.read().await.unwrap(), 55);

        // Verify real sleep and timeout combinators.
        let t0 = now();
        sleep(Duration::from_millis(10)).await;
        let elapsed = now().saturating_duration_since(t0);
        assert!(
            elapsed >= Duration::from_millis(8),
            "sleep returned too early: {elapsed:?}"
        );

        let fast = timeout(Duration::from_millis(50), async {
            sleep(Duration::from_millis(2)).await;
            42u32
        })
        .await;
        assert_eq!(fast, Ok(42));

        let slow = timeout(Duration::from_millis(5), async {
            sleep(Duration::from_millis(100)).await;
        })
        .await;
        assert!(slow.is_err());

        received
    });
    assert_eq!(result, 55);
}

#[test]
fn latency_matters_queue_preempts_background_queue() {
    let clock = host_test_clock();
    let cfg = MetalExecutorConfig::spin(0, clock).with_preempt_timer(Duration::from_millis(50));
    let ex = MetalExecutor::new(cfg);

    let (lat_ran_before_bg_done, bg_preemptions) = ex.run(async {
        let bg_tq = create_task_queue(Shares::Static(100), Latency::NotImportant, "bg");
        let lat_tq = create_task_queue(
            Shares::Static(1000),
            Latency::Matters(Duration::from_millis(2)),
            "lat",
        );

        let bg_done = Rc::new(Cell::new(false));
        let lat_saw_bg_incomplete = Rc::new(Cell::new(false));
        let preempt_count = Rc::new(Cell::new(0usize));

        let bg_done_c = Rc::clone(&bg_done);
        let preempt_c = Rc::clone(&preempt_count);
        let bg_task = spawn_local_into(
            async move {
                let start = now();
                while now().saturating_duration_since(start) < Duration::from_millis(12) {
                    if need_preempt() {
                        preempt_c.set(preempt_c.get() + 1);
                    }
                    yield_if_needed().await;
                }
                bg_done_c.set(true);
            },
            bg_tq,
        )
        .unwrap();

        let bg_done_l = Rc::clone(&bg_done);
        let lat_saw_l = Rc::clone(&lat_saw_bg_incomplete);
        let lat_task = spawn_local_into(
            async move {
                sleep(Duration::from_millis(3)).await;
                lat_saw_l.set(!bg_done_l.get());
            },
            lat_tq,
        )
        .unwrap();

        lat_task.await;
        bg_task.await;
        remove_task_queue(lat_tq).unwrap();
        remove_task_queue(bg_tq).unwrap();
        (lat_saw_bg_incomplete.get(), preempt_count.get())
    });

    assert!(
        lat_ran_before_bg_done,
        "latency-sensitive queue should preempt background queue before it finishes"
    );
    assert!(
        bg_preemptions > 0,
        "background queue should observe need_preempt()"
    );
}

#[derive(Debug, Default)]
struct CountingIpiSender {
    sent: AtomicUsize,
}

impl IpiSender for CountingIpiSender {
    fn send_wake_ipi(&self, _target_apic_id: u32) {
        self.sent.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn cross_thread_foreign_wake_fires_dekker_ipi_and_never_loses_wake() {
    let sender = Arc::new(CountingIpiSender::default());
    foreign_wake::install_ipi_sender(Arc::clone(&sender) as Arc<dyn IpiSender + Send + Sync>);

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(7, host_test_clock()));
    let completed = ex.run(async {
        let mut count = 0usize;
        for _ in 0..32 {
            let ready = Arc::new(AtomicBool::new(false));
            let waker_slot = Arc::new(std::sync::Mutex::new(None::<Waker>));
            let ready_w = Arc::clone(&ready);
            let slot_w = Arc::clone(&waker_slot);

            let worker = std::thread::spawn(move || {
                loop {
                    let maybe = slot_w.lock().unwrap().take();
                    if let Some(w) = maybe {
                        std::thread::sleep(Duration::from_micros(200));
                        ready_w.store(true, Ordering::Release);
                        w.wake();
                        break;
                    }
                    std::thread::yield_now();
                }
            });

            poll_fn(|cx| {
                if ready.load(Ordering::Acquire) {
                    Poll::Ready(())
                } else {
                    *waker_slot.lock().unwrap() = Some(cx.waker().clone());
                    Poll::Pending
                }
            })
            .await;

            worker.join().unwrap();
            count += 1;
        }
        count
    });

    foreign_wake::clear_ipi_sender();
    assert_eq!(completed, 32);
    assert!(
        sender.sent.load(Ordering::Relaxed) > 0,
        "at least some foreign wakes should have hit a parked core and sent a Dekker IPI"
    );
}

#[cfg(feature = "actor-core")]
#[test]
fn actor_core_runs_end_to_end_on_metal_actor_runtime() {
    use actor_core::{
        Actor, ActorConfig, ActorContext, ActorIdGenerator, ExitReason, LocalRef, LocalReplyTo,
        MailboxConfig, NoCatchBoundary, NodeId, PollBoundary, RunnerHooks, RuntimeHandle, ShardId,
        local_mailbox, run_actor_with_handles,
    };

    enum CounterMsg {
        Add(u64),
        Get(LocalReplyTo<u64>),
        SleepAndAdd(Duration, u64),
        Stop,
    }

    struct CounterActor {
        total: u64,
    }

    impl Actor for CounterActor {
        type Msg = CounterMsg;
        type Error = core::convert::Infallible;

        async fn handle(
            &mut self,
            msg: Self::Msg,
            ctx: &mut ActorContext<Self>,
        ) -> Result<(), Self::Error> {
            match msg {
                CounterMsg::Add(v) => {
                    self.total += v;
                    Ok(())
                }
                CounterMsg::Get(reply) => {
                    let _ = reply.send(self.total);
                    Ok(())
                }
                CounterMsg::SleepAndAdd(dur, v) => {
                    sleep(dur).await;
                    self.total += v;
                    Ok(())
                }
                CounterMsg::Stop => {
                    ctx.stop();
                    Ok(())
                }
            }
        }
    }

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    let final_total = ex.run(async {
        let id_gen = Rc::new(ActorIdGenerator::new(NodeId(0), ShardId(0)));
        let actor_id = id_gen.next_id();
        let (tx, rx) = local_mailbox::<CounterMsg>(actor_id, MailboxConfig::bounded(32));
        let actor_ref = LocalRef::new(tx);
        let runtime_handle = RuntimeHandle::new(crate::MetalActorRuntime, Rc::clone(&id_gen));
        let dyn_boundary: Rc<dyn PollBoundary> = Rc::new(NoCatchBoundary);

        let actor_task = spawn_local({
            let self_ref = actor_ref.clone();
            let id_gen = Rc::clone(&id_gen);
            async move {
                run_actor_with_handles(
                    actor_id,
                    || CounterActor { total: 0 },
                    rx,
                    None,
                    Some(self_ref),
                    ActorConfig::default(),
                    crate::MetalActorRuntime,
                    NoCatchBoundary,
                    runtime_handle,
                    dyn_boundary,
                    RunnerHooks {
                        id_gen: Some(id_gen),
                        ..RunnerHooks::default()
                    },
                )
                .await
            }
        });

        let mut expected = 0u64;
        for i in 1..=20u64 {
            actor_ref.tell(CounterMsg::Add(i)).await.unwrap();
            expected += i;
        }
        actor_ref
            .tell(CounterMsg::SleepAndAdd(Duration::from_millis(5), 100))
            .await
            .unwrap();
        expected += 100;

        let got = actor_ref.ask(CounterMsg::Get).await.unwrap();
        assert_eq!(got, expected);

        actor_ref.tell(CounterMsg::Stop).await.unwrap();
        let exit = actor_task.await;
        assert_eq!(exit, ExitReason::Normal);
        got
    });

    assert_eq!(final_total, 310);
}
