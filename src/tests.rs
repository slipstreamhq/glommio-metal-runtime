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

#[cfg(feature = "actor-core")]
#[test]
fn metal_actor_system_full_orchestration_works() {
    use actor_core::{Actor, ActorContext, ReplyTo};

    enum PingMsg {
        Add(u64),
        Get(ReplyTo<u64>),
    }

    struct AccActor(u64);

    impl Actor for AccActor {
        type Msg = PingMsg;
        type Error = &'static str;

        async fn handle(
            &mut self,
            msg: Self::Msg,
            _ctx: &mut ActorContext<Self>,
        ) -> Result<(), Self::Error> {
            match msg {
                PingMsg::Add(v) => self.0 += v,
                PingMsg::Get(reply) => {
                    let _ = reply.send(self.0);
                }
            }
            Ok(())
        }
    }

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    let got = ex.run(async {
        let sys = crate::MetalActorSystem::new();
        let actor_ref: crate::MetalActorRef<PingMsg> = sys.spawn(|| AccActor(10));
        actor_ref.tell(PingMsg::Add(32)).await.unwrap();
        let ans = actor_ref
            .ask_timeout(Duration::from_secs(1), PingMsg::Get)
            .await
            .unwrap();
        sys.shutdown().await;
        ans
    });
    assert_eq!(got, 42);
}

#[test]
fn device_irq_wait_wakes_race_free_across_threads_and_handles_ready_fast_path() {
    use crate::{
        IrqWaitOutcome, device_irq_count, device_irq_vector, signal_device_irq, wait_for_device_irq,
    };

    assert_eq!(device_irq_vector(0), Some(0x40));
    assert_eq!(device_irq_vector(15), Some(0x4F));
    assert_eq!(device_irq_vector(63), Some(0x7F));
    assert_eq!(device_irq_vector(64), None);

    // Use distinct slots per test so parallel host tests never interfere.
    const SLOT: u8 = 1;

    // 1. Pre-existing stale IRQ before waiting must NOT trigger a false wake
    //    if `arm_and_check` returns `false`, and immediate-ready returns `Ready`.
    signal_device_irq(SLOT);
    let before = device_irq_count(SLOT);

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    ex.run(async {
        let ready = wait_for_device_irq(SLOT, || true).await;
        assert_eq!(ready, IrqWaitOutcome::Ready);

        // Stale bit cleared when slot transitions empty -> armed; timeout should fire.
        let timed_out = timeout(
            Duration::from_millis(5),
            wait_for_device_irq(SLOT, || false),
        )
        .await;
        assert!(
            timed_out.is_err(),
            "stale pre-existing IRQ must not spuriously wake"
        );

        // IRQ firing *inside* `arm_and_check` must be caught by the generation counter.
        let raced = wait_for_device_irq(SLOT, || {
            signal_device_irq(SLOT);
            false
        })
        .await;
        assert_eq!(raced, IrqWaitOutcome::Irq);
    });
    assert_eq!(device_irq_count(SLOT), before + 1);

    // 2. Concurrent thread signaling IRQ across 64 rounds (with external hang guard).
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let runner = std::thread::spawn(move || {
        let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
        let wakes = ex.run(async {
            let mut count = 0usize;
            for i in 0..64usize {
                let armed = Arc::new(AtomicBool::new(false));
                let armed_bg = Arc::clone(&armed);
                let producer = std::thread::spawn(move || {
                    while !armed_bg.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                    // Alternate immediate race vs delayed wake after park.
                    if i % 2 == 1 {
                        std::thread::sleep(Duration::from_micros(150));
                    }
                    signal_device_irq(SLOT);
                });

                let outcome = wait_for_device_irq(SLOT, || {
                    armed.store(true, Ordering::Release);
                    false
                })
                .await;
                assert_eq!(outcome, IrqWaitOutcome::Irq);
                producer.join().unwrap();
                count += 1;
            }
            count
        });
        let _ = done_tx.send(wakes);
    });

    let wakes = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("device_irq_wait lost a wakeup and timed out");
    runner.join().unwrap();
    assert_eq!(wakes, 64);
}

#[test]
fn device_irq_multi_waiter_and_cancellation_preserves_siblings() {
    use crate::{IrqWaitOutcome, signal_device_irq, wait_for_device_irq};

    const SLOT: u8 = 2;

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    let inbox = Arc::clone(ex.foreign_wake_inbox());

    let (a, b) = ex.run(async {
        let t1 = spawn_local(async { wait_for_device_irq(SLOT, || false).await });
        let t2 = spawn_local(async { wait_for_device_irq(SLOT, || false).await });
        let t3_cancel = spawn_local(async {
            timeout(
                Duration::from_millis(4),
                wait_for_device_irq(SLOT, || false),
            )
            .await
        });

        // Let t3 time out and drop while t1 and t2 stay registered on SLOT.
        assert!(t3_cancel.await.is_err());
        assert_ne!(
            inbox.watched_irq_mask() & (1u64 << SLOT),
            0,
            "cancelling one waiter must keep watched bit set for sibling waiters"
        );

        // One IRQ must wake BOTH t1 and t2.
        let producer = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(2));
            signal_device_irq(SLOT);
        });
        let r1 = t1.await;
        let r2 = t2.await;
        producer.join().unwrap();
        (r1, r2)
    });

    assert_eq!(a, IrqWaitOutcome::Irq);
    assert_eq!(b, IrqWaitOutcome::Irq);
    assert_eq!(
        inbox.watched_irq_mask(),
        0,
        "watched_irq_mask must be 0 once all waiters complete"
    );
}

#[test]
fn metal_channel_and_oneshot_cross_executor_request_reply_and_batch_drain() {
    use crate::{metal_oneshot, metal_unbounded_channel};
    use alloc::vec::Vec;

    enum Req {
        Add(u64),
        Sum(crate::MetalOneshotSender<u64>),
    }

    let (tx, mut rx) = metal_unbounded_channel::<Req>();

    let worker = std::thread::spawn(move || {
        let ex = MetalExecutor::new(MetalExecutorConfig::spin(1, host_test_clock()));
        ex.run(async move {
            let mut sum = 0u64;
            let mut batch = Vec::with_capacity(64);
            loop {
                batch.clear();
                let n = rx.recv_batch(&mut batch).await;
                if n == 0 {
                    break;
                }
                for req in batch.drain(..) {
                    match req {
                        Req::Add(v) => sum += v,
                        Req::Sum(reply) => {
                            let _ = reply.send(sum);
                        }
                    }
                }
            }
            sum
        })
    });

    let bsp = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    let observed = bsp.run(async move {
        let mut last = 0u64;
        for round in 1..=32u64 {
            for k in 1..=16u64 {
                tx.try_send(Req::Add(k)).unwrap();
            }
            let (rtx, rrx) = metal_oneshot();
            tx.try_send(Req::Sum(rtx)).unwrap();
            last = timeout(Duration::from_secs(2), rrx)
                .await
                .expect("oneshot reply timed out")
                .expect("oneshot sender dropped");
            assert_eq!(last, round * 136);
        }
        drop(tx);
        last
    });

    let worker_sum = worker.join().unwrap();
    assert_eq!(observed, 32 * 136);
    assert_eq!(worker_sum, observed);
}

#[test]
fn metal_channel_bounded_backpressure_cancellation_and_close_semantics() {
    use crate::{RecvError, TryRecvError, TrySendError, metal_channel, metal_oneshot};

    // 1. Oneshot sender drop & receiver drop edge cases + MetalTakeCell.
    let cell = crate::MetalTakeCell::new(77u32);
    assert!(cell.is_some());
    assert_eq!(cell.take(), Some(77));
    assert!(!cell.is_some());
    assert_eq!(cell.take(), None);

    let (otx, orx) = metal_oneshot::<u32>();
    drop(otx);
    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    assert_eq!(ex.run(orx), Err(RecvError));

    let (otx2, orx2) = metal_oneshot::<u32>();
    drop(orx2);
    assert!(otx2.is_closed());
    assert_eq!(otx2.send(99), Err(99));

    // 2. Bounded channel: cancelling one blocked sender must never deadlock a sibling sender.
    let (tx, mut rx) = metal_channel::<u32>(1);
    tx.try_send(10).unwrap();
    assert_eq!(tx.try_send(20), Err(TrySendError::Full(20)));

    let tx_a = tx.clone();
    let tx_b = tx.clone();
    let res = ex.run(async move {
        // Task A times out and cancels while blocked on full channel.
        let t_a =
            spawn_local(async move { timeout(Duration::from_millis(5), tx_a.send(20)).await });
        // Task B waits on the same full channel and MUST succeed once `rx` pops `10`.
        let t_b = spawn_local(async move { tx_b.send(30).await });

        assert!(
            t_a.await.is_err(),
            "t_a should time out while channel is full"
        );
        assert_eq!(rx.try_recv(), Ok(10));
        assert_eq!(
            timeout(Duration::from_secs(2), t_b)
                .await
                .expect("t_b deadlocked"),
            Ok(())
        );

        // `close()` rejects new sends while still allowing buffered messages to drain.
        rx.close();
        assert_eq!(tx.try_send(40), Err(TrySendError::Closed(40)));
        assert_eq!(rx.recv().await, Some(30));
        drop(tx);
        assert_eq!(rx.try_recv(), Err(TryRecvError::Closed));
        assert_eq!(rx.recv().await, None);
        true
    });
    assert!(res);
}

#[cfg(feature = "actor-core")]
#[test]
fn spawn_local_actor_handles_tell_ask_and_stop() {
    use crate::spawn_local_actor;
    use actor_core::{Actor, ActorContext, ExitReason, LocalReplyTo};

    enum CounterMsg {
        Inc(u64),
        Get(LocalReplyTo<u64>),
        Stop,
    }

    struct Counter(u64);
    impl Actor for Counter {
        type Msg = CounterMsg;
        type Error = core::convert::Infallible;

        async fn handle(
            &mut self,
            msg: Self::Msg,
            ctx: &mut ActorContext<Self>,
        ) -> Result<(), Self::Error> {
            match msg {
                CounterMsg::Inc(v) => self.0 += v,
                CounterMsg::Get(r) => {
                    let _ = r.send(self.0);
                }
                CounterMsg::Stop => ctx.stop(),
            }
            Ok(())
        }
    }

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    let (val, exit) = ex.run(async {
        let (actor, task) = spawn_local_actor(0, 64, || Counter(0));
        actor.try_tell(CounterMsg::Inc(17)).unwrap();
        actor.try_tell(CounterMsg::Inc(25)).unwrap();
        let v = actor.ask(CounterMsg::Get).await.unwrap();
        actor.tell(CounterMsg::Stop).await.unwrap();
        let exit = task.await;
        (v, exit)
    });
    assert_eq!(val, 42);
    assert_eq!(exit, ExitReason::Normal);
}

#[test]
fn device_irq_64_slots_cover_high_bits_31_32_63() {
    use crate::{
        DEVICE_IRQ_SLOTS, IrqWaitOutcome, device_irq_count, device_irq_vector, signal_device_irq,
        wait_for_device_irq,
    };

    assert_eq!(DEVICE_IRQ_SLOTS, 64);
    assert_eq!(device_irq_vector(0), Some(0x40));
    assert_eq!(device_irq_vector(31), Some(0x5F));
    assert_eq!(device_irq_vector(32), Some(0x60));
    assert_eq!(device_irq_vector(63), Some(0x7F));
    assert_eq!(device_irq_vector(64), None);

    let ex = MetalExecutor::new(MetalExecutorConfig::spin(0, host_test_clock()));
    ex.run(async {
        for slot in [31u8, 32u8, 63u8] {
            let before = device_irq_count(slot);
            let t = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(1));
                signal_device_irq(slot);
            });
            let out = timeout(Duration::from_secs(2), wait_for_device_irq(slot, || false))
                .await
                .expect("high-slot IRQ wait timed out");
            assert_eq!(out, IrqWaitOutcome::Irq);
            t.join().unwrap();
            assert!(device_irq_count(slot) > before);
        }
    });
}

#[test]
fn crash_hook_invokes_once_with_reentrancy_guard_and_decodes_pf_flags() {
    use core::fmt::Write as _;

    use crate::{
        CrashEvent, CrashKind, StackString, clear_crash_hook, crash::reset_crash_guard_for_test,
        format_page_fault_flags, invoke_crash_hook, set_crash_hook, x86_exception_name,
    };

    assert_eq!(x86_exception_name(6), "#UD Invalid Opcode");
    assert_eq!(x86_exception_name(8), "#DF Double Fault");
    assert_eq!(x86_exception_name(13), "#GP General Protection");
    assert_eq!(x86_exception_name(14), "#PF Page Fault");

    let mut pf = StackString::<64>::new();
    // Present + Write + Kernel (W^X violation on `.rodata` / `.text`).
    format_page_fault_flags(0x03, &mut pf).unwrap();
    assert_eq!(pf.as_str(), "PRESENT WRITE KERNEL");

    let mut pf_nx = StackString::<64>::new();
    // Present + Instruction Fetch + Kernel (NX violation).
    format_page_fault_flags(0x11, &mut pf_nx).unwrap();
    assert_eq!(pf_nx.as_str(), "PRESENT INSN_FETCH KERNEL");

    // Verify StackString safely truncates at UTF-8 boundary without panicking.
    let mut tiny = StackString::<5>::new();
    let _ = write!(tiny, "ab🦀cd");
    assert_eq!(tiny.as_str(), "ab");

    static SEEN_VECTOR: AtomicUsize = AtomicUsize::new(0);
    static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);
    fn test_hook(ev: &CrashEvent<'_>) {
        CALL_COUNT.fetch_add(1, Ordering::SeqCst);
        SEEN_VECTOR.store(usize::from(ev.vector), Ordering::SeqCst);
    }

    reset_crash_guard_for_test();
    set_crash_hook(test_hook);
    let ev = CrashEvent {
        kind: CrashKind::CpuException,
        vector: 14,
        error_code: 3,
        apic_id: 2,
        rip: 0xDEAD_BEEF,
        rsp: 0x1000_0000,
        rflags: 0x202,
        cr2: 0xCAFE_BABE,
        cr3: 0x5000,
        regs: [0; 15],
        image_base: 0x0040_0000,
        build_id: glommio_metal_hal::pe::PeBuildId::default(),
        backtrace: glommio_metal_hal::backtrace::BacktraceFrames::new(),
        message: "test #PF",
    };
    invoke_crash_hook(&ev);
    // Second invocation must be suppressed by atomic re-entrancy guard.
    invoke_crash_hook(&ev);
    assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(SEEN_VECTOR.load(Ordering::SeqCst), 14);
    clear_crash_hook();
    reset_crash_guard_for_test();

    // Verify ARM64 ESR_EL1 Data Abort (EC=0x25, WnR=1, DFSC=0x0F Permission Fault L3).
    assert_eq!(
        crate::aarch64_exception_class_name(0x25),
        "Data Abort (Same EL)"
    );
    let mut esr_out = StackString::<128>::new();
    let esr = (0x25u64 << 26) | (1 << 6) | 0x0F;
    crate::format_aarch64_esr(esr, &mut esr_out).unwrap();
    assert_eq!(
        esr_out.as_str(),
        "EC=0x25 (Data Abort (Same EL)) WRITE PERMISSION_FAULT(L3, FSC=0x0f)"
    );
}
