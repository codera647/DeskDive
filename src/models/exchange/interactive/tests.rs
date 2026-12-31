use super::*;
use crate::{
    audio::PlaybackPosition,
    config::{MemoryProfileId, MemoryRevision, MemorySnapshot},
    context::SessionContext,
    control::{Evidence, ExecutionEpoch, PointingCue, ProposalOrigin},
    desktop::Rect,
    host::ClientId,
    models::{
        CapabilityRole, ConnectionId, FrameRecipient, OutputId, PlaybackPrecision, ProfileConfig,
        Verdict, brain::qwen_omni_realtime::DashScopeRealtime, wire::realtime::OpenAiRealtime,
    },
    surface::SurfaceBindingRef,
};
use futures::{SinkExt, channel::mpsc};
use tokio::{
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_tungstenite::{WebSocketStream, accept_async, tungstenite::Message};

/// A Standard snapshot with a summary and reference memory.
pub(in crate::models) fn snapshot_with_memory() -> EpochSnapshot {
    EpochSnapshot {
        task_kind: TaskKind::Run,
        anchors: Default::default(),
        summary: "earlier turn".into(),
        memory: Some(MemorySnapshot {
            profile: MemoryProfileId::default(),
            revision: MemoryRevision(1),
            text: "remember this".into(),
        }),
    }
}

#[test]
fn base_instructions_come_first_and_speech_gets_none() {
    let prefix = snapshot_with_memory();
    for split in [false, true] {
        let parts = instruction_parts(&prefix, split, Some("BASE"));
        assert!(parts[0].starts_with("BASE\n"), "{split}");
        assert!(parts[0].contains("remember this"), "{split}");
        // A stable prefix keeps the growing summary out of the first part.
        assert_eq!(parts[0].contains("earlier turn"), !split);
        assert_eq!(parts.len(), if split { 2 } else { 1 });
    }
    assert!(instruction_parts(&prefix, false, None).is_empty());
    assert!(instruction_parts(&prefix, true, None).is_empty());
}

pub(in crate::models) fn ctx() -> Ctx {
    Ctx {
        session_id: "test".into(),
        generation_id: 1,
        command_origin: None,
        deadline: Instant::now() + Duration::from_secs(10),
        task_kind: TaskKind::Run,
        budget: None,
        memory: Default::default(),
        cancellation_token: Default::default(),
    }
}

pub(in crate::models) fn snapshot() -> ExchangeSnapshot {
    let origin = ProposalOrigin {
        session_id: "test".into(),
        epoch: ExecutionEpoch(2),
        generation_id: 3,
        turn_id: 4,
    };
    ExchangeSnapshot {
        response: ResponseBinding {
            exchange: ExchangeRef {
                connection_id: ConnectionId(1),
                prompt_epoch: EpochId(1),
                stream_turn: 1,
                exchange_id: 8,
            },
            origin: origin.clone(),
        },
        surface: SurfaceBindingRef {
            surface_id: 2,
            binding_generation: 1,
        },
        handover: Arc::new(
            SessionContext::default().handover(CapabilityRole::Brain, TaskKind::Run),
        ),
        deadline: Some(ctx().deadline),
        playback: None,
        playback_precision: PlaybackPrecision::Unknown,
        heard_revision: 0,
        tool: Some((
            "c".into(),
            StepRef {
                origin,
                proposal_id: 6,
                step_index: 0,
            },
        )),
    }
}

pub(in crate::models) fn observation(observation_id: u64, shade: u8) -> Observation {
    Observation {
        observation_id,
        captured_at: Instant::now(),
        bounds: Rect {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        },
        frame: Arc::new(image::RgbaImage::from_pixel(
            32,
            32,
            image::Rgba([shade, shade, shade, 255]),
        )),
        monitors: Vec::new(),
        active_window: None,
        pointer: None,
    }
}

#[test]
fn digest_reuse_needs_exact_scene_encoding_surface_recipient_and_upload() {
    use crate::desktop::{MonitorInfo, WindowInfo};
    let state = snapshot();
    let exchange = state.response.exchange;
    let sent = FrameSequence {
        stream_generation: 1,
        sequence: 1,
    };
    let next = FrameSequence {
        sequence: 2,
        ..sent
    };
    let mut source = observation(1, 0);
    source.active_window = Some(WindowInfo {
        id: "w".into(),
        title: "Draft".into(),
        app: None,
        editable: None,
        bounds: Some(source.bounds),
    });
    let screen = |source: &Observation| {
        Screen::new(
            &BrainVisual {
                source,
                scene_revision: 7,
            },
            Some(state.surface),
            Some((32, 16)),
        )
    };
    let delivery = FrameDelivery::inference(
        exchange,
        sent,
        state.surface.surface_id,
        1,
        FrameView::Clean,
    )
    .unwrap();
    let mut base = Baseline {
        screen: screen(&source),
        delivery,
        jpeg: Baseline::cache_jpeg("AQID".into()).unwrap(),
        pointable: true,
    };
    let mut fresh = observation(2, 0);
    fresh.active_window = source.active_window.clone();
    assert!(base.matches(&screen(&fresh), exchange, next));
    for change in 0..5 {
        let mut other = fresh.clone();
        match change {
            0 => other.bounds.x -= 1,
            1 => {
                other.frame = Arc::new(
                    image::RgbaImage::from_raw(16, 64, fresh.frame.as_raw().clone()).unwrap(),
                )
            }
            2 => other.monitors.push(MonitorInfo {
                id: "left".into(),
                bounds: other.bounds,
                primary: true,
                scale_factor: 1.25,
                work_area: None,
            }),
            3 => other.active_window.as_mut().unwrap().editable = Some(true),
            _ => other.active_window.as_mut().unwrap().title.push('*'),
        }
        let candidate = screen(&other);
        assert_eq!(candidate.digest, base.screen.digest);
        assert!(!base.matches(&candidate, exchange, next));
    }
    let mut changed = fresh.clone();
    Arc::make_mut(&mut changed.frame).get_pixel_mut(0, 0)[3] = 0;
    assert!(!base.matches(&screen(&changed), exchange, next));
    // Both colors round to zero luma. Advisory tile settings cannot alias
    // distinct clean uploads.
    let mut color = fresh.clone();
    Arc::make_mut(&mut color.frame).get_pixel_mut(0, 0)[2] = 4;
    for enabled in [false, true] {
        let mut gate = crate::frame::FrameGate::with_color_change_detection(enabled);
        gate.observe(&source);
        gate.mark_sent(1);
        gate.observe(&color);
        assert_eq!(gate.tile_luma_motion(), Some(Default::default()));
        assert_eq!(
            gate.tile_color_changes().map(|t| t[0][0]),
            enabled.then_some(true)
        );
        assert!(!base.matches(&screen(&color), exchange, next));
    }
    let mut candidate = screen(&fresh);
    candidate.source.revision += 1;
    assert!(!base.matches(&candidate, exchange, next));
    let mut candidate = screen(&fresh);
    candidate.surface.as_mut().unwrap().binding_generation += 1;
    assert!(!base.matches(&candidate, exchange, next));
    let mut candidate = screen(&fresh);
    candidate.limit = Some((16, 32));
    assert!(!base.matches(&candidate, exchange, next));
    let candidate = screen(&fresh);
    assert!(!base.matches(
        &candidate,
        ExchangeRef {
            stream_turn: 2,
            ..exchange
        },
        next
    ));
    assert!(!base.matches(&candidate, exchange, sent));
    base.delivery.view = FrameView::Decorated;
    assert!(!base.matches(&candidate, exchange, next));
    base.delivery = FrameDelivery {
        acknowledged_baseline: Some(sent),
        ..delivery
    };
    assert!(!base.matches(&candidate, exchange, next));
}

#[test]
fn clean_cache_caps_the_base64_payload() {
    for n in [262_143, 262_144, 262_145] {
        assert_eq!(Baseline::cache_jpeg("A".repeat(n)).is_ok(), n <= 262_144);
    }
}

#[tokio::test]
async fn clean_cache_promotes_only_after_flush_and_delivery_ack() {
    for (expire, lose_ack) in [(true, false), (false, true), (false, false)] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = client(&listener, "openai-realtime");
        let prefix = snapshot().handover;
        let (connected, mut peer) =
            tokio::join!(live.connect(true, &prefix.snapshot, None, false), async {
                let mut ws = accept_async(listener.accept().await.unwrap().0)
                    .await
                    .unwrap();
                write(&mut ws, json!({"type":"session.created"})).await;
                let setup = read(&mut ws).await;
                write(
                    &mut ws,
                    json!({"type":"session.updated","session":setup["session"]}),
                )
                .await;
                ws
            });
        let mut connection = connected.unwrap();
        let mut session = live.session(&connection, SessionMemory::default());
        session.epoch = Some(PromptEpoch {
            connection_id: ConnectionId(1),
            prompt_epoch: EpochId(1),
        });
        let mut destination = None;
        let mut events = Some(output(ctx(), |sink| {
            destination = Some(Destination::Brain(sink));
            async { Ok(()) }
        }));
        if lose_ack {
            drop(events.take());
        }
        let mut input = futures::stream::pending().boxed().peekable();
        let mut open = true;
        let mut context = ctx();
        session
            .handle_input(
                &context,
                &mut input,
                &mut connection,
                &mut open,
                Some(Instant::now()),
                Some(BrainInput::Observation {
                    observation: observation(1, 0),
                    scene_revision: 7,
                }),
            )
            .await
            .unwrap();
        session.delivery.encode(false).await;
        let encoded = session.delivery.take_ready(false).unwrap();
        assert!(session.baseline.is_none());
        if expire {
            context.deadline = Instant::now() - Duration::from_secs(1);
        }
        let result = session
            .publish(
                &context,
                &destination.unwrap(),
                &mut connection,
                &mut input,
                encoded,
            )
            .await;
        assert_eq!(session.images, u64::from(!expire));
        if expire || lose_ack {
            assert!(result.is_err());
            assert!(session.baseline.is_none());
            assert_eq!(session.scene.observation_id, None);
        } else {
            result.unwrap();
            assert!(matches!(
                events.unwrap().next().await.unwrap().unwrap(),
                BrainEvent::FrameDelivery {
                    delivery: crate::frame::FrameDelivery::Sent(1),
                    ..
                }
            ));
            let base = session.baseline.unwrap();
            assert_eq!(base.delivery.source.observation_id.get(), 1);
            assert_eq!(
                read(&mut peer).await["item"]["content"][0]["image_url"],
                format!("data:image/jpeg;base64,{}", base.jpeg)
            );
        }
    }
}

#[test]
fn negotiated_capabilities_limit_declarations_and_reject_required_tools() {
    let session = negotiate(
        &json!({"id":"peer","capabilities":{
            "tools":false,"vision":true,"max_fps":5,"max_image_size":[640,480],
            "usage":"cumulative","resume":true,"no_store":true
        }}),
        InteractiveCapabilities {
            vision: true,
            tools: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(session.engine_session.as_deref(), Some("peer"));
    let caps = session.capabilities;
    assert!(caps.vision && !caps.audio_input && !caps.tools && caps.resume && caps.no_store);
    assert_eq!(caps.max_image_size, Some((640, 480)));
    assert_eq!(caps.max_fps, Some(5));
    assert_eq!(caps.usage, UsageScope::Cumulative);
    assert!(
        caps.validate(false, false, PlaybackPrecision::Unknown)
            .is_ok()
    );
    assert!(matches!(
        caps.validate(true, false, PlaybackPrecision::Confirmed),
        Err(ModelError::Config(_))
    ));
    assert!(!caps.image_ready(true, true));
}

#[tokio::test]
async fn route_binding_checks_tool_and_playback_requirements_after_setup() {
    for (tools, strict, allowed) in [
        (Some(false), false, true),
        (None, false, true),
        (Some(true), false, false),
        (None, true, false),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut live = client(&listener, "openai-realtime");
        live.tools = tools;
        live.strict_confirmed_playback = strict;
        let prefix = snapshot().handover;
        let (result, ()) = tokio::join!(live.connect(true, &prefix.snapshot, None, false), async {
            let mut ws = accept_async(listener.accept().await.unwrap().0)
                .await
                .unwrap();
            write(&mut ws,json!({"type":"session.created","session":{"id":"s","capabilities":{"tools":false}}})).await;
            let update = read(&mut ws).await;
            assert!(update["session"].get("tools").is_none());
            write(&mut ws, json!({"type":"session.updated","session":{}})).await;
        });
        if allowed {
            assert!(!result.unwrap().capabilities.tools);
        } else {
            assert!(matches!(result, Err(ModelError::Config(_))));
        }
    }
}

#[test]
fn replacing_a_successor_leaves_both_upload_clocks_unchanged() {
    let mut sessions = [8, 8].map(|fps| Session {
        capabilities: InteractiveCapabilities {
            vision: true,
            ..Default::default()
        },
        pacer: FramePacer::new(fps),
        ..Default::default()
    });
    let now = Instant::now();
    for session in &mut sessions {
        session.pacer.request(CapturePriority::Inference);
        FramePacer::next_recipient([((), &mut session.pacer)], now).unwrap();
        session.queue_frame(observation(1, 0), 7);
    }
    sessions[0].queue_frame(observation(2, 40), 7);
    assert_eq!(sessions[0].pacer.coalesced(), 1);
    assert_eq!(sessions[0].pacer.congestion_drops(), 0);
    assert_eq!(sessions[1].pacer.coalesced(), 0);
    assert_eq!(
        sessions[0].pacer.due_at(now),
        Some(now + Duration::from_millis(125))
    );
    assert_eq!(
        sessions[1].pacer.due_at(now),
        Some(now + Duration::from_millis(125))
    );
}

#[tokio::test]
async fn retirement_notifies_owner_before_a_stalled_cancel_write() {
    let stalled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let called = stalled.clone();
    let (resume, blocked) = tokio::sync::oneshot::channel();
    let mut events = output(ctx(), move |events| async move {
        let mut session = Session {
            active: Some(snapshot().response),
            answer: "draft".into(),
            ..Default::default()
        };
        session.folded.append("settled action".into());
        session
            .interrupt(&events, async {
                called.store(true, std::sync::atomic::Ordering::SeqCst);
                blocked.await.unwrap();
                Ok(())
            })
            .await?;
        assert!(session.active.is_none() && session.answer.is_empty());
        assert_eq!(session.folded.summary(), "settled action");
        Ok(())
    });
    assert_eq!(
        events.next().await.unwrap().unwrap(),
        BrainEvent::Interrupted
    );
    assert!(!stalled.load(std::sync::atomic::Ordering::SeqCst));
    assert!(events.next().now_or_never().is_none());
    assert!(stalled.load(std::sync::atomic::Ordering::SeqCst));
    resume.send(()).unwrap();
    assert!(events.next().await.is_none());
}

#[test]
fn execution_receipt_is_not_post_action_evidence() {
    let after = Instant::now();
    let target = PostAction::After {
        before: Some(1),
        completed: after,
    };
    assert!(!target.accepts(&observation(1, 0)));
    let mut frame = observation(2, 0);
    frame.captured_at = after - Duration::from_millis(1);
    assert!(!target.accepts(&frame));
    frame.captured_at = after;
    assert!(target.accepts(&frame));
    let mut result = json!({"status":"executed"});
    Session::delivery_failure(&mut result, RefusalCode::FrameDeliveryUnavailable);
    assert_eq!(
        result,
        json!({"status":"executed","frame_delivery":"frame_delivery_unavailable","retryable":false})
    );
}

#[tokio::test(start_paused = true)]
async fn tap_and_marks_cannot_resume_a_turn_and_the_turn_deadline_wins() {
    let state = snapshot();
    let mut wait = VisualWait {
        command_id: "c".into(),
        target: PostAction::Verified(2),
        deadline: Instant::now() + Duration::from_millis(90),
        step: state.tool.map(|(_, s)| s),
        read_only: None,
        expected: None,
        pending: None,
        offered: None,
        answer: None,
    };
    let offered = FrameSequence {
        stream_generation: 1,
        sequence: 1,
    };
    let active = &state.response;
    wait.offer(&observation(2, 0), 7, active.exchange, 2, offered);
    let clean = FrameDelivery {
        recipient: FrameRecipient::Inference(active.exchange),
        frame: offered,
        source: wait.pending.as_ref().unwrap().expected,
        view: FrameView::Clean,
        acknowledged_baseline: None,
    };
    let ready = |ack| wait.ready(Some(active), 7, ack, None);
    assert_eq!(
        ready(FrameDelivery {
            recipient: FrameRecipient::FrameTap(ClientId(uuid::Uuid::nil())),
            ..clean
        }),
        Ok(false)
    );
    assert_eq!(
        ready(FrameDelivery {
            view: FrameView::Decorated,
            ..clean
        }),
        Ok(false)
    );
    assert_eq!(ready(clean), Ok(true));
    tokio::time::advance(Duration::from_millis(90)).await;
    assert_eq!(ready(clean), Err(RefusalCode::FrameDeliveryTimeout));
}

#[tokio::test(start_paused = true)]
async fn task_seam_read_only_visual_wait_requires_matching_response_source_and_revision() {
    let active = snapshot().response;
    let mut wait = VisualWait {
        command_id: "inspect".into(),
        target: PostAction::Verified(9),
        deadline: Instant::now() + Duration::from_millis(200),
        step: None,
        pending: None,
        offered: None,
        answer: None,
        read_only: Some(active.clone()),
        expected: None,
    };
    let frame = FrameSequence {
        stream_generation: 1,
        sequence: 4,
    };
    wait.offer(&observation(9, 0), 7, active.exchange, 2, frame);
    assert!(wait.step.is_none() && wait.pending.is_none());
    let ack = FrameDelivery::inference(active.exchange, frame, 2, 9, FrameView::Clean).unwrap();
    assert_eq!(wait.ready(Some(&active), 7, ack, None), Ok(true));
    let mut other = active.clone();
    other.exchange.stream_turn += 1;
    assert_eq!(
        wait.ready(Some(&other), 7, ack, None),
        Err(RefusalCode::FrameDeliveryUnavailable)
    );
    assert_eq!(
        wait.ready(Some(&active), 8, ack, None),
        Err(RefusalCode::FrameDeliveryUnavailable)
    );
    let wrong = FrameDelivery::inference(active.exchange, frame, 3, 9, FrameView::Clean).unwrap();
    assert_eq!(wait.ready(Some(&active), 7, wrong, None), Ok(false));
    tokio::time::advance(Duration::from_millis(200)).await;
    assert_eq!(
        wait.ready(Some(&active), 7, ack, None),
        Err(RefusalCode::FrameDeliveryTimeout)
    );
}

#[test]
fn socket_reuse_requires_both_exact_origin_and_exchange() {
    let initial = snapshot();
    let (tx, owner) = ExchangeContext::open(initial.clone(), || None, ExchangeContext::current);
    let mut session = Session {
        owner,
        active: Some(initial.response.clone()),
        surface: Some(initial.surface),
        epoch: Some(PromptEpoch {
            connection_id: ConnectionId(1),
            prompt_epoch: EpochId(1),
        }),
        ..Default::default()
    };
    assert!(session.eligible());
    for change in 0..4 {
        let mut next = initial.clone();
        match change {
            0 => next.response.origin.epoch.0 += 1,
            1 => next.response.origin.generation_id += 1,
            2 => next.response.exchange.exchange_id += 1,
            _ => next.response.exchange.stream_turn += 1,
        }
        tx.send_replace(next);
        session.bind_response();
        assert!(session.stale_response(Some("old")));
        assert!(!session.eligible());
    }
    drop(tx);
    assert!(!session.eligible());
}

#[test]
fn playback_can_drain_after_terminal_without_rebinding_tool_authority() {
    let key = PlaybackKey {
        epoch: EpochId(1),
        output_id: OutputId(3),
    };
    let mut state = snapshot();
    state.playback = Some(key);
    let draining = Some(state.response.clone());
    let (tx, owner) = ExchangeContext::open(
        state,
        move || {
            Some(PlaybackPosition {
                key,
                samples: 240,
                precision: PlaybackPrecision::Confirmed,
            })
        },
        ExchangeContext::current,
    );
    let mut session = Session {
        owner,
        playback: Playback {
            draining,
            ..Default::default()
        },
        capabilities: InteractiveCapabilities {
            audio_output: true,
            truncate: true,
            ..Default::default()
        },
        ..Default::default()
    };
    session.playback.audio(Some(("item".into(), 0)), 960);
    assert!(matches!(
        session.playback_report(true),
        Some(Outbound::Truncate {
            audio_end_ms: 10,
            ..
        })
    ));
    assert!(!session.eligible());
    tx.send_modify(|s| s.response.exchange.stream_turn += 1);
    assert!(session.playback_report(true).is_none());
}

#[test]
fn playback_needs_the_real_key_and_position_and_respects_strict_precision() {
    let key = PlaybackKey {
        epoch: EpochId(1),
        output_id: OutputId(2),
    };
    let mut caps = InteractiveCapabilities {
        audio_output: true,
        truncate: true,
        ..Default::default()
    };
    for precision in [
        PlaybackPrecision::Unknown,
        PlaybackPrecision::Estimated,
        PlaybackPrecision::Confirmed,
    ] {
        let (tx, owner) = ExchangeContext::open(
            snapshot(),
            move || {
                Some(PlaybackPosition {
                    key,
                    samples: 245,
                    precision,
                })
            },
            ExchangeContext::current,
        );
        let owner = owner.unwrap();
        let mut playback = Playback::default();
        playback.audio(Some(("audio".into(), 1)), 4800);
        assert!(caps.validate(false, false, precision).is_ok());
        assert_eq!(
            caps.validate(false, true, precision).is_ok(),
            precision == PlaybackPrecision::Confirmed
        );
        assert!(playback.report(&owner, key, caps, false).is_none());
        let cutoff = playback.report(&owner, key, caps, true);
        assert_eq!(
            matches!(
                cutoff,
                Some(Outbound::Truncate {
                    audio_end_ms: 10,
                    ..
                })
            ),
            precision != PlaybackPrecision::Unknown
        );
        caps.cumulative_ack = true;
        playback.engine_turn = Some("turn".into());
        assert_eq!(
            matches!(
                playback.report(&owner, key, caps, false),
                Some(Outbound::Playback { samples: 245, .. })
            ),
            precision != PlaybackPrecision::Unknown
        );
        assert!(playback.report(&owner, key, caps, false).is_none());
        assert!(
            playback
                .report(
                    &owner,
                    PlaybackKey {
                        output_id: OutputId(3),
                        ..key
                    },
                    caps,
                    true
                )
                .is_none()
        );
        caps.cumulative_ack = false;
        drop(tx);
    }
}

#[test]
fn raw_playback_keeps_three_samples_and_rejects_unknown_zero() {
    let key = PlaybackKey {
        epoch: EpochId(7),
        output_id: OutputId(41),
    };
    let caps = InteractiveCapabilities {
        audio_output: true,
        truncate: true,
        ..Default::default()
    };
    let pos = PlaybackPosition {
        key,
        samples: 3,
        precision: PlaybackPrecision::Confirmed,
    };
    let report = |p| PlaybackReport::from_raw_position(caps, key, p, 4, true);
    assert_eq!(report(pos), Some(PlaybackReport::Truncate(pos)));
    let zero = PlaybackPosition { samples: 0, ..pos };
    assert_eq!(report(zero), Some(PlaybackReport::Truncate(zero)));
    assert_eq!(
        report(PlaybackPosition {
            precision: PlaybackPrecision::Unknown,
            ..zero
        }),
        None
    );
    assert_eq!(report(PlaybackPosition { samples: 5, ..pos }), None);
    assert_eq!(
        report(PlaybackPosition {
            key: PlaybackKey {
                epoch: EpochId(6),
                ..key
            },
            ..pos
        }),
        None
    );
}

const WAIT: Duration = Duration::from_secs(3);
type Peer = WebSocketStream<TcpStream>;

pub(in crate::models) async fn read<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
) -> Value {
    let packet = timeout(WAIT, ws.next()).await.unwrap().unwrap().unwrap();
    serde_json::from_slice(&packet.into_data()).unwrap()
}

pub(in crate::models) async fn write<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    packet: Value,
) {
    ws.send(Message::text(packet.to_string())).await.unwrap();
}

struct Client {
    ws: Peer,
    input: mpsc::UnboundedSender<BrainInput>,
    events: mpsc::UnboundedReceiver<BrainEvent>,
    epoch: PromptEpoch,
}

fn client(listener: &TcpListener, dialect: &str) -> Live {
    let profile: ProfileConfig = serde_json::from_value(json!({
        "adapter": dialect,
        "endpoint": format!("ws://{}",listener.local_addr().unwrap()),
        "model":"live"
    }))
    .unwrap();
    match dialect {
        "gemini-live" => Live::new(&profile, None),
        "qwen-omni-realtime" => DashScopeRealtime::client(&profile, None, MotorMode::Direct),
        _ => OpenAiRealtime::client(&profile, None, MotorMode::Direct, false),
    }
    .unwrap()
}

impl Client {
    async fn open(dialect: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = client(&listener, dialect);
        let (input, rx) = mpsc::unbounded();
        let (state, mut stream) = ExchangeContext::open(
            snapshot(),
            || None,
            || Brain::open(&live, ctx(), rx.boxed()),
        );
        let (tx, mut events) = mpsc::unbounded();
        tokio::spawn(async move {
            while let Some(event) = stream.next().await {
                let event = event.unwrap();
                if let BrainEvent::EpochStarted {
                    connection_id,
                    prompt_epoch,
                } = event
                {
                    state.send_modify(|s| {
                        s.response.exchange.connection_id = connection_id;
                        s.response.exchange.prompt_epoch = prompt_epoch;
                    });
                }
                if tx.unbounded_send(event).is_err() {
                    break;
                }
            }
        });
        let mut ws = accept_async(timeout(WAIT, listener.accept()).await.unwrap().unwrap().0)
            .await
            .unwrap();
        if dialect == "gemini-live" {
            assert!(read(&mut ws).await["setup"]["tools"].is_array());
            write(&mut ws, json!({"setupComplete":{}})).await;
        } else {
            write(&mut ws, json!({"type":"session.created"})).await;
            let setup = read(&mut ws).await;
            write(
                &mut ws,
                json!({"type":"session.updated","session":setup["session"]}),
            )
            .await;
        }
        let BrainEvent::EpochStarted {
            connection_id,
            prompt_epoch,
        } = timeout(WAIT, events.next()).await.unwrap().unwrap()
        else {
            panic!()
        };
        Self {
            ws,
            input,
            events,
            epoch: PromptEpoch {
                connection_id,
                prompt_epoch,
            },
        }
    }

    fn offer(&self, observation: Observation) {
        self.input
            .unbounded_send(BrainInput::Observation {
                observation,
                scene_revision: 7,
            })
            .unwrap();
    }

    async fn next(&mut self) -> BrainEvent {
        timeout(WAIT, self.events.next()).await.unwrap().unwrap()
    }

    async fn click(&mut self, gemini: bool) {
        let args = json!({"target":{"point":{"x":0.3,"y":0.4}}});
        let packet = if gemini {
            json!({"toolCall":{"functionCalls":[{"id":"c","name":"click","args":args}]}})
        } else {
            json!({"type":"response.done","response":{"id":"old","status":"completed","output":[
                {"type":"function_call","call_id":"c","name":"click","arguments":args.to_string()}]}})
        };
        write(&mut self.ws, packet).await;
        let BrainEvent::Update { envelope, .. } = self.next().await else {
            panic!()
        };
        assert_eq!(envelope.generation_id, 3);
        self.input
            .unbounded_send(BrainInput::ToolResult {
                command_id: "c".into(),
                result: ResultMsg::Verified(Evidence {
                    observation_id: 2,
                    verdict: Verdict::Confirmed {
                        reason: String::new(),
                    },
                    elapsed: Duration::ZERO,
                }),
            })
            .unwrap();
        if !gemini {
            assert_eq!(read(&mut self.ws).await["item"]["call_id"], "c");
        }
    }
}

#[tokio::test]
async fn delayed_repaint_keeps_microphone_live_and_precedes_each_trigger() {
    for dialect in ["gemini-live", "openai-realtime", "qwen-omni-realtime"] {
        let mut client = Client::open(dialect).await;
        let gemini = dialect == "gemini-live";
        client.click(gemini).await;
        client.offer(observation(1, 0));
        client
            .input
            .unbounded_send(BrainInput::Audio(vec![1, 2]))
            .unwrap();
        let audio = read(&mut client.ws).await;
        assert!(
            audio["realtimeInput"]["audio"].is_object()
                || audio["type"] == "input_audio_buffer.append"
        );
        assert!(
            timeout(Duration::from_millis(30), client.ws.next())
                .await
                .is_err()
        );
        client.offer(observation(2, 200));
        let frame = read(&mut client.ws).await;
        assert!(
            frame["clientContent"]["turns"][0]["parts"][0]["inlineData"]["mimeType"]
                == "image/jpeg"
                || frame["realtimeInput"]["video"].is_object()
                || frame["item"]["content"][0]["type"] == "input_image"
                || frame["type"] == "input_image_buffer.append"
        );
        let trigger = read(&mut client.ws).await;
        assert!(if gemini {
            trigger["toolResponse"]["functionResponses"][0]["id"] == "c"
        } else {
            trigger["type"] == "response.create"
        });
        assert!(matches!(
            client.next().await,
            BrainEvent::FrameReceipt { delivery, .. } if delivery.view == FrameView::Clean && delivery.source.observation_id.get() == 2
        ));
    }
}

#[tokio::test]
async fn unchanged_clean_baseline_resumes_without_a_second_upload() {
    let mut client = Client::open("openai-realtime").await;
    client.offer(observation(1, 0));
    read(&mut client.ws).await;
    assert!(matches!(
        client.next().await,
        BrainEvent::FrameReceipt { delivery, .. } if delivery.view == FrameView::Clean && delivery.source.observation_id.get() == 1
    ));
    client.click(false).await;
    client.offer(observation(2, 0));
    assert_eq!(read(&mut client.ws).await["type"], "response.create");
    assert!(matches!(
        client.next().await,
        BrainEvent::FrameReceipt { delivery, .. } if delivery.acknowledged_baseline.is_some() && delivery.source.observation_id.get() == 2
    ));
}

#[tokio::test]
async fn timeout_preserves_execution_and_does_not_retry() {
    let mut client = Client::open("gemini-live").await;
    let start = Instant::now();
    client.click(true).await;
    let answer = read(&mut client.ws).await;
    assert!(start.elapsed() >= Duration::from_secs(1));
    let result = &answer["toolResponse"]["functionResponses"][0]["response"]["result"];
    assert_eq!(result["status"], "verified");
    assert_eq!(result["frame_delivery"], "frame_delivery_timeout");
    assert_eq!(result["retryable"], false);
}

#[tokio::test]
async fn consecutive_requests_can_each_be_interrupted_before_created() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (input, mut events) = stream_client(&client(&listener, "openai-realtime"));
    let (mut ws, session) = accept_session(&listener).await;
    write(&mut ws, json!({"type":"session.updated","session":session})).await;
    let mut next = async || {
        timeout(WAIT, events.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
    };
    assert!(matches!(next().await, BrainEvent::EpochStarted { .. }));

    let request = async |ws: &mut Peer, prompt: &str| {
        input
            .unbounded_send(BrainInput::Text(prompt.into()))
            .unwrap();
        assert_eq!(read(ws).await["item"]["content"][0]["text"], prompt);
        assert_eq!(read(ws).await["type"], "response.create");
    };
    request(&mut ws, "A").await;
    write(&mut ws, json!({"type":"input_audio_buffer.speech_started"})).await;
    assert_eq!(next().await, BrainEvent::Interrupted);
    write(
        &mut ws,
        json!({"type":"response.done","response":{"status":"cancelled"}}),
    )
    .await;

    request(&mut ws, "B").await;
    write(&mut ws, json!({"type":"input_audio_buffer.speech_started"})).await;
    write(
        &mut ws,
        json!({"type":"response.created","response":{"id":"b"}}),
    )
    .await;
    write(
        &mut ws,
        json!({"type":"response.done","response":{"id":"b","status":"completed","output":[
            {"type":"function_call","call_id":"late","name":"inspect","arguments":"{}"}
        ]}}),
    )
    .await;
    assert_eq!(next().await, BrainEvent::Interrupted);

    request(&mut ws, "C").await;
    for (id, delta) in [("b", "late"), ("c", "fresh")] {
        write(
            &mut ws,
            json!({"type":"response.output_text.delta","response_id":id,"delta":delta}),
        )
        .await;
    }
    assert_eq!(next().await, BrainEvent::TextDelta("fresh".into()));
}

#[tokio::test]
async fn barge_in_discards_the_pending_trigger_even_after_speech_stop() {
    let mut client = Client::open("openai-realtime").await;
    client.click(false).await;
    write(
        &mut client.ws,
        json!({"type":"input_audio_buffer.speech_started"}),
    )
    .await;
    assert_eq!(client.next().await, BrainEvent::Interrupted);
    write(
        &mut client.ws,
        json!({"type":"input_audio_buffer.speech_stopped"}),
    )
    .await;
    client.offer(observation(2, 255));
    assert!(
        timeout(Duration::from_millis(100), client.ws.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn physical_f8_replaces_hint_then_releases_to_the_clean_source() {
    let mut client = Client::open("openai-realtime").await;
    let source = observation(1, 32);
    client.offer(source.clone());
    let clean = read(&mut client.ws).await;
    assert!(matches!(
        client.next().await,
        BrainEvent::FrameReceipt { delivery, .. } if delivery.view == FrameView::Clean && delivery.source.observation_id.get() == 1
    ));
    let mut moved = source.clone();
    moved.bounds.x = -250;
    client
        .input
        .unbounded_send(BrainInput::Pointing {
            epoch: client.epoch,
            observation: moved,
            scene_revision: 7,
            cue: PointingCue {
                observation_id: 1,
                point: Some(NormPoint { x: 0.6, y: 0.4 }),
                region: None,
            },
        })
        .unwrap();
    assert!(
        timeout(Duration::from_millis(50), client.ws.next())
            .await
            .is_err()
    );
    let cue = |point| {
        client
            .input
            .unbounded_send(BrainInput::Pointing {
                epoch: client.epoch,
                observation: source.clone(),
                scene_revision: 7,
                cue: PointingCue {
                    observation_id: 1,
                    point,
                    region: None,
                },
            })
            .unwrap()
    };
    cue(Some(NormPoint { x: 0.2, y: 0.3 }));
    let hint = read(&mut client.ws).await;
    cue(Some(NormPoint { x: 0.8, y: 0.9 }));
    let physical = read(&mut client.ws).await;
    assert_ne!(physical, hint);
    assert_ne!(physical, clean);
    cue(None);
    assert_eq!(read(&mut client.ws).await, clean);
    for view in [
        FrameView::Decorated,
        FrameView::Decorated,
        FrameView::CleanPostPointing,
    ] {
        assert!(
            matches!(client.next().await, BrainEvent::FrameReceipt {delivery,..} if delivery.view == view && delivery.source.observation_id.get() == 1)
        );
    }
    assert!(
        timeout(Duration::from_millis(50), client.events.next())
            .await
            .is_err()
    );
    assert!(
        timeout(Duration::from_millis(50), client.ws.next())
            .await
            .is_err()
    );
}

pub(in crate::models) fn stream_client(
    live: &dyn Brain,
) -> (
    mpsc::UnboundedSender<BrainInput>,
    mpsc::UnboundedReceiver<Result<BrainEvent, ModelError>>,
) {
    let (input, rx) = mpsc::unbounded();
    let (tx, events) = mpsc::unbounded();
    let mut stream = Brain::open(live, ctx(), rx.boxed());
    tokio::spawn(async move {
        while let Some(event) = stream.next().await {
            if tx.unbounded_send(event).is_err() {
                break;
            }
        }
    });
    (input, events)
}

pub(in crate::models) async fn accept_session(listener: &TcpListener) -> (Peer, Value) {
    let mut ws = accept_async(timeout(WAIT, listener.accept()).await.unwrap().unwrap().0)
        .await
        .unwrap();
    write(&mut ws, json!({"type":"session.created"})).await;
    let update = read(&mut ws).await;
    assert_eq!(update["type"], "session.update");
    (ws, update["session"].clone())
}

#[tokio::test]
async fn initial_reference_fills_only_an_absent_owner_snapshot() {
    for cleared in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = client(&listener, "openai-realtime");
        let mut context = ctx();
        context.memory.enabled = true;
        context.memory.snapshot = snapshot_with_memory().memory;
        let mut state = snapshot();
        if cleared {
            let mut empty = context.memory.snapshot.clone().unwrap();
            empty.text.clear();
            Arc::make_mut(&mut state.handover).snapshot.memory = Some(empty);
        }
        let (_input, rx) = mpsc::unbounded();
        let (_owner, mut events) =
            ExchangeContext::open(state, || None, || Brain::open(&live, context, rx.boxed()));
        let setup = async {
            let (mut ws, config) = accept_session(&listener).await;
            assert_eq!(
                config["instructions"]
                    .as_str()
                    .unwrap()
                    .contains("remember this"),
                !cleared
            );
            write(&mut ws, json!({"type":"session.updated","session":config})).await;
            ws
        };
        let (epoch, _socket) = tokio::join!(events.next(), setup);
        assert!(matches!(epoch, Some(Ok(BrainEvent::EpochStarted { .. }))));
    }
}

#[tokio::test]
async fn setup_preserves_opening_audio_and_rejects_overflow_before_actions() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    for overflow in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = client(&listener, "openai-realtime");
        let (input, mut events) = stream_client(&live);
        let (mut ws, config) = accept_session(&listener).await;
        let mut pcm = vec![0i16; 128_000];
        pcm[0] = -500;
        pcm[127_999] = 500;
        input.unbounded_send(BrainInput::Audio(pcm)).unwrap();
        if overflow {
            input.unbounded_send(BrainInput::Audio(vec![1])).unwrap();
            assert!(
                matches!(timeout(WAIT, events.next()).await.unwrap(), Some(Err(ModelError::Unavailable(message))) if message.contains("repeat"))
            );
            assert!(events.next().await.is_none());
            assert!(!matches!(ws.next().await, Some(Ok(Message::Text(_)))));
            continue;
        }
        assert!(timeout(Duration::from_millis(50), ws.next()).await.is_err());
        write(&mut ws, json!({"type":"session.updated","session":config})).await;
        assert!(matches!(
            events.next().await,
            Some(Ok(BrainEvent::EpochStarted { .. }))
        ));
        let mut bytes = Vec::new();
        while bytes.len() < 384_000 {
            let packet = read(&mut ws).await;
            assert_eq!(packet["type"], "input_audio_buffer.append");
            bytes.extend(STANDARD.decode(packet["audio"].as_str().unwrap()).unwrap());
        }
        assert_eq!(bytes.len(), 384_000);
        assert_eq!(&bytes[..2], &(-500i16).to_le_bytes());
        assert_eq!(&bytes[bytes.len() - 2..], &500i16.to_le_bytes());
    }
}

#[tokio::test]
async fn single_slot_rotation_drains_closes_and_verifies_before_advancing() {
    for (window, rotate, fail) in [
        (8192, 6144, false),
        (16384, 12288, false),
        (8192, 6144, true),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut live = client(&listener, "openai-realtime");
        live.context_window = Some(window);
        let (input, mut events) = stream_client(&live);
        let (mut old, mut setup) = accept_session(&listener).await;
        setup["capabilities"] = json!({"usage":"live"});
        write(&mut old, json!({"type":"session.updated","session":setup})).await;
        let Some(Ok(BrainEvent::EpochStarted {
            connection_id,
            prompt_epoch,
        })) = events.next().await
        else {
            panic!()
        };
        let terminal = |id: &str, n| json!({"type":"response.done","response":{"status":"completed","id":id,"usage":{"input_tokens":n}}});
        write(&mut old, terminal("a", rotate - 1)).await;
        assert_eq!(
            events.next().await.unwrap().unwrap(),
            BrainEvent::UtteranceComplete
        );
        if fail {
            write(
                &mut old,
                json!({"type":"response.done","response":{
                    "id":"change","status":"completed","output":[{
                        "type":"function_call","call_id":"one-time-call","name":"text",
                        "arguments":r#"{"text":"submit once"}"#
                    }]
                }}),
            )
            .await;
            let Some(Ok(BrainEvent::Update { envelope, .. })) = events.next().await else {
                panic!()
            };
            input
                .unbounded_send(BrainInput::ToolResult {
                    command_id: envelope.command_id,
                    result: ResultMsg::Verified(Evidence {
                        observation_id: 2,
                        verdict: Verdict::Confirmed {
                            reason: "changed".into(),
                        },
                        elapsed: Duration::ZERO,
                    }),
                })
                .unwrap();
            input
                .unbounded_send(BrainInput::Observation {
                    observation: observation(2, 70),
                    scene_revision: 2,
                })
                .unwrap();
            assert_eq!(read(&mut old).await["item"]["call_id"], "one-time-call");
            assert_eq!(
                read(&mut old).await["item"]["content"][0]["type"],
                "input_image"
            );
            assert_eq!(read(&mut old).await["type"], "response.create");
            assert!(matches!(
                events.next().await,
                Some(Ok(BrainEvent::FrameDelivery { .. }))
            ));
        }
        write(&mut old, terminal("b", rotate)).await;
        assert_eq!(
            events.next().await.unwrap().unwrap(),
            BrainEvent::UtteranceComplete
        );
        let Some(Ok(BrainEvent::BarrierReady(rotation))) =
            timeout(WAIT, events.next()).await.unwrap()
        else {
            panic!()
        };
        assert_eq!(rotation.reason, EpochRotationReason::ContextBudget);
        assert!(
            timeout(Duration::from_millis(50), listener.accept())
                .await
                .is_err()
        );
        input
            .unbounded_send(BrainInput::RotateEpoch(rotation))
            .unwrap();
        assert!(matches!(
            timeout(WAIT, old.next()).await.unwrap(),
            Some(Ok(Message::Close(_)))
        ));
        let (mut next, update) = accept_session(&listener).await;
        assert!(events.try_recv().is_err());
        if fail {
            assert!(!update.to_string().contains("one-time-call"));
            assert!(!update.to_string().contains("submit once"));
            write(&mut next, json!({"type":"error"})).await;
            assert!(matches!(
                events.next().await,
                Some(Err(ModelError::Protocol(_)))
            ));
            assert_eq!(live.usage.snapshot().rotations, 0);
            assert!(events.next().await.is_none());
            assert!(!matches!(next.next().await, Some(Ok(Message::Text(_)))));
        } else {
            write(
                &mut next,
                json!({"type":"session.updated","session":update}),
            )
            .await;
            assert!(
                matches!(events.next().await,Some(Ok(BrainEvent::EpochStarted{connection_id:new,prompt_epoch:epoch})) if new!=connection_id && epoch.0==prompt_epoch.0+1)
            );
            assert_eq!(live.usage.snapshot().rotations, 1);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn local_capture_keeps_fifteen_slots_under_one_upload_per_second() {
    let state = snapshot();
    let exchange = state.response.exchange;
    let (tx, owner) = ExchangeContext::open(state, || None, || ExchangeContext::current().unwrap());
    let mut session = Session {
        owner: Some(owner),
        surface: Some(snapshot().surface),
        active: Some(snapshot().response),
        capabilities: InteractiveCapabilities {
            vision: true,
            image_prerequisite: Some(crate::models::ImagePrerequisite::None),
            max_fps: Some(1),
            ..Default::default()
        },
        pacer: FramePacer::new(1),
        ..Default::default()
    };
    let start = Instant::now();
    session.pacer.started(start);
    let mut previous = None;
    for id in 1..=15 {
        let request = ExchangeContext::with_frame_demand(true, async {
            let due = session.demand_at().unwrap();
            tokio::time::sleep_until(due).await;
            session.request_frame();
            std::future::pending::<()>().await
        })
        .await;
        assert_eq!(request, Err(exchange));
        if let Some(last) = previous {
            assert!(Instant::now() - last >= Duration::from_nanos(66_666_667));
        }
        previous = Some(Instant::now());
        session.queue_frame(observation(id, id as u8), 1);
        session.admit_latest(None);
        assert!(session.delivery.idle());
    }
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!(session.pacer.coalesced(), 14);
    assert_eq!(session.pacer.congestion_drops(), 0);
    assert_eq!(session.latest.as_ref().unwrap().0.observation_id, 15);
    assert_eq!(
        ExchangeContext::with_frame_demand(false, async { session.demand_at() }).await,
        Ok(None)
    );
    tx.send_modify(|state| state.response.exchange.exchange_id += 1);
    assert_eq!(
        ExchangeContext::with_frame_demand(true, async { session.demand_at() }).await,
        Ok(None)
    );
}

#[tokio::test(start_paused = true)]
async fn post_action_after_wait_keeps_demanding_frames_after_a_missed_capture() {
    for max_fps in [Some(1), None] {
        let now = Instant::now();
        let mut state = snapshot();
        state.deadline = Some(now + Duration::from_secs(5));
        let exchange = state.response.exchange;
        let surface = state.surface;
        let active = state.response.clone();
        let (_tx, owner) =
            ExchangeContext::open(state, || None, || ExchangeContext::current().unwrap());
        let mut session = Session {
            owner: Some(owner),
            surface: Some(surface),
            active: Some(active),
            capabilities: InteractiveCapabilities {
                vision: true,
                image_prerequisite: Some(crate::models::ImagePrerequisite::None),
                max_fps,
                ..Default::default()
            },
            pacer: max_fps.map_or_else(FramePacer::default, FramePacer::new),
            visual: Some(VisualWait {
                command_id: "c".into(),
                target: PostAction::After {
                    before: Some(1),
                    completed: now,
                },
                deadline: now + Duration::from_secs(1),
                step: None,
                pending: None,
                read_only: None,
                expected: None,
                offered: None,
                answer: None,
            }),
            ..Default::default()
        };
        session
            .capture
            .kick(CapturePriority::VerificationOrContinuation);
        let first = ExchangeContext::with_frame_demand(true, async {
            let due = session.demand_at().unwrap();
            tokio::time::sleep_until(due).await;
            session.request_frame();
            std::future::pending::<()>().await
        })
        .await;
        assert_eq!(first, Err(exchange), "max_fps={max_fps:?}");
        let first_at = Instant::now();

        // Simulate a dropped or failed demanded frame capture (no observation delivered).
        let retry_due =
            ExchangeContext::with_frame_demand(true, async { session.demand_at() }).await;
        let retry_due = retry_due
            .unwrap()
            .unwrap_or_else(|| panic!("expected retry demand for max_fps={max_fps:?}"));
        assert!(retry_due >= first_at + Duration::from_nanos(66_666_667));
        assert!(retry_due < now + Duration::from_secs(1));
        let second = ExchangeContext::with_frame_demand(true, async {
            tokio::time::sleep_until(retry_due).await;
            session.request_frame();
            std::future::pending::<()>().await
        })
        .await;
        assert_eq!(second, Err(exchange), "max_fps={max_fps:?}");

        // Once an accepted post-action observation is queued, stop demanding.
        let mut frame = observation(2, 1);
        frame.captured_at = now;
        session.queue_frame(frame, 1);
        assert_eq!(
            ExchangeContext::with_frame_demand(true, async { session.demand_at() }).await,
            Ok(None)
        );
        session.latest = None;

        // PostAction::Verified does not demand captures.
        session.visual.as_mut().unwrap().target = PostAction::Verified(2);
        assert_eq!(
            ExchangeContext::with_frame_demand(true, async { session.demand_at() }).await,
            Ok(None)
        );

        // Once the visual wait deadline passes, stop demanding.
        session.visual.as_mut().unwrap().target = PostAction::After {
            before: Some(1),
            completed: now,
        };
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(
            ExchangeContext::with_frame_demand(true, async { session.demand_at() }).await,
            Ok(None)
        );
    }
}

#[tokio::test]
async fn same_wire_id_after_rotation_cannot_consume_a_receipt_from_the_old_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "openai-realtime");
    let (input, mut events) = stream_client(&live);
    let (mut ws, mut setup) = accept_session(&listener).await;
    setup["capabilities"] = json!({"usage":"live"});
    write(&mut ws, json!({"type":"session.updated","session":setup})).await;
    let action = json!({"type":"response.done","response":{"id":"a","status":"completed","output":[
        {"type":"function_call","name":"inspect","call_id":"check","arguments":"{}"}
    ]}});
    let mut previous = None;
    for i in 0..2 {
        assert!(matches!(
            events.next().await,
            Some(Ok(BrainEvent::EpochStarted { .. }))
        ));
        write(&mut ws, action.clone()).await;
        let Some(Ok(BrainEvent::Update { envelope, .. })) = events.next().await else {
            panic!()
        };
        if let Some(old) = previous.take() {
            assert_ne!(envelope.command_id, old);
            input
                .unbounded_send(BrainInput::ToolResult {
                    command_id: old,
                    result: ResultMsg::Failed("expired".into()),
                })
                .unwrap();
            assert!(timeout(Duration::from_millis(80), ws.next()).await.is_err());
        }
        previous = Some(envelope.command_id.clone());
        input
            .unbounded_send(BrainInput::ToolResult {
                command_id: envelope.command_id,
                result: ResultMsg::Planned {
                    observation_id: 1,
                    preview: None,
                },
            })
            .unwrap();
        assert_eq!(read(&mut ws).await["item"]["call_id"], "check");
        assert_eq!(read(&mut ws).await["type"], "response.create");
        if i == 0 {
            write(&mut ws,json!({"type":"response.done","response":{"id":"end","status":"completed","usage":{"input_tokens":96000}}})).await;
            assert_eq!(
                events.next().await.unwrap().unwrap(),
                BrainEvent::UtteranceComplete
            );
            let Some(Ok(BrainEvent::BarrierReady(rotate))) = events.next().await else {
                panic!()
            };
            input
                .unbounded_send(BrainInput::RotateEpoch(rotate))
                .unwrap();
            let (mut replacement, config) = accept_session(&listener).await;
            assert!(!config["instructions"].as_str().unwrap().contains("expired"));
            write(
                &mut replacement,
                json!({"type":"session.updated","session":config}),
            )
            .await;
            assert!(matches!(
                timeout(WAIT, ws.next()).await.unwrap(),
                Some(Ok(Message::Close(_)))
            ));
            ws = replacement;
        }
    }
}

#[tokio::test]
async fn active_stream_requests_new_observations_until_authority_expires() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "openai-realtime");
    let (input, rx) = mpsc::unbounded();
    let (owner, mut stream) = ExchangeContext::open(
        snapshot(),
        || None,
        || Brain::open(&live, ctx(), rx.boxed()),
    );
    let setup = async {
        let (mut ws, mut config) = accept_session(&listener).await;
        config["capabilities"] = json!({"max_fps":30});
        write(&mut ws, json!({"type":"session.updated","session":config})).await;
        ws
    };
    let (epoch, mut ws) = tokio::join!(stream.next(), setup);
    let Some(Ok(BrainEvent::EpochStarted { connection_id, .. })) = epoch else {
        panic!()
    };
    owner.send_modify(|s| s.response.exchange.connection_id = connection_id);
    let mut requests = Vec::new();
    for id in 1..=4 {
        let exchange = timeout(
            WAIT,
            ExchangeContext::with_frame_demand(true, stream.next()),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(exchange.connection_id, connection_id);
        requests.push(Instant::now());
        input
            .unbounded_send(BrainInput::Observation {
                observation: observation(id, id as u8 * 30),
                scene_revision: 3,
            })
            .unwrap();
        let receipt = timeout(
            WAIT,
            ExchangeContext::with_frame_demand(true, stream.next()),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            matches!(receipt,Some(Ok(BrainEvent::FrameReceipt{delivery,..})) if delivery.source.observation_id.get()==id)
        );
        assert_eq!(
            read(&mut ws).await["item"]["content"][0]["type"],
            "input_image"
        );
    }
    assert!(
        requests
            .windows(2)
            .all(|w| w[1] - w[0] >= Duration::from_nanos(66_666_667))
    );
    owner.send_modify(|s| s.deadline = None);
    assert!(
        timeout(
            Duration::from_millis(120),
            ExchangeContext::with_frame_demand(true, stream.next())
        )
        .await
        .is_err()
    );
    assert_eq!(live.usage.snapshot().images_sent, 4);
}

#[tokio::test]
async fn tool_less_route_rejects_terminal_and_direct_calls_before_admission() {
    for dialect in ["openai-realtime", "gemini-live", "qwen-omni-realtime"] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut live = client(&listener, dialect);
        live.tools = Some(false);
        live.routed = true;
        let (input, mut events) = stream_client(&live);
        let mut ws;
        if dialect == "gemini-live" {
            ws = accept_async(listener.accept().await.unwrap().0)
                .await
                .unwrap();
            let setup = read(&mut ws).await;
            assert!(setup["setup"].get("tools").is_none());
            assert!(!setup.to_string().contains("Use the provided tools"));
            write(
                &mut ws,
                json!({"setupComplete":{"capabilities":{"tools":true}}}),
            )
            .await;
        } else {
            let (mut socket, config) = accept_session(&listener).await;
            assert!(config.get("tools").is_none());
            assert!(!config.to_string().contains("Use the provided tools"));
            write(
                &mut socket,
                json!({"type":"session.updated","session":config}),
            )
            .await;
            ws = socket;
        }
        assert!(matches!(
            events.next().await,
            Some(Ok(BrainEvent::EpochStarted { .. }))
        ));
        let packet = match dialect {
            "gemini-live" => {
                json!({"toolCall":{"functionCalls":[{"id":"denied","name":"inspect","args":{}}]}})
            }
            "qwen-omni-realtime" => {
                json!({"type":"response.function_call_arguments.done","call_id":"denied","name":"inspect","arguments":"{}"})
            }
            _ => {
                json!({"type":"response.done","response":{"status":"completed","output":[{"type":"function_call","name":"inspect","call_id":"denied","arguments":"{}"}]}})
            }
        };
        write(&mut ws, packet).await;
        assert!(matches!(
            events.next().await,
            Some(Err(ModelError::Protocol(_)))
        ));
        drop(input);
    }
}

#[tokio::test]
async fn cold_setup_cannot_hold_sparse_speech_beyond_eight_seconds() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "openai-realtime");
    let (input, mut events) = stream_client(&live);
    let (mut ws, _) = accept_session(&listener).await;
    input
        .unbounded_send(BrainInput::Audio(vec![-10; 320]))
        .unwrap();
    assert!(timeout(Duration::from_millis(50), ws.next()).await.is_err());
    tokio::time::pause();
    tokio::time::advance(Duration::from_millis(8050)).await;
    tokio::time::resume();
    assert!(
        matches!(timeout(WAIT,events.next()).await.unwrap(),Some(Err(ModelError::Unavailable(message))) if message.contains("repeat"))
    );
    assert!(!matches!(ws.next().await, Some(Ok(Message::Text(_)))));
}

#[tokio::test]
async fn routing_config_enforces_implicit_no_tools_without_a_billing_route() {
    use crate::models::{RoutingConfig, StructuredTools, routing::build_models};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut config = RoutingConfig::default();
    config.routing.brain = "local".into();
    config.profiles.insert(
        "local".into(),
        ProfileConfig {
            adapter: "vllm-omni-realtime".into(),
            endpoint: Some(format!("ws://{}/v1", listener.local_addr().unwrap())),
            model: Some("native".into()),
            ..Default::default()
        },
    );
    let bundle = build_models(&config).unwrap();
    assert_eq!(
        bundle.capabilities.declared.structured_tools,
        StructuredTools::None
    );
    let (_input, mut events) = stream_client(bundle.brain.as_ref());
    let (mut ws, session) = accept_session(&listener).await;
    assert!(session.get("tools").is_none());
    assert_eq!(
        session["instructions"],
        brain::base_instructions(MotorMode::Direct, TaskKind::Run, false)
    );
    write(
        &mut ws,
        json!({"type":"session.updated","session":{"tools":true}}),
    )
    .await;
    assert!(matches!(
        events.next().await,
        Some(Ok(BrainEvent::EpochStarted { .. }))
    ));
    write(&mut ws,json!({"type":"response.done","response":{"status":"completed","output":[{"type":"function_call","name":"inspect","call_id":"unchecked","arguments":"{}"}]}})).await;
    assert!(matches!(
        events.next().await,
        Some(Err(ModelError::Protocol(_)))
    ));
}

#[tokio::test]
async fn initial_structured_tools_denial_survives_a_permissive_update() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "openai-realtime");
    let (_input, mut events) = stream_client(&live);
    let mut ws = accept_async(listener.accept().await.unwrap().0)
        .await
        .unwrap();
    write(
        &mut ws,
        json!({"type":"session.created","session":{"capabilities":{"structured_tools":"none"}}}),
    )
    .await;
    let update = read(&mut ws).await;
    let session = &update["session"];
    assert!(session.get("tools").is_none());
    assert_eq!(
        session["instructions"],
        brain::base_instructions(MotorMode::Direct, TaskKind::Run, false)
    );
    write(&mut ws,json!({"type":"session.updated","session":{"capabilities":{"tools":true,"structured_tools":"declared"}}})).await;
    assert!(matches!(
        events.next().await,
        Some(Ok(BrainEvent::EpochStarted { .. }))
    ));
    write(&mut ws,json!({"type":"response.done","response":{"status":"completed","output":[{"type":"function_call","name":"inspect","call_id":"unchecked","arguments":"{}"}]}})).await;
    assert!(matches!(
        events.next().await,
        Some(Err(ModelError::Protocol(_)))
    ));
}

async fn gemini_setup(listener: &TcpListener) -> (Peer, Value) {
    let mut peer = accept_async(timeout(WAIT, listener.accept()).await.unwrap().unwrap().0)
        .await
        .unwrap();
    let setup = read(&mut peer).await["setup"].take();
    assert_eq!(
        setup["contextWindowCompression"],
        json!({"slidingWindow":{}})
    );
    assert!(setup.get("sessionResumption").is_none());
    (peer, setup)
}

#[tokio::test]
async fn compression_requires_acceptance_and_never_enables_resumption() {
    for supported in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = client(&listener, "gemini-live");
        let prefix = snapshot().handover;
        let (result, _peer) =
            tokio::join!(live.connect(true, &prefix.snapshot, None, false), async {
                let (mut peer, _) = gemini_setup(&listener).await;
                write(
                    &mut peer,
                    json!({"setupComplete":{"capabilities":{
                        "context_window_compression":supported, "resume":true
                    }}}),
                )
                .await;
                peer
            });
        if supported {
            let caps = result.unwrap().capabilities;
            assert!(caps.context_window_compression && !caps.resume);
            assert_eq!(caps.max_fps, Some(1));
        } else {
            assert!(
                matches!(result, Err(ModelError::Config(message)) if message.contains("contextWindowCompression"))
            );
            assert!(
                timeout(Duration::from_millis(30), listener.accept())
                    .await
                    .is_err()
            );
        }
    }
}

#[tokio::test]
async fn trailing_calls_cannot_consume_an_unsent_prompt() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "gemini-live");
    let prefix = snapshot().handover;
    let (connection, _peer) =
        tokio::join!(live.connect(true, &prefix.snapshot, None, false), async {
            let (mut peer, _) = gemini_setup(&listener).await;
            write(&mut peer, json!({"setupComplete":{}})).await;
            peer
        });
    let mut connection = connection.unwrap();
    let mut session = live.session(&connection, SessionMemory::default());
    let prompt = json!({"realtimeInput":{"text":"new task"}});
    connection.after_screen = Some(prompt.clone());
    let mut destination = None;
    let mut events = output(ctx(), |sink| {
        destination = Some(Destination::Brain(sink));
        async { Ok(()) }
    });
    for (name, args) in [
        ("inspect", json!({})),
        ("finish", json!({"status":"completed","summary":"old task"})),
    ] {
        let packet = json!({"toolCall":{"functionCalls":[{"id":"old","name":name,"args":args}]}});
        session
            .handle_incoming(
                &ctx(),
                destination.as_ref().unwrap(),
                &mut connection,
                Some(packet),
                true,
            )
            .await
            .unwrap();
        assert_eq!(connection.after_screen.as_ref(), Some(&prompt));
        assert!(session.pending.is_empty() && !session.task_finished);
        assert!(events.next().now_or_never().is_none());
    }
}

#[tokio::test]
async fn task_seam_gemini_continues_across_empty_response_and_go_away_without_finish_echo() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "gemini-live");
    let (owner, (tx, mut events)) =
        ExchangeContext::open(snapshot(), || None, || stream_client(&live));
    let (mut old, setup) = gemini_setup(&listener).await;
    assert!(
        setup["tools"][0]["functionDeclarations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["name"] == "finish")
    );
    write(&mut old, json!({"setupComplete":{}})).await;
    let Some(Ok(BrainEvent::EpochStarted { connection_id, .. })) = events.next().await else {
        panic!()
    };
    owner.send_modify(|s| s.response.exchange.connection_id = connection_id);
    tx.unbounded_send(BrainInput::Text("watch".into())).unwrap();
    assert_eq!(read(&mut old).await["realtimeInput"]["text"], "watch");
    write(&mut old, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(
        events.next().await.unwrap().unwrap(),
        BrainEvent::UtteranceComplete
    );
    owner.send_modify(|s| s.response.exchange.stream_turn += 1);
    tx.unbounded_send(BrainInput::Continue).unwrap();
    assert_eq!(
        read(&mut old).await["realtimeInput"]["text"],
        super::super::CONTINUE_PROMPT
    );
    owner.send_modify(|s| {
        s.playback = Some(PlaybackKey {
            epoch: s.response.exchange.prompt_epoch,
            output_id: OutputId(1),
        })
    });
    write(&mut old,json!({"goAway":{},"serverContent":{"outputTranscription":{"text":"checking"},"turnComplete":true}})).await;
    assert_eq!(
        events.next().await.unwrap().unwrap(),
        BrainEvent::TextDelta("checking".into())
    );
    assert_eq!(
        events.next().await.unwrap().unwrap(),
        BrainEvent::UtteranceComplete
    );
    assert!(
        timeout(Duration::from_millis(120), events.next())
            .await
            .is_err()
    );
    owner.send_modify(|s| s.playback = None);
    let Some(Ok(BrainEvent::BarrierReady(rotation))) = timeout(WAIT, events.next()).await.unwrap()
    else {
        panic!()
    };
    // The first grant can race pending Owner work. The quiet socket must re-offer.
    assert_eq!(
        timeout(WAIT, events.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
        BrainEvent::BarrierReady(rotation)
    );
    owner.send_modify(|s| s.response.exchange.stream_turn += 1);
    tx.unbounded_send(BrainInput::Continue).unwrap();
    tx.unbounded_send(BrainInput::RotateEpoch(rotation))
        .unwrap();
    let (mut next, _) = gemini_setup(&listener).await;
    write(&mut next, json!({"setupComplete":{}})).await;
    let Some(Ok(BrainEvent::EpochStarted {
        connection_id,
        prompt_epoch,
    })) = events.next().await
    else {
        panic!()
    };
    owner.send_modify(|s| {
        s.response.exchange.connection_id = connection_id;
        s.response.exchange.prompt_epoch = prompt_epoch;
        s.response.exchange.stream_turn = 1;
    });
    assert_eq!(
        read(&mut next).await["realtimeInput"]["text"],
        super::super::CONTINUE_PROMPT
    );
    write(&mut next,json!({"toolCall":{"functionCalls":[{"name":"finish","id":"f","args":{"status":"blocked","summary":"cannot proceed"}}]},"serverContent":{"turnComplete":true}})).await;
    assert!(
        matches!(events.next().await,Some(Ok(BrainEvent::TaskFinish(f))) if f.summary == "cannot proceed")
    );
    assert!(
        timeout(Duration::from_millis(60), events.next())
            .await
            .is_err()
    );
    assert!(
        timeout(Duration::from_millis(60), next.next())
            .await
            .is_err()
    );
    assert_eq!(live.usage.snapshot().rotations, 1);
}

#[tokio::test]
async fn only_live_occupancy_at_the_declared_high_water_offers_rotation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "gemini-live");
    let prefix = snapshot().handover;
    let (result, _peer) = tokio::join!(live.connect(true, &prefix.snapshot, None, false), async {
        let (mut peer, _) = gemini_setup(&listener).await;
        write(
            &mut peer,
            json!({"setupComplete":{"capabilities":{"context_window_tokens":32768}}}),
        )
        .await;
        peer
    });
    let mut connection = result.unwrap();
    assert_eq!(
        connection.capabilities.live_high_water_tokens(),
        Some(24576)
    );
    let mut destination = None;
    let _events = output(ctx(), |sink| {
        destination = Some(Destination::Brain(sink));
        async { Ok(()) }
    });
    let destination = destination.unwrap();
    for (window, threshold) in [
        (8192, 6144),
        (16384, 12288),
        (32768, 24576),
        (256000, 192000),
    ] {
        let mut session = live.session(&connection, SessionMemory::default());
        session.epoch = Some(PromptEpoch {
            connection_id: ConnectionId(1),
            prompt_epoch: EpochId(1),
        });
        session.capabilities.context_window_tokens = Some(window);
        for (scope, tokens) in [
            (UsageScope::Unknown, 256000),
            (UsageScope::Cumulative, 256000),
            (UsageScope::PerRequest, 256000),
            (UsageScope::Live, threshold - 1),
            (UsageScope::Live, threshold),
        ] {
            session.capabilities.usage = scope;
            session
                .handle_incoming(
                    &ctx(),
                    &destination,
                    &mut connection,
                    Some(json!({"usageMetadata":{"promptTokenCount":tokens}})),
                    true,
                )
                .await
                .unwrap();
            assert_eq!(
                session.rotation.map(|r| r.reason),
                (tokens == threshold).then_some(EpochRotationReason::ContextBudget)
            );
        }
    }
}

#[tokio::test]
async fn go_away_drains_revoked_work_once_and_freezes_the_latest_owner_handover() {
    use crate::{
        context::TaskRecord,
        control::{DispatchDisposition, Effect, VerificationDisposition},
        models::brain::history::AnchorKind,
    };

    for fail in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = client(&listener, "gemini-live");
        let mut state = snapshot();
        let mut context = SessionContext::default();
        context.set_objective(4, "locate invoice");
        for i in 1..=2 {
            context
                .pin(AnchorKind::Fact, format!("pinned-{i}"))
                .unwrap();
        }
        let task = |id| {
            let mut step = state.tool.as_ref().unwrap().1.clone();
            step.proposal_id = id;
            step.origin.session_id = "private-lineage".into();
            let mut task = TaskRecord::new(step, Effect::DesktopInput);
            task.dispatch = Some(DispatchDisposition::Partial);
            task.verification = Some(if id % 2 == 0 {
                VerificationDisposition::Confirmed
            } else {
                VerificationDisposition::Uncertain
            });
            task
        };
        context.record_task(task(1));
        let handover = |context: &SessionContext| {
            Arc::new(context.handover(CapabilityRole::Brain, TaskKind::Run))
        };
        state.handover = handover(&context);
        let (owner, (input, mut events)) =
            ExchangeContext::open(state.clone(), || None, || stream_client(&live));
        let (mut old, initial) = gemini_setup(&listener).await;
        let parts = &initial["systemInstruction"]["parts"];
        let tail = parts[1]["text"].as_str().unwrap();
        assert!(!parts[0].to_string().contains("locate invoice"));
        for fact in [
            "locate invoice",
            "pinned-1",
            "pinned-2",
            r#""dispatch":"partial""#,
            r#""verification":"uncertain""#,
        ] {
            assert_eq!(tail.matches(fact).count(), 1, "{tail}");
        }
        write(&mut old, json!({"setupComplete":{}})).await;
        let Some(Ok(BrainEvent::EpochStarted {
            connection_id,
            prompt_epoch,
        })) = events.next().await
        else {
            panic!()
        };
        owner.send_modify(|s| s.response.exchange.connection_id = connection_id);
        input
            .unbounded_send(BrainInput::Text("continue".into()))
            .unwrap();
        assert_eq!(read(&mut old).await["realtimeInput"]["text"], "continue");
        write(&mut old, json!({"toolCall":{"functionCalls":[{"id":"retired-call","name":"inspect","args":{}}]}})).await;
        assert!(matches!(
            events.next().await,
            Some(Ok(BrainEvent::Update { .. }))
        ));
        for seconds in ["20s", "19s"] {
            write(&mut old, json!({"goAway":{"timeLeft":seconds}})).await;
        }
        write(&mut old, json!({"serverContent":{"turnComplete":true}})).await;
        let expected = EpochRotation {
            connection_id,
            prompt_epoch,
            reason: EpochRotationReason::ServerGoAway,
        };
        input
            .unbounded_send(BrainInput::RotateEpoch(expected))
            .unwrap();
        assert!(
            timeout(Duration::from_millis(50), events.next())
                .await
                .is_err()
        );

        for i in 3..=8 {
            context
                .pin(AnchorKind::Fact, format!("pinned-{i}"))
                .unwrap();
        }
        for i in 2..=10 {
            context.record_task(task(i));
        }
        context.record_task(TaskRecord::new(task(11).step, Effect::ExternalInput));
        context.commit_turn(4, "settled question", "settled answer");
        owner.send_modify(|s| s.handover = handover(&context));
        write(
            &mut old,
            json!({"toolCallCancellation":{"ids":["retired-call"]}}),
        )
        .await;
        assert!(
            matches!(events.next().await, Some(Ok(BrainEvent::ToolWithdrawn { command_id, .. })) if command_id == "retired-call")
        );
        assert_eq!(
            events.next().await.unwrap().unwrap(),
            BrainEvent::UtteranceComplete
        );
        assert_eq!(
            events.next().await.unwrap().unwrap(),
            BrainEvent::BarrierReady(expected)
        );
        assert!(
            timeout(Duration::from_millis(30), listener.accept())
                .await
                .is_err()
        );
        input
            .unbounded_send(BrainInput::ToolResult {
                command_id: "retired-call".into(),
                result: ResultMsg::Failed("revoked-result".into()),
            })
            .unwrap();
        input
            .unbounded_send(BrainInput::RotateEpoch(expected))
            .unwrap();
        let (mut next, replacement) = gemini_setup(&listener).await;
        write(
            &mut old,
            json!({"serverContent":{"outputTranscription":{"text":"late"},"turnComplete":true},
            "toolCall":{"functionCalls":[{"id":"late","name":"inspect","args":{}}]}}),
        )
        .await;
        let parts = &replacement["systemInstruction"]["parts"];
        assert!(
            parts[0]["text"]
                .as_str()
                .unwrap()
                .contains("settled answer")
        );
        let tail = parts[1]["text"].as_str().unwrap();
        assert_eq!(tail.matches("Task outcome:").count(), 10);
        assert_eq!(tail.matches("pinned-").count(), 8);
        assert_eq!(tail.matches("locate invoice").count(), 1);
        for (index, line) in tail
            .lines()
            .filter_map(|line| line.strip_prefix("Task outcome: "))
            .enumerate()
        {
            assert_eq!(
                serde_json::from_str::<Value>(line).unwrap()["verification"],
                if index % 2 == 0 {
                    "uncertain"
                } else {
                    "confirmed"
                }
            );
        }
        for private in [
            "retired-call",
            "revoked-result",
            "private-lineage",
            "external_input",
        ] {
            assert!(!replacement.to_string().contains(private));
        }
        if fail {
            write(&mut next, json!({"error":{"code":400}})).await;
            assert!(
                matches!(events.next().await, Some(Err(ModelError::Rpc {code:400, message})) if message.contains("setup"))
            );
            assert!(events.next().await.is_none());
            assert_eq!(live.usage.snapshot().rotations, 0);
        } else {
            write(&mut next, json!({"setupComplete":{}})).await;
            assert!(
                matches!(events.next().await, Some(Ok(BrainEvent::EpochStarted { connection_id: id, prompt_epoch: epoch }))
                if id != connection_id && epoch.0 == prompt_epoch.0 + 1)
            );
            assert!(
                timeout(Duration::from_millis(50), events.next())
                    .await
                    .is_err()
            );
            assert_eq!(live.usage.snapshot().rotations, 1);
        }
        assert!(
            timeout(Duration::from_millis(30), listener.accept())
                .await
                .is_err()
        );
    }
}

#[tokio::test]
async fn partial_image_flush_retires_locally_before_control_and_preserves_wire_order() {
    use std::{
        io,
        sync::atomic::{AtomicBool, Ordering},
        task::{Context, Poll},
    };
    use tokio::{
        io::{DuplexStream, duplex},
        sync::Notify,
    };
    use tokio_tungstenite::client_async;

    struct NotifyWrite {
        inner: DuplexStream,
        armed: Arc<AtomicBool>,
        wrote: Arc<Notify>,
        notified: bool,
    }

    impl AsyncRead for NotifyWrite {
        fn poll_read(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut tokio::io::ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            Pin::new(&mut self.inner).poll_read(cx, buf)
        }
    }

    impl AsyncWrite for NotifyWrite {
        fn poll_write(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            let poll = Pin::new(&mut self.inner).poll_write(cx, buf);
            if matches!(poll, Poll::Ready(Ok(n)) if n > 0)
                && self.armed.load(Ordering::Acquire)
                && !self.notified
            {
                self.notified = true;
                self.wrote.notify_one();
            }
            poll
        }

        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Pin::new(&mut self.inner).poll_flush(cx)
        }

        fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Pin::new(&mut self.inner).poll_shutdown(cx)
        }
    }

    // Use a bounded in-memory duplex stream so a legal image cannot flush
    // until the peer reads it, independent of OS TCP loopback buffering.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "openai-realtime");
    let (client_io, server_io) = duplex(4096);
    let armed = Arc::new(AtomicBool::new(false));
    let wrote = Arc::new(Notify::new());
    let wrapped = NotifyWrite {
        inner: client_io,
        armed: armed.clone(),
        wrote: wrote.clone(),
        notified: false,
    };
    let (ws, peer) = tokio::join!(
        client_async("ws://127.0.0.1/", wrapped),
        accept_async(server_io)
    );
    let peer = &mut peer.unwrap();
    let mut connection = Connection {
        socket: ws.unwrap().0,
        wire: (live.wire)(),
        billing: Billing::default(),
        capabilities: InteractiveCapabilities {
            cancellation: true,
            audio_input: true,
            ..Default::default()
        },
        image_limit: None,
        after_screen: None,
        writing_image: false,
    };
    let mut session = live.session(&connection, SessionMemory::default());
    session.active_response = Some("retired".into());
    session.epoch = Some(PromptEpoch {
        connection_id: ConnectionId(1),
        prompt_epoch: EpochId(1),
    });
    let data = Arc::new("A".repeat(media::REALTIME_BASE64_LIMIT));
    let frame = EncodedFrame {
        exchange: session.exchange(),
        offered: session.next_sequence(),
        id: 1,
        revision: 1,
        view: Ok(View::Screen {
            screen: Box::new(Screen::new(
                &BrainVisual {
                    source: &observation(1, 0),
                    scene_revision: 1,
                },
                None,
                None,
            )),
            jpeg: data.clone(),
            unchanged: None,
        }),
    };
    armed.store(true, Ordering::Release);
    let mut events = output(ctx(), move |sink| async move {
        let mut input = futures::stream::pending().boxed().peekable();
        session
            .publish(
                &ctx(),
                &Destination::Brain(sink),
                &mut connection,
                &mut input,
                frame,
            )
            .await?;
        assert_eq!(session.images, 0);
        assert!(session.baseline.is_none() && session.delivery.idle());
        assert!(!connection.writing_image);
        connection.dispatch(&ctx(), Outbound::Audio(vec![1])).await
    });
    let (event, ()) = tokio::join!(events.next(), async {
        timeout(WAIT, wrote.notified()).await.unwrap();
        write(peer, json!({"type":"input_audio_buffer.speech_started"})).await;
    });
    assert_eq!(event.unwrap().unwrap(), BrainEvent::Interrupted);
    assert!(events.next().now_or_never().is_none());
    let (end, ()) = tokio::join!(events.next(), async {
        let frame = read(peer).await;
        assert_eq!(
            frame["item"]["content"][0]["image_url"]
                .as_str()
                .unwrap()
                .strip_prefix("data:image/jpeg;base64,")
                .unwrap(),
            data.as_str()
        );
        assert_eq!(read(peer).await["type"], "response.cancel");
        assert_eq!(read(peer).await["type"], "input_audio_buffer.append");
    });
    assert!(end.is_none());
}

#[tokio::test]
async fn encoded_image_yields_to_ready_audio_and_cancellation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "gemini-live");
    let prefix = snapshot().handover;
    let (result, mut peer) =
        tokio::join!(live.connect(true, &prefix.snapshot, None, false), async {
            let (mut peer, _) = gemini_setup(&listener).await;
            write(&mut peer, json!({"setupComplete":{}})).await;
            peer
        });
    let mut connection = result.unwrap();
    let mut session = live.session(&connection, SessionMemory::default());
    let mut input =
        futures::stream::iter([BrainInput::Audio(vec![10]), BrainInput::Audio(vec![20])])
            .boxed()
            .peekable();
    let context = ctx();
    session.queue_frame(observation(1, 0), 1);
    session.admit_latest(connection.image_limit);
    session.delivery.encode(false).await;
    assert!(
        session
            .forward_ready_audio(&context, &mut connection, &mut input)
            .await
            .unwrap()
    );
    assert!(read(&mut peer).await["realtimeInput"]["audio"].is_object());
    assert!(session.delivery.ready(false));
    context.cancellation_token.cancel();
    assert!(matches!(
        session
            .forward_ready_audio(&context, &mut connection, &mut input)
            .await,
        Err(ModelError::Cancelled)
    ));
    assert!(matches!(
        connection.enqueue_image(&context, "AAAA", None).await,
        Err(ModelError::Cancelled)
    ));
    assert!(
        timeout(Duration::from_millis(30), peer.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn slow_writes_reduce_only_optional_pixels_and_pressure_recovers() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let mut session = Session {
        capabilities: InteractiveCapabilities {
            vision: true,
            ..Default::default()
        },
        ..Default::default()
    };
    session.measure_write(Duration::from_millis(150));
    session.queue_frame(observation(1, 0), 1);
    session.measure_write(Duration::from_millis(150));
    assert_eq!(session.pacer.congestion_drops(), 1);
    assert_eq!((session.capture.fps(), session.pacer.fps()), (15, 7));
    assert!(session.latest.is_none());

    for (id, evidence, size) in [(2, false, 6), (3, true, 24), (4, false, 24)] {
        if evidence {
            session.visual = Some(VisualWait {
                command_id: "settled".into(),
                target: PostAction::Verified(id),
                deadline: ctx().deadline,
                step: None,
                read_only: None,
                expected: None,
                pending: None,
                offered: None,
                answer: None,
            });
        }
        session.queue_frame(observation(id, 50), 1);
        session.admit_latest(Some((32, 24)));
        session.delivery.encode(false).await;
        let frame = session.delivery.take_ready(false).unwrap();
        let Ok(View::Screen { jpeg, .. }) = frame.view else {
            panic!()
        };
        assert!(jpeg.len() <= media::REALTIME_BASE64_LIMIT);
        let decoded = image::load_from_memory(&STANDARD.decode(jpeg.as_str()).unwrap()).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (size, size));
        session.visual = None;
        session.measure_write(Duration::from_millis(1));
    }
}

#[tokio::test]
async fn action_kicks_a_fresh_capture_before_the_upload_slot_and_holds_the_answer() {
    use crate::desktop::Receipt;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live = client(&listener, "gemini-live");
    let (input, rx) = mpsc::unbounded();
    let (owner, mut stream) = ExchangeContext::open(
        snapshot(),
        || None,
        || Brain::open(&live, ctx(), rx.boxed()),
    );
    let (epoch, mut peer) = tokio::join!(stream.next(), async {
        let (mut peer, _) = gemini_setup(&listener).await;
        write(
            &mut peer,
            json!({"setupComplete":{"capabilities":{"max_fps":1}}}),
        )
        .await;
        peer
    });
    let Some(Ok(BrainEvent::EpochStarted { connection_id, .. })) = epoch else {
        panic!()
    };
    owner.send_modify(|s| s.response.exchange.connection_id = connection_id);
    let exchange = owner.borrow().response.exchange;
    let offer = |frame| {
        input
            .unbounded_send(BrainInput::Observation {
                observation: frame,
                scene_revision: 7,
            })
            .unwrap()
    };
    let first = Instant::now();
    offer(observation(1, 0));
    assert!(matches!(
        stream.next().await,
        Some(Ok(BrainEvent::FrameReceipt { .. }))
    ));
    assert!(
        read(&mut peer).await["clientContent"]["turns"][0]["parts"][0]["inlineData"]["mimeType"]
            == "image/jpeg"
    );
    write(
        &mut peer,
        json!({"toolCall":{"functionCalls":[{
            "id":"c","name":"click","args":{"target":{"point":{"x":0.3,"y":0.4}}}
        }]}}),
    )
    .await;
    assert!(matches!(
        stream.next().await,
        Some(Ok(BrainEvent::Update { .. }))
    ));
    let stale = observation(2, 20);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let receipt = Receipt {
        observation_id: 1,
        started_at: first,
        completed_at: Instant::now(),
    };
    input
        .unbounded_send(BrainInput::ToolResult {
            command_id: "c".into(),
            result: ResultMsg::AppliedUnverified {
                receipt,
                reason: "uncertain".into(),
            },
        })
        .unwrap();
    offer(stale);
    let demand = timeout(
        Duration::from_millis(400),
        ExchangeContext::with_frame_demand(true, stream.next()),
    )
    .await
    .unwrap();
    assert_eq!(demand.unwrap_err(), exchange);
    offer(observation(3, 90));
    assert!(
        timeout(Duration::from_millis(50), stream.next())
            .await
            .is_err()
    );
    assert!(
        matches!(stream.next().await, Some(Ok(BrainEvent::FrameReceipt {delivery,..}))
        if delivery.source.observation_id.get() == 3)
    );
    assert!(first.elapsed() >= Duration::from_secs(1));
    assert!(
        read(&mut peer).await["clientContent"]["turns"][0]["parts"][0]["inlineData"]["mimeType"]
            == "image/jpeg"
    );
    let answer = read(&mut peer).await;
    assert_eq!(answer["toolResponse"]["functionResponses"][0]["id"], "c");
    assert!(!answer.to_string().contains("frame_delivery_timeout"));
}

#[tokio::test]
async fn compressed_audio_video_stays_on_one_socket_for_three_minutes() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut live = client(&listener, "gemini-live");
    live.motor = MotorMode::Direct;
    let mut context = ctx();
    context.deadline = Instant::now() + Duration::from_secs(240);
    let (input, rx) = mpsc::unbounded();
    let mut events = Brain::open(&live, context, rx.boxed());
    let (epoch, mut peer) = tokio::join!(events.next(), async {
        let (mut peer, _) = gemini_setup(&listener).await;
        peer.get_mut().set_nodelay(true).unwrap();
        write(
            &mut peer,
            json!({"setupComplete":{"capabilities":{"max_fps":1}}}),
        )
        .await;
        peer
    });
    let Some(Ok(BrainEvent::EpochStarted { connection_id, .. })) = epoch else {
        panic!()
    };
    let start = Instant::now();
    for id in 1..=180 {
        // Advance only the clock between samples. Socket I/O and encoding
        // use the normal executor, including warm-connection keepalives.
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::time::resume();
        input
            .unbounded_send(BrainInput::Audio(vec![1; 160]))
            .unwrap();
        input
            .unbounded_send(BrainInput::Observation {
                observation: observation(id, id as u8),
                scene_revision: id,
            })
            .unwrap();
        let (receipt, ()) = tokio::join!(events.next(), async {
            for key in ["audio", "video"] {
                let packet = loop {
                    let msg = timeout(WAIT, peer.next()).await.unwrap().unwrap().unwrap();
                    if msg.is_text() {
                        break serde_json::from_slice::<Value>(&msg.into_data()).unwrap();
                    }
                    assert!(msg.is_ping());
                };
                if key == "video" {
                    assert_eq!(
                        packet["clientContent"]["turns"][0]["parts"][0]["inlineData"]["mimeType"],
                        "image/jpeg"
                    );
                    assert_eq!(packet["clientContent"]["turnComplete"], false);
                } else {
                    assert!(packet["realtimeInput"][key].is_object());
                }
            }
        });
        assert!(
            matches!(receipt, Some(Ok(BrainEvent::FrameDelivery {epoch,..})) if epoch.connection_id == connection_id)
        );
        if id % 30 == 0 {
            write(&mut peer, json!({"serverContent":{"outputTranscription":{"text":"ready"},"turnComplete":true}})).await;
            assert_eq!(
                events.next().await.unwrap().unwrap(),
                BrainEvent::TextDelta("ready".into())
            );
            assert_eq!(
                events.next().await.unwrap().unwrap(),
                BrainEvent::UtteranceComplete
            );
        }
    }
    assert!(start.elapsed() >= Duration::from_secs(180));
    assert!(
        timeout(Duration::from_millis(30), events.next())
            .await
            .is_err()
    );
    assert_eq!(live.usage.snapshot().images_sent, 180);
    assert_eq!(live.usage.snapshot().rotations, 0);
}

#[test]
fn post_action_returns_verified_for_fresh_inspect_and_wait_but_not_circle() {
    let executed_with_obs = |observation_id| {
        let now = Instant::now();
        ResultMsg::Executed {
            receipt: crate::desktop::Receipt {
                observation_id,
                started_at: now,
                completed_at: now,
            },
            timings: crate::control::Timings {
                queued: Duration::ZERO,
                grounding: None,
                execution: Duration::ZERO,
            },
        }
    };
    assert!(matches!(
        PostAction::for_result("inspect", &executed_with_obs(2), Some(1)),
        Some(PostAction::Verified(2))
    ));
    assert!(PostAction::for_result("inspect", &executed_with_obs(1), Some(1)).is_none());
    assert!(matches!(
        PostAction::for_result("wait", &executed_with_obs(3), Some(1)),
        Some(PostAction::Verified(3))
    ));
    assert!(PostAction::for_result("circle", &executed_with_obs(4), Some(1)).is_none());
}
