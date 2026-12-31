#[path = "control_support.rs"]
pub mod support;

use deskdive::{
    control::*,
    desktop::*,
    models::{BrainEvent, BrainInput, ModelBundle, NoopDecider, Target, brain::MotorMode},
    overlay::HudPresentation,
    session_events::{SessionEvent, SessionEventStream, SessionFact},
};
use futures::{FutureExt, StreamExt, future::BoxFuture, stream::BoxStream};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use support::{Harness, config, envelope};
use tokio::time::{Duration, timeout};
use tokio_util::sync::CancellationToken;

fn text(value: &str) -> ActionBlockStep {
    ActionBlockStep::TypeText { text: value.into() }
}

fn move_step() -> ActionBlockStep {
    ActionBlockStep::Move {
        target: Target::Point(NormPoint { x: 0.5, y: 0.5 }),
    }
}

async fn start(mode: TaskKind) -> (Arc<Harness>, ControlHandle) {
    let io = Arc::new(Harness::default());
    let handle = io
        .start_with_config(ControlConfig {
            task_kind: mode,
            ..config()
        })
        .await;
    (io, handle)
}

async fn submit(handle: &ControlHandle, steps: Vec<ActionBlockStep>) -> ResultMsg {
    handle
        .submit(
            envelope(&handle.status().await.unwrap()),
            Update::Block(ActionBlock::new(steps).unwrap()),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn bounds_and_guide_limit_action_blocks() {
    for steps in [vec![], vec![text("a"); 4], vec![text("a"), text("")]] {
        assert!(ActionBlock::new(steps).is_err());
    }
    {
        let (io, h) = start(TaskKind::Guide).await;
        assert!(matches!(
            submit(&h, vec![text("a"); 3]).await,
            ResultMsg::Failed(_)
        ));
        assert!(io.applied.lock().unwrap().is_empty());
        assert_eq!(io.captures.load(Ordering::Relaxed), 0);
    }
}

#[tokio::test]
async fn dry_run_previews_without_actuation() {
    let (io, h) = start(TaskKind::Plan).await;
    let click = |x| ActionBlockStep::Click {
        target: deskdive::models::Target::Point(NormPoint { x, y: 0.5 }),
        button: MouseButton::Left,
        count: 1,
    };
    let steps = vec![click(0.), ActionBlockStep::Wait { ms: 60000 }, click(1.)];
    assert_eq!(
        submit(&h, steps).await,
        ResultMsg::Block(BlockOutcome::Planned { planned_steps: 3 })
    );
    assert!(io.applied.lock().unwrap().is_empty());
    assert!(io.goals.lock().unwrap().is_empty());
    let HudPresentation::Plan(previews) = io.preview_surface.presentation() else {
        panic!("missing preview")
    };
    assert_eq!(
        previews
            .iter()
            .map(|p| p.step_index.unwrap().get())
            .collect::<Vec<_>>(),
        [1, 3]
    );
    assert!(matches!(
        previews[1].geometry,
        deskdive::overlay::PreviewGeometry::Drag {
            from: (-20, _),
            to: (619, _)
        }
    ));
}

#[tokio::test]
async fn standard_executes_in_order() {
    let (io, h) = start_editor(TaskKind::Run).await;
    assert_eq!(
        submit(
            &h,
            vec![text("a"), ActionBlockStep::Wait { ms: 1 }, text("b")]
        )
        .await,
        ResultMsg::Block(BlockOutcome::Completed { completed_steps: 3 })
    );
    let applied = io.applied.lock().unwrap();
    assert!(
        matches!(&applied[..], [(_,Primitive::Text(a)),(_,Primitive::Text(b))] if a=="a" && b=="b")
    );
}

#[tokio::test(start_paused = true)]
async fn popup_during_block_preserves_prior_and_partial_dispatch_receipts() {
    for between_presses in [false, true] {
        let io = Arc::new(Harness::default());
        let bounds = Rect {
            x: -100,
            y: 0,
            width: 100,
            height: 100,
        };
        let desktop = Arc::new(
            FakeDesktop::with_monitors(vec![MonitorInfo {
                id: "primary".into(),
                primary: true,
                bounds,
                scale_factor: 1.,
                work_area: None,
            }])
            .unwrap(),
        );
        let window = WindowInfo {
            id: "editor".into(),
            title: "Draft".into(),
            app: Some("Editor".into()),
            bounds: Some(bounds),
            editable: None,
        };
        desktop.set_active_window(Some(window.clone()));
        let mut cfg = config();
        cfg.session_events.enabled = true;
        let control = start_control(
            cfg,
            desktop.clone(),
            io.clone(),
            None,
            ModelBundle {
                brain: io.clone(),
                speech: io.clone(),
                motor: io.clone(),
                verify: io.clone(),
                decider: Arc::new(NoopDecider),
                capabilities: io.capabilities,
            },
        )
        .await
        .unwrap();
        control.observe(Default::default()).await.unwrap();
        let mut frame = image::RgbaImage::new(100, 100);
        frame.get_pixel_mut(50, 50).0[0] = 255;
        desktop.set_frame(frame).unwrap();
        let mut events = desktop.events();
        let steps = vec![
            ActionBlockStep::PressKey {
                chord: vec!["Tab".into()],
            },
            ActionBlockStep::Click {
                target: Target::Point(NormPoint { x: 1., y: 0.5 }),
                button: MouseButton::Left,
                count: 2,
            },
            text("tail"),
        ];
        let mut task = Box::pin(submit(&control, steps));
        let mut keys = Vec::new();
        let mut buttons = Vec::new();
        loop {
            tokio::select! {
                result = &mut task => panic!("block finished before popup: {result:?}"),
                event = events.next() => {
                    let event = event.unwrap().unwrap();
                    match event.kind {
                        InputKind::Key { key, pressed } => keys.push((key, pressed)),
                        InputKind::Motion { .. } if !between_presses => break,
                        InputKind::Button { pressed, .. } => {
                            assert!(between_presses && pressed);
                            buttons.push(pressed);
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(keys, [("Tab".into(), true), ("Tab".into(), false)]);
        desktop.set_active_window(Some(WindowInfo {
            id: "popup".into(),
            ..window
        }));
        let result = timeout(Duration::from_secs(2), task).await.unwrap();
        assert!(matches!(result, ResultMsg::Block(BlockOutcome::Aborted {
            completed_steps: 1, planned_steps: 2, reason, ..
        }) if reason == "stale_target"));
        while let Some(Some(event)) = events.next().now_or_never() {
            match event.unwrap().kind {
                InputKind::Button { pressed, .. } => buttons.push(pressed),
                InputKind::Motion { .. } => {}
                other => panic!("unintended input after popup: {other:?}"),
            }
        }
        assert_eq!(
            buttons,
            if between_presses {
                vec![true, false]
            } else {
                vec![]
            }
        );
        assert_eq!(
            desktop.recorded(),
            [Primitive::Key {
                chord: vec!["Tab".into()]
            }]
        );
        assert!(desktop.held_inputs().unwrap().clear());
        assert!(io.checks.lock().unwrap().is_empty());

        let reader = control.session_events().await.unwrap();
        let settled = reader
            .read_after(0)
            .into_iter()
            .filter(|event| matches!(event.fact, SessionFact::ActuationSettled { .. }))
            .collect::<Vec<_>>();
        let [first, second] = settled.as_slice() else {
            panic!("{settled:?}")
        };
        let SessionFact::ActuationSettled {
            step: first_step,
            dispatch,
            evidence,
            reason,
            held_inputs,
            ..
        } = &first.fact
        else {
            unreachable!()
        };
        assert_eq!(first_step.step_index, 0);
        assert_eq!(*dispatch, DispatchDisposition::Dispatched);
        assert!(evidence.dispatched_against.is_some());
        assert_eq!(*reason, None);
        assert_eq!(*held_inputs, (&HeldInputs::default()).into());
        let SessionFact::ActuationSettled {
            step: second_step,
            dispatch,
            evidence,
            reason,
            held_inputs,
            ..
        } = &second.fact
        else {
            unreachable!()
        };
        assert_eq!(second_step.origin, first_step.origin);
        assert_eq!(second_step.proposal_id, first_step.proposal_id);
        assert_eq!(second_step.step_index, 1);
        assert_eq!(
            *dispatch,
            if between_presses {
                DispatchDisposition::Partial
            } else {
                DispatchDisposition::NotDispatched
            }
        );
        assert_eq!(evidence.dispatched_against.is_some(), between_presses);
        assert_eq!(*reason, Some(RefusalCode::StaleTarget));
        assert_eq!(*held_inputs, (&HeldInputs::default()).into());
        assert_eq!(evidence.observed_after, None);

        // A canonical settlement must carry held-input counts even when zero.
        for event in &settled {
            let mut wire = serde_json::to_value(event).unwrap();
            assert_eq!(
                serde_json::from_value::<SessionEvent>(wire.clone()).unwrap(),
                *event
            );
            assert!(
                wire["fact"]["actuation_settled"]
                    .as_object_mut()
                    .unwrap()
                    .remove("held_inputs")
                    .is_some()
            );
            assert!(serde_json::from_value::<SessionEvent>(wire).is_err());
        }
        control.observe(Default::default()).await.unwrap();
        let retained = reader
            .read_after(0)
            .into_iter()
            .filter(|event| matches!(event.fact, SessionFact::ActuationSettled { .. }))
            .collect::<Vec<_>>();
        assert_eq!(retained, settled);
    }
}

// Let a real input edge set the dispatch marker, then fail the next unit.
#[derive(Default)]
struct InterruptedText(FakeDesktop);

impl DesktopBackend for InterruptedText {
    fn preflight<'a>(&'a self, target: &'a TargetBinding) -> BoxFuture<'a, CheckResult> {
        self.0.preflight(target)
    }
    fn text_entry_evidence(&self) -> BoxFuture<'_, Result<TextEntryEvidence, DesktopError>> {
        self.0.text_entry_evidence()
    }
    fn observe(&self, request: CaptureRequest) -> BoxFuture<'_, Result<Observation, DesktopError>> {
        self.0.observe(request)
    }
    fn apply(
        &self,
        id: u64,
        p: Primitive,
        token: CancellationToken,
    ) -> BoxFuture<'_, Result<Receipt, DesktopError>> {
        Box::pin(async move {
            let Primitive::Text(text) = p else {
                panic!("expected text")
            };
            self.0
                .apply(id, Primitive::Text(text[..1].into()), token.clone())
                .await?;
            if text == "short" {
                return Err(DesktopError::Backend("short write".into()));
            }
            self.0.set_active_window(None);
            self.0
                .apply(id, Primitive::Text(text[1..].into()), token)
                .await
        })
    }
    fn events(&self) -> BoxStream<'static, Result<InputEvent, DesktopError>> {
        self.0.events()
    }
    fn release_all_inputs(&self) -> BoxFuture<'_, Result<(), DesktopError>> {
        self.0.release_all_inputs()
    }
    fn capabilities(&self) -> Capabilities {
        self.0.capabilities()
    }
}

async fn interrupted_text(mode: TaskKind) -> (ControlHandle, Arc<InterruptedText>, Arc<Harness>) {
    let io = Arc::new(Harness::default());
    let desktop = Arc::new(InterruptedText::default());
    let mut cfg = ControlConfig {
        task_kind: mode,
        ..config()
    };
    cfg.session_events.enabled = true;
    let c = start_control(
        cfg,
        desktop.clone(),
        io.clone(),
        None,
        ModelBundle {
            brain: io.clone(),
            speech: io.clone(),
            motor: io.clone(),
            verify: io.clone(),
            decider: Arc::new(NoopDecider),
            capabilities: io.capabilities,
        },
    )
    .await
    .unwrap();
    (c, desktop, io)
}

#[tokio::test]
async fn partial_text_aborts_the_block_without_counting_the_prefix_or_running_the_tail() {
    let (c, desktop, _) = interrupted_text(TaskKind::Run).await;
    let outcome = submit(
        &c,
        vec![
            ActionBlockStep::Wait { ms: 1 },
            text("prefix"),
            text("tail"),
        ],
    )
    .await;
    assert!(
        matches!(&outcome, ResultMsg::Block(BlockOutcome::Aborted {
        completed_steps: 1, planned_steps: 2, reason, ..
    }) if reason == "stale_target"),
        "{outcome:?}"
    );
    assert_eq!(desktop.0.recorded(), [Primitive::Text("p".into())]);
    assert!(desktop.0.held_inputs().unwrap().clear());
    let facts = c.session_events().await.unwrap().read_after(0);
    assert!(facts.iter().any(|event| matches!(
        event.fact,
        SessionFact::ActuationSettled {
            dispatch: DispatchDisposition::Partial,
            reason: Some(RefusalCode::StaleTarget),
            ..
        }
    )));
    assert!(facts.iter().any(|event| matches!(
        event.fact,
        SessionFact::TurnClosed {
            outcome: CommandOutcome::AppliedUnverified,
            ..
        }
    )));
}

#[tokio::test]
async fn correlated_partial_text_returns_the_same_non_retryable_receipt_on_lookup() {
    use deskdive::host::{
        ActRequest, Assessment, ExternalAction, ExternalHost, ExternalReply,
        ExternalRequest as Request, RequestId, RequestState, SubmissionOutcome,
    };
    let (c, desktop, _) = interrupted_text(TaskKind::Run).await;
    let ExternalReply::Registered(caps) = c.request(Request::RegisterClient).await.unwrap() else {
        panic!()
    };
    let client = caps.client_scope;
    c.request(Request::BeginTurn {
        client,
        request_id: RequestId(1),
    })
    .await
    .unwrap();
    let ExternalReply::Image { viewport, .. } = c
        .request(Request::Observe {
            client,
            include_image: true,
            monitor_id: None,
            roi: None,
            max_size: None,
            since_observation_id: None,
            full_desktop: false,
        })
        .await
        .unwrap()
    else {
        panic!()
    };
    let request_id = RequestId(2);
    let request = Request::Act {
        client,
        request_id,
        action: ActRequest {
            action: ExternalAction::Update(Update::Ready(Action::Text("prefix".into()))),
            observation: viewport.source,
            options: Default::default(),
            coordinates: Default::default(),
        },
    };
    let result = c.request(request.clone()).await.unwrap();
    assert!(
        matches!(&result, ExternalReply::Result(RequestState::Submitted(reply))
        if matches!(reply.outcome, SubmissionOutcome::Applied {verification:Assessment::Unavailable(_), ..})),
        "{result:?}"
    );
    assert_eq!(
        c.request(Request::GetResult { client, request_id })
            .await
            .unwrap(),
        result
    );
    assert_eq!(c.request(request).await.unwrap(), result);
    assert_eq!(desktop.0.recorded(), [Primitive::Text("p".into())]);
}

#[tokio::test]
async fn escape_drains_the_current_step_and_reports_only_applied_input() {
    let (io, h) = start_editor(TaskKind::Run).await;
    let stop = async {
        while !io.trace.lock().unwrap().contains(&"holding") {
            tokio::task::yield_now().await;
        }
        io.physical(InputKind::Key {
            key: "Escape".into(),
            pressed: true,
        });
    };
    let (message, ()) = tokio::time::timeout(std::time::Duration::from_secs(3), async {
        tokio::join!(
            submit(&h, vec![text("a"), text("slow"), text("tail")]),
            stop
        )
    })
    .await
    .unwrap();
    assert!(matches!(
        message,
        ResultMsg::Block(BlockOutcome::Aborted {
            completed_steps: 1,
            planned_steps: 2,
            state: SessionState::Paused,
            ..
        })
    ));
    assert_eq!(io.applied.lock().unwrap().len(), 1);
}

struct Editor(Arc<Harness>);
impl DesktopBackend for Editor {
    fn text_entry_evidence(&self) -> BoxFuture<'_, Result<TextEntryEvidence, DesktopError>> {
        self.0.text_entry_evidence()
    }
    fn preflight<'a>(
        &'a self,
        target: &'a deskdive::desktop::TargetBinding,
    ) -> BoxFuture<'a, deskdive::desktop::CheckResult> {
        self.0.preflight(target)
    }
    fn observe(&self, request: CaptureRequest) -> BoxFuture<'_, Result<Observation, DesktopError>> {
        self.0.observe(request)
    }
    fn apply(
        &self,
        id: u64,
        p: Primitive,
        token: CancellationToken,
    ) -> BoxFuture<'_, Result<Receipt, DesktopError>> {
        match &p {
            Primitive::Text(t) if t == "fail" => {
                return Box::pin(async { Err(DesktopError::Backend("input failed".into())) });
            }
            Primitive::Text(t) if t == "unverified" => {
                self.0.fail_capture.store(true, Ordering::Relaxed)
            }
            _ => {}
        }
        Box::pin(async move {
            let receipt = self.0.apply(id, p, token).await?;
            self.0.pixel.fetch_add(37, Ordering::Relaxed);
            Ok(receipt)
        })
    }
    fn events(&self) -> BoxStream<'static, Result<InputEvent, DesktopError>> {
        self.0.events()
    }
    fn release_all_inputs(&self) -> BoxFuture<'_, Result<(), DesktopError>> {
        self.0.release_all_inputs()
    }
    fn capabilities(&self) -> Capabilities {
        let mut caps = self.0.capabilities();
        if matches!(self.0.entry, Some(TextEntryEvidence::UnknownFocus { .. })) {
            caps.intervention.as_mut().unwrap().source = InterventionSource::QuartzEventTap;
        }
        caps
    }
}

async fn start_editor(mode: TaskKind) -> (Arc<Harness>, ControlHandle) {
    let io = Arc::new(Harness::default());
    let cfg = ControlConfig {
        task_kind: mode,
        ..config()
    };
    let h = editor_control(&io, cfg).await;
    (io, h)
}

async fn editor_control(io: &Arc<Harness>, cfg: ControlConfig) -> ControlHandle {
    start_control(
        cfg,
        Arc::new(Editor(io.clone())),
        io.clone(),
        None,
        ModelBundle {
            decider: Arc::new(NoopDecider),
            brain: io.clone(),
            motor: io.clone(),
            speech: io.clone(),
            verify: io.clone(),
            capabilities: io.capabilities,
        },
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn abort_counts_input_that_landed_even_if_capture_failed() {
    for (fault, count) in [("fail", 1), ("unverified", 2)] {
        let (io, h) = start_editor(TaskKind::Run).await;
        let message = submit(&h, vec![text("a"), text(fault), text("tail")]).await;
        assert!(
            matches!(message,ResultMsg::Block(BlockOutcome::Aborted{completed_steps,planned_steps,..}) if completed_steps==count && planned_steps==3-count)
        );
        assert_eq!(io.applied.lock().unwrap().len(), count);
    }
}

#[test]
fn terse_proposals_are_complete_and_mode_checked() {
    let parse = |line: &str| ActionBlock::parse_terse(line, MotorMode::Grounded);
    assert_eq!(
        parse(r#"type text=" a ; b ""#).unwrap().steps(),
        &[text(" a ; b ")]
    );
    assert!(matches!(
        parse(r#"click target="Save as""#).unwrap().steps(),
        [ActionBlockStep::Click {
            button: MouseButton::Left,
            count: 1,
            ..
        }]
    ));
    assert!(
        matches!(parse(r#"key name="Enter""#).unwrap().steps(),[ActionBlockStep::PressKey{chord}] if chord==&["Enter"])
    );
    for line in [
        "",
        "type text=\"no end",
        "key name=\"\"",
        "click target=\"a\" junk",
        "key name=\"a\"\ntype text=\"b\"",
        "stop",
        r#"type text="ok"; key name="""#,
        r#"key name="a"; key name="b"; key name="c"; key name="d""#,
    ] {
        assert!(parse(line).is_err(), "{line}");
    }
    for line in [
        r#"click target="0.3,0.4""#,
        r#"click x=0.3 y=0.4"#,
        r#"click target="{\"point\":{\"x\":0,\"y\":1}}""#,
    ] {
        assert!(
            parse(line)
                .unwrap_err()
                .to_string()
                .contains("TARGET_MODE_MISMATCH"),
            "{line}"
        );
    }
}

#[tokio::test]
async fn unchanged_frames_allow_the_remaining_steps_across_blocks() {
    let (io, h) = start(TaskKind::Run).await;
    for steps in [
        vec![move_step(), move_step()],
        vec![text("c"), text("tail")],
    ] {
        assert_eq!(
            submit(&h, steps).await,
            ResultMsg::Block(BlockOutcome::Completed { completed_steps: 2 })
        );
    }
    let status = h.status().await.unwrap();
    assert_eq!(status.state, SessionState::Ready);
    assert_eq!(status.pause_cause, None);
    assert_eq!(io.applied.lock().unwrap().len(), 4);
}

#[tokio::test]
async fn select_all_type_and_enter_run_once_without_visible_feedback() {
    let (io, h) = start(TaskKind::Run).await;
    let steps = vec![
        ActionBlockStep::PressKey {
            chord: vec!["Ctrl".into(), "a".into()],
        },
        text("sample"),
        ActionBlockStep::PressKey {
            chord: vec!["Enter".into()],
        },
    ];
    assert_eq!(
        submit(&h, steps).await,
        ResultMsg::Block(BlockOutcome::Completed { completed_steps: 3 })
    );
    assert_eq!(h.status().await.unwrap().state, SessionState::Ready);
    assert!(matches!(&io.applied.lock().unwrap()[..],
        [(_, Primitive::Key {chord: first}), (_, Primitive::Text(value)), (_, Primitive::Key {chord: last})]
        if first == &["Ctrl", "a"] && value == "sample" && last == &["Enter"]));
}

#[tokio::test]
async fn wait_has_one_capture_for_the_receipt_and_delivered_frame() {
    let (io, h) = start(TaskKind::Run).await;
    h.command("wait".into()).await.unwrap();
    let inputs = async |count| {
        timeout(Duration::from_secs(2), async {
            while io.brain_inputs.lock().unwrap().len() < count {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    };
    inputs(2).await;
    let before = io.captures.load(Ordering::Relaxed);
    let offset = io.brain_inputs.lock().unwrap().len();
    let envelope = envelope(&h.status().await.unwrap());
    io.brains
        .lock()
        .unwrap()
        .last()
        .unwrap()
        .1
        .unbounded_send(BrainEvent::Update {
            envelope,
            update: Update::Ready(Action::Wait(Duration::from_millis(60))),
        })
        .unwrap();
    inputs(offset + 2).await;
    let status = h.status().await.unwrap();
    let history = io.brain_inputs.lock().unwrap();
    assert_eq!(io.captures.load(Ordering::Relaxed), before + 1);
    assert!(matches!(&history[offset..],
        [BrainInput::ToolResult { result: ResultMsg::Executed { receipt, .. }, .. },
        BrainInput::Observation { observation, .. }, ..]
        if receipt.observation_id == before + 1 && receipt.observation_id == observation.observation_id
            && Some(observation.observation_id) == status.observation_id));
}

#[tokio::test]
async fn move_blocks_continue_across_window_changes_and_session_reset() {
    let (io, h) = start(TaskKind::Run).await;
    for i in 0..4 {
        if i == 1 {
            io.pixel.store(235, Ordering::Relaxed);
        }
        if i == 2 {
            io.window.store(2, Ordering::Relaxed);
            // A new window needs its own observation before submitting points.
            let fresh = h.observe(CaptureRequest::default()).await.unwrap();
            assert_eq!(fresh.active_window.unwrap().id, "2");
        }
        if i == 3 {
            h.reset_session(SessionResetReason::UserRequested)
                .await
                .unwrap();
        }
        assert_eq!(
            submit(&h, vec![move_step(), move_step()]).await,
            ResultMsg::Block(BlockOutcome::Completed { completed_steps: 2 })
        );
        assert_eq!(h.status().await.unwrap().state, SessionState::Ready);
    }
    assert_eq!(io.applied.lock().unwrap().len(), 8);
}

#[tokio::test]
async fn brain_receives_block_counts_after_denial_without_executing_the_tail() {
    let io = Arc::new(Harness::default());
    let mut cfg = config();
    cfg.boundaries
        .blocked_actions
        .push(policy::ActionClass::Key);
    let h = editor_control(&io, cfg).await;
    h.command("fill form".into()).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while io.brain_inputs.lock().unwrap().len() < 2 {
            tokio::task::yield_now().await;
        }
        let envelope = envelope(&h.status().await.unwrap());
        let update = Update::Block(
            ActionBlock::parse_terse(
                r#"type text="first"; key name="Enter"; type text="tail""#,
                MotorMode::Grounded,
            )
            .unwrap(),
        );
        io.brains
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .1
            .unbounded_send(BrainEvent::Update { envelope, update })
            .unwrap();
        while io.brain_inputs.lock().unwrap().len() < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(matches!(
        &io.brain_inputs.lock().unwrap()[2],
        BrainInput::ToolResult {
            result: ResultMsg::Block(BlockOutcome::Aborted {
                completed_steps: 1,
                planned_steps: 2,
                ..
            }),
            ..
        }
    ));
    assert_eq!(io.applied.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn standalone_clicks_on_unchanged_frames_leave_the_session_ready() {
    let (io, h) = start(TaskKind::Run).await;
    for i in 0..5 {
        if i == 2 {
            io.window.store(9, Ordering::Relaxed);
            h.observe(CaptureRequest::default()).await.unwrap();
        }
        let header = envelope(&h.status().await.unwrap());
        assert!(matches!(
            h.submit(header, support::query_click("File")).await,
            Ok(ResultMsg::Verified(_))
        ));
        assert_eq!(h.status().await.unwrap().state, SessionState::Ready);
    }
}

#[tokio::test]
async fn contradicted_click_aborts_but_ambiguous_pixels_allow_a_fresh_step() {
    use deskdive::models::{Check, Ctx, ModelError, Verdict, Verify};

    struct Verification(Verdict);
    impl Verify for Verification {
        fn assess(&self, _: Ctx, _: Check) -> BoxFuture<'static, Result<Verdict, ModelError>> {
            Box::pin(futures::future::ready(Ok(self.0.clone())))
        }
    }

    for (verdict, expected) in [
        (
            Verdict::Contradicted {
                reason: "click missed".into(),
            },
            Some("click missed"),
        ),
        (
            Verdict::Uncertain {
                reason: "unclear".into(),
            },
            None,
        ),
    ] {
        let io = Arc::new(Harness::default());
        let h = start_control(
            config(),
            io.clone(),
            io.clone(),
            None,
            ModelBundle {
                decider: Arc::new(NoopDecider),
                brain: io.clone(),
                motor: io.clone(),
                speech: io.clone(),
                verify: Arc::new(Verification(verdict)),
                capabilities: io.capabilities,
            },
        )
        .await
        .unwrap();
        let click = ActionBlockStep::Click {
            target: deskdive::models::Target::Query("Save".into()),
            button: MouseButton::Left,
            count: 1,
        };
        let outcome = submit(&h, vec![click, text("next")]).await;
        let Some(expected) = expected else {
            assert_eq!(
                outcome,
                ResultMsg::Block(BlockOutcome::Completed { completed_steps: 2 })
            );
            assert_eq!(io.applied.lock().unwrap().len(), 2);
            continue;
        };
        assert!(matches!(
            outcome,
            ResultMsg::Block(BlockOutcome::Aborted {
                completed_steps: 1,
                planned_steps: 1,
                reason,
                ..
            }) if reason == expected
        ));
        assert_eq!(io.applied.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn repeated_mcp_moves_defer_capture_until_the_next_input() {
    use deskdive::host::{
        Assessment, Host, LocalHost, PostAction, SubmissionOutcome, SubmitOptions,
    };

    let (io, h) = start(TaskKind::Run).await;
    let host = LocalHost::new(h.clone());
    for id in 1..=4 {
        let reply = host
            .submit_with_options(
                Some(GrantOwner::Mcp),
                envelope(&host.status().await.unwrap()),
                Update::Ready(move_step().into()),
                SubmitOptions {
                    post_action: PostAction::ClientManaged,
                    return_observation: false,
                },
            )
            .await
            .unwrap();
        assert!(matches!(reply.outcome, SubmissionOutcome::Applied {
            receipt, verification: Assessment::NotRequested,
        } if receipt.observation_id == id));
        assert_eq!(io.captures.load(Ordering::Relaxed), id);
        assert_eq!(h.status().await.unwrap().state, SessionState::Ready);
    }
    assert_eq!(io.applied.lock().unwrap().len(), 4);
    let result = h
        .submit_with_owner(
            GrantOwner::Mcp,
            envelope(&h.status().await.unwrap()),
            Update::Ready(Action::Key {
                chord: vec!["Enter".into()],
            }),
        )
        .await
        .unwrap();
    assert!(matches!(result, ResultMsg::AppliedUnverified { .. }));
    assert_eq!(io.applied.lock().unwrap().len(), 5);
}

#[tokio::test]
async fn brain_can_cancel_block_using_starting_observation_after_step_one() {
    let (io, h) = start_editor(TaskKind::Run).await;
    h.command("fill".into()).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while io.brain_inputs.lock().unwrap().len() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let start_status = h.status().await.unwrap();
    let start_env = envelope(&start_status);
    let tx = io.brains.lock().unwrap()[0].1.clone();
    let block = ActionBlock::new(vec![text("first"), ActionBlockStep::Wait { ms: 2000 }]).unwrap();
    tx.unbounded_send(BrainEvent::Update {
        envelope: start_env.clone(),
        update: Update::Block(block),
    })
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while h.status().await.unwrap().observation_id == start_status.observation_id {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let mut cancel_env = start_env;
    cancel_env.seq += 1;
    tx.unbounded_send(BrainEvent::Update {
        envelope: cancel_env,
        update: Update::Cancelled("abort block".into()),
    })
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while h.status().await.unwrap().state != SessionState::Ready {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

mod still {
    use super::*;
    use deskdive::{
        i18n::MsgKey,
        overlay::{
            FakeOverlay, HudContext, NoopOverlay, Overlay, OverlayError, OverlayEvent,
            PresentationSlot, Scene,
        },
    };
    use futures::channel::mpsc::UnboundedSender;
    use std::{path::Path, time::Duration};
    use tokio::{sync::mpsc, time::timeout};

    const TIMEOUT: Duration = Duration::from_secs(10);

    fn provision(mode: TaskKind, dir: &Path) -> ControlConfig {
        let mut cfg = config();
        cfg.task_kind = mode;
        cfg.screenshots.dir = Some(dir.canonicalize().unwrap());
        cfg
    }

    async fn until(ready: impl Fn() -> bool) {
        timeout(TIMEOUT, async {
            while !ready() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    async fn request(io: &Harness, h: &ControlHandle) -> (UnboundedSender<BrainEvent>, Envelope) {
        h.command("describe this window".into()).await.unwrap();
        until(|| io.brain_inputs.lock().unwrap().len() == 2).await;
        let brain = io.brains.lock().unwrap()[0].1.clone();
        let mut envelope = envelope(&h.status().await.unwrap());
        envelope.command_id = "save".into();
        brain
            .unbounded_send(BrainEvent::Update {
                envelope: envelope.clone(),
                update: Update::StillExport,
            })
            .unwrap();
        (brain, envelope)
    }

    async fn receipt(io: &Harness) -> ResultMsg {
        until(|| io.brain_inputs.lock().unwrap().len() >= 3).await;
        let inputs = io.brain_inputs.lock().unwrap();
        let [BrainInput::ToolResult { command_id, result }] = &inputs[2..] else {
            panic!("expected only the correlated tool result, without a frame");
        };
        assert_eq!(command_id, "save");
        result.clone()
    }

    // Keep the initial prompt and the frame to save distinguishable.
    async fn queue_frames(io: &Harness) -> Arc<image::RgbaImage> {
        let samples = Harness::default();
        let prompt = samples.observe(Default::default()).await.unwrap();
        samples.pixel.store(120, Ordering::Relaxed);
        let original = samples.observe(Default::default()).await.unwrap();
        io.observations
            .lock()
            .unwrap()
            .extend([prompt, original.clone()]);
        original.frame
    }

    fn only_png(dir: &Path) -> image::RgbaImage {
        let mut files = dir.read_dir().unwrap();
        let file = files.next().unwrap().unwrap().path();
        assert!(files.next().is_none());
        assert_eq!(file.extension().unwrap(), "png");
        image::open(file).unwrap().to_rgba8()
    }

    #[tokio::test]
    async fn guide_plan_and_unconfigured_exports_only_capture_the_prompt() {
        let dir = tempfile::tempdir().unwrap();
        for cfg in [
            config(),
            provision(TaskKind::Guide, dir.path()),
            provision(TaskKind::Plan, dir.path()),
        ] {
            let io = Arc::new(Harness::default());
            let h = io.start_with_config(cfg).await;
            request(&io, &h).await;
            assert_eq!(
                receipt(&io).await,
                ResultMsg::Failed("Still export unavailable".into())
            );
            assert_eq!(io.captures.load(Ordering::Relaxed), 1, "prompt only");
            assert!(io.applied.lock().unwrap().is_empty());
            assert_eq!(dir.path().read_dir().unwrap().count(), 0);
        }
    }

    #[tokio::test]
    async fn hidden_and_headless_exports_save_the_clean_frame() {
        let hidden = Arc::new(FakeOverlay::new());
        hidden.hide_for_capture().await.unwrap();
        for overlay in [hidden as Arc<dyn Overlay>, Arc::new(NoopOverlay::new())] {
            let dir = tempfile::tempdir().unwrap();
            let io = Arc::new(Harness::default());
            let h = io
                .start_with_overlay(provision(TaskKind::Run, dir.path()), overlay)
                .await;
            let original = queue_frames(&io).await;
            request(&io, &h).await;
            assert_eq!(
                receipt(&io).await,
                ResultMsg::StillExported { observation_id: 2 }
            );
            assert_eq!(only_png(dir.path()), *original);
            assert_eq!(io.captures.load(Ordering::Relaxed), 2);
            assert!(io.applied.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn headless_export_discards_the_staged_file_when_the_foreground_changes() {
        let dir = tempfile::tempdir().unwrap();
        let io = Arc::new(Harness::default());
        let h = io
            .start_with_overlay(
                provision(TaskKind::Run, dir.path()),
                Arc::new(NoopOverlay::new()),
            )
            .await;
        let prompt = Harness::default()
            .observe(Default::default())
            .await
            .unwrap();
        io.observations.lock().unwrap().push_back(prompt);
        io.window.store(2, Ordering::Relaxed);
        request(&io, &h).await;
        assert_eq!(
            receipt(&io).await,
            ResultMsg::Failed("Still export unavailable".into())
        );
        assert_eq!(io.captures.load(Ordering::Relaxed), 2);
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }

    #[tokio::test]
    async fn provisioned_brain_does_not_grant_still_export_to_submissions_or_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let io = Arc::new(Harness::default());
        let cfg = provision(TaskKind::Run, dir.path());
        let h = io.start_with_config(cfg).await;
        h.command("describe this window".into()).await.unwrap();
        let before = h.status().await.unwrap();
        assert!(matches!(
            h.submit(envelope(&before), Update::StillExport).await,
            Err(ControlError::InvalidRequest(_))
        ));
        for name in ["save_screenshot", "still_export"] {
            let alias = Update::SemanticAction {
                intent: name.into(),
                target: "screen".into(),
                expected_effect: "saved".into(),
            };
            assert!(matches!(
                h.submit_with_owner(GrantOwner::Mcp, envelope(&before), alias)
                    .await,
                Err(ControlError::InvalidRequest(_))
            ));
            let steps = serde_json::json!([{"type_text":{"text":"first"}}, {(name):{}}]);
            assert!(serde_json::from_value::<ActionBlock>(steps).is_err());
            assert!(ActionBlock::parse_terse(name, MotorMode::Direct).is_err());
        }
        assert_eq!(h.status().await.unwrap(), before);
        assert_eq!(io.captures.load(Ordering::Relaxed), 1);
        assert!(io.applied.lock().unwrap().is_empty());
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }

    struct NoticeHud {
        surface: Arc<Harness>,
        notices: mpsc::UnboundedSender<MsgKey>,
        stall: bool,
    }

    impl Overlay for NoticeHud {
        fn presentation_slot(&self) -> &PresentationSlot {
            self.surface.presentation_slot()
        }
        fn supports_confirmation(&self) -> bool {
            self.surface.supports_confirmation()
        }
        fn is_visible_surface(&self) -> bool {
            self.surface.is_visible_surface()
        }
        fn present_hud(
            &self,
            scene: Scene,
            context: HudContext,
        ) -> BoxFuture<'_, Result<(), OverlayError>> {
            Box::pin(async move {
                if let Some(key @ (MsgKey::StillExportSaving | MsgKey::StillExportSaved)) =
                    context.notice
                {
                    self.notices.send(key).unwrap();
                    if self.stall {
                        return futures::future::pending().await;
                    }
                    return Err(OverlayError::Unavailable("HUD unavailable".into()));
                }
                self.surface.present_hud(scene, context).await
            })
        }
        fn present(&self, scene: Scene) -> BoxFuture<'_, Result<(), OverlayError>> {
            self.surface.present(scene)
        }
        fn events(&self) -> BoxStream<'static, Result<OverlayEvent, OverlayError>> {
            Overlay::events(self.surface.as_ref())
        }
        fn hide_for_capture(&self) -> BoxFuture<'_, Result<(), OverlayError>> {
            self.surface.hide_for_capture()
        }
        fn restore_after_capture(&self) -> BoxFuture<'_, Result<(), OverlayError>> {
            self.surface.restore_after_capture()
        }
    }

    #[tokio::test]
    async fn failed_or_stalled_notices_cannot_block_export_or_its_receipt() {
        for stall in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let io = Arc::new(Harness::default());
            let (notices, mut rx) = mpsc::unbounded_channel();
            let hud = Arc::new(NoticeHud {
                surface: io.clone(),
                notices,
                stall,
            });
            let h = io
                .start_with_overlay(provision(TaskKind::Run, dir.path()), hud)
                .await;
            let original = queue_frames(&io).await;
            request(&io, &h).await;
            assert_eq!(
                receipt(&io).await,
                ResultMsg::StillExported { observation_id: 2 }
            );
            assert_eq!(rx.try_recv().unwrap(), MsgKey::StillExportSaving);
            assert_eq!(rx.try_recv().unwrap(), MsgKey::StillExportSaved);
            assert_eq!(only_png(dir.path()), *original);
        }
    }
}

#[tokio::test]
async fn waits_keep_step_ordinals_and_each_accepted_block_has_its_own_proposal() {
    let io = Arc::new(Harness::default());
    let mut cfg = config();
    cfg.session_events.enabled = true;
    let c = editor_control(&io, cfg).await;
    for steps in [
        vec![text("a"), ActionBlockStep::Wait { ms: 1 }, text("b")],
        vec![ActionBlockStep::Wait { ms: 1 }, text("c")],
        vec![ActionBlockStep::Wait { ms: 1 }, text("d")],
    ] {
        let result = submit(&c, steps).await;
        assert!(
            matches!(result, ResultMsg::Block(BlockOutcome::Completed { .. })),
            "{result:?}"
        );
    }
    let steps = c
        .session_events()
        .await
        .unwrap()
        .read_after(0)
        .into_iter()
        .filter_map(|e| match e.fact {
            SessionFact::ActuationSettled { step, .. } => Some((step.proposal_id, step.step_index)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(steps, [(1, 0), (1, 2), (2, 1), (3, 1)]);
}

#[tokio::test]
async fn headless_boundary_denial_reports_the_executed_prefix() {
    let io = Arc::new(Harness::default());
    let mut cfg = config();
    cfg.boundaries
        .blocked_actions
        .push(policy::ActionClass::Key);
    let c = io
        .start_with_overlay(cfg, Arc::new(deskdive::overlay::NoopOverlay::new()))
        .await;
    let result = submit(
        &c,
        vec![
            text("first"),
            ActionBlockStep::PressKey {
                chord: vec!["Enter".into()],
            },
            text("tail"),
        ],
    )
    .await;
    assert!(matches!(result, ResultMsg::Block(BlockOutcome::Aborted {
        completed_steps: 1,
        planned_steps: 2,
        reason, ..
    }) if reason == "policy_denied"));
    assert_eq!(io.applied.lock().unwrap().len(), 1);
}

#[test]
fn workflow_bounds_do_not_change_legacy_block_limits() {
    let valid =
        |steps, checkpoints| ControlValidation::workflow(&Workflow { steps, checkpoints }).is_ok();
    for count in [0, 1, 12, 13] {
        assert_eq!(
            valid(vec![move_step(); count], vec![]),
            matches!(count, 1 | 12)
        );
    }
    for checkpoints in [vec![0], vec![2, 1], vec![1, 1], vec![5], vec![1, 2, 3, 4]] {
        assert!(!valid(vec![move_step(); 5], checkpoints));
    }
    assert!(valid(vec![move_step(); 4], vec![1, 2, 3]));
    let wait = |ms| ActionBlockStep::Wait { ms };
    assert!(!valid(vec![wait(0)], vec![]));
    assert!(valid(
        vec![wait(1000), wait(1000), wait(0), move_step()],
        vec![]
    ));
    assert!(!valid(vec![wait(1001), move_step()], vec![]));
    assert!(!valid(
        vec![move_step(), wait(1000), wait(1000), wait(1)],
        vec![]
    ));
    for len in [255, 256] {
        assert_eq!(
            valid(vec![text(&"字".repeat(len)), text("😀")], vec![]),
            len == 255
        );
    }
    for n in [0, 1, 8, 9] {
        assert_eq!(
            valid(
                vec![ActionBlockStep::PressKey {
                    chord: vec!["a".into(); n]
                }],
                vec![]
            ),
            matches!(n, 1 | 8)
        );
    }
    assert!(!valid(
        vec![ActionBlockStep::PressKey {
            chord: vec!["　".into()]
        }],
        vec![]
    ));
    let target = Target::Point(NormPoint { x: 0.5, y: 0.5 });
    for count in [0, 1, 3, 4, 255] {
        let click = ActionBlockStep::Click {
            target: target.clone(),
            button: MouseButton::Left,
            count,
        };
        assert_eq!(valid(vec![click.clone()], vec![]), (1..=3).contains(&count));
        assert_eq!(ActionBlock::new(vec![click]).is_ok(), count != 0);
    }
    for delta in [-21, -20, -1, 0, 1, 20, 21] {
        assert_eq!(
            valid(
                vec![ActionBlockStep::Scroll {
                    target: target.clone(),
                    delta
                }],
                vec![]
            ),
            delta != 0 && (-20..=20).contains(&delta)
        );
    }
}

#[test]
fn workflow_checkpoint_errors_explain_before_final_step_rule() {
    let err = ControlValidation::workflow(&Workflow {
        steps: vec![move_step()],
        checkpoints: vec![1],
    })
    .unwrap_err();
    match err {
        ControlError::InvalidRequest(msg) => {
            assert!(
                msg.contains("1-step") && msg.contains("before the final step"),
                "{msg}"
            );
        }
        other => panic!("unexpected error: {other:?}"),
    }

    let err = ControlValidation::workflow(&Workflow {
        steps: vec![move_step(); 2],
        checkpoints: vec![2],
    })
    .unwrap_err();
    match err {
        ControlError::InvalidRequest(msg) => {
            assert!(msg.contains("before the final step"), "{msg}");
        }
        other => panic!("unexpected error: {other:?}"),
    }

    for checkpoints in [vec![2, 1], vec![1, 1], vec![0], vec![1, 2, 3, 4]] {
        assert!(
            ControlValidation::workflow(&Workflow {
                steps: vec![move_step(); 5],
                checkpoints,
            })
            .is_err()
        );
    }
    assert!(
        ControlValidation::workflow(&Workflow {
            steps: vec![move_step()],
            checkpoints: vec![],
        })
        .is_ok()
    );
    assert!(
        ControlValidation::workflow(&Workflow {
            steps: vec![move_step(); 4],
            checkpoints: vec![1, 2, 3],
        })
        .is_ok()
    );
}
