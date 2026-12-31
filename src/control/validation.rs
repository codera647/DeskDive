//! Argument checks only. Admission and desktop state belong to the owner.

use super::{Action, ActionBlock, ControlError, Update};
use crate::{
    desktop::{NormPoint, Rect},
    models::Target,
    overlay::OverlayShape,
};

pub struct ControlValidation;

impl ControlValidation {
    /// A bare application, a trailing slash and the explicit question mark
    /// all request discovery. Slashes inside a button name remain literal.
    pub(super) fn background_target(update: &Update) -> Option<(&str, &str)> {
        let Update::SemanticAction { intent, target, .. } = update else {
            return None;
        };
        if !intent.eq_ignore_ascii_case("press_button") {
            return None;
        }
        let (app, label) = target.split_once('/').unwrap_or((target, ""));
        Some((app, if label == "?" { "" } else { label }))
    }

    pub(super) fn background_intent(
        update: &Update,
    ) -> Option<crate::desktop::semantic::BackgroundActionIntent> {
        let (application, label) = Self::background_target(update)?;
        Some(
            crate::desktop::semantic::BackgroundActionIntent::PressButton {
                application: application.to_owned(),
                label: label.to_owned(),
            },
        )
    }

    pub fn model_timeout_secs(value: Option<u64>) -> Result<(), ControlError> {
        if let Some(seconds) = value {
            Self::model_timeout(std::time::Duration::from_secs(seconds))?;
        }
        Ok(())
    }

    pub(super) fn model_timeout(timeout: std::time::Duration) -> Result<(), ControlError> {
        require(!timeout.is_zero(), "model_timeout_secs must be positive")
    }

    pub fn max_task_responses(value: Option<u32>) -> Result<(), ControlError> {
        require(
            value != Some(0),
            "max_task_responses must be at least 1 (omit for unlimited)",
        )
    }

    pub fn max_task_secs(value: Option<u64>) -> Result<(), ControlError> {
        require(
            value != Some(0),
            "max_task_secs must be at least 1 (omit for unlimited)",
        )
    }

    pub(super) fn normalize(update: &mut Update) {
        match update {
            Update::Ready(Action::Key { chord }) => {
                for key in chord {
                    if key == "\x08" {
                        *key = "Backspace".into();
                    }
                }
            }
            Update::Ready(Action::Text(text)) if text == "\x08" => {
                *update = Update::Ready(Action::Key {
                    chord: vec!["Backspace".into()],
                });
            }
            _ => {}
        }
    }

    pub(super) fn still_request(update: &Update) -> bool {
        matches!(update, Update::StillExport)
            || matches!(update,
            Update::SemanticAction {intent, ..} if ["save_screenshot", "still_export"]
                .iter().any(|alias| intent.trim().eq_ignore_ascii_case(alias)))
    }

    pub fn update(update: &Update) -> Result<(), ControlError> {
        match update {
            Update::StillExport => Err(ControlError::InvalidRequest(
                super::STILL_EXPORT_UNAVAILABLE.into(),
            )),
            Update::Hold(_) => Err(ControlError::InvalidRequest("hold_unavailable".into())),
            Update::Begin(_) => Ok(()),
            Update::Delta(text) | Update::Cancelled(text) => nonblank(text),
            Update::Ready(action) => Self::action(action),
            Update::Block(block) => Self::action_block(block),
            Update::SemanticAction {
                intent,
                target,
                expected_effect,
            } => {
                require(
                    !Self::still_request(update),
                    "Still export is not a semantic action",
                )?;
                require(
                    !intent.trim().is_empty(),
                    "intent must be a nonblank string",
                )?;
                if let Some((app, label)) = Self::background_target(update) {
                    require(
                        crate::desktop::semantic::check_application(app, &[]).is_ok()
                            && (label.is_empty()
                                || crate::desktop::semantic::valid_button_label(label)),
                        "Expected an exact application/button label or application/?",
                    )?;
                }
                if !intent.eq_ignore_ascii_case("clipboard_paste") {
                    require(
                        !target.trim().is_empty(),
                        "target must be a nonblank string",
                    )?;
                }
                require(
                    !expected_effect.trim().is_empty(),
                    "expected_effect must describe the expected change",
                )
            }
            Update::SceneDelta { changes, .. } => {
                require(changes.len() <= 16, "Expected at most 16 shapes")?;
                changes.iter().enumerate().try_for_each(|(i, shape)| {
                    Self::shape(shape).map_err(|error| match error {
                        ControlError::InvalidRequest(reason) => {
                            ControlError::InvalidRequest(format!("shapes[{i}].{reason}"))
                        }
                        other => other,
                    })
                })
            }
        }
    }

    pub(super) fn shape(shape: &OverlayShape) -> Result<(), ControlError> {
        match shape {
            OverlayShape::Circle { center, radius_px } => circle(*center, *radius_px),
            OverlayShape::Box { bounds } => rectangle(*bounds),
            OverlayShape::Arrow { from, to } => arrow(*from, *to),
            OverlayShape::Label { at, text } => label(*at, text),
        }
    }

    pub fn action(action: &Action) -> Result<(), ControlError> {
        match action {
            Action::Move { target }
            | Action::Inspect {
                target: Some(target),
            } => check_target("target", target),
            Action::Click { target, count, .. } => {
                check_target("target", target)?;
                require(*count > 0, "Click count must be in [1,255]")
            }
            Action::Drag { from, to } => {
                check_target("from", from)?;
                check_target("to", to)
            }
            Action::Scroll { target, delta } => {
                check_target("target", target)?;
                require(
                    *delta != 0 && (-20..=20).contains(delta),
                    "scroll.delta must be a nonzero integer in [-20,20]",
                )
            }
            Action::Key { chord } => {
                require(!chord.is_empty(), "Empty key chord")?;
                require(
                    chord.iter().all(|key| !key.trim().is_empty()),
                    "chord must contain nonblank key names",
                )
            }
            Action::Text(text) => require(!text.is_empty(), "Text must not be empty"),
            Action::Circle { center, radius_px } => circle(*center, *radius_px),
            Action::Box { bounds } => rectangle(*bounds),
            Action::Arrow { from, to } => arrow(*from, *to),
            Action::Label { at, text } => label(*at, text),
            Action::Wait(delay) => require(
                tokio::time::Instant::now().checked_add(*delay).is_some(),
                "Invalid wait",
            ),
            Action::Inspect { target: None } | Action::Stop | Action::Clear => Ok(()),
        }
    }

    pub fn workflow(workflow: &super::Workflow) -> Result<(), ControlError> {
        use super::block::*;
        let len = workflow.steps.len();
        require(
            (1..=MAX_WORKFLOW_STEPS).contains(&len),
            "Expected 1 to 12 workflow steps",
        )?;
        if !workflow.checkpoints.is_empty() && len == 1 {
            return Err(ControlError::InvalidRequest(
                "Checkpoints must reference steps before the final step (a 1-step workflow cannot have checkpoints)".into(),
            ));
        }
        let mut previous = 0;
        require(
            workflow.checkpoints.len() <= MAX_WORKFLOW_CHECKPOINTS
                && workflow.checkpoints.iter().all(|&ordinal| {
                    let valid = ordinal > previous && usize::from(ordinal) < len;
                    previous = ordinal;
                    valid
                }),
            "Expected up to three strictly increasing checkpoint ordinals before the final step (1..step_count)",
        )?;

        let mut wait = 0;
        let mut text = 0;
        let mut actuating = false;
        for step in &workflow.steps {
            match step {
                WorkflowStep::Wait { ms } => {
                    require(*ms <= MAX_WORKFLOW_WAIT_MS, "Workflow wait exceeds 1000 ms")?;
                    wait += ms;
                    require(
                        wait <= MAX_WORKFLOW_TOTAL_WAIT_MS,
                        "Workflow waits exceed 2000 ms",
                    )?;
                    continue;
                }
                WorkflowStep::TypeText { text: value } => {
                    text += value.chars().count();
                    require(
                        text <= MAX_WORKFLOW_TEXT_SCALARS,
                        "Workflow text exceeds 256 characters",
                    )?;
                }
                WorkflowStep::PressKey { chord } => require(
                    chord.len() <= MAX_WORKFLOW_CHORD_KEYS,
                    "Workflow chord exceeds 8 keys",
                )?,
                WorkflowStep::Click { count, .. } => require(
                    *count <= MAX_WORKFLOW_CLICK_COUNT,
                    "Workflow click count exceeds 3",
                )?,
                _ => {}
            }
            Self::action(&step.clone().into())?;
            actuating = true;
        }
        require(actuating, "Workflow needs an actuating step")
    }

    pub fn action_block(block: &ActionBlock) -> Result<(), ControlError> {
        require(
            (1..=ActionBlock::MAX_STEPS).contains(&block.steps().len()),
            "Expected 1 to 3 steps",
        )?;
        if let Some(timing) = block.timing() {
            let mut previous = 0;
            require(
                timing.len() == block.steps().len(),
                "Expected one timing per step",
            )?;
            for step in timing {
                require(
                    previous <= step.offset_ms
                        && step.offset_ms < step.expiry_ms
                        && step.expiry_ms <= super::block::WORKFLOW_DEADLINE_SECS * 1000,
                    "Step offsets must be nondecreasing and precede expiry within 12 seconds",
                )?;
                previous = step.offset_ms;
            }
        }
        block
            .steps()
            .iter()
            .try_for_each(|step| Self::action(&step.clone().into()))
    }
}

fn require(valid: bool, message: &str) -> Result<(), ControlError> {
    if valid {
        Ok(())
    } else {
        Err(ControlError::InvalidRequest(message.into()))
    }
}

fn nonblank(text: &str) -> Result<(), ControlError> {
    require(!text.trim().is_empty(), "Expected nonblank text")
}

fn check_target(field: &str, target: &Target) -> Result<(), ControlError> {
    match target {
        Target::Node(_) => Ok(()),
        Target::Point(p) => point(&format!("{field}.point"), *p),
        Target::Query(query) => require(
            !query.trim().is_empty(),
            &format!("{field}.query must be a nonblank string"),
        ),
    }
}

fn point(field: &str, p: NormPoint) -> Result<(), ControlError> {
    if super::canvas::point(p) {
        return Ok(());
    }
    let axis = if (0.0..=1.0).contains(&p.x) { "y" } else { "x" };
    Err(ControlError::InvalidRequest(format!(
        "{field}.{axis} must be in [0,1]. Express x and y as fractions of screen width and height."
    )))
}

fn circle(center: NormPoint, radius: f64) -> Result<(), ControlError> {
    point("circle.center", center)?;
    require(
        radius.is_finite() && radius > 0.0,
        "circle.radius_px must be positive",
    )
}

fn rectangle(bounds: Rect) -> Result<(), ControlError> {
    require(
        bounds.width > 0 && bounds.height > 0,
        "box.bounds.width and height must be positive",
    )
}

fn arrow(from: NormPoint, to: NormPoint) -> Result<(), ControlError> {
    point("arrow.from", from)?;
    point("arrow.to", to)
}

fn label(at: NormPoint, text: &str) -> Result<(), ControlError> {
    point("label.at", at)?;
    nonblank(text)
}
