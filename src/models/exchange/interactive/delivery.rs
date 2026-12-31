//! Exactly one encoding or write can own the socket's frame slot. A new
//! observation replaces the successor in Session::latest, never this slot.
use super::*;

use std::{cell::Cell, task::Poll};

// The producer is polled inline by Owner. A capture request lives for just
// that poll, so control events win and a retired stream cannot leave a timer
// or a queued capture behind.
tokio::task_local! {
    static CAPTURE: Cell<Option<ExchangeRef>>;
}

impl ExchangeContext {
    pub(in crate::models) fn demand_frame(exchange: ExchangeRef) {
        let _ = CAPTURE.try_with(|request| request.set(Some(exchange)));
    }

    /// Poll ordinary work first. Only an active, authorized visual exchange
    /// may ask Owner for a fresh observation when that work is pending.
    pub async fn with_frame_demand<T>(
        authorized: bool,
        work: impl Future<Output = T>,
    ) -> Result<T, ExchangeRef> {
        if !authorized {
            return Ok(work.await);
        }
        tokio::pin!(work);
        CAPTURE
            .scope(
                Cell::new(None),
                std::future::poll_fn(|cx| match work.as_mut().poll(cx) {
                    Poll::Ready(event) => Poll::Ready(Ok(event)),
                    Poll::Pending => CAPTURE.with(|request| match request.take() {
                        Some(exchange) => Poll::Ready(Err(exchange)),
                        None => Poll::Pending,
                    }),
                }),
            )
            .await
    }
}

#[derive(Default)]
enum Stage {
    #[default]
    Idle,
    Offered(BoxFuture<'static, EncodedFrame>),
    Encoded(EncodedFrame),
    AwaitingAudio(EncodedFrame),
    Writing(FrameSequence),
    Flushed(FrameSequence),
    Delivered,
}

#[derive(Default)]
pub(super) struct Delivery {
    stage: Stage,
    pub(super) deadline: Option<Instant>,
}

impl Delivery {
    pub(super) fn idle(&self) -> bool {
        matches!(self.stage, Stage::Idle | Stage::Delivered)
    }

    pub(super) fn pointing(&self) -> bool {
        matches!(&self.stage, Stage::Encoded(frame) if matches!(frame.view, Ok(View::Mark(_) | View::Clear(_))))
    }

    pub(super) fn encoding(&self) -> bool {
        matches!(self.stage, Stage::Offered(_))
    }

    pub(super) fn ready(&self, real_audio: bool) -> bool {
        matches!(self.stage, Stage::Encoded(_))
            || real_audio && matches!(self.stage, Stage::AwaitingAudio(_))
    }

    pub(super) async fn encode(&mut self, combined: bool) {
        let Stage::Offered(encode) = &mut self.stage else {
            unreachable!()
        };
        let frame = encode.await;
        let pair = combined
            && matches!(
                &frame.view,
                Ok(View::Clear(_)
                    | View::Mark(_)
                    | View::Screen {
                        unchanged: None,
                        ..
                    })
            );
        self.stage = Stage::Encoded(frame);
        if pair && let Stage::Encoded(frame) = std::mem::take(&mut self.stage) {
            self.stage = Stage::AwaitingAudio(frame);
        }
    }

    pub(super) fn take_ready(&mut self, real_audio: bool) -> Option<EncodedFrame> {
        if !self.ready(real_audio) {
            return None;
        }
        match std::mem::take(&mut self.stage) {
            Stage::Encoded(frame) | Stage::AwaitingAudio(frame) => Some(frame),
            _ => unreachable!(),
        }
    }

    pub(super) fn writing(&mut self, frame: FrameSequence) {
        self.stage = Stage::Writing(frame);
    }

    pub(super) fn flushed(&mut self, frame: FrameSequence) -> Result<(), ModelError> {
        if !matches!(self.stage, Stage::Writing(id) if id == frame) {
            return Err(invalid_response());
        }
        self.stage = Stage::Flushed(frame);
        Ok(())
    }

    pub(super) fn validate(&self, receipt: FrameDelivery) -> Result<(), ModelError> {
        if receipt.acknowledged_baseline.is_none()
            && !matches!(self.stage, Stage::Flushed(id) if id == receipt.frame)
        {
            return Err(invalid_response());
        }
        Ok(())
    }

    pub(super) fn delivered(&mut self) {
        self.stage = Stage::Delivered;
        self.deadline = None;
    }

    pub(super) fn cancel(&mut self) {
        *self = Self::default();
    }
}

impl Session {
    pub(super) fn demand_at(&mut self) -> Option<Instant> {
        let active = self.active.as_ref()?;
        if (self.capabilities.max_fps.is_none()
            && !self.capabilities.combined_av_frames
            && self.visual.is_none())
            || self.retiring()
            || !self.can_upload()
            || (self.visual.is_some() && (self.latest.is_some() || !self.delivery.idle()))
            || self.marked_source.is_some()
            || !self.pointing.is_empty()
            || CAPTURE.try_with(|_| ()).is_err()
        {
            return None;
        }
        let current = self.snapshot()?;
        let deadline = current.deadline?;
        let limit = self
            .visual
            .as_ref()
            .map_or(deadline, |wait| deadline.min(wait.deadline));
        let now = Instant::now();
        if current.response != *active || Some(current.surface) != self.surface || limit <= now {
            return None;
        }
        // A slow upload can own one frame and one replaceable successor.
        // Neither changes the local sampling clock.
        match self.visual.as_ref().map(|wait| &wait.target) {
            None => self.capture.request(CapturePriority::Inference),
            Some(PostAction::After { .. }) => self
                .capture
                .request(CapturePriority::VerificationOrContinuation),
            Some(PostAction::Verified(_)) => {}
        }
        let due = self.capture.due_at(now)?;
        (due < limit).then_some(due)
    }

    pub(super) fn request_frame(&mut self) {
        if self.demand_at().is_none()
            || FramePacer::next_recipient([((), &mut self.capture)], Instant::now()).is_none()
        {
            return;
        }
        ExchangeContext::demand_frame(self.exchange());
    }

    pub(super) fn offer_frame(&mut self, encode: BoxFuture<'static, EncodedFrame>) {
        debug_assert!(self.delivery.idle());
        let deadline = self.visual.as_ref().map(|wait| wait.deadline).or_else(|| {
            self.capabilities.combined_av_frames.then(|| {
                let until = Instant::now() + Duration::from_secs(1);
                self.snapshot()
                    .and_then(|s| s.deadline)
                    .map_or(until, |d| d.min(until))
            })
        });
        self.delivery = Delivery {
            stage: Stage::Offered(encode),
            deadline,
        };
    }

    pub(super) fn delivery_deadline(&self) -> Option<Instant> {
        self.visual
            .as_ref()
            .map(|wait| wait.deadline)
            .into_iter()
            .chain(self.delivery.deadline.filter(|_| !self.delivery.idle()))
            .min()
    }

    pub(super) fn restore_clean(&mut self) {
        if self.check_privacy().is_ok()
            && let Some(clean) = self.marked_source.take()
            && self.surface == self.snapshot().map(|s| s.surface)
        {
            let offered = self.next_sequence();
            self.offer_frame(
                async move {
                    EncodedFrame {
                        exchange: clean.exchange,
                        offered,
                        id: clean.id,
                        revision: clean.revision,
                        view: Ok(View::Clear(clean.jpeg)),
                    }
                }
                .boxed(),
            );
        }
    }
}
