"""End-to-end detection pipeline coordinating the four external boundary seams."""

from __future__ import annotations

import contextlib
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from anti_bird.config import AppConfig
from anti_bird.domain import DecisionKind, Detection, Frame, PolicyDecision, Polygon
from anti_bird.motion import ProtectedZoneMotionGate
from anti_bird.observability import (
    EventKind,
    EventRecord,
    EventSink,
    SnapshotStore,
    serialize_detection,
    serialize_pulse,
)
from anti_bird.policy import TriggerPolicy
from anti_bird.ports import Clock, DeterrentActuator, FrameSource, ObjectDetector
from anti_bird.training_samples import SampleCategory, TrainingSampleStore


@runtime_checkable
class _UncertainDetector(Protocol):
    def detect_with_uncertain(
        self,
        frame: Frame,
        *,
        uncertain_min_confidence: float,
    ) -> tuple[Sequence[Detection], Sequence[Detection]]: ...


@dataclass(frozen=True)
class PipelineSummary:
    """Aggregate statistics returned when a pipeline run completes."""

    frames_processed: int
    decision_counts: dict[DecisionKind, int]
    pulses_fired: int


class DetectionPipeline:
    """Runs FrameSource -> MotionGate -> ObjectDetector -> TriggerPolicy -> DeterrentActuator."""

    def __init__(
        self,
        config: AppConfig,
        frame_source: FrameSource,
        detector: ObjectDetector,
        actuator: DeterrentActuator,
        clock: Clock,
        rng: random.Random | None = None,
        *,
        event_sink: EventSink | None = None,
        snapshot_store: SnapshotStore | None = None,
        training_sample_store: TrainingSampleStore | None = None,
    ) -> None:
        self._frame_source = frame_source
        self._detector = detector
        self._actuator = actuator
        self._clock = clock
        self._event_sink = event_sink
        self._snapshot_store = snapshot_store
        self._training_sample_store = training_sample_store
        self._state_lock = threading.RLock()
        self._motion_gate = ProtectedZoneMotionGate(
            config=config.motion_gate,
            zone=config.protected_zone.to_polygon(),
        )
        self._policy = TriggerPolicy(config=config, clock=clock, rng=rng)

    def update_protected_zone(self, new_zone: Polygon) -> None:
        """Atomically swap the active Protected Zone across motion gate, policy, and snapshots."""
        with self._state_lock:
            self._motion_gate.update_zone(new_zone)
            self._policy.update_zone(new_zone)
            if self._snapshot_store is not None:
                self._snapshot_store.update_zone(new_zone)

    def _detect_frame(
        self,
        frame: Frame,
    ) -> tuple[Sequence[Detection], Sequence[Detection]]:
        store = self._training_sample_store
        if (
            store is not None
            and store.enabled
            and store.uncertain_min_confidence is not None
            and isinstance(self._detector, _UncertainDetector)
        ):
            return self._detector.detect_with_uncertain(
                frame,
                uncertain_min_confidence=store.uncertain_min_confidence,
            )
        return self._detector.detect(frame), ()

    def _save_snapshot(
        self,
        frame: Frame,
        event: EventKind,
        detections: Sequence[Detection],
        zone: Polygon,
    ) -> tuple[str | None, str | None]:
        if self._snapshot_store is None:
            return None, None
        try:
            saved = self._snapshot_store.save_annotated(frame, event, detections, zone=zone)
        except (OSError, RuntimeError, ValueError) as exc:
            return None, f"Snapshot write failed ({type(exc).__name__})."
        return (str(saved) if saved is not None else None), None

    def _save_training_sample(
        self,
        frame: Frame,
        category: SampleCategory,
        detections: Sequence[Detection],
        timestamp: datetime,
    ) -> str | None:
        if self._training_sample_store is None:
            return None
        try:
            self._training_sample_store.save_sample(
                frame,
                category,
                detections,
                timestamp=timestamp,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            return f"Training sample write failed ({type(exc).__name__})."
        return None

    def _emit_training_sample_error(self, timestamp: datetime, message: str) -> None:
        if self._event_sink is None:
            return
        with contextlib.suppress(Exception):
            self._event_sink.emit(
                EventRecord(
                    timestamp=timestamp.isoformat(),
                    event=EventKind.TRAINING_SAMPLE_ERROR,
                    error=message,
                )
            )

    def _emit_decision(
        self,
        frame: Frame,
        decision: PolicyDecision,
        evaluated_zone: Polygon,
        uncertain_detections: Sequence[Detection] = (),
    ) -> None:
        if (
            self._event_sink is None
            and self._snapshot_store is None
            and self._training_sample_store is None
        ):
            return
        errors: list[str] = []
        if decision.kind is DecisionKind.TRIGGERED:
            event_kind = EventKind.TRIGGER
            snapshot_path, snapshot_error = self._save_snapshot(
                frame, event_kind, decision.bird_detections, evaluated_zone
            )
            if snapshot_error is not None:
                errors.append(snapshot_error)
            sample_error = self._save_training_sample(
                frame,
                SampleCategory.TRIGGER,
                decision.bird_detections,
                decision.timestamp,
            )
            if sample_error is not None:
                errors.append(sample_error)
        elif decision.kind is DecisionKind.SAFETY_VETO:
            event_kind = EventKind.SAFETY_VETO
            combined = decision.bird_detections + decision.veto_detections
            snapshot_path, snapshot_error = self._save_snapshot(
                frame, event_kind, combined, evaluated_zone
            )
            if snapshot_error is not None:
                errors.append(snapshot_error)
            sample_error = self._save_training_sample(
                frame,
                SampleCategory.SAFETY_VETO,
                combined,
                decision.timestamp,
            )
            if sample_error is not None:
                errors.append(sample_error)
        elif decision.kind is DecisionKind.HOURLY_CAP_REACHED:
            event_kind = EventKind.HOURLY_CAP_SUPPRESSED
            snapshot_path = None
            if uncertain_detections:
                sample_error = self._save_training_sample(
                    frame,
                    SampleCategory.UNCERTAIN,
                    uncertain_detections,
                    decision.timestamp,
                )
                if sample_error is not None:
                    errors.append(sample_error)
        else:
            if uncertain_detections:
                sample_error = self._save_training_sample(
                    frame,
                    SampleCategory.UNCERTAIN,
                    uncertain_detections,
                    decision.timestamp,
                )
                if sample_error is not None:
                    self._emit_training_sample_error(decision.timestamp, sample_error)
            return

        if self._event_sink is None:
            return
        self._event_sink.emit(
            EventRecord(
                timestamp=decision.timestamp.isoformat(),
                event=event_kind,
                reason=decision.reason,
                bird_detections=tuple(serialize_detection(d) for d in decision.bird_detections),
                veto_detections=tuple(serialize_detection(d) for d in decision.veto_detections),
                pulse=serialize_pulse(decision.pulse) if decision.pulse is not None else None,
                snapshot_path=snapshot_path,
                error="; ".join(errors) if errors else None,
            )
        )

    def _emit_actuator_error(self, action: str, exc: Exception) -> None:
        if self._event_sink is None:
            return
        with contextlib.suppress(Exception):
            self._event_sink.emit(
                EventRecord(
                    timestamp=self._clock.now().isoformat(),
                    event=EventKind.ACTUATOR_ERROR,
                    error=f"Actuator {action} failed ({type(exc).__name__}).",
                )
            )

    def run(self) -> PipelineSummary:
        """Process all frames from the source while guaranteeing fail-safe actuator shutdown."""
        frames_processed = 0
        pulses_fired = 0
        decision_counts: dict[DecisionKind, int] = {}

        try:
            try:
                self._actuator.startup_safe_off()
            except Exception as exc:
                self._emit_actuator_error("startup_safe_off", exc)
                raise
            for frame in self._frame_source.frames():
                frames_processed += 1
                with self._state_lock:
                    should_run = self._motion_gate.should_run_detector(frame)
                if not should_run:
                    kind = DecisionKind.SKIPPED_NO_MOTION
                    decision_counts[kind] = decision_counts.get(kind, 0) + 1
                    continue
                primary, uncertain = self._detect_frame(frame)
                frame_size = (
                    (int(frame.image.shape[1]), int(frame.image.shape[0]))
                    if frame.image.ndim >= 2
                    else None
                )
                with self._state_lock:
                    decision = self._policy.evaluate(primary, frame_size=frame_size)
                    evaluated_zone = self._policy.zone
                decision_counts[decision.kind] = decision_counts.get(decision.kind, 0) + 1
                self._emit_decision(frame, decision, evaluated_zone, uncertain)
                if decision.kind is DecisionKind.TRIGGERED and decision.pulse is not None:
                    try:
                        self._actuator.fire(decision.pulse)
                    except Exception as exc:
                        self._emit_actuator_error("fire", exc)
                        raise
                    pulses_fired += 1
        finally:
            try:
                self._frame_source.close()
            finally:
                try:
                    self._actuator.shutdown_off()
                except Exception as exc:
                    self._emit_actuator_error("shutdown_off", exc)
                    raise

        return PipelineSummary(
            frames_processed=frames_processed,
            decision_counts=decision_counts,
            pulses_fired=pulses_fired,
        )
