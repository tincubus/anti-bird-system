"""End-to-end detection pipeline coordinating the four external boundary seams."""

from __future__ import annotations

import random
from dataclasses import dataclass

from anti_bird.config import AppConfig
from anti_bird.domain import DecisionKind
from anti_bird.motion import ProtectedZoneMotionGate
from anti_bird.policy import TriggerPolicy
from anti_bird.ports import Clock, DeterrentActuator, FrameSource, ObjectDetector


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
    ) -> None:
        self._frame_source = frame_source
        self._detector = detector
        self._actuator = actuator
        self._motion_gate = ProtectedZoneMotionGate(
            config=config.motion_gate,
            zone=config.protected_zone.to_polygon(),
        )
        self._policy = TriggerPolicy(config=config, clock=clock, rng=rng)

    def run(self) -> PipelineSummary:
        """Process all frames from the source while guaranteeing fail-safe actuator shutdown."""
        frames_processed = 0
        pulses_fired = 0
        decision_counts: dict[DecisionKind, int] = {}

        try:
            self._actuator.startup_safe_off()
            for frame in self._frame_source.frames():
                frames_processed += 1
                if not self._motion_gate.should_run_detector(frame):
                    kind = DecisionKind.SKIPPED_NO_MOTION
                    decision_counts[kind] = decision_counts.get(kind, 0) + 1
                    continue
                detections = self._detector.detect(frame)
                decision = self._policy.evaluate(detections)
                decision_counts[decision.kind] = decision_counts.get(decision.kind, 0) + 1
                if decision.kind is DecisionKind.TRIGGERED and decision.pulse is not None:
                    self._actuator.fire(decision.pulse)
                    pulses_fired += 1
        finally:
            try:
                self._frame_source.close()
            finally:
                self._actuator.shutdown_off()

        return PipelineSummary(
            frames_processed=frames_processed,
            decision_counts=decision_counts,
            pulses_fired=pulses_fired,
        )
