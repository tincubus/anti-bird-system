import random
import threading
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from anti_bird.adapters.dry_run_actuator import DryRunActuator
from anti_bird.config import (
    ActiveWindowConfig,
    AppConfig,
    ConfirmedPresenceConfig,
    DetectorConfig,
    MotionGateConfig,
    PointConfig,
    ProtectedZoneConfig,
    PulseConfig,
    SafetyVetoConfig,
    SnapshotConfig,
    TrainingSampleConfig,
)
from anti_bird.domain import (
    BoundingBox,
    DecisionKind,
    Detection,
    DeterrencePulse,
    Frame,
    Point,
    Polygon,
)
from anti_bird.observability import EventKind, EventRecord, SnapshotStore
from anti_bird.pipeline import DetectionPipeline
from anti_bird.policy import TriggerPolicy
from anti_bird.training_samples import SampleCategory, TrainingSampleRecord, TrainingSampleStore
from tests.fakes import FakeFrameSource, ScriptedDetector, VirtualClock


def _make_config(
    *,
    vertices: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 100.0),
        (0.0, 100.0),
    ),
    min_detections: int = 3,
    window_seconds: float = 5.0,
    active_start: str = "06:00",
    active_end: str = "19:00",
    cooldown_seconds: float = 60.0,
    max_activations_per_hour: int = 2,
    bird_labels: tuple[str, ...] = ("bird",),
    safety_veto_enabled: bool = True,
    veto_labels: tuple[str, ...] = ("person", "cat", "dog"),
    motion_gate: MotionGateConfig | None = None,
) -> AppConfig:
    # Existing policy tests emit identical blank frames spaced 1s apart, so default
    # motion_gate to disabled here unless a test explicitly supplies MotionGateConfig.
    effective_motion_gate = (
        motion_gate if motion_gate is not None else MotionGateConfig(enabled=False)
    )
    return AppConfig(
        protected_zone=ProtectedZoneConfig(
            vertices=tuple(PointConfig(x=x, y=y) for x, y in vertices)
        ),
        confirmed_presence=ConfirmedPresenceConfig(
            min_detections=min_detections,
            window_seconds=window_seconds,
        ),
        active_window=ActiveWindowConfig.model_validate(
            {"start": active_start, "end": active_end}
        ),
        cooldown_seconds=cooldown_seconds,
        max_activations_per_hour=max_activations_per_hour,
        pulse=PulseConfig(
            min_on_seconds=3.0,
            max_on_seconds=5.0,
            min_off_seconds=3.0,
            max_off_seconds=4.5,
            min_segments=1,
            max_segments=3,
        ),
        detector=DetectorConfig(bird_labels=bird_labels),
        safety_veto=SafetyVetoConfig(enabled=safety_veto_enabled, veto_labels=veto_labels),
        motion_gate=effective_motion_gate,
    )


def _detection_at(cx: float, cy: float, label: str = "bird", confidence: float = 0.9) -> Detection:
    return Detection(
        label=label,
        confidence=confidence,
        box=BoundingBox(x1=cx - 5.0, y1=cy - 5.0, x2=cx + 5.0, y2=cy + 5.0),
    )


def test_confirmed_presence_triggers_single_bounded_pulse_with_safe_lifecycle() -> None:
    start_wall = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=start_wall, start_monotonic=100.0)
    steps = [
        (start_wall + timedelta(seconds=offset), 100.0 + offset)
        for offset in (0.0, 2.0, 4.0)
    ]
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({0: (bird,), 1: (bird,), 2: (bird,)})
    actuator = DryRunActuator()
    config = _make_config()

    summary = DetectionPipeline(
        config=config,
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(42),
    ).run()

    assert source.closed is True
    assert summary.frames_processed == 3
    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.TRIGGERED: 1,
    }
    assert actuator.events == ["startup_safe_off", "fire", "shutdown_off"]
    assert len(actuator.recorded_pulses) == 1
    pulse = actuator.recorded_pulses[0]
    assert 1 <= len(pulse.segments) <= 3
    for seg in pulse.segments:
        assert 3.0 <= seg.on_seconds <= 5.0
        assert 3.0 <= seg.off_seconds <= 4.5


def test_outside_zone_and_non_bird_detections_never_trigger() -> None:
    start_wall = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=start_wall, start_monotonic=0.0)
    steps = [(start_wall + timedelta(seconds=i), float(i)) for i in range(4)]
    source = FakeFrameSource(clock, steps)
    outside_bird = _detection_at(150.0, 50.0)
    inside_cat = _detection_at(50.0, 50.0, label="cat")
    inside_person = _detection_at(50.0, 50.0, label="person")
    detector = ScriptedDetector(
        {
            0: (outside_bird,),
            1: (inside_cat,),
            2: (inside_person,),
            3: (outside_bird, inside_cat),
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(1),
    ).run()

    assert summary.pulses_fired == 0
    assert summary.decision_counts == {DecisionKind.NO_BIRD: 4}
    assert actuator.recorded_pulses == []


def test_protected_zone_includes_edges_vertices_and_respects_concave_notch() -> None:
    u_shape = (
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 100.0),
        (70.0, 100.0),
        (70.0, 30.0),
        (30.0, 30.0),
        (30.0, 100.0),
        (0.0, 100.0),
    )
    start_wall = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=start_wall, start_monotonic=0.0)
    steps = [(start_wall + timedelta(seconds=i), float(i)) for i in range(4)]
    source = FakeFrameSource(clock, steps)
    detector = ScriptedDetector(
        {
            0: (_detection_at(50.0, 60.0),),  # inside concave notch -> outside polygon
            1: (_detection_at(0.0, 0.0),),  # exact vertex -> inside
            2: (_detection_at(50.0, 0.0),),  # exact top edge -> inside
            3: (_detection_at(15.0, 80.0),),  # inside left arm -> triggers 3rd hit
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(vertices=u_shape),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(7),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 1,
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.TRIGGERED: 1,
    }


def test_brief_fly_by_expires_outside_sliding_window() -> None:
    start_wall = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=start_wall, start_monotonic=0.0)
    steps = [
        (start_wall + timedelta(seconds=0.0), 0.0),
        (start_wall + timedelta(seconds=1.0), 1.0),
        (start_wall + timedelta(seconds=5.5), 5.5),  # frame 0 aged out (> 5.0s)
        (start_wall + timedelta(seconds=6.5), 6.5),  # frame 1 aged out (> 5.0s)
    ]
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({0: (bird,), 1: (bird,), 2: (bird,), 3: (bird,)})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(min_detections=3, window_seconds=5.0),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert summary.pulses_fired == 0
    assert summary.decision_counts == {DecisionKind.UNCONFIRMED_PRESENCE: 4}


def test_single_frame_flicker_does_not_reset_confirmed_presence() -> None:
    start_wall = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=start_wall, start_monotonic=0.0)
    steps = [(start_wall + timedelta(seconds=t), t) for t in (0.0, 1.5, 3.0, 5.0)]
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    # Missing detection at frame 2 simulates single-frame detector flicker
    detector = ScriptedDetector({0: (bird,), 1: (bird,), 2: (), 3: (bird,)})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(min_detections=3, window_seconds=5.0),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(3),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.NO_BIRD: 1,
        DecisionKind.TRIGGERED: 1,
    }


def test_multiple_birds_in_single_frame_count_as_one_presence_observation() -> None:
    start_wall = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=start_wall, start_monotonic=0.0)
    steps = [(start_wall, 0.0)]
    source = FakeFrameSource(clock, steps)
    detector = ScriptedDetector(
        {0: (_detection_at(20.0, 20.0), _detection_at(50.0, 50.0), _detection_at(80.0, 80.0))}
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(min_detections=3, window_seconds=5.0),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert summary.pulses_fired == 0
    assert summary.decision_counts == {DecisionKind.UNCONFIRMED_PRESENCE: 1}


def test_daytime_active_window_enforces_half_open_bounds_and_clears_stale_presence() -> None:
    # Active window is [06:00, 19:00); verify exact start included, start-1s excluded,
    # exact end excluded, and stale presence cleared across quiet hours even when
    # monotonic elapsed time remains within window_seconds.
    day1 = datetime(2026, 12, 29, 0, 0, 0)
    day2 = datetime(2026, 12, 30, 0, 0, 0)
    steps = [
        (day1.replace(hour=5, minute=59, second=59), 0.0),  # outside exact start-1s
        (day1.replace(hour=6, minute=0, second=0), 1.0),  # inside exact start (1/3)
        (day1.replace(hour=6, minute=0, second=1), 2.0),  # inside (2/3)
        (day1.replace(hour=19, minute=0, second=0), 3.0),  # outside exact end -> clears hits
        # Still within window_seconds=5.0 of mono=1.0 & 2.0; must NOT trigger on 1st hit
        (day2.replace(hour=6, minute=0, second=2), 4.0),  # inside (1/3, stale cleared)
        (day2.replace(hour=6, minute=0, second=3), 5.0),  # inside (2/3)
        (day2.replace(hour=6, minute=0, second=4), 6.0),  # inside (3/3 -> trigger)
    ]
    clock = VirtualClock(start_wall=steps[0][0], start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(len(steps))})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(active_start="06:00", active_end="19:00"),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(17),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.OUTSIDE_ACTIVE_WINDOW: 2,
        DecisionKind.UNCONFIRMED_PRESENCE: 4,
        DecisionKind.TRIGGERED: 1,
    }


def test_overnight_active_window_wraps_across_midnight() -> None:
    # Active window is [22:00, 05:00)
    day1 = datetime(2026, 12, 29, 0, 0, 0)
    day2 = datetime(2026, 12, 30, 0, 0, 0)
    steps = [
        (day1.replace(hour=21, minute=59, second=59), 0.0),  # outside exact start-1s
        (day1.replace(hour=22, minute=0, second=0), 1.0),  # inside exact start (1/3)
        (day1.replace(hour=23, minute=59, second=59), 2.0),  # inside (2/3)
        (day2.replace(hour=0, minute=0, second=0), 3.0),  # inside (3/3 -> trigger)
        (day2.replace(hour=5, minute=0, second=0), 4.0),  # outside exact end
    ]
    clock = VirtualClock(start_wall=steps[0][0], start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(len(steps))})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(active_start="22:00", active_end="05:00"),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(11),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.OUTSIDE_ACTIVE_WINDOW: 2,
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.TRIGGERED: 1,
    }


def test_full_day_active_window_matches_all_times() -> None:
    day = datetime(2026, 12, 29, 0, 0, 0)
    steps = [
        (day.replace(hour=0, minute=0, second=0), 0.0),
        (day.replace(hour=0, minute=0, second=1), 1.0),
        (day.replace(hour=0, minute=0, second=2), 2.0),
    ]
    clock = VirtualClock(start_wall=steps[0][0], start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(3)})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(active_start="00:00", active_end="00:00"),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(5),
    ).run()

    assert summary.pulses_fired == 1


def test_cooldown_uses_monotonic_clock_and_consumes_pre_trigger_window() -> None:
    # Even with a short cooldown (2s) inside a 5s presence window, pre-trigger
    # hits must be cleared on trigger so a single post-cooldown frame does not re-fire.
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [
        (base, 0.0),  # 1/3
        (base, 0.5),  # 2/3
        (base, 1.0),  # 3/3 -> TRIGGER #1
        # Wall clock jumps forward +2 hours, monotonic only +1.9s (< 2.0s cooldown)
        (base + timedelta(hours=2), 2.5),  # 1/3 post-trigger
        (base + timedelta(hours=2), 2.6),  # 2/3 post-trigger
        (base + timedelta(hours=2), 2.9),  # 3/3 -> COOLDOWN_ACTIVE
        # Exact cooldown expiry boundary: 3.0 - 1.0 == 2.0s -> TRIGGER #2
        (base + timedelta(hours=2), 3.0),  # 4th post-trigger -> TRIGGER #2
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(len(steps))})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=3,
            window_seconds=5.0,
            cooldown_seconds=2.0,
            max_activations_per_hour=5,
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(19),
    ).run()

    assert summary.pulses_fired == 2
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 4,
        DecisionKind.COOLDOWN_ACTIVE: 1,
        DecisionKind.TRIGGERED: 2,
    }


def test_single_frame_after_short_cooldown_does_not_retrigger() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [
        (base, 0.0),  # 1/3
        (base, 0.5),  # 2/3
        (base, 1.0),  # 3/3 -> TRIGGER #1 (consumes window)
        (base + timedelta(seconds=3), 4.0),  # cooldown expired, but only 1/3 fresh hits
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(len(steps))})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=3,
            window_seconds=5.0,
            cooldown_seconds=2.0,
            max_activations_per_hour=5,
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(21),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 3,
        DecisionKind.TRIGGERED: 1,
    }


def test_rolling_hourly_cap_uses_monotonic_clock_and_expires_after_3600s() -> None:
    # Keep wall clock fixed inside Active Window while advancing monotonic clock past 3600s.
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [
        # Trigger #1 at mono=1.0
        (base, 0.0),
        (base, 1.0),
        # Trigger #2 at mono=101.0 (past 60s cooldown)
        (base, 100.0),
        (base, 101.0),
        # Blocked by hourly cap (cap=2) at mono=3599.0 and 3600.0 (3599s after Trigger #1)
        (base, 3598.0),
        (base, 3599.0),
        (base, 3600.0),
        # Trigger #1 expires at mono=3601.0 (3601.0 - 1.0 == 3600.0), allowing Trigger #3
        (base, 3601.0),
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(len(steps))})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=2,
            window_seconds=5.0,
            cooldown_seconds=60.0,
            max_activations_per_hour=2,
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(13),
    ).run()

    assert summary.pulses_fired == 3
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 3,
        DecisionKind.HOURLY_CAP_REACHED: 2,
        DecisionKind.TRIGGERED: 3,
    }


def test_pulse_generation_is_deterministic_for_same_seed() -> None:
    def _run_once() -> list[DeterrencePulse]:
        base = datetime(2026, 12, 29, 10, 0, 0)
        steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
        clock = VirtualClock(start_wall=base, start_monotonic=0.0)
        source = FakeFrameSource(clock, steps)
        bird = _detection_at(50.0, 50.0)
        detector = ScriptedDetector({0: (bird,), 1: (bird,), 2: (bird,)})
        actuator = DryRunActuator()
        DetectionPipeline(
            config=_make_config(),
            frame_source=source,
            detector=detector,
            actuator=actuator,
            clock=clock,
            rng=random.Random(99),
        ).run()
        return actuator.recorded_pulses

    first = _run_once()
    second = _run_once()
    assert first == second
    assert len(first) == 1


class _FailingStartupActuator(DryRunActuator):
    def startup_safe_off(self) -> None:
        super().startup_safe_off()
        raise RuntimeError("Actuator startup failure")


class _FailingFireActuator(DryRunActuator):
    def fire(self, pulse: DeterrencePulse) -> None:
        super().fire(pulse)
        raise RuntimeError("Actuator fire failure")


@pytest.mark.parametrize(
    "failure_mode",
    ["actuator_startup", "source", "detector", "actuator_fire", "source_close"],
)
def test_pipeline_always_calls_shutdown_off_and_closes_source_on_errors(
    failure_mode: str,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    bird = _detection_at(50.0, 50.0)

    source = FakeFrameSource(
        clock,
        steps,
        fail_on_step=1 if failure_mode == "source" else None,
        fail_on_close=failure_mode == "source_close",
    )
    detector = ScriptedDetector(
        {0: (bird,), 1: (bird,), 2: (bird,)},
        fail_on_seq=1 if failure_mode == "detector" else None,
    )
    if failure_mode == "actuator_startup":
        actuator: DryRunActuator = _FailingStartupActuator()
    elif failure_mode == "actuator_fire":
        actuator = _FailingFireActuator()
    else:
        actuator = DryRunActuator()

    with pytest.raises(RuntimeError):
        DetectionPipeline(
            config=_make_config(),
            frame_source=source,
            detector=detector,
            actuator=actuator,
            clock=clock,
            rng=random.Random(1),
        ).run()

    assert source.closed is True
    assert actuator.startup_calls == 1
    assert actuator.shutdown_calls == 1
    assert actuator.events[0] == "startup_safe_off"
    assert actuator.events[-1] == "shutdown_off"


@pytest.mark.parametrize("veto_label", ["person", "cat", "dog"])
@pytest.mark.parametrize(
    ("veto_x", "veto_y"),
    [(250.0, 250.0), (50.0, 50.0)],  # outside Protected Zone, inside Protected Zone
)
def test_safety_veto_suppresses_all_default_veto_classes_full_frame(
    veto_label: str,
    veto_x: float,
    veto_y: float,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    veto_entity = _detection_at(veto_x, veto_y, label=veto_label)
    detector = ScriptedDetector(
        {
            0: (bird,),
            1: (bird,),
            2: (bird, veto_entity),
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(min_detections=3, window_seconds=5.0),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(1),
    ).run()

    assert summary.pulses_fired == 0
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.SAFETY_VETO: 1,
    }
    assert actuator.recorded_pulses == []


@pytest.mark.parametrize(
    ("other_x", "other_y"),
    [(250.0, 250.0), (50.0, 50.0)],
)
def test_non_veto_label_does_not_suppress_deterrence_pulse(
    other_x: float,
    other_y: float,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    other = _detection_at(other_x, other_y, label="chair")
    detector = ScriptedDetector({0: (bird,), 1: (bird,), 2: (bird, other)})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(min_detections=3, window_seconds=5.0),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(2),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.TRIGGERED: 1,
    }


def test_safety_veto_preserves_confirmed_presence_and_does_not_consume_cooldown_or_cap() -> None:
    # With max_activations_per_hour=2 and cooldown_seconds=60.0:
    # - A veto on frame 2 does not start cooldown or consume hourly cap, and
    #   preserving presence lets frame 3 fire immediately once the person leaves.
    # - A veto during cooldown still reports SAFETY_VETO and does not extend cooldown.
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [
        (base, 0.0),  # 1/3
        (base, 1.0),  # 2/3
        (base, 2.0),  # 3/3 + person -> SAFETY_VETO (does NOT consume cap/cooldown/presence)
        (base, 3.0),  # 4/3, clear -> TRIGGER #1
        (base, 10.0),  # 1/3 post-trigger
        (base, 11.0),  # 2/3 post-trigger
        (base, 12.0),  # 3/3 + cat during cooldown -> SAFETY_VETO (does NOT reset cooldown)
        (base, 60.0),  # 1/3 fresh
        (base, 61.0),  # 2/3 fresh
        (base, 62.9),  # 3/3 -> COOLDOWN_ACTIVE (59.9s since t=3.0)
        (base, 63.0),  # 4/3 -> TRIGGER #2 (60.0s since t=3.0)
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    outside_person = _detection_at(200.0, 200.0, label="person")
    outside_cat = _detection_at(180.0, 20.0, label="cat")
    detector = ScriptedDetector(
        {
            0: (bird,),
            1: (bird,),
            2: (bird, outside_person),
            3: (bird,),
            4: (bird,),
            5: (bird,),
            6: (bird, outside_cat),
            7: (bird,),
            8: (bird,),
            9: (bird,),
            10: (bird,),
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=3,
            window_seconds=5.0,
            cooldown_seconds=60.0,
            max_activations_per_hour=2,
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(5),
    ).run()

    assert summary.pulses_fired == 2
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 6,
        DecisionKind.SAFETY_VETO: 2,
        DecisionKind.COOLDOWN_ACTIVE: 1,
        DecisionKind.TRIGGERED: 2,
    }


def test_safety_veto_disabled_in_config_allows_trigger_with_person_present() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    outside_person = _detection_at(250.0, 250.0, label="person")
    detector = ScriptedDetector(
        {
            0: (bird, outside_person),
            1: (bird, outside_person),
            2: (bird, outside_person),
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(min_detections=3, window_seconds=5.0, safety_veto_enabled=False),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(3),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.TRIGGERED: 1,
    }


def test_active_window_precedes_safety_veto() -> None:
    night = datetime(2026, 12, 29, 3, 0, 0)
    clock = VirtualClock(start_wall=night, start_monotonic=0.0)
    source = FakeFrameSource(clock, [(night, 0.0)])
    bird = _detection_at(50.0, 50.0)
    person = _detection_at(250.0, 250.0, label="person")
    detector = ScriptedDetector({0: (bird, person)})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=1,
            active_start="06:00",
            active_end="19:00",
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert summary.pulses_fired == 0
    assert summary.decision_counts == {DecisionKind.OUTSIDE_ACTIVE_WINDOW: 1}


def test_policy_decision_exposes_veto_detections_and_no_pulse_on_safety_veto() -> None:
    """Verifies the PolicyDecision contract returned directly by TriggerPolicy."""
    now = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=now, start_monotonic=0.0)
    policy = TriggerPolicy(
        config=_make_config(min_detections=1, window_seconds=5.0),
        clock=clock,
    )
    bird = _detection_at(50.0, 50.0)
    outside_person = _detection_at(250.0, 250.0, label="person")
    inside_dog = _detection_at(60.0, 60.0, label="dog")

    decision = policy.evaluate((bird, outside_person, inside_dog))

    assert decision.kind is DecisionKind.SAFETY_VETO
    assert decision.timestamp == now
    assert decision.bird_detections == (bird,)
    assert decision.veto_detections == (outside_person, inside_dog)
    assert decision.pulse is None
    assert "dog" in decision.reason
    assert "person" in decision.reason


def test_custom_veto_labels_override_defaults() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [
        (base, 0.0),  # bird + fox -> SAFETY_VETO (custom label active)
        (base, 1.0),  # bird + person -> TRIGGERED (person not in custom veto_labels)
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    outside_fox = _detection_at(250.0, 250.0, label="fox")
    outside_person = _detection_at(250.0, 250.0, label="person")
    detector = ScriptedDetector(
        {
            0: (bird, outside_fox),
            1: (bird, outside_person),
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=1,
            window_seconds=5.0,
            veto_labels=("fox",),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(11),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.SAFETY_VETO: 1,
        DecisionKind.TRIGGERED: 1,
    }


def test_safety_veto_precedes_hourly_cap_without_altering_budget() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [
        (base, 0.0),  # TRIGGER #1 (reaches cap=1)
        (base, 10.0),  # bird + person while cap already reached -> SAFETY_VETO
        (base, 11.0),  # bird only, still within 3600s -> HOURLY_CAP_REACHED
        (base, 3600.0),  # trigger #1 expires at mono=3600.0 -> TRIGGER #2
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps)
    bird = _detection_at(50.0, 50.0)
    outside_person = _detection_at(250.0, 250.0, label="person")
    detector = ScriptedDetector(
        {
            0: (bird,),
            1: (bird, outside_person),
            2: (bird,),
            3: (bird,),
        }
    )
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=1,
            window_seconds=5.0,
            cooldown_seconds=5.0,
            max_activations_per_hour=1,
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(12),
    ).run()

    assert summary.pulses_fired == 2
    assert summary.decision_counts == {
        DecisionKind.TRIGGERED: 2,
        DecisionKind.SAFETY_VETO: 1,
        DecisionKind.HOURLY_CAP_REACHED: 1,
    }


def test_motion_gate_default_runs_first_frame_and_skips_idle_frames() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(5)]
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[blank] * 5)
    detector = ScriptedDetector({})
    actuator = DryRunActuator()
    # Explicitly construct AppConfig without motion_gate to prove default is enabled=True.
    config = AppConfig(
        protected_zone=ProtectedZoneConfig(
            vertices=(
                PointConfig(x=10.0, y=10.0),
                PointConfig(x=90.0, y=10.0),
                PointConfig(x=90.0, y=90.0),
                PointConfig(x=10.0, y=90.0),
            )
        ),
        confirmed_presence=ConfirmedPresenceConfig(min_detections=3, window_seconds=5.0),
        active_window=ActiveWindowConfig.model_validate({"start": "06:00", "end": "19:00"}),
        cooldown_seconds=60.0,
        max_activations_per_hour=2,
        pulse=PulseConfig(
            min_on_seconds=3.0,
            max_on_seconds=5.0,
            min_off_seconds=3.0,
            max_off_seconds=4.5,
            min_segments=1,
            max_segments=3,
        ),
    )

    summary = DetectionPipeline(
        config=config,
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0]
    assert summary.frames_processed == 5
    assert summary.pulses_fired == 0
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 1,
        DecisionKind.SKIPPED_NO_MOTION: 4,
    }


def test_motion_gate_disabled_runs_detector_on_every_idle_frame() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(4)]
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[blank] * 4)
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(motion_gate=MotionGateConfig(enabled=False)),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 1, 2, 3]
    assert summary.frames_processed == 4
    assert summary.decision_counts == {DecisionKind.NO_BIRD: 4}


def test_motion_gate_triggers_inside_zone_and_ignores_motion_outside_zone() -> None:
    # Protected Zone covers x in [20, 39], y in [20, 39] (400 pixels) inside a 100x100 frame.
    zone = ((20.0, 20.0), (39.0, 20.0), (39.0, 39.0), (20.0, 39.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(4)]

    frame0 = np.zeros((100, 100, 3), dtype=np.uint8)
    # Huge movement strictly outside the Protected Zone
    frame1 = frame0.copy()
    frame1[60:95, 60:95, :] = 255
    # Movement strictly inside the Protected Zone (100 pixels inside 20x20 zone)
    frame2 = frame1.copy()
    frame2[25:35, 25:35, :] = 255
    # Motion stops (identical to frame2) -> must skip immediately
    frame3 = frame2.copy()

    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[frame0, frame1, frame2, frame3])
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(
                enabled=True,
                diff_threshold=20.0,
                min_changed_ratio=0.05,
                heartbeat_seconds=10.0,
                blur_kernel_size=5,
            ),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 2]
    assert summary.frames_processed == 4
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 2,
        DecisionKind.SKIPPED_NO_MOTION: 2,
    }


def test_motion_gate_enforces_exact_changed_ratio_and_diff_threshold_boundaries() -> None:
    # 10x10 frame where Protected Zone covers all 100 pixels (inclusive [0..9, 0..9]).
    zone = ((0.0, 0.0), (9.0, 0.0), (9.0, 9.0), (0.0, 9.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(4)]

    frame0 = np.zeros((10, 10), dtype=np.uint8)
    # Frame 1: 10 pixels changed by 19 (< diff_threshold=20.0) -> skip
    frame1 = frame0.copy()
    frame1[0, :10] = 19
    # Frame 2: 9 pixels changed by 20 relative to frame1 (9/100 = 0.09 < 0.10) -> skip
    frame2 = frame1.copy()
    frame2[0, :9] = 39
    # Frame 3: 10 pixels changed by 20 vs frame2 (10/100 = 0.10 == min_changed_ratio) -> run
    frame3 = frame2.copy()
    frame3[1, :10] = 20

    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[frame0, frame1, frame2, frame3])
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(
                enabled=True,
                diff_threshold=20.0,
                min_changed_ratio=0.10,
                heartbeat_seconds=10.0,
                blur_kernel_size=1,
            ),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 3]
    assert summary.frames_processed == 4
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 2,
        DecisionKind.SKIPPED_NO_MOTION: 2,
    }


def test_motion_gate_heartbeat_boundary_confirms_motionless_perched_bird() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    timestamps = (0.0, 9.9, 10.0, 19.9, 20.0)
    steps = [(base + timedelta(seconds=t), t) for t in timestamps]
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[blank] * len(steps))
    bird = _detection_at(50.0, 50.0)
    detector = ScriptedDetector({i: (bird,) for i in range(len(steps))})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            min_detections=3,
            window_seconds=30.0,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        rng=random.Random(23),
    ).run()

    assert detector.called_sequences == [0, 2, 4]
    assert summary.frames_processed == 5
    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.SKIPPED_NO_MOTION: 2,
        DecisionKind.UNCONFIRMED_PRESENCE: 2,
        DecisionKind.TRIGGERED: 1,
    }


def test_motion_gate_motion_resets_heartbeat_timer() -> None:
    zone = ((20.0, 20.0), (49.0, 20.0), (49.0, 49.0), (20.0, 49.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    timestamps = (0.0, 5.0, 10.0, 14.9, 15.0)
    steps = [(base + timedelta(seconds=t), t) for t in timestamps]
    idle = np.zeros((100, 100, 3), dtype=np.uint8)
    moved = idle.copy()
    moved[25:45, 25:45, :] = 255
    images = [idle, moved, moved, moved, moved]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=images)
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 1, 4]
    assert summary.frames_processed == 5
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 3,
        DecisionKind.SKIPPED_NO_MOTION: 2,
    }


def test_motion_gate_rebuilds_mask_and_runs_detector_on_resolution_change() -> None:
    zone = ((10.0, 10.0), (40.0, 10.0), (40.0, 40.0), (10.0, 40.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(4)]
    small = np.zeros((50, 50, 3), dtype=np.uint8)
    large = np.zeros((80, 80, 3), dtype=np.uint8)
    large_moved = large.copy()
    large_moved[15:35, 15:35, :] = 255
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[small, large, large, large_moved])
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    # Frame 0 runs (initial), frame 1 runs (shape changed), frame 2 skips (idle),
    # frame 3 runs (motion inside rebuilt zone mask).
    assert detector.called_sequences == [0, 1, 3]
    assert summary.frames_processed == 4
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 3,
        DecisionKind.SKIPPED_NO_MOTION: 1,
    }


def test_motion_gate_handles_out_of_bounds_zone_without_division_by_zero() -> None:
    # Entire Protected Zone lies outside the 50x50 frame -> zero zone pixels.
    outside_zone = ((200.0, 200.0), (300.0, 200.0), (300.0, 300.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    timestamps = (0.0, 1.0, 10.0)
    steps = [(base + timedelta(seconds=t), t) for t in timestamps]
    frame0 = np.zeros((50, 50, 3), dtype=np.uint8)
    frame1 = np.full((50, 50, 3), 255, dtype=np.uint8)
    frame2 = frame1.copy()
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[frame0, frame1, frame2])
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=outside_zone,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 2]
    assert summary.frames_processed == 3
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 2,
        DecisionKind.SKIPPED_NO_MOTION: 1,
    }


@pytest.mark.parametrize("blur_kernel_size", [5, 21])
def test_motion_gate_blur_does_not_leak_outside_zone_ring_into_zone(
    blur_kernel_size: int,
) -> None:
    # Protected Zone covers [30..69, 30..69] inside a 100x100 frame.
    zone = ((30.0, 30.0), (69.0, 30.0), (69.0, 69.0), (30.0, 69.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]

    frame0 = np.zeros((100, 100, 3), dtype=np.uint8)
    # 2px ring strictly outside all 4 edges of the Protected Zone flips 0 -> 255.
    frame1 = frame0.copy()
    frame1[28:30, 28:72, :] = 255
    frame1[70:72, 28:72, :] = 255
    frame1[30:70, 28:30, :] = 255
    frame1[30:70, 70:72, :] = 255
    # Inside-zone motion still triggers normally.
    frame2 = frame1.copy()
    frame2[45:55, 45:55, :] = 255

    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[frame0, frame1, frame2])
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(
                enabled=True,
                diff_threshold=20.0,
                min_changed_ratio=0.01,
                heartbeat_seconds=10.0,
                blur_kernel_size=blur_kernel_size,
            ),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 2]
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 2,
        DecisionKind.SKIPPED_NO_MOTION: 1,
    }


def test_motion_gate_blur_kernel_larger_than_frame_does_not_leak_outside_zone() -> None:
    # 10x10 frame with k=21 (> frame dimensions); zone is [3..6, 3..6].
    zone = ((3.0, 3.0), (6.0, 3.0), (6.0, 6.0), (3.0, 6.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(2)]
    frame0 = np.zeros((10, 10), dtype=np.uint8)
    frame1 = np.full((10, 10), 255, dtype=np.uint8)
    frame1[3:7, 3:7] = 0  # strictly outside zone flips 0 -> 255; inside stays 0

    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, steps, images=[frame0, frame1])
    detector = ScriptedDetector({})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(
                enabled=True,
                diff_threshold=1.0,
                min_changed_ratio=0.01,
                heartbeat_seconds=10.0,
                blur_kernel_size=21,
            ),
        ),
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
    ).run()

    assert detector.called_sequences == [0]
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 1,
        DecisionKind.SKIPPED_NO_MOTION: 1,
    }


def test_motion_gate_blur_suppresses_isolated_pixel_noise_inside_zone() -> None:
    zone = ((0.0, 0.0), (19.0, 0.0), (19.0, 19.0), (0.0, 19.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    frame0 = np.zeros((20, 20), dtype=np.uint8)
    frame1 = frame0.copy()
    frame1[10, 10] = 255  # isolated 1px sensor spike inside zone
    frame2 = frame1.copy()
    frame2[6:14, 6:14] = 255  # coherent patch inside zone

    def _run_with_kernel(kernel_size: int) -> list[int]:
        clock = VirtualClock(start_wall=base, start_monotonic=0.0)
        source = FakeFrameSource(clock, steps, images=[frame0, frame1, frame2])
        detector = ScriptedDetector({})
        DetectionPipeline(
            config=_make_config(
                vertices=zone,
                motion_gate=MotionGateConfig(
                    enabled=True,
                    diff_threshold=60.0,
                    min_changed_ratio=0.0025,  # 1 / 400 pixels
                    heartbeat_seconds=10.0,
                    blur_kernel_size=kernel_size,
                ),
            ),
            frame_source=source,
            detector=detector,
            actuator=DryRunActuator(),
            clock=clock,
        ).run()
        return detector.called_sequences

    assert _run_with_kernel(1) == [0, 1, 2]
    assert _run_with_kernel(5) == [0, 2]


def test_motion_gate_clips_extreme_out_of_bounds_triangles_without_slope_distortion() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    timestamps = (0.0, 1.0, 10.0)
    steps = [(base + timedelta(seconds=t), t) for t in timestamps]
    frame0 = np.zeros((100, 100, 3), dtype=np.uint8)
    frame1 = np.full((100, 100, 3), 255, dtype=np.uint8)
    frame2 = frame1.copy()

    # Strictly above the 100x100 frame (y < -98 across x in [0, 99]).
    outside_triangle = ((-100.0, -100.0), (1e12, 1e10), (1e12, -1e12))
    clock_out = VirtualClock(start_wall=base, start_monotonic=0.0)
    detector_out = ScriptedDetector({})
    DetectionPipeline(
        config=_make_config(
            vertices=outside_triangle,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=FakeFrameSource(clock_out, steps, images=[frame0, frame1, frame2]),
        detector=detector_out,
        actuator=DryRunActuator(),
        clock=clock_out,
    ).run()
    assert detector_out.called_sequences == [0, 2]

    # Covers almost the entire 100x100 frame despite extreme vertices.
    covering_triangle = ((0.0, 0.0), (1e12, 1e9), (0.0, 1e12))
    clock_in = VirtualClock(start_wall=base, start_monotonic=0.0)
    detector_in = ScriptedDetector({})
    DetectionPipeline(
        config=_make_config(
            vertices=covering_triangle,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=FakeFrameSource(clock_in, steps, images=[frame0, frame1, frame2]),
        detector=detector_in,
        actuator=DryRunActuator(),
        clock=clock_in,
    ).run()
    assert detector_in.called_sequences == [0, 1]


def test_motion_gate_resets_baseline_on_non_monotonic_timestamp_jump() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    timestamps = (100.0, 5.0, 14.9, 15.0)
    steps = [(base, t) for t in timestamps]
    blank = np.zeros((50, 50, 3), dtype=np.uint8)
    clock = VirtualClock(start_wall=base, start_monotonic=100.0)
    source = FakeFrameSource(clock, steps, images=[blank] * len(steps))
    detector = ScriptedDetector({})

    summary = DetectionPipeline(
        config=_make_config(
            vertices=((0.0, 0.0), (49.0, 0.0), (49.0, 49.0), (0.0, 49.0)),
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=source,
        detector=detector,
        actuator=DryRunActuator(),
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 1, 3]
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 3,
        DecisionKind.SKIPPED_NO_MOTION: 1,
    }


def test_motion_gate_respects_concave_polygon_notch() -> None:
    u_shape = (
        (0.0, 0.0),
        (99.0, 0.0),
        (99.0, 99.0),
        (70.0, 99.0),
        (70.0, 30.0),
        (30.0, 30.0),
        (30.0, 99.0),
        (0.0, 99.0),
    )
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    frame0 = np.zeros((100, 100, 3), dtype=np.uint8)
    # Motion strictly inside the concave notch -> ignored
    frame1 = frame0.copy()
    frame1[40:90, 35:65, :] = 255
    # Motion inside the left arm -> triggers
    frame2 = frame1.copy()
    frame2[40:80, 5:25, :] = 255
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    detector = ScriptedDetector({})

    DetectionPipeline(
        config=_make_config(
            vertices=u_shape,
            motion_gate=MotionGateConfig(enabled=True, blur_kernel_size=5),
        ),
        frame_source=FakeFrameSource(clock, steps, images=[frame0, frame1, frame2]),
        detector=detector,
        actuator=DryRunActuator(),
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 2]


@pytest.mark.parametrize("shape", [(40, 40, 1), (40, 40, 4)])
def test_motion_gate_supports_single_channel_and_bgra_frames(
    shape: tuple[int, int, int],
) -> None:
    zone = ((0.0, 0.0), (39.0, 0.0), (39.0, 39.0), (0.0, 39.0))
    base = datetime(2026, 12, 29, 10, 0, 0)
    steps = [(base + timedelta(seconds=float(i)), float(i)) for i in range(3)]
    frame0 = np.zeros(shape, dtype=np.uint8)
    frame1 = frame0.copy()
    frame2 = frame0.copy()
    frame2[10:30, 10:30, : min(3, shape[2])] = 255
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    detector = ScriptedDetector({})

    DetectionPipeline(
        config=_make_config(
            vertices=zone,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=10.0),
        ),
        frame_source=FakeFrameSource(clock, steps, images=[frame0, frame1, frame2]),
        detector=detector,
        actuator=DryRunActuator(),
        clock=clock,
    ).run()

    assert detector.called_sequences == [0, 2]


@pytest.mark.parametrize(
    "bad_image",
    [
        np.zeros((16,), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 0, 3), dtype=np.uint8),
    ],
)
def test_motion_gate_rejects_invalid_image_shapes_cleanly(
    bad_image: np.ndarray[tuple[int, ...], np.dtype[np.uint8]],
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, [(base, 0.0)], images=[bad_image])
    actuator = DryRunActuator()

    with pytest.raises(ValueError, match="motion gating"):
        DetectionPipeline(
            config=_make_config(motion_gate=MotionGateConfig(enabled=True)),
            frame_source=source,
            detector=ScriptedDetector({}),
            actuator=actuator,
            clock=clock,
        ).run()

    assert source.closed is True
    assert actuator.shutdown_calls == 1


def test_hot_reload_rebuilds_motion_gate_clears_presence_preserves_cooldown_and_cap(
    tmp_path: Path,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    zone_a = ((0.0, 0.0), (49.0, 0.0), (49.0, 49.0), (0.0, 49.0))
    zone_b = Polygon(
        vertices=(
            Point(x=0.5, y=0.5),
            Point(x=1.0, y=0.5),
            Point(x=1.0, y=1.0),
            Point(x=0.5, y=1.0),
        ),
        normalized=True,
    )
    zone_c = Polygon(
        vertices=(
            Point(x=0.4, y=0.4),
            Point(x=1.0, y=0.4),
            Point(x=1.0, y=1.0),
            Point(x=0.4, y=1.0),
        ),
        normalized=True,
    )

    bird_a = _detection_at(25.0, 25.0)
    bird_b = _detection_at(75.0, 75.0)

    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    motion_old_a = blank.copy()
    motion_old_a[5:40, 5:40, :] = 255
    motion_old_a_2 = blank.copy()
    motion_old_a_2[10:45, 10:45, :] = 128
    motion_new_b = motion_old_a_2.copy()
    motion_new_b[60:95, 60:95, :] = 255
    motion_new_b_toggle = motion_new_b.copy()
    motion_new_b_toggle[60:95, 60:95, :] = 0
    motion_new_b_again = motion_new_b.copy()
    motion_new_b_again[60:95, 60:95, :] = 200
    motion_new_b_3 = motion_new_b.copy()
    motion_new_b_3[60:95, 60:95, :] = 50
    motion_new_b_4 = motion_new_b.copy()
    motion_new_b_4[60:95, 60:95, :] = 250
    motion_new_b_5 = motion_new_b.copy()
    motion_new_b_5[60:95, 60:95, :] = 10
    motion_new_b_6 = motion_new_b.copy()
    motion_new_b_6[60:95, 60:95, :] = 240

    frames_spec = [
        (0.0, blank),  # 0: baseline, bird_a -> UNCONFIRMED_PRESENCE (1/2)
        (1.0, motion_old_a),  # 1: after reload->B (first frame rebuilds baseline) -> bird_b (1/2!)
        (2.0, motion_old_a_2),  # 2: motion only in old A -> SKIPPED_NO_MOTION
        (3.0, motion_new_b),  # 3: motion in B -> bird_b (2/2) -> TRIGGER #1
        (10.0, motion_new_b_toggle),  # 4: after reload->C -> bird_b (1/2)
        (11.0, motion_new_b_again),  # 5: bird_b (2/2) -> COOLDOWN_ACTIVE (preserved!)
        (100.0, motion_new_b_3),  # 6: past cooldown -> bird_b (1/2)
        (101.0, motion_new_b_4),  # 7: bird_b (2/2) -> TRIGGER #2 (hits cap=2)
        (200.0, motion_new_b_5),  # 8: after reload->B -> bird_b (1/2)
        (201.0, motion_new_b_6),  # 9: bird_b (2/2) -> HOURLY_CAP_REACHED (preserved!)
    ]
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    detector = ScriptedDetector(
        {
            0: (bird_a,),
            1: (bird_b,),
            3: (bird_b,),
            4: (bird_b,),
            5: (bird_b,),
            6: (bird_b,),
            7: (bird_b,),
            8: (bird_b,),
            9: (bird_b,),
        }
    )
    snap_dir = tmp_path / "snaps"
    snapshot_store = SnapshotStore(
        config=SnapshotConfig(enabled=True, directory=snap_dir),
        zone=_make_config(vertices=zone_a).protected_zone.to_polygon(),
        clock=clock,
    )

    pipeline_holder: list[DetectionPipeline] = []

    class _ReloadingSource:
        def frames(self) -> Iterator[Frame]:
            for seq, (mono, img) in enumerate(frames_spec):
                if seq == 1:
                    pipeline_holder[0].update_protected_zone(zone_b)
                elif seq == 4:
                    pipeline_holder[0].update_protected_zone(zone_c)
                elif seq == 8:
                    pipeline_holder[0].update_protected_zone(zone_b)
                clock.set(base + timedelta(seconds=mono), mono)
                yield Frame(image=img, timestamp=clock.now(), monotonic_time=mono, sequence=seq)

        def close(self) -> None:
            pass

    pipeline = DetectionPipeline(
        config=_make_config(
            vertices=zone_a,
            min_detections=2,
            window_seconds=10.0,
            cooldown_seconds=60.0,
            max_activations_per_hour=2,
            motion_gate=MotionGateConfig(enabled=True, heartbeat_seconds=100.0, blur_kernel_size=1),
        ),
        frame_source=_ReloadingSource(),
        detector=detector,
        actuator=DryRunActuator(),
        clock=clock,
        rng=random.Random(7),
        snapshot_store=snapshot_store,
    )
    pipeline_holder.append(pipeline)

    summary = pipeline.run()

    assert summary.pulses_fired == 2
    assert summary.decision_counts == {
        DecisionKind.UNCONFIRMED_PRESENCE: 5,
        DecisionKind.SKIPPED_NO_MOTION: 1,
        DecisionKind.TRIGGERED: 2,
        DecisionKind.COOLDOWN_ACTIVE: 1,
        DecisionKind.HOURLY_CAP_REACHED: 1,
    }
    assert detector.called_sequences == [0, 1, 3, 4, 5, 6, 7, 8, 9]

    saved_snaps = sorted(snap_dir.glob("*.jpg"))
    assert len(saved_snaps) == 2
    first_snap = cv2.imread(str(saved_snaps[0]))
    assert first_snap is not None
    # Trigger #1 snapshot must have normalized Zone B drawn (top edge y=50, x=75), not old Zone A.
    assert np.any(first_snap[50, 75] != 0)
    assert np.array_equal(first_snap[0, 25], np.array([0, 0, 0], dtype=np.uint8))


def test_hot_reload_does_not_hold_state_lock_across_detector() -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    source = FakeFrameSource(clock, [(base, 0.0)], images=[np.zeros((100, 100, 3), dtype=np.uint8)])
    in_detect = threading.Event()
    reload_done = threading.Event()
    reload_error: list[BaseException] = []
    pipeline_holder: list[DetectionPipeline] = []

    new_zone = Polygon(
        vertices=(
            Point(x=0.5, y=0.5),
            Point(x=1.0, y=0.5),
            Point(x=1.0, y=1.0),
            Point(x=0.5, y=1.0),
        ),
        normalized=True,
    )

    class _BlockingDetector:
        def detect(self, _frame: Frame) -> tuple[Detection, ...]:
            in_detect.set()
            assert reload_done.wait(timeout=2.0), "update_protected_zone blocked on detector!"
            return (_detection_at(75.0, 75.0),)

    def _reloader() -> None:
        assert in_detect.wait(timeout=2.0)
        try:
            pipeline_holder[0].update_protected_zone(new_zone)
        except BaseException as exc:  # pragma: no cover - captured for assertion
            reload_error.append(exc)
        finally:
            reload_done.set()

    pipeline = DetectionPipeline(
        config=_make_config(
            vertices=((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)),
            min_detections=1,
            motion_gate=MotionGateConfig(enabled=True),
        ),
        frame_source=source,
        detector=_BlockingDetector(),
        actuator=DryRunActuator(),
        clock=clock,
    )
    pipeline_holder.append(pipeline)

    worker = threading.Thread(target=_reloader)
    worker.start()
    summary = pipeline.run()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert not reload_error
    # Frame 0's detection in (75, 75) was evaluated against the newly reloaded zone!
    assert summary.pulses_fired == 1


def test_hot_reload_during_snapshot_emit_draws_evaluated_zone(tmp_path: Path) -> None:
    from collections.abc import Sequence

    from anti_bird.observability import EventKind

    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    old_zone = ((0.0, 0.0), (49.0, 0.0), (49.0, 49.0), (0.0, 49.0))
    new_zone = Polygon(
        vertices=(
            Point(x=0.5, y=0.5),
            Point(x=1.0, y=0.5),
            Point(x=1.0, y=1.0),
            Point(x=0.5, y=1.0),
        ),
        normalized=True,
    )
    snap_dir = tmp_path / "snaps"
    pipeline_holder: list[DetectionPipeline] = []

    class _ReloadingSnapshotStore(SnapshotStore):
        def save_annotated(
            self,
            frame: Frame,
            event: EventKind,
            detections: Sequence[Detection],
            *,
            zone: Polygon | None = None,
        ) -> Path | None:
            # Hot-reload happens after policy.evaluate() but before annotation renders.
            pipeline_holder[0].update_protected_zone(new_zone)
            return super().save_annotated(frame, event, detections, zone=zone)

    store = _ReloadingSnapshotStore(
        config=SnapshotConfig(enabled=True, directory=snap_dir),
        zone=_make_config(vertices=old_zone).protected_zone.to_polygon(),
        clock=clock,
    )
    pipeline = DetectionPipeline(
        config=_make_config(vertices=old_zone, min_detections=1),
        frame_source=FakeFrameSource(
            clock, [(base, 0.0)], images=[np.zeros((100, 100, 3), dtype=np.uint8)]
        ),
        detector=ScriptedDetector({0: (_detection_at(25.0, 25.0),)}),
        actuator=DryRunActuator(),
        clock=clock,
        snapshot_store=store,
    )
    pipeline_holder.append(pipeline)

    summary = pipeline.run()
    assert summary.pulses_fired == 1

    saved = sorted(snap_dir.glob("*.jpg"))
    assert len(saved) == 1
    img = cv2.imread(str(saved[0]))
    assert img is not None
    # Snapshot must draw old_zone (top edge y=0, x=25), NOT new_zone (bottom-right edge y=50, x=75).
    assert np.any(img[0, 25] != 0)
    assert np.all(img[50, 75] < 10)


def _clean_textured_bgr(width: int = 120, height: int = 100) -> np.ndarray:
    xs = np.linspace(20, 140, width, dtype=np.uint8)
    ys = np.linspace(30, 110, height, dtype=np.uint8)
    blue = np.broadcast_to(xs[None, :], (height, width)).copy()
    green = np.broadcast_to(ys[:, None], (height, width)).copy()
    red = np.full((height, width), 85, dtype=np.uint8)
    return np.stack([blue, green, red], axis=2)


def test_pipeline_harvests_clean_training_samples_alongside_annotated_snapshots(
    tmp_path: Path,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    clean_frame_img = _clean_textured_bgr()
    snap_dir = tmp_path / "snapshots"
    sample_dir = tmp_path / "samples"
    config = _make_config(min_detections=1, cooldown_seconds=0.0)
    snap_store = SnapshotStore(
        config=SnapshotConfig(enabled=True, directory=snap_dir),
        zone=config.protected_zone.to_polygon(),
        clock=clock,
    )
    sample_store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=sample_dir, jpeg_quality=95),
        detector_config=config.detector,
        clock=clock,
    )
    bird = _detection_at(50.0, 50.0, label="bird", confidence=0.9)
    person = _detection_at(10.0, 10.0, label="person", confidence=0.95)
    source = FakeFrameSource(
        clock,
        [(base, 0.0), (base + timedelta(seconds=1.0), 1.0)],
        images=[clean_frame_img.copy(), clean_frame_img.copy()],
    )
    detector = ScriptedDetector({0: (bird,), 1: (bird, person)})
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=config,
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        snapshot_store=snap_store,
        training_sample_store=sample_store,
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.TRIGGERED: 1,
        DecisionKind.SAFETY_VETO: 1,
    }
    samples, total = sample_store.list_samples()
    assert total == 2
    by_category = {s.category: s for s in samples}
    assert set(by_category) == {SampleCategory.TRIGGER, SampleCategory.SAFETY_VETO}
    assert len(by_category[SampleCategory.TRIGGER].detections) == 1
    assert len(by_category[SampleCategory.SAFETY_VETO].detections) == 2

    # Annotated snapshot has drawn pure-green box pixels; Training Sample remains clean.
    snap_img = cv2.imread(str(sorted(snap_dir.glob("*.jpg"))[0]))
    trigger_id = by_category[SampleCategory.TRIGGER].sample_id
    sample_img = cv2.imread(str(sample_store.get_image_path(trigger_id)))
    assert snap_img is not None and sample_img is not None
    snap_green = (snap_img[:, :, 1] > 220) & (snap_img[:, :, 0] < 40) & (snap_img[:, :, 2] < 40)
    sample_green = (
        (sample_img[:, :, 1] > 220) & (sample_img[:, :, 0] < 40) & (sample_img[:, :, 2] < 40)
    )
    assert int(np.sum(snap_green)) > 0
    assert int(np.sum(sample_green)) == 0
    diff = np.abs(sample_img.astype(np.float32) - clean_frame_img.astype(np.float32))
    assert float(np.mean(diff)) < 2.0


def test_pipeline_isolates_uncertain_detections_from_policy_and_applies_cooldown(
    tmp_path: Path,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    sample_dir = tmp_path / "samples"
    config = _make_config(min_detections=2, window_seconds=60.0, cooldown_seconds=0.0)
    config = config.model_copy(
        update={
            "training_samples": TrainingSampleConfig(
                enabled=True,
                directory=sample_dir,
                uncertain_min_confidence=0.15,
                uncertain_cooldown_seconds=30.0,
            )
        }
    )
    sample_store = TrainingSampleStore(
        config=config.training_samples,
        detector_config=config.detector,
        clock=clock,
    )

    uncertain_bird = _detection_at(50.0, 50.0, label="bird", confidence=0.20)
    uncertain_person = _detection_at(20.0, 20.0, label="person", confidence=0.18)
    primary_bird = _detection_at(50.0, 50.0, label="bird", confidence=0.90)

    class _UncertainDetector:
        def __init__(self) -> None:
            self.uncertain_calls = 0

        def detect(self, frame: Frame) -> Sequence[Detection]:
            raise AssertionError("detect() should not be called when uncertain capture is active")

        def detect_with_uncertain(
            self,
            frame: Frame,
            *,
            uncertain_min_confidence: float,
        ) -> tuple[Sequence[Detection], Sequence[Detection]]:
            assert uncertain_min_confidence == 0.15
            self.uncertain_calls += 1
            if frame.sequence == 0:
                return (), (uncertain_bird, uncertain_person)
            if frame.sequence in (1, 2):
                return (), (uncertain_bird,)
            if frame.sequence == 3:
                return (primary_bird,), ()
            return (primary_bird,), (uncertain_person,)

    steps = [(base + timedelta(seconds=t), t) for t in (0.0, 10.0, 30.0, 31.0, 32.0)]
    source = FakeFrameSource(
        clock,
        steps,
        images=[_clean_textured_bgr() for _ in steps],
    )
    detector = _UncertainDetector()
    actuator = DryRunActuator()

    summary = DetectionPipeline(
        config=config,
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        training_sample_store=sample_store,
    ).run()

    assert detector.uncertain_calls == 5
    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.NO_BIRD: 3,
        DecisionKind.UNCONFIRMED_PRESENCE: 1,
        DecisionKind.TRIGGERED: 1,
    }
    samples, total = sample_store.list_samples()
    assert total == 3
    uncertain_samples = [s for s in samples if s.category is SampleCategory.UNCERTAIN]
    trigger_samples = [s for s in samples if s.category is SampleCategory.TRIGGER]
    assert len(uncertain_samples) == 2
    assert len(trigger_samples) == 1
    assert [d["label"] for d in trigger_samples[0].detections] == ["bird"]


def test_pipeline_isolates_training_sample_errors_and_releases_state_lock(
    tmp_path: Path,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    config = _make_config(min_detections=1, cooldown_seconds=0.0)
    config = config.model_copy(
        update={
            "training_samples": TrainingSampleConfig(
                enabled=True,
                directory=tmp_path / "samples",
                uncertain_min_confidence=0.15,
            )
        }
    )
    recorded_events: list[EventRecord] = []

    class _MemorySink:
        def emit(self, record: EventRecord) -> None:
            recorded_events.append(record)

        def close(self) -> None:
            pass

    pipeline_holder: list[DetectionPipeline] = []
    lock_acquired_in_thread: list[bool] = []
    new_zone = Polygon(
        vertices=(Point(0.0, 0.0), Point(1.0, 0.0), Point(1.0, 1.0), Point(0.0, 1.0)),
        normalized=True,
    )

    class _FailingStore(TrainingSampleStore):
        def save_sample(
            self,
            frame: Frame,
            category: SampleCategory,
            detections: Sequence[Detection],
            *,
            timestamp: datetime | None = None,
        ) -> TrainingSampleRecord | None:
            if category is SampleCategory.TRIGGER:
                # Verify _state_lock is NOT held during save_sample.
                def _updater() -> None:
                    pipeline_holder[0].update_protected_zone(new_zone)
                    lock_acquired_in_thread.append(True)

                worker = threading.Thread(target=_updater)
                worker.start()
                worker.join(timeout=2.0)
            raise OSError("disk full")

    class _Detector:
        def detect(self, frame: Frame) -> Sequence[Detection]:
            return ()

        def detect_with_uncertain(
            self,
            frame: Frame,
            *,
            uncertain_min_confidence: float,
        ) -> tuple[Sequence[Detection], Sequence[Detection]]:
            if frame.sequence == 0:
                return (), (_detection_at(50.0, 50.0, confidence=0.2),)
            return (_detection_at(50.0, 50.0, confidence=0.9),), ()

    actuator = DryRunActuator()
    pipeline = DetectionPipeline(
        config=config,
        frame_source=FakeFrameSource(
            clock,
            [(base, 0.0), (base + timedelta(seconds=1.0), 1.0)],
            images=[_clean_textured_bgr(), _clean_textured_bgr()],
        ),
        detector=_Detector(),
        actuator=actuator,
        clock=clock,
        event_sink=_MemorySink(),
        training_sample_store=_FailingStore(
            config=config.training_samples,
            detector_config=config.detector,
            clock=clock,
        ),
    )
    pipeline_holder.append(pipeline)

    summary = pipeline.run()

    assert summary.pulses_fired == 1
    assert lock_acquired_in_thread == [True]
    assert any(
        ev.event is EventKind.TRAINING_SAMPLE_ERROR and ev.error is not None
        for ev in recorded_events
    )
    trigger_events = [ev for ev in recorded_events if ev.event is EventKind.TRIGGER]
    assert len(trigger_events) == 1
    assert trigger_events[0].error is not None
    assert "Training sample write failed" in trigger_events[0].error


def test_pipeline_hourly_cap_harvests_uncertain_and_isolates_error(tmp_path: Path) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    config = _make_config(
        min_detections=1,
        cooldown_seconds=0.0,
        max_activations_per_hour=1,
    ).model_copy(
        update={
            "training_samples": TrainingSampleConfig(
                enabled=True,
                directory=tmp_path / "samples",
                uncertain_min_confidence=0.15,
                uncertain_cooldown_seconds=0.0,
            )
        }
    )
    recorded_events: list[EventRecord] = []

    class _Sink:
        def emit(self, record: EventRecord) -> None:
            recorded_events.append(record)

        def close(self) -> None:
            pass

    class _Detector:
        def detect(self, frame: Frame) -> Sequence[Detection]:
            return ()

        def detect_with_uncertain(
            self,
            frame: Frame,
            *,
            uncertain_min_confidence: float,
        ) -> tuple[Sequence[Detection], Sequence[Detection]]:
            bird = _detection_at(50.0, 50.0, confidence=0.9)
            if frame.sequence == 0:
                return (bird,), ()
            return (bird,), (_detection_at(20.0, 20.0, label="cat", confidence=0.2),)

    class _FailOnUncertainStore(TrainingSampleStore):
        def save_sample(
            self,
            frame: Frame,
            category: SampleCategory,
            detections: Sequence[Detection],
            *,
            timestamp: datetime | None = None,
        ) -> TrainingSampleRecord | None:
            if category is SampleCategory.UNCERTAIN:
                raise OSError("uncertain disk error")
            return super().save_sample(frame, category, detections, timestamp=timestamp)

    summary = DetectionPipeline(
        config=config,
        frame_source=FakeFrameSource(
            clock,
            [(base, 0.0), (base + timedelta(seconds=1.0), 1.0)],
            images=[_clean_textured_bgr(), _clean_textured_bgr()],
        ),
        detector=_Detector(),
        actuator=DryRunActuator(),
        clock=clock,
        event_sink=_Sink(),
        training_sample_store=_FailOnUncertainStore(
            config=config.training_samples,
            detector_config=config.detector,
            clock=clock,
        ),
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts == {
        DecisionKind.TRIGGERED: 1,
        DecisionKind.HOURLY_CAP_REACHED: 1,
    }
    cap_events = [ev for ev in recorded_events if ev.event is EventKind.HOURLY_CAP_SUPPRESSED]
    assert len(cap_events) == 1
    assert cap_events[0].error == "Training sample write failed (OSError)."


def test_pipeline_preserves_full_frame_detections_and_skips_uncertain_when_disabled(
    tmp_path: Path,
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    # Zone covers [0, 100] x [0, 100]; outside_bird sits at (110, 50) inside 120x100 frame.
    config = _make_config(
        min_detections=1,
        cooldown_seconds=0.0,
        max_activations_per_hour=1,
    ).model_copy(
        update={
            "training_samples": TrainingSampleConfig(
                enabled=True,
                directory=tmp_path / "samples",
                uncertain_min_confidence=0.15,
                uncertain_cooldown_seconds=0.0,
            )
        }
    )
    sample_store = TrainingSampleStore(
        config=config.training_samples,
        detector_config=config.detector,
        clock=clock,
    )
    in_zone_bird = _detection_at(50.0, 50.0, label="bird", confidence=0.92)
    outside_bird = _detection_at(110.0, 50.0, label="bird", confidence=0.88)
    uncertain_cat = _detection_at(20.0, 20.0, label="cat", confidence=0.20)
    recorded_events: list[EventRecord] = []

    class _Sink:
        def emit(self, record: EventRecord) -> None:
            recorded_events.append(record)

        def close(self) -> None:
            pass

    class _Detector:
        def detect(self, frame: Frame) -> Sequence[Detection]:
            raise AssertionError("detect() should not be called when enabled")

        def detect_with_uncertain(
            self,
            frame: Frame,
            *,
            uncertain_min_confidence: float,
        ) -> tuple[Sequence[Detection], Sequence[Detection]]:
            if frame.sequence == 0:
                return (in_zone_bird, outside_bird), ()
            return (in_zone_bird,), (uncertain_cat,)

    DetectionPipeline(
        config=config,
        frame_source=FakeFrameSource(
            clock,
            [(base, 0.0), (base + timedelta(seconds=1.0), 1.0)],
            images=[_clean_textured_bgr(), _clean_textured_bgr()],
        ),
        detector=_Detector(),
        actuator=DryRunActuator(),
        clock=clock,
        event_sink=_Sink(),
        training_sample_store=sample_store,
    ).run()

    samples, total = sample_store.list_samples()
    assert total == 2
    by_category = {s.category: s for s in samples}
    # TRIGGER keeps full-frame primary detections (both in-zone and outside-zone birds).
    assert len(by_category[SampleCategory.TRIGGER].detections) == 2
    # EventRecord retains only policy-relevant in-zone bird.
    trigger_ev = [e for e in recorded_events if e.event is EventKind.TRIGGER][0]
    assert len(trigger_ev.bird_detections) == 1
    # UNCERTAIN on HOURLY_CAP_REACHED includes co-occurring primary bird AND uncertain cat.
    assert sorted(str(d["label"]) for d in by_category[SampleCategory.UNCERTAIN].detections) == [
        "bird",
        "cat",
    ]

    # Disabled store with uncertain_min_confidence set must NOT call detect_with_uncertain.
    disabled_store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=False,
            directory=tmp_path / "disabled_samples",
            uncertain_min_confidence=0.15,
        ),
        detector_config=config.detector,
        clock=clock,
    )

    class _OnlyDetect:
        def __init__(self) -> None:
            self.detect_calls = 0

        def detect(self, frame: Frame) -> Sequence[Detection]:
            self.detect_calls += 1
            return ()

        def detect_with_uncertain(
            self,
            frame: Frame,
            *,
            uncertain_min_confidence: float,
        ) -> tuple[Sequence[Detection], Sequence[Detection]]:
            raise AssertionError("detect_with_uncertain must not run when store is disabled")

    only_detect = _OnlyDetect()
    DetectionPipeline(
        config=config,
        frame_source=FakeFrameSource(clock, [(base, 0.0)], images=[_clean_textured_bgr()]),
        detector=only_detect,
        actuator=DryRunActuator(),
        clock=clock,
        training_sample_store=disabled_store,
    ).run()
    assert only_detect.detect_calls == 1
    assert not (tmp_path / "disabled_samples").exists()


@pytest.mark.parametrize("exc_type", [RuntimeError, ValueError])
def test_pipeline_isolates_runtime_and_value_errors_from_training_sample_store(
    tmp_path: Path,
    exc_type: type[Exception],
) -> None:
    base = datetime(2026, 12, 29, 10, 0, 0)
    clock = VirtualClock(start_wall=base, start_monotonic=0.0)
    config = _make_config(min_detections=1, cooldown_seconds=0.0)
    events: list[EventRecord] = []

    class _Sink:
        def emit(self, record: EventRecord) -> None:
            events.append(record)

        def close(self) -> None:
            pass

    class _RaisingStore(TrainingSampleStore):
        def save_sample(
            self,
            frame: Frame,
            category: SampleCategory,
            detections: Sequence[Detection],
            *,
            timestamp: datetime | None = None,
        ) -> TrainingSampleRecord | None:
            raise exc_type("boom")

    summary = DetectionPipeline(
        config=config,
        frame_source=FakeFrameSource(clock, [(base, 0.0)], images=[_clean_textured_bgr()]),
        detector=ScriptedDetector({0: (_detection_at(50.0, 50.0),)}),
        actuator=DryRunActuator(),
        clock=clock,
        event_sink=_Sink(),
        training_sample_store=_RaisingStore(
            config=TrainingSampleConfig(enabled=True, directory=tmp_path / "samples"),
            detector_config=config.detector,
            clock=clock,
        ),
    ).run()

    assert summary.pulses_fired == 1
    assert events[0].error == f"Training sample write failed ({exc_type.__name__})."



