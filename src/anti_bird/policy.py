"""Trigger policy for Protected Zone, Confirmed Presence, Safety Veto, and rate caps."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence

from anti_bird.config import AppConfig
from anti_bird.domain import (
    DecisionKind,
    Detection,
    DeterrencePulse,
    PolicyDecision,
    Polygon,
    PulseSegment,
)
from anti_bird.ports import Clock

_ONE_HOUR_SECONDS = 3600.0


class TriggerPolicy:
    """Evaluates detections against Active Window, Protected Zone, Confirmed Presence,
    Safety Veto, and rate caps.

    Wall-clock time (`clock.now()`) governs the local Active Window check, while
    monotonic time (`clock.monotonic()`) governs sliding-window Confirmed Presence,
    cooldown enforcement, and the rolling 3600-second hourly activation cap.
    """

    def __init__(
        self,
        config: AppConfig,
        clock: Clock,
        rng: random.Random | None = None,
    ) -> None:
        self._config = config
        self._clock = clock
        self._rng = rng if rng is not None else random.Random()
        self._zone = config.protected_zone.to_polygon()
        self._bird_labels = frozenset(config.detector.bird_labels)
        self._veto_labels = frozenset(config.safety_veto.veto_labels)
        self._presence_timestamps: deque[float] = deque()
        self._activation_timestamps: deque[float] = deque()
        self._last_activation_monotonic: float | None = None

    @property
    def zone(self) -> Polygon:
        """Return the currently active Protected Zone polygon."""
        return self._zone

    def update_zone(self, zone: Polygon) -> None:
        """Swap the Protected Zone and clear Confirmed Presence while keeping rate limits."""
        self._zone = zone
        self._presence_timestamps.clear()

    def evaluate(
        self,
        detections: Sequence[Detection],
        frame_size: tuple[int, int] | None = None,
    ) -> PolicyDecision:
        """Evaluate a frame's detections and optionally emit a bounded Deterrence Pulse."""
        if self._zone.normalized:
            if frame_size is None:
                raise ValueError(
                    "frame_size=(width, height) is required when Protected Zone is normalized."
                )
            width, height = frame_size
            active_zone = self._zone.to_pixel_polygon(width, height)
        else:
            active_zone = self._zone

        now = self._clock.now()
        mono = self._clock.monotonic()
        self._prune_expired(mono)

        birds_in_zone = tuple(
            detection
            for detection in detections
            if detection.label in self._bird_labels
            and active_zone.contains_box_center(detection.box)
        )

        if not self._config.active_window.contains(now):
            # Clear accumulated presence so detections seen before quiet hours end
            # cannot immediately trigger at the start of the next Active Window.
            self._presence_timestamps.clear()
            return PolicyDecision(
                kind=DecisionKind.OUTSIDE_ACTIVE_WINDOW,
                timestamp=now,
                bird_detections=birds_in_zone,
                reason="Outside configured Active Window.",
            )

        if not birds_in_zone:
            # Do not clear presence history here so single-frame detection flicker
            # does not reset Confirmed Presence progress.
            return PolicyDecision(
                kind=DecisionKind.NO_BIRD,
                timestamp=now,
                bird_detections=(),
                reason="No bird detections inside Protected Zone.",
            )

        # Record at most one positive presence event per frame so multiple birds
        # in a single fly-by frame cannot bypass Confirmed Presence.
        self._presence_timestamps.append(mono)
        required = self._config.confirmed_presence.min_detections
        if len(self._presence_timestamps) < required:
            return PolicyDecision(
                kind=DecisionKind.UNCONFIRMED_PRESENCE,
                timestamp=now,
                bird_detections=birds_in_zone,
                reason=(
                    f"Confirmed Presence pending ({len(self._presence_timestamps)}/{required})."
                ),
            )

        if self._config.safety_veto.enabled:
            veto_hits = tuple(
                detection for detection in detections if detection.label in self._veto_labels
            )
            if veto_hits:
                labels_seen = ", ".join(sorted({detection.label for detection in veto_hits}))
                # Preserve _presence_timestamps so a person briefly walking past does not
                # reset Confirmed Presence progress; stale hits still expire after window_seconds.
                return PolicyDecision(
                    kind=DecisionKind.SAFETY_VETO,
                    timestamp=now,
                    bird_detections=birds_in_zone,
                    veto_detections=veto_hits,
                    pulse=None,
                    reason=f"Safety Veto active ({labels_seen} detected in full frame).",
                )

        if (
            self._last_activation_monotonic is not None
            and (mono - self._last_activation_monotonic) < self._config.cooldown_seconds
        ):
            return PolicyDecision(
                kind=DecisionKind.COOLDOWN_ACTIVE,
                timestamp=now,
                bird_detections=birds_in_zone,
                reason="Cooldown period active after previous Deterrence Pulse.",
            )

        if len(self._activation_timestamps) >= self._config.max_activations_per_hour:
            return PolicyDecision(
                kind=DecisionKind.HOURLY_CAP_REACHED,
                timestamp=now,
                bird_detections=birds_in_zone,
                reason="Rolling hourly Deterrence Pulse cap reached.",
            )

        reason = (
            f"Confirmed Presence reached ({len(self._presence_timestamps)} frames "
            f"within {self._config.confirmed_presence.window_seconds}s)."
        )
        pulse = self._build_pulse(reason)
        self._last_activation_monotonic = mono
        self._activation_timestamps.append(mono)
        # Consume the Confirmed Presence window so stale pre-trigger hits cannot
        # immediately re-fire right after a short cooldown expires.
        self._presence_timestamps.clear()
        return PolicyDecision(
            kind=DecisionKind.TRIGGERED,
            timestamp=now,
            bird_detections=birds_in_zone,
            pulse=pulse,
            reason=reason,
        )

    def _prune_expired(self, mono: float) -> None:
        window_seconds = self._config.confirmed_presence.window_seconds
        while self._presence_timestamps and (mono - self._presence_timestamps[0]) > window_seconds:
            self._presence_timestamps.popleft()

        while (
            self._activation_timestamps
            and (mono - self._activation_timestamps[0]) >= _ONE_HOUR_SECONDS
        ):
            self._activation_timestamps.popleft()

    def _build_pulse(self, reason: str) -> DeterrencePulse:
        pulse_cfg = self._config.pulse
        segment_count = self._rng.randint(pulse_cfg.min_segments, pulse_cfg.max_segments)
        segments = tuple(
            PulseSegment(
                on_seconds=self._rng.uniform(pulse_cfg.min_on_seconds, pulse_cfg.max_on_seconds),
                off_seconds=self._rng.uniform(
                    pulse_cfg.min_off_seconds,
                    pulse_cfg.max_off_seconds,
                ),
            )
            for _ in range(segment_count)
        )
        return DeterrencePulse(segments=segments, reason=reason)
