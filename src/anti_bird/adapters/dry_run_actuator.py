"""No-op recording Deterrent actuator for dry-run and offline replay modes."""

from __future__ import annotations

from anti_bird.domain import DeterrencePulse


class DryRunActuator:
    """Records lifecycle calls and emitted Deterrence Pulse commands without touching hardware."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.recorded_pulses: list[DeterrencePulse] = []
        self.startup_calls: int = 0
        self.shutdown_calls: int = 0

    def startup_safe_off(self) -> None:
        self.startup_calls += 1
        self.events.append("startup_safe_off")

    def fire(self, pulse: DeterrencePulse) -> None:
        self.recorded_pulses.append(pulse)
        self.events.append("fire")

    def shutdown_off(self) -> None:
        self.shutdown_calls += 1
        self.events.append("shutdown_off")
