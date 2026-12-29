"""Command-line interface for the anti-bird detection system."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import typer
import yaml
from pydantic import ValidationError

from anti_bird.adapters.dry_run_actuator import DryRunActuator
from anti_bird.adapters.local_media_source import LocalMediaSource
from anti_bird.adapters.onnx_detector import OnnxYoloDetector
from anti_bird.adapters.stub_detector import StubDetector
from anti_bird.config import AppConfig, format_validation_error, format_yaml_error, load_config
from anti_bird.domain import DecisionKind, Frame
from anti_bird.pipeline import DetectionPipeline
from anti_bird.ports import FrameSource, ObjectDetector

app = typer.Typer(
    name="anti-bird",
    help="Local, privacy-first anti-bird detection and deterrent system.",
    no_args_is_help=True,
)


def _build_detector(config: AppConfig) -> ObjectDetector:
    """Build the configured ObjectDetector seam."""
    if config.detector.model_path is not None:
        return OnnxYoloDetector(config.detector)
    return StubDetector()


@app.callback()
def _root() -> None:
    """Keep subcommand dispatch explicit (e.g., `anti-bird replay ...`)."""


class _ReplayClock:
    """Advancing virtual clock synced to replayed frame timestamps."""

    def __init__(self, start_wall: datetime, start_monotonic: float = 0.0) -> None:
        self._wall = start_wall
        self._monotonic = start_monotonic

    def now(self) -> datetime:
        return self._wall

    def monotonic(self) -> float:
        return self._monotonic

    def sync_to(self, frame: Frame) -> None:
        self._wall = frame.timestamp
        self._monotonic = frame.monotonic_time


class _ClockSyncedFrameSource:
    """Wraps a FrameSource so the replay clock tracks each yielded frame."""

    def __init__(self, source: FrameSource, clock: _ReplayClock) -> None:
        self._source = source
        self._clock = clock

    def frames(self) -> Iterator[Frame]:
        for frame in self._source.frames():
            self._clock.sync_to(frame)
            yield frame

    def close(self) -> None:
        self._source.close()


@app.command()
def replay(
    path: Path = typer.Argument(  # noqa: B008
        ...,
        help="Path to a local video file, image file, or directory of images.",
    ),
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to validated YAML configuration file.",
    ),
    frame_interval: float | None = typer.Option(
        None,
        "--frame-interval",
        min=0.001,
        help="Seconds between replayed frames (defaults to video FPS or 1.0s for images).",
    ),
    no_veto: bool = typer.Option(
        False,
        "--no-veto",
        help="Disable full-frame Safety Veto for this run (does not modify config).",
    ),
) -> None:
    """Replay local media through the core policy pipeline in dry-run mode."""
    try:
        app_config = load_config(config)
        veto_overridden = no_veto and app_config.safety_veto.enabled
        if veto_overridden:
            app_config = app_config.with_veto_disabled()
        clock = _ReplayClock(start_wall=datetime.now())
        detector = _build_detector(app_config)
        media_source = LocalMediaSource(
            path=path,
            clock=clock,
            frame_interval_seconds=frame_interval,
        )
    except ValidationError as exc:
        typer.echo(f"Error: Invalid configuration: {format_validation_error(exc)}", err=True)
        raise typer.Exit(code=1) from exc
    except yaml.YAMLError as exc:
        typer.echo(f"Error: {format_yaml_error(exc)}", err=True)
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    actuator = DryRunActuator()
    pipeline = DetectionPipeline(
        config=app_config,
        frame_source=_ClockSyncedFrameSource(media_source, clock),
        detector=detector,
        actuator=actuator,
        clock=clock,
    )
    try:
        summary = pipeline.run()
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if veto_overridden:
        veto_status = "disabled (--no-veto)"
    elif not app_config.safety_veto.enabled:
        veto_status = "disabled"
    else:
        veto_status = "enabled"

    typer.echo(f"Replay source: {path}")
    typer.echo("Actuator mode: dry-run (no hardware accessed)")
    typer.echo(f"Safety Veto: {veto_status}")
    typer.echo(f"Frames processed: {summary.frames_processed}")
    typer.echo(f"Pulses fired: {summary.pulses_fired}")
    typer.echo("Decision breakdown:")
    for kind in DecisionKind:
        count = summary.decision_counts.get(kind, 0)
        if count > 0:
            typer.echo(f"  {kind.value}: {count}")


def main() -> None:
    """Console script entry point."""
    app()
