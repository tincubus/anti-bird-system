"""Command-line interface for the anti-bird detection system."""

from __future__ import annotations

import contextlib
import math
import re
import signal
import threading
import time
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import typer
import yaml
from pydantic import ValidationError

from anti_bird.adapters.dry_run_actuator import DryRunActuator
from anti_bird.adapters.local_media_source import LocalMediaSource
from anti_bird.adapters.onnx_detector import OnnxYoloDetector
from anti_bird.adapters.rtsp_source import RtspFrameSource, RtspStreamError, StreamErrorCallback
from anti_bird.adapters.stub_detector import StubDetector
from anti_bird.adapters.tapo_actuator import (
    ActuatorError,
    SignalInterruptedError,
    TapoDeterrentActuator,
)
from anti_bird.annotate import annotate_frame
from anti_bird.config import AppConfig, format_validation_error, format_yaml_error, load_config
from anti_bird.dataset_export import (
    DEFAULT_SEED,
    DEFAULT_VAL_RATIO,
    DatasetExportError,
    DatasetExportReport,
    export_dataset,
    is_archive_path,
)
from anti_bird.domain import DecisionKind, DeterrencePulse, Frame, PulseSegment
from anti_bird.model_validator import (
    DEFAULT_BENCHMARK_RUNS,
    DEFAULT_MIN_VETO_RECALL,
    DEFAULT_WARMUP_RUNS,
    ClassRole,
    ModelValidationError,
    ModelValidationReport,
    redact_path_text,
    validate_model,
)
from anti_bird.observability import EventKind, JsonlEventSink, SnapshotStore
from anti_bird.pipeline import DetectionPipeline
from anti_bird.ports import Clock, DeterrentActuator, FrameSource, ObjectDetector
from anti_bird.secrets import (
    RtspEndpoint,
    TapoCredentials,
    load_rtsp_endpoint,
    load_tapo_credentials,
    redact_urls_in_text,
)
from anti_bird.training_samples import TrainingSampleStore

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


def _build_tapo_actuator(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
    """Build the configured Tapo DeterrentActuator seam."""
    if config.actuator.tapo_host is None:
        raise ValueError("actuator.tapo_host must be configured.")
    return TapoDeterrentActuator(
        host=config.actuator.tapo_host,
        credentials=credentials,
        config=config.actuator,
    )


def _build_rtsp_source(
    config: AppConfig,
    endpoint: RtspEndpoint,
    clock: Clock,
    stop_event: threading.Event,
    on_error: StreamErrorCallback,
) -> RtspFrameSource:
    """Build the resilient RTSP FrameSource seam."""
    return RtspFrameSource(
        endpoint=endpoint,
        config=config.camera,
        clock=clock,
        stop_event=stop_event,
        on_error=on_error,
    )


def _build_live_actuator(
    config: AppConfig,
    dry_run: bool,
    env_file: Path | None,
) -> DeterrentActuator:
    """Build the dry-run or live Tapo DeterrentActuator seam."""
    if dry_run:
        return DryRunActuator()
    if config.actuator.tapo_host is None:
        raise ValueError("actuator.tapo_host must be configured when running without --dry-run.")
    credentials = load_tapo_credentials(env_file=env_file)
    return _build_tapo_actuator(config, credentials)


def _resolve_veto_config(app_config: AppConfig, *, no_veto: bool) -> tuple[AppConfig, str]:
    veto_overridden = no_veto and app_config.safety_veto.enabled
    if veto_overridden:
        app_config = app_config.with_veto_disabled()
        return app_config, "disabled (--no-veto)"
    if not app_config.safety_veto.enabled:
        return app_config, "disabled"
    return app_config, "enabled"


def _build_event_sink(config: AppConfig, clock: Clock) -> JsonlEventSink:
    """Build the rotating local JSONL EventSink configured for this run."""
    return JsonlEventSink(
        log_path=config.observability.log_path,
        max_bytes=config.observability.log_max_bytes,
        backup_count=config.observability.log_backup_count,
        clock=clock,
    )


def _build_snapshot_store(config: AppConfig, clock: Clock) -> SnapshotStore:
    """Build the opt-in local annotated JPEG SnapshotStore configured for this run."""
    return SnapshotStore(
        config=config.observability.snapshots,
        zone=config.protected_zone.to_polygon(),
        clock=clock,
    )


def _format_snapshot_status(config: AppConfig) -> str:
    if config.observability.snapshots.enabled:
        return f"enabled ({config.observability.snapshots.directory})"
    return "disabled (RAM-only)"


def _build_training_sample_store(config: AppConfig, clock: Clock) -> TrainingSampleStore:
    """Build the opt-in local TrainingSampleStore configured for this run."""
    return TrainingSampleStore(
        config=config.training_samples,
        detector_config=config.detector,
        clock=clock,
    )


def _format_training_sample_status(config: AppConfig) -> str:
    if config.training_samples.enabled:
        return f"enabled ({config.training_samples.directory})"
    return "disabled"


def _safe_emit_error(event_sink: JsonlEventSink, kind: EventKind, message: str) -> None:
    with contextlib.suppress(Exception):
        event_sink.emit_error(kind, message)


def _make_stderr_writer() -> StreamErrorCallback:
    lock = threading.Lock()

    def _write(message: str) -> None:
        with lock:
            typer.echo(message, err=True)

    return _write


def _make_stream_error_handler(
    stderr_writer: StreamErrorCallback,
    event_sink: JsonlEventSink,
) -> StreamErrorCallback:
    def _handle(message: str) -> None:
        redacted = redact_urls_in_text(message)
        _safe_emit_error(event_sink, EventKind.STREAM_ERROR, redacted)
        with contextlib.suppress(OSError):
            stderr_writer(redacted)

    return _handle


@app.callback()
def _root() -> None:
    """Keep subcommand dispatch explicit (e.g., `anti-bird replay ...`)."""


class _SystemClock:
    """Live timezone-aware local wall-clock and monotonic time source."""

    def now(self) -> datetime:
        return datetime.now().astimezone()

    def monotonic(self) -> float:
        return time.monotonic()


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


def _load_app_config(config_path: Path) -> AppConfig:
    """Load validated YAML config and report secret-redacted errors on exit."""
    try:
        return load_config(config_path)
    except ValidationError as exc:
        typer.echo(f"Error: Invalid configuration: {format_validation_error(exc)}", err=True)
        raise typer.Exit(code=1) from exc
    except yaml.YAMLError as exc:
        typer.echo(f"Error: {format_yaml_error(exc)}", err=True)
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _print_decision_breakdown(decision_counts: dict[DecisionKind, int]) -> None:
    typer.echo("Decision breakdown:")
    for kind in DecisionKind:
        count = decision_counts.get(kind, 0)
        if count > 0:
            typer.echo(f"  {kind.value}: {count}")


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
    app_config = _load_app_config(config)
    try:
        app_config, veto_status = _resolve_veto_config(app_config, no_veto=no_veto)
        clock = _ReplayClock(start_wall=datetime.now().astimezone())
        detector = _build_detector(app_config)
        media_source = LocalMediaSource(
            path=path,
            clock=clock,
            frame_interval_seconds=frame_interval,
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    actuator = DryRunActuator()
    event_sink = _build_event_sink(app_config, clock)
    snapshot_store = _build_snapshot_store(app_config, clock)
    training_sample_store = _build_training_sample_store(app_config, clock)
    pipeline = DetectionPipeline(
        config=app_config,
        frame_source=_ClockSyncedFrameSource(media_source, clock),
        detector=detector,
        actuator=actuator,
        clock=clock,
        event_sink=event_sink,
        snapshot_store=snapshot_store,
        training_sample_store=training_sample_store,
    )
    try:
        summary = pipeline.run()
    except (ValueError, OSError) as exc:
        redacted_err = redact_urls_in_text(str(exc))
        typer.echo(f"Error: {redacted_err}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        event_sink.close()

    typer.echo(f"Replay source: {path}")
    typer.echo("Actuator mode: dry-run (no hardware accessed)")
    typer.echo(f"Safety Veto: {veto_status}")
    typer.echo(f"Event log: {app_config.observability.log_path}")
    typer.echo(f"Snapshots: {_format_snapshot_status(app_config)}")
    typer.echo(f"Training samples: {_format_training_sample_status(app_config)}")
    typer.echo(f"Frames processed: {summary.frames_processed}")
    typer.echo(f"Pulses fired: {summary.pulses_fired}")
    _print_decision_breakdown(summary.decision_counts)


@app.command()
def snapshot(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to validated YAML configuration file.",
    ),
    output: Path = typer.Option(  # noqa: B008
        ...,
        "--output",
        "-o",
        help="Local output image path for the annotated snapshot.",
    ),
    env_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--env-file",
        help="Optional path to a .env file providing RTSP credentials or RTSP_URL.",
    ),
    timeout: float = typer.Option(
        10.0,
        "--timeout",
        help="Maximum seconds to wait for a live frame from the RTSP stream.",
    ),
) -> None:
    """Grab one live frame, overlay the Protected Zone polygon, and save it locally."""
    app_config = _load_app_config(config)
    if not math.isfinite(timeout) or timeout <= 0.0:
        typer.echo("Error: --timeout must be a finite positive number.", err=True)
        raise typer.Exit(code=1)

    try:
        endpoint = load_rtsp_endpoint(app_config.camera, env_file=env_file)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    stop_event = threading.Event()
    source: RtspFrameSource | None = None
    output_path = output.expanduser()
    emit_stderr = _make_stderr_writer()
    clock = _SystemClock()
    event_sink = _build_event_sink(app_config, clock)
    on_stream_error = _make_stream_error_handler(emit_stderr, event_sink)
    try:
        source = _build_rtsp_source(
            app_config,
            endpoint,
            clock,
            stop_event,
            on_stream_error,
        )
        frame = source.read_one(timeout_seconds=timeout)
        annotated = annotate_frame(frame.image, app_config.protected_zone.to_polygon())
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            written = bool(cv2.imwrite(str(output_path), annotated))
        except cv2.error:
            written = False
        if not written:
            raise ValueError(
                f"Unable to write snapshot image to {output_path} "
                "(check output path and file extension)."
            )
    except (RtspStreamError, OSError, ValueError) as exc:
        redacted_err = redact_urls_in_text(str(exc))
        if isinstance(exc, RtspStreamError):
            _safe_emit_error(event_sink, EventKind.STREAM_ERROR, redacted_err)
        emit_stderr(f"Error: {redacted_err}")
        raise typer.Exit(code=1) from exc
    finally:
        try:
            if source is not None:
                source.close()
        finally:
            event_sink.close()

    typer.echo(f"Snapshot saved: {output_path}")
    typer.echo(f"RTSP stream: {endpoint.redacted_url}")


@app.command()
def run(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to validated YAML configuration file.",
    ),
    env_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--env-file",
        help="Optional path to a .env file providing RTSP and Tapo credentials.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run the full live pipeline without activating the Tapo smart plug.",
    ),
    no_veto: bool = typer.Option(
        False,
        "--no-veto",
        help="Disable full-frame Safety Veto for this run (does not modify config).",
    ),
) -> None:
    """Run the live RTSP detection and deterrence pipeline.

    Exits with status 0 after a clean shutdown on SIGINT or SIGTERM so service
    supervisors (for example, systemd) treat intentional stops as graceful. Exits
    nonzero (128 + signal) if shutdown cannot confirm the Deterrent is OFF.
    """
    app_config = _load_app_config(config)
    app_config, veto_status = _resolve_veto_config(app_config, no_veto=no_veto)

    try:
        endpoint = load_rtsp_endpoint(app_config.camera, env_file=env_file)
        actuator = _build_live_actuator(app_config, dry_run=dry_run, env_file=env_file)
        detector = _build_detector(app_config)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    actuator_mode = (
        "dry-run (no hardware accessed)"
        if dry_run
        else f"tapo ({app_config.actuator.tapo_host})"
    )
    snapshot_status = _format_snapshot_status(app_config)
    training_sample_status = _format_training_sample_status(app_config)

    stop_event = threading.Event()
    received_signal: int | None = None
    is_main = threading.current_thread() is threading.main_thread()
    previous_handlers: dict[signal.Signals, Any] = {}
    source: RtspFrameSource | None = None
    pipeline_started = False
    summary = None
    interrupted_by_signal = False
    emit_stderr = _make_stderr_writer()
    clock = _SystemClock()
    event_sink = _build_event_sink(app_config, clock)
    snapshot_store = _build_snapshot_store(app_config, clock)
    training_sample_store = _build_training_sample_store(app_config, clock)
    on_stream_error = _make_stream_error_handler(emit_stderr, event_sink)

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal received_signal
        if received_signal is None:
            received_signal = signum
        stop_event.set()

    try:
        if is_main:
            for sig in (signal.SIGINT, signal.SIGTERM):
                prev = signal.getsignal(sig)
                if prev is not None:
                    previous_handlers[sig] = prev
                signal.signal(sig, _handle_stop)

        source = _build_rtsp_source(
            app_config,
            endpoint,
            clock,
            stop_event,
            on_stream_error,
        )
        pipeline = DetectionPipeline(
            config=app_config,
            frame_source=source,
            detector=detector,
            actuator=actuator,
            clock=clock,
            event_sink=event_sink,
            snapshot_store=snapshot_store,
            training_sample_store=training_sample_store,
        )
        typer.echo(f"Starting live pipeline on {endpoint.redacted_url}")
        typer.echo(f"Actuator mode: {actuator_mode}")
        typer.echo(f"Safety Veto: {veto_status}")
        typer.echo(f"Event log: {app_config.observability.log_path}")
        typer.echo(f"Snapshots: {snapshot_status}")
        typer.echo(f"Training samples: {training_sample_status}")

        pipeline_started = True
        summary = pipeline.run()
    except SignalInterruptedError as exc:
        stop_event.set()
        if received_signal is None:
            received_signal = exc.signum
        if not exc.off_confirmed:
            redacted_err = redact_urls_in_text(str(exc))
            _safe_emit_error(event_sink, EventKind.ACTUATOR_ERROR, redacted_err)
            emit_stderr(f"Error: {redacted_err}")
            raise typer.Exit(code=128 + exc.signum) from exc
        interrupted_by_signal = True
    except (ActuatorError, RtspStreamError, OSError, ValueError) as exc:
        redacted_err = redact_urls_in_text(str(exc))
        if isinstance(exc, RtspStreamError):
            _safe_emit_error(event_sink, EventKind.STREAM_ERROR, redacted_err)
        emit_stderr(f"Error: {redacted_err}")
        raise typer.Exit(code=1) from exc
    finally:
        try:
            try:
                if not pipeline_started:
                    try:
                        if source is not None:
                            source.close()
                    finally:
                        try:
                            actuator.shutdown_off()
                        except ActuatorError as shutdown_exc:
                            redacted_shutdown = redact_urls_in_text(str(shutdown_exc))
                            _safe_emit_error(
                                event_sink, EventKind.ACTUATOR_ERROR, redacted_shutdown
                            )
                            emit_stderr(f"Warning: {redacted_shutdown}")
            finally:
                event_sink.close()
        finally:
            if is_main:
                for sig, prev in previous_handlers.items():
                    signal.signal(sig, prev)

    typer.echo(f"RTSP stream: {endpoint.redacted_url}")
    typer.echo(f"Actuator mode: {actuator_mode}")
    typer.echo(f"Safety Veto: {veto_status}")
    typer.echo(f"Event log: {app_config.observability.log_path}")
    typer.echo(f"Snapshots: {snapshot_status}")
    typer.echo(f"Training samples: {training_sample_status}")
    if received_signal is not None:
        typer.echo(f"Shutdown reason: {signal.Signals(received_signal).name}")
    if interrupted_by_signal or summary is None:
        typer.echo("Shutdown completed cleanly (interrupted by signal).")
        return

    typer.echo(f"Frames processed: {summary.frames_processed}")
    typer.echo(f"Pulses fired: {summary.pulses_fired}")
    _print_decision_breakdown(summary.decision_counts)


@app.command(name="test-deterrent")
def test_deterrent(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to validated YAML configuration file.",
    ),
    env_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--env-file",
        help="Optional path to a .env file providing TAPO_USERNAME and TAPO_PASSWORD.",
    ),
    on_seconds: float | None = typer.Option(
        None,
        "--on-seconds",
        help=(
            "Override ON segment duration in seconds "
            "(validated against relay-safe minimum and hard max-ON)."
        ),
    ),
) -> None:
    """Fire a single bounded Deterrence Pulse on the configured Tapo smart plug."""
    app_config = _load_app_config(config)

    host = app_config.actuator.tapo_host
    if host is None:
        typer.echo(
            "Error: actuator.tapo_host must be configured in YAML before running test-deterrent.",
            err=True,
        )
        raise typer.Exit(code=1)

    min_seg = max(3.0, app_config.actuator.min_segment_seconds)
    max_on = app_config.actuator.hard_max_on_seconds
    if on_seconds is not None:
        if not math.isfinite(on_seconds) or on_seconds < min_seg or on_seconds > max_on:
            typer.echo(
                f"Error: --on-seconds must be a finite number between {min_seg} and {max_on}.",
                err=True,
            )
            raise typer.Exit(code=1)
        resolved_on = on_seconds
    else:
        resolved_on = min(max(app_config.pulse.min_on_seconds, min_seg), max_on)

    resolved_off = max(app_config.pulse.min_off_seconds, min_seg)
    pulse = DeterrencePulse(
        segments=(PulseSegment(on_seconds=resolved_on, off_seconds=resolved_off),),
        reason="cli_test_deterrent",
    )

    try:
        credentials = load_tapo_credentials(env_file=env_file)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    actuator = _build_tapo_actuator(app_config, credentials)
    try:
        actuator.startup_safe_off()
        actuator.fire(pulse)
    except SignalInterruptedError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=128 + exc.signum) from exc
    except ActuatorError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        actuator.shutdown_off()

    typer.echo(f"Deterrence Pulse completed on Tapo plug {host}.")
    typer.echo(f"Segment: ON {resolved_on:.1f}s / OFF {resolved_off:.1f}s")


def _format_class_map(class_map: Mapping[int, str]) -> str:
    if not class_map:
        return "none"
    return ", ".join(f"{class_id}: {label}" for class_id, label in sorted(class_map.items()))


_URL_PREFIX_RE = re.compile(r"(?i)\A[a-z][a-z0-9+.-]+:(?://?|[^/]*@)")


def _format_class_role(role: ClassRole, *, is_gated: bool) -> str:
    if role == "veto" and not is_gated:
        return "veto (ungated)"
    return role


def _echo_evaluation_table(report: ModelValidationReport) -> None:
    evaluation = report.evaluation
    if evaluation is None:
        return
    typer.echo(
        f"Validation dataset: {redact_path_text(str(evaluation.val_dir))} "
        f"({evaluation.layout}, {evaluation.images_evaluated} images, "
        f"IoU >= {evaluation.iou_threshold:.2f})"
    )
    roles = [_format_class_role(m.role, is_gated=m.is_gated) for m in evaluation.class_metrics]
    label_width = max([len("Class"), *(len(m.label) for m in evaluation.class_metrics)])
    role_width = max([len("Role"), *(len(r) for r in roles)])
    header = (
        f"  {'Class':<{label_width}}  {'Role':<{role_width}}  "
        f"{'GT':>4}  {'TP':>4}  {'FP':>4}  {'FN':>4}  "
        f"{'Precision':>9}  {'Recall':>6}  {'F1':>6}"
    )
    typer.echo(header)
    typer.echo("  " + "-" * (len(header) - 2))
    for metric, role in zip(evaluation.class_metrics, roles, strict=True):
        precision_str = f"{metric.precision:.3f}" if (metric.tp + metric.fp) > 0 else "n/a"
        recall_str = f"{metric.recall:.3f}" if metric.gt_count > 0 else "n/a"
        f1_str = (
            f"{metric.f1:.3f}"
            if (metric.tp + metric.fp > 0 or metric.gt_count > 0)
            else "n/a"
        )
        typer.echo(
            f"  {metric.label:<{label_width}}  {role:<{role_width}}  "
            f"{metric.gt_count:>4}  {metric.tp:>4}  {metric.fp:>4}  {metric.fn:>4}  "
            f"{precision_str:>9}  {recall_str:>6}  {f1_str:>6}"
        )

    if evaluation.veto_failures:
        typer.echo(
            f"Error: Safety Veto Recall Gate FAILED (threshold {evaluation.min_veto_recall:.3f}):",
            err=True,
        )
        for failure in evaluation.veto_failures:
            typer.echo(
                f"  - {failure.label}: recall={failure.recall:.3f} "
                f"({failure.tp}/{failure.gt_count}, fn={failure.fn}) < {failure.threshold:.3f}",
                err=True,
            )
    else:
        gated_metrics = [m for m in evaluation.class_metrics if m.is_gated]
        if not gated_metrics:
            typer.echo("Safety Veto Recall Gate: NOT ENFORCED (no gated Safety Veto classes)")
        elif not any(m.gt_count >= 1 for m in gated_metrics):
            typer.echo(
                f"Safety Veto Recall Gate: PASS "
                f"(threshold {evaluation.min_veto_recall:.3f}; "
                "0 gated class GT instances in dataset)"
            )
        else:
            typer.echo(
                f"Safety Veto Recall Gate: PASS (threshold {evaluation.min_veto_recall:.3f})"
            )


def _echo_validation_report(report: ModelValidationReport, app_config: AppConfig) -> None:
    layout_desc = (
        "canonical (1, 4+C, N)"
        if report.contract.output_layout == "canonical"
        else "transposed (1, N, 4+C)"
    )
    gated_labels = set(app_config.safety_veto.veto_labels) & set(report.veto_class_ids.values())
    ungated = list(
        dict.fromkeys(
            label
            for _class_id, label in sorted(report.veto_class_ids.items())
            if label not in gated_labels
        )
    )
    ungated_suffix = f" (ungated: {', '.join(ungated)})" if ungated else ""
    typer.echo(f"Model: {redact_path_text(str(report.model_path))}")
    typer.echo("Contract: PASS")
    typer.echo(f"Provider: {', '.join(report.contract.providers)}")
    typer.echo(f"Input: {report.contract.input_type} {list(report.contract.input_shape)}")
    typer.echo(
        f"Output: {report.contract.output_type} {list(report.contract.output_shape)} "
        f"({layout_desc})"
    )
    typer.echo(f"Bird class IDs: {_format_class_map(report.bird_class_ids)}")
    typer.echo(f"Safety Veto class IDs: {_format_class_map(report.veto_class_ids)}{ungated_suffix}")
    typer.echo(
        f"CPU Latency ({report.latency.warmup_runs} warmup, "
        f"{report.latency.benchmark_runs} runs): "
        f"p50={report.latency.p50_ms:.2f} ms, p95={report.latency.p95_ms:.2f} ms"
    )
    _echo_evaluation_table(report)


def _parse_local_path(raw: str, flag_name: str) -> Path:
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{flag_name} must not be blank.")
    if _URL_PREFIX_RE.match(stripped):
        raise ValueError(f"{flag_name} must be a local path, not a URL.")
    return Path(stripped)


@app.command(name="validate-model")
def validate_model_command(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to validated YAML configuration file.",
    ),
    model: str = typer.Option(
        ...,
        "--model",
        help="Path to candidate YOLO ONNX model file.",
    ),
    val_dir: str | None = typer.Option(
        None,
        "--val-dir",
        help=(
            "Optional labeled YOLO validation directory "
            "(images/val+labels/val, images/+labels/, or flat)."
        ),
    ),
    min_veto_recall: float = typer.Option(
        DEFAULT_MIN_VETO_RECALL,
        "--min-veto-recall",
        help=(
            "Minimum required recall [0.0, 1.0] for each gated Safety Veto class "
            "present in --val-dir."
        ),
    ),
    warmup: int = typer.Option(
        DEFAULT_WARMUP_RUNS,
        "--warmup",
        help="Number of unmeasured warm-up inference iterations.",
    ),
    benchmark_runs: int = typer.Option(
        DEFAULT_BENCHMARK_RUNS,
        "--benchmark-runs",
        help="Number of timed CPU inference iterations.",
    ),
) -> None:
    """Validate a candidate ONNX model against the CPU runtime contract."""
    app_config = _load_app_config(config)
    try:
        model_path = _parse_local_path(model, "--model")
        val_path = _parse_local_path(val_dir, "--val-dir") if val_dir is not None else None
        report = validate_model(
            app_config,
            model_path,
            val_dir=val_path,
            min_veto_recall=min_veto_recall,
            warmup=warmup,
            benchmark_runs=benchmark_runs,
        )
    except (ModelValidationError, OSError, ValueError) as exc:
        typer.echo(f"Error: {redact_path_text(str(exc))}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_validation_report(report, app_config)
    if not report.passed:
        raise typer.Exit(code=1)


def _echo_export_report(report: DatasetExportReport) -> None:
    mode = "archive" if report.archive_mode else "directory"
    typer.echo(f"Dataset exported: {redact_path_text(str(report.output_path))} ({mode})")
    typer.echo(
        f"Total samples: {report.total_samples} "
        f"(train: {report.train_count}, val: {report.val_count})"
    )
    typer.echo(f"Curated samples: {report.curated_count}")
    typer.echo(f"Hard negatives (false_positive): {report.hard_negative_count}")
    configured_classes: dict[int, str] = {
        **report.bird_class_ids,
        **report.veto_class_ids,
    }
    typer.echo("Class label counts:")
    for class_id in sorted(configured_classes):
        label = configured_classes[class_id]
        role = " [Safety Veto]" if class_id in report.veto_class_ids else ""
        typer.echo(f"  {class_id}: {label}{role} = {report.class_counts.get(class_id, 0)}")
    if report.missing_veto_classes:
        typer.echo(
            "WARNING: Missing Safety Veto class labels in exported dataset (0 labeled instances):",
            err=True,
        )
        for class_id, label in report.missing_veto_classes:
            typer.echo(f"  - {class_id}: {label}", err=True)
        typer.echo(
            "Fine-tuning without these Safety Veto classes can degrade full-frame safety "
            "protection!",
            err=True,
        )


@app.command(name="export-dataset")
def export_dataset_command(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to validated YAML configuration file.",
    ),
    output: str = typer.Option(
        ...,
        "--output",
        "-o",
        help="Destination directory or .tar.gz / .tgz archive path.",
    ),
    val_ratio: float = typer.Option(
        DEFAULT_VAL_RATIO,
        "--val-ratio",
        help="Fraction of samples placed in val split (strictly between 0.0 and 1.0).",
    ),
    seed: int = typer.Option(
        DEFAULT_SEED,
        "--seed",
        help="Deterministic random seed for train/val splitting.",
    ),
    curated_only: bool = typer.Option(
        False,
        "--curated-only",
        help="Export only curated samples (confirmed and false_positive), excluding unreviewed.",
    ),
) -> None:
    """Package harvested Training Samples into an Ultralytics YOLO dataset."""
    app_config = _load_app_config(config)
    try:
        output_path = _parse_local_path(output, "--output")
        stripped_output = output.strip()
        trimmed = stripped_output
        while trimmed.endswith(("/", "\\", "/.", "\\.")):
            trimmed = trimmed[:-2] if trimmed.endswith(("/.", "\\.")) else trimmed[:-1]
        if trimmed != stripped_output and is_archive_path(Path(trimmed)):
            raise DatasetExportError("Archive output path must not end with a path separator.")
        report = export_dataset(
            app_config,
            output_path,
            val_ratio=val_ratio,
            seed=seed,
            curated_only=curated_only,
        )
    except (DatasetExportError, OSError, ValueError) as exc:
        typer.echo(f"Error: {redact_path_text(str(exc))}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_export_report(report)


def main() -> None:
    """Console script entry point."""
    app()
