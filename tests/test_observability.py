"""Tests for rotating JSONL event logs, opt-in annotated snapshots, and config validation."""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from anti_bird.adapters.dry_run_actuator import DryRunActuator
from anti_bird.adapters.rtsp_source import RtspStreamError, StreamErrorCallback
from anti_bird.adapters.tapo_actuator import ActuatorConnectionError, SignalInterruptedError
from anti_bird.cli import app
from anti_bird.config import (
    AppConfig,
    SnapshotConfig,
    format_validation_error,
    load_config,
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
from anti_bird.observability import EventKind, EventRecord, JsonlEventSink, SnapshotStore
from anti_bird.pipeline import DetectionPipeline
from anti_bird.ports import Clock
from anti_bird.secrets import RtspEndpoint, redact_urls_in_text
from tests.fakes import FakeFrameSource, ScriptedDetector, VirtualClock


def _base_raw_config() -> dict[str, Any]:
    return {
        "protected_zone": {
            "vertices": [
                {"x": 10, "y": 10},
                {"x": 100, "y": 10},
                {"x": 100, "y": 90},
                {"x": 10, "y": 90},
            ]
        },
        "confirmed_presence": {"min_detections": 2, "window_seconds": 5.0},
        "active_window": {"start": "00:00", "end": "00:00"},
        "cooldown_seconds": 60.0,
        "max_activations_per_hour": 2,
        "pulse": {
            "min_on_seconds": 3.0,
            "max_on_seconds": 4.0,
            "min_off_seconds": 3.0,
            "max_off_seconds": 4.0,
            "min_segments": 1,
            "max_segments": 1,
        },
    }


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_observability_config_defaults_and_relative_path_resolution(tmp_path: Path) -> None:
    cfg_file = _write_yaml(tmp_path / "config.yaml", _base_raw_config())

    cfg = load_config(cfg_file)

    assert cfg.observability.log_path == (tmp_path / "logs" / "events.jsonl").resolve()
    assert cfg.observability.log_max_bytes == 5 * 1024 * 1024
    assert cfg.observability.log_backup_count == 3
    assert cfg.observability.snapshots.enabled is False
    assert cfg.observability.snapshots.directory == (tmp_path / "snapshots").resolve()
    assert cfg.observability.snapshots.max_age_days == 7.0
    assert cfg.observability.snapshots.max_total_mb == 200.0
    assert cfg.observability.snapshots.jpeg_quality == 85


def test_observability_config_resolves_custom_absolute_and_tilde_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    abs_log = tmp_path / "var" / "events.jsonl"

    raw = _base_raw_config()
    raw["observability"] = {
        "log_path": str(abs_log),
        "log_max_bytes": 256,
        "log_backup_count": 2,
        "snapshots": {
            "enabled": True,
            "directory": "~/captures",
            "max_age_days": 3.5,
            "max_total_mb": 50.0,
            "jpeg_quality": 75,
        },
    }
    cfg = load_config(_write_yaml(tmp_path / "config.yaml", raw))

    assert cfg.observability.log_path == abs_log.resolve()
    assert cfg.observability.log_max_bytes == 256
    assert cfg.observability.log_backup_count == 2
    assert cfg.observability.snapshots.enabled is True
    assert cfg.observability.snapshots.directory == (home_dir / "captures").resolve()
    assert cfg.observability.snapshots.max_age_days == 3.5
    assert cfg.observability.snapshots.max_total_mb == 50.0
    assert cfg.observability.snapshots.jpeg_quality == 75


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [
        ("observability", "log_path", ""),
        ("observability", "log_path", "   "),
        ("observability", "log_path", None),
        ("observability", "log_path", True),
        ("observability", "log_max_bytes", 0),
        ("observability", "log_max_bytes", -10),
        ("observability", "log_max_bytes", True),
        ("observability", "log_max_bytes", 128.5),
        ("observability", "log_backup_count", 0),
        ("observability", "log_backup_count", -1),
        ("observability", "log_backup_count", False),
        ("observability", "log_backup_count", 1.5),
        ("snapshots", "directory", ""),
        ("snapshots", "directory", "   "),
        ("snapshots", "directory", None),
        ("snapshots", "directory", False),
        ("snapshots", "max_age_days", 0.0),
        ("snapshots", "max_age_days", -1.0),
        ("snapshots", "max_age_days", float("nan")),
        ("snapshots", "max_age_days", float("inf")),
        ("snapshots", "max_age_days", 1e308),
        ("snapshots", "max_age_days", True),
        ("snapshots", "max_total_mb", 0.0),
        ("snapshots", "max_total_mb", -5.0),
        ("snapshots", "max_total_mb", float("nan")),
        ("snapshots", "max_total_mb", float("inf")),
        ("snapshots", "max_total_mb", 1e308),
        ("snapshots", "max_total_mb", False),
        ("snapshots", "jpeg_quality", 0),
        ("snapshots", "jpeg_quality", 101),
        ("snapshots", "jpeg_quality", True),
        ("snapshots", "jpeg_quality", 85.5),
    ],
)
def test_observability_config_rejects_invalid_values(
    tmp_path: Path, section: str, field: str, bad_value: Any
) -> None:
    raw = _base_raw_config()
    if section == "observability":
        raw["observability"] = {field: bad_value}
    else:
        raw["observability"] = {"snapshots": {field: bad_value}}
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(cfg_file)
    message = format_validation_error(exc_info.value)
    assert field in message


def test_observability_config_forbids_unknown_fields(tmp_path: Path) -> None:
    raw = _base_raw_config()
    raw["observability"] = {"cloud_upload_url": "https://user:secret@example.com"}
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(cfg_file)
    message = format_validation_error(exc_info.value)
    assert "cloud_upload_url" in message
    assert "secret" not in message


def test_redact_urls_in_text_scrubs_credentials_and_preserves_punctuation() -> None:
    text = (
        "Failed on rtsp://admin:s3cr3t@192.168.1.25:554/stream2, "
        "fallback (https://alice:pw99@example.com/hook?token=tok123); "
        "ipv6='rtsp://u6:p6@[::1]:8554/live;sid=mat1#frag99' "
        'bad="rtsps://u7:p7@host/a@b" <rtsp://u8:p8@10.0.0.1/s>; retrying.'
    )
    scrubbed = redact_urls_in_text(text)

    for secret in (
        "s3cr3t",
        "admin",
        "pw99",
        "alice",
        "tok123",
        "p6",
        "mat1",
        "frag99",
        "p7",
        "p8",
    ):
        assert secret not in scrubbed
    assert "rtsp://***:***@192.168.1.25:554/stream2," in scrubbed
    assert "(https://***:***@example.com/hook?token=***);" in scrubbed
    assert "ipv6='rtsp://***:***@[::1]:8554/live;sid=***#***'" in scrubbed
    assert 'bad="rtsps://<redacted>"' in scrubbed
    assert "<rtsp://***:***@10.0.0.1/s>;" in scrubbed
    assert scrubbed.endswith("retrying.")


def test_event_record_redacts_pulse_reason_without_mutating_caller_dict() -> None:
    original_pulse: dict[str, object] = {
        "segments": [{"on_seconds": 3.0, "off_seconds": 3.0}],
        "reason": "Triggered via rtsp://u:pulse_secret@192.168.1.25:554/stream2",
    }
    record = EventRecord(
        timestamp="2026-06-01T09:30:00+00:00",
        event=EventKind.TRIGGER,
        pulse=original_pulse,
    )
    assert "pulse_secret" in str(original_pulse["reason"])
    assert record.pulse is not None
    assert "pulse_secret" not in str(record.pulse["reason"])
    assert "rtsp://***:***@192.168.1.25:554/stream2" in str(record.pulse["reason"])


def test_jsonl_sink_lazy_dir_schema_redaction_and_nan_rejection(tmp_path: Path) -> None:
    log_path = tmp_path / "nested_logs" / "events.jsonl"
    clock = VirtualClock(datetime(2026, 6, 1, 9, 30, 0))
    sink = JsonlEventSink(log_path, max_bytes=4096, backup_count=2, clock=clock)

    assert not log_path.parent.exists()

    sink.emit_error(
        EventKind.STREAM_ERROR,
        "Disconnected from rtsp://camuser:topsecret@192.168.1.25:554/stream2.",
    )
    assert log_path.is_file()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed == {
        "timestamp": "2026-06-01T09:30:00",
        "event": "stream_error",
        "reason": "",
        "bird_detections": [],
        "veto_detections": [],
        "pulse": None,
        "snapshot_path": None,
        "error": "Disconnected from rtsp://***:***@192.168.1.25:554/stream2.",
    }

    bad_record = EventRecord(
        timestamp=clock.now().isoformat(),
        event=EventKind.TRIGGER,
        bird_detections=({"label": "bird", "confidence": float("nan"), "box": {}},),
    )
    with pytest.raises(ValueError, match="Out of range float|NaN|not JSON"):
        sink.emit(bad_record)

    sink.close()
    sink.close()


def test_jsonl_sink_rotates_and_caps_backups_deterministically(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    clock = VirtualClock(datetime(2026, 6, 1, 10, 0, 0))
    sample = EventRecord(
        timestamp=clock.now().isoformat(),
        event=EventKind.HOURLY_CAP_SUPPRESSED,
        reason="seq-00",
    )
    one_line_bytes = len((sample.to_json_line() + "\n").encode("utf-8"))
    # Allow at most 2 records per file before rotating, keeping 2 backups (.1 and .2).
    sink = JsonlEventSink(
        log_path,
        max_bytes=one_line_bytes * 2 + 1,
        backup_count=2,
        clock=clock,
    )

    for index in range(7):
        sink.emit(
            EventRecord(
                timestamp=clock.now().isoformat(),
                event=EventKind.HOURLY_CAP_SUPPRESSED,
                reason=f"seq-{index:02d}",
            )
        )

    backup_1 = tmp_path / "events.jsonl.1"
    backup_2 = tmp_path / "events.jsonl.2"
    backup_3 = tmp_path / "events.jsonl.3"
    assert log_path.is_file()
    assert backup_1.is_file()
    assert backup_2.is_file()
    assert not backup_3.exists()

    def _reasons(path: Path) -> list[str]:
        return [
            json.loads(line)["reason"] for line in path.read_text(encoding="utf-8").splitlines()
        ]

    assert _reasons(backup_2) == ["seq-02", "seq-03"]
    assert _reasons(backup_1) == ["seq-04", "seq-05"]
    assert _reasons(log_path) == ["seq-06"]


def test_jsonl_sink_handles_single_oversized_record_and_concurrent_writes(tmp_path: Path) -> None:
    oversized_log = tmp_path / "tiny.jsonl"
    clock = VirtualClock(datetime(2026, 6, 1, 11, 0, 0))
    tiny_sink = JsonlEventSink(oversized_log, max_bytes=16, backup_count=1, clock=clock)
    tiny_sink.emit(
        EventRecord(
            timestamp=clock.now().isoformat(),
            event=EventKind.ACTUATOR_ERROR,
            error="first-oversized-entry",
        )
    )
    tiny_sink.emit(
        EventRecord(
            timestamp=clock.now().isoformat(),
            event=EventKind.ACTUATOR_ERROR,
            error="second-oversized-entry",
        )
    )
    assert json.loads((tmp_path / "tiny.jsonl.1").read_text(encoding="utf-8").strip())[
        "error"
    ] == "first-oversized-entry"
    assert json.loads(oversized_log.read_text(encoding="utf-8").strip())[
        "error"
    ] == "second-oversized-entry"

    concurrent_log = tmp_path / "concurrent.jsonl"
    sink = JsonlEventSink(concurrent_log, max_bytes=1024, backup_count=20, clock=clock)

    def _worker(worker_id: int) -> None:
        for seq in range(15):
            sink.emit_error(EventKind.STREAM_ERROR, f"w{worker_id}-s{seq}")

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    seen: set[str] = set()
    for candidate in tmp_path.glob("concurrent.jsonl*"):
        for line in candidate.read_text(encoding="utf-8").splitlines():
            seen.add(json.loads(line)["error"])
    assert len(seen) == 60


@pytest.mark.parametrize(
    ("max_bytes", "backup_count"),
    [(0, 1), (-1, 1), (True, 1), (100, 0), (100, -1), (100, False)],
)
def test_jsonl_sink_rejects_invalid_rotation_params(
    tmp_path: Path, max_bytes: Any, backup_count: Any
) -> None:
    with pytest.raises(ValueError):
        JsonlEventSink(
            tmp_path / "events.jsonl",
            max_bytes=max_bytes,
            backup_count=backup_count,
        )


def _test_zone() -> Polygon:
    return Polygon(
        vertices=(Point(20.0, 20.0), Point(120.0, 20.0), Point(120.0, 100.0), Point(20.0, 100.0))
    )


def _textured_frame(clock: VirtualClock, seq: int = 0) -> Frame:
    rng = np.random.default_rng(42 + seq)
    image = rng.integers(0, 60, size=(120, 160, 3), dtype=np.uint8)
    return Frame(image=image, timestamp=clock.now(), monotonic_time=clock.monotonic(), sequence=seq)


def test_snapshot_store_disabled_by_default_creates_no_files_or_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap_dir = tmp_path / "never_created"
    clock = VirtualClock(datetime(2026, 6, 1, 12, 0, 0))
    store = SnapshotStore(SnapshotConfig(directory=snap_dir), _test_zone(), clock)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("annotate_frame must not run when snapshots are disabled")

    monkeypatch.setattr("anti_bird.observability.annotate_frame", _boom)

    saved = store.save_annotated(
        _textured_frame(clock),
        EventKind.TRIGGER,
        (Detection("bird", 0.91, BoundingBox(40.0, 40.0, 80.0, 80.0)),),
    )

    assert saved is None
    assert not snap_dir.exists()


def test_snapshot_store_saves_annotated_jpeg_and_respects_quality(tmp_path: Path) -> None:
    clock = VirtualClock(datetime(2026, 6, 1, 12, 0, 0))
    zone = _test_zone()
    frame = Frame(
        image=np.zeros((120, 160, 3), dtype=np.uint8),
        timestamp=clock.now(),
        monotonic_time=clock.monotonic(),
        sequence=0,
    )
    detections = (Detection("bird", 0.93, BoundingBox(40.0, 40.0, 80.0, 80.0)),)

    dir_high = tmp_path / "high"
    store_high = SnapshotStore(
        SnapshotConfig(enabled=True, directory=dir_high, jpeg_quality=95),
        zone,
        clock,
    )
    path_high = store_high.save_annotated(frame, EventKind.TRIGGER, detections)
    assert path_high is not None
    assert path_high.is_file()
    assert path_high.suffix == ".jpg"
    assert "trigger_000001.jpg" in path_high.name
    decoded = cv2.imread(str(path_high))
    assert decoded is not None
    assert decoded.shape == (120, 160, 3)
    # Protected Zone border (y=20, x=70) and detection box border (y=40, x=60) are drawn.
    assert np.any(decoded[20, 70] != 0)
    assert np.any(decoded[40, 60] != 0)

    noisy = _textured_frame(clock)
    high_noisy = store_high.save_annotated(noisy, EventKind.SAFETY_VETO, detections)
    store_low = SnapshotStore(
        SnapshotConfig(enabled=True, directory=tmp_path / "low", jpeg_quality=10),
        zone,
        clock,
    )
    low_noisy = store_low.save_annotated(noisy, EventKind.SAFETY_VETO, detections)
    assert high_noisy is not None and low_noisy is not None
    assert high_noisy.stat().st_size > low_noisy.stat().st_size


def test_snapshot_store_prunes_by_age_boundary_and_ignores_non_managed_entries(
    tmp_path: Path,
) -> None:
    snap_dir = tmp_path / "snaps"
    start = datetime(2026, 6, 1, 8, 0, 0)
    clock = VirtualClock(start)
    store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_age_days=7.0, max_total_mb=10.0),
        _test_zone(),
        clock,
    )
    bird = (Detection("bird", 0.9, BoundingBox(30.0, 30.0, 70.0, 70.0)),)

    expired = store.save_annotated(_textured_frame(clock, 0), EventKind.TRIGGER, bird)
    assert expired is not None

    clock.advance(1.0)
    exact_boundary = store.save_annotated(_textured_frame(clock, 1), EventKind.TRIGGER, bird)
    assert exact_boundary is not None

    # Create non-managed entries that must never be deleted by pruning.
    note_file = snap_dir / "keep.txt"
    note_file.write_text("do not delete", encoding="utf-8")
    nested_dir = snap_dir / "subdir"
    nested_dir.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    symlink_jpg = snap_dir / "link.jpg"
    os.symlink(outside, symlink_jpg)
    # Age the symlink and note way past retention.
    ancient_ts = (start - timedelta(days=30)).timestamp()
    os.utime(note_file, (ancient_ts, ancient_ts))
    os.utime(symlink_jpg, (ancient_ts, ancient_ts), follow_symlinks=False)

    # Advance so `expired` is 7d + 1s old and `exact_boundary` is exactly 7d old.
    clock.advance(7 * 86400.0)
    fresh = store.save_annotated(_textured_frame(clock, 2), EventKind.TRIGGER, bird)
    assert fresh is not None

    assert not expired.exists()
    assert exact_boundary.exists()
    assert fresh.exists()
    assert note_file.exists()
    assert nested_dir.is_dir()
    assert symlink_jpg.is_symlink()
    assert outside.exists()


def test_snapshot_store_prunes_oldest_first_by_size_and_rejects_oversized_single_jpeg(
    tmp_path: Path,
) -> None:
    snap_dir = tmp_path / "budget"
    clock = VirtualClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC))
    probe_store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_total_mb=10.0),
        _test_zone(),
        clock,
    )
    bird = (Detection("bird", 0.85, BoundingBox(30.0, 30.0, 70.0, 70.0)),)
    oldest = probe_store.save_annotated(_textured_frame(clock, 0), EventKind.TRIGGER, bird)
    assert oldest is not None
    single_size = oldest.stat().st_size

    # Budget holds strictly 2 snapshots of this size.
    budget_mb = (single_size * 2 + 512) / (1024.0 * 1024.0)
    store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_age_days=30.0, max_total_mb=budget_mb),
        _test_zone(),
        clock,
    )
    clock.advance(1.0)
    middle = store.save_annotated(_textured_frame(clock, 1), EventKind.TRIGGER, bird)
    assert middle is not None and middle != oldest
    assert oldest.exists() and middle.exists()

    # Third snapshot triggers oldest-first eviction: `oldest` is removed, `middle` + `newest` stay.
    clock.advance(1.0)
    newest = store.save_annotated(_textured_frame(clock, 2), EventKind.TRIGGER, bird)
    assert newest is not None and newest.exists()
    assert not oldest.exists()
    assert middle.exists()
    managed = list(snap_dir.glob("*.jpg"))
    total_bytes = sum(p.stat().st_size for p in managed)
    assert total_bytes <= budget_mb * 1024.0 * 1024.0
    assert set(managed) == {middle, newest}

    # Same frozen timestamp on a fresh SnapshotStore instance creates a distinct filename.
    restart_store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_age_days=30.0, max_total_mb=10.0),
        _test_zone(),
        clock,
    )
    duplicate_ts = restart_store.save_annotated(_textured_frame(clock, 3), EventKind.TRIGGER, bird)
    assert duplicate_ts is not None
    assert duplicate_ts != newest
    assert newest.exists() and duplicate_ts.exists()

    # Tiny budget smaller than a single encoded JPEG returns None and leaves no dangling path.
    tiny_store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_age_days=30.0, max_total_mb=0.0001),
        _test_zone(),
        clock,
    )
    oversized = tiny_store.save_annotated(_textured_frame(clock, 4), EventKind.TRIGGER, bird)
    assert oversized is None
    assert list(snap_dir.glob("*.jpg")) == []


def test_snapshot_store_keeps_protected_file_even_when_peer_has_future_mtime(
    tmp_path: Path,
) -> None:
    snap_dir = tmp_path / "future_peer"
    clock = VirtualClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC))
    probe = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_total_mb=10.0),
        _test_zone(),
        clock,
    )
    bird = (Detection("bird", 0.9, BoundingBox(30.0, 30.0, 70.0, 70.0)),)
    seed = probe.save_annotated(_textured_frame(clock, 0), EventKind.TRIGGER, bird)
    assert seed is not None
    seed_size = seed.stat().st_size
    future_ts = (clock.now() + timedelta(days=5)).timestamp()
    os.utime(seed, (future_ts, future_ts))

    # Budget fits only 1 snapshot; newly written file must survive despite peer's future mtime.
    budget_mb = (seed_size + 512) / (1024.0 * 1024.0)
    store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_age_days=30.0, max_total_mb=budget_mb),
        _test_zone(),
        clock,
    )
    fresh = store.save_annotated(_textured_frame(clock, 1), EventKind.TRIGGER, bird)
    assert fresh is not None and fresh.exists()
    assert not seed.exists()


def test_snapshot_store_interprets_naive_datetime_as_local_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset not available on this platform")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        naive_local = datetime(2026, 6, 1, 12, 0, 0)  # 19:00 UTC (PDT = UTC-7)
        expected_ts = naive_local.timestamp()
        clock = VirtualClock(naive_local)
        store = SnapshotStore(
            SnapshotConfig(enabled=True, directory=tmp_path / "tz_snaps", max_total_mb=10.0),
            _test_zone(),
            clock,
        )
        saved = store.save_annotated(
            _textured_frame(clock, 0),
            EventKind.TRIGGER,
            (Detection("bird", 0.9, BoundingBox(30.0, 30.0, 70.0, 70.0)),),
        )
        assert saved is not None
        assert saved.name.startswith("20260601T190000_000000Z_")
        assert saved.stat().st_mtime == pytest.approx(expected_ts, abs=1e-3)
    finally:
        monkeypatch.undo()
        time.tzset()


def _pipeline_config(
    tmp_path: Path,
    *,
    snapshots_enabled: bool,
    max_activations_per_hour: int = 1,
) -> AppConfig:
    raw = _base_raw_config()
    raw["protected_zone"] = {
        "vertices": [
            {"x": 20, "y": 20},
            {"x": 120, "y": 20},
            {"x": 120, "y": 100},
            {"x": 20, "y": 100},
        ]
    }
    raw["motion_gate"] = {"enabled": False}
    raw["max_activations_per_hour"] = max_activations_per_hour
    raw["observability"] = {
        "log_path": str(tmp_path / "logs" / "events.jsonl"),
        "snapshots": {
            "enabled": snapshots_enabled,
            "directory": str(tmp_path / "snapshots"),
        },
    }
    return AppConfig.model_validate(raw)


def _read_jsonl(log_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]


def test_pipeline_emits_jsonl_and_saves_snapshots_only_on_trigger_and_veto(
    tmp_path: Path,
) -> None:
    cfg = _pipeline_config(tmp_path, snapshots_enabled=True, max_activations_per_hour=1)
    start = datetime(2026, 6, 1, 10, 0, 0)
    clock = VirtualClock(start)
    steps = [
        (start, 0.0),
        (start + timedelta(seconds=1), 1.0),
        (start + timedelta(seconds=2), 2.0),
        (start + timedelta(seconds=3), 3.0),
        (start + timedelta(seconds=65), 65.0),
        (start + timedelta(seconds=66), 66.0),
    ]
    images = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in steps]
    source = FakeFrameSource(clock, steps, images=images)
    bird_in_zone = Detection("bird", 0.92, BoundingBox(40.0, 40.0, 80.0, 80.0))
    person_outside = Detection("person", 0.88, BoundingBox(130.0, 20.0, 155.0, 90.0))
    detector = ScriptedDetector(
        {
            0: (),
            1: (bird_in_zone,),
            2: (bird_in_zone, person_outside),
            3: (bird_in_zone,),
            4: (bird_in_zone,),
            5: (bird_in_zone,),
        }
    )
    actuator = DryRunActuator()
    event_sink = JsonlEventSink(
        cfg.observability.log_path,
        max_bytes=cfg.observability.log_max_bytes,
        backup_count=cfg.observability.log_backup_count,
        clock=clock,
    )
    snapshot_store = SnapshotStore(
        cfg.observability.snapshots,
        cfg.protected_zone.to_polygon(),
        clock,
    )

    summary = DetectionPipeline(
        config=cfg,
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        event_sink=event_sink,
        snapshot_store=snapshot_store,
    ).run()

    assert summary.pulses_fired == 1
    assert summary.decision_counts[DecisionKind.SAFETY_VETO] == 1
    assert summary.decision_counts[DecisionKind.HOURLY_CAP_REACHED] == 1

    records = _read_jsonl(cfg.observability.log_path)
    assert [r["event"] for r in records] == [
        "safety_veto",
        "trigger",
        "hourly_cap_suppressed",
    ]

    veto_rec, trigger_rec, cap_rec = records
    assert len(veto_rec["bird_detections"]) == 1
    assert veto_rec["veto_detections"][0]["label"] == "person"
    assert veto_rec["snapshot_path"] is not None
    veto_img = cv2.imread(veto_rec["snapshot_path"])
    assert veto_img is not None
    # Both bird box (y=40, x=60) and full-frame person box (y=20, x=142) plus zone are drawn.
    assert np.any(veto_img[40, 60] != 0)
    assert np.any(veto_img[20, 142] != 0)

    assert trigger_rec["pulse"] is not None
    assert len(trigger_rec["pulse"]["segments"]) == 1
    assert trigger_rec["snapshot_path"] is not None
    assert Path(trigger_rec["snapshot_path"]).is_file()

    assert cap_rec["snapshot_path"] is None
    assert len(list(cfg.observability.snapshots.directory.glob("*.jpg"))) == 2


def test_pipeline_keeps_ram_only_when_snapshots_disabled(tmp_path: Path) -> None:
    cfg = _pipeline_config(tmp_path, snapshots_enabled=False, max_activations_per_hour=2)
    start = datetime(2026, 6, 1, 10, 0, 0)
    clock = VirtualClock(start)
    steps = [(start, 0.0), (start + timedelta(seconds=1), 1.0)]
    bird = Detection("bird", 0.9, BoundingBox(40.0, 40.0, 80.0, 80.0))
    source = FakeFrameSource(clock, steps)
    detector = ScriptedDetector({0: (bird,), 1: (bird,)})
    event_sink = JsonlEventSink(cfg.observability.log_path, clock=clock)
    snapshot_store = SnapshotStore(
        cfg.observability.snapshots,
        cfg.protected_zone.to_polygon(),
        clock,
    )

    summary = DetectionPipeline(
        config=cfg,
        frame_source=source,
        detector=detector,
        actuator=DryRunActuator(),
        clock=clock,
        event_sink=event_sink,
        snapshot_store=snapshot_store,
    ).run()

    assert summary.pulses_fired == 1
    records = _read_jsonl(cfg.observability.log_path)
    assert [r["event"] for r in records] == ["trigger"]
    assert records[0]["snapshot_path"] is None
    assert not cfg.observability.snapshots.directory.exists()


@pytest.mark.parametrize("fail_phase", ["startup_safe_off", "fire", "shutdown_off"])
def test_pipeline_logs_sanitized_actuator_error_and_preserves_shutdown(
    tmp_path: Path, fail_phase: str
) -> None:
    cfg = _pipeline_config(tmp_path, snapshots_enabled=False, max_activations_per_hour=2)
    start = datetime(2026, 6, 1, 10, 0, 0)
    clock = VirtualClock(start)
    source = FakeFrameSource(clock, [(start, 0.0), (start + timedelta(seconds=1), 1.0)])
    bird = Detection("bird", 0.9, BoundingBox(40.0, 40.0, 80.0, 80.0))
    detector = ScriptedDetector({0: (bird,), 1: (bird,)})
    secret_payload = "TOP_SECRET_PASSWORD_XYZ"
    shutdowns: list[bool] = []

    class _FailingActuator:
        def startup_safe_off(self) -> None:
            if fail_phase == "startup_safe_off":
                raise RuntimeError(f"boom {secret_payload}")

        def fire(self, _pulse: DeterrencePulse) -> None:
            if fail_phase == "fire":
                raise RuntimeError(f"boom {secret_payload}")

        def shutdown_off(self) -> None:
            shutdowns.append(True)
            if fail_phase == "shutdown_off":
                raise RuntimeError(f"boom {secret_payload}")

    event_sink = JsonlEventSink(cfg.observability.log_path, clock=clock)

    with pytest.raises(RuntimeError, match="boom"):
        DetectionPipeline(
            config=cfg,
            frame_source=source,
            detector=detector,
            actuator=_FailingActuator(),
            clock=clock,
            event_sink=event_sink,
        ).run()

    assert source.closed is True
    assert shutdowns == [True]
    raw_log = cfg.observability.log_path.read_text(encoding="utf-8")
    assert secret_payload not in raw_log
    records = _read_jsonl(cfg.observability.log_path)
    error_records = [r for r in records if r["event"] == "actuator_error"]
    assert len(error_records) == 1
    assert fail_phase in error_records[0]["error"]
    assert "RuntimeError" in error_records[0]["error"]


@pytest.mark.parametrize("fail_phase", ["startup_safe_off", "fire", "shutdown_off"])
def test_pipeline_failing_event_sink_never_masks_actuator_error_or_skips_shutdown(
    tmp_path: Path, fail_phase: str
) -> None:
    cfg = _pipeline_config(tmp_path, snapshots_enabled=False, max_activations_per_hour=2)
    start = datetime(2026, 6, 1, 10, 0, 0)
    clock = VirtualClock(start)
    source = FakeFrameSource(clock, [(start, 0.0), (start + timedelta(seconds=1), 1.0)])
    bird = Detection("bird", 0.9, BoundingBox(40.0, 40.0, 80.0, 80.0))
    shutdowns: list[bool] = []
    emitted_kinds: list[EventKind] = []

    class _ExplodingActuator:
        def startup_safe_off(self) -> None:
            if fail_phase == "startup_safe_off":
                raise RuntimeError("primary actuator failure")

        def fire(self, _pulse: DeterrencePulse) -> None:
            if fail_phase == "fire":
                raise RuntimeError("primary actuator failure")

        def shutdown_off(self) -> None:
            shutdowns.append(True)
            if fail_phase == "shutdown_off":
                raise RuntimeError("primary actuator failure")

    class _BrokenErrorSink:
        def emit(self, record: EventRecord) -> None:
            emitted_kinds.append(record.event)
            if record.event is EventKind.ACTUATOR_ERROR:
                raise OSError("disk full")

        def close(self) -> None:
            return None

    with pytest.raises(RuntimeError, match="primary actuator failure"):
        DetectionPipeline(
            config=cfg,
            frame_source=source,
            detector=ScriptedDetector({0: (bird,), 1: (bird,)}),
            actuator=_ExplodingActuator(),
            clock=clock,
            event_sink=_BrokenErrorSink(),
        ).run()

    assert source.closed is True
    assert shutdowns == [True]
    assert EventKind.ACTUATOR_ERROR in emitted_kinds


@pytest.mark.parametrize(
    "snap_exc",
    [
        OSError("disk full secret-path"),
        RuntimeError("encode boom"),
        ValueError("invalid frame dtype"),
    ],
)
def test_pipeline_snapshot_failure_logs_error_and_continues_fire(
    tmp_path: Path, snap_exc: Exception
) -> None:
    cfg = _pipeline_config(tmp_path, snapshots_enabled=True, max_activations_per_hour=2)
    start = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    clock = VirtualClock(start)
    source = FakeFrameSource(clock, [(start, 0.0), (start + timedelta(seconds=1), 1.0)])
    bird = Detection("bird", 0.9, BoundingBox(40.0, 40.0, 80.0, 80.0))
    detector = ScriptedDetector({0: (bird,), 1: (bird,)})
    actuator = DryRunActuator()
    event_sink = JsonlEventSink(cfg.observability.log_path, clock=clock)

    class _FailingSnapshotStore(SnapshotStore):
        def save_annotated(
            self,
            frame: Frame,
            event: EventKind,
            detections: Any,
            *,
            zone: Any = None,
        ) -> Path | None:
            del frame, event, detections, zone
            raise snap_exc

    broken_store = _FailingSnapshotStore(
        cfg.observability.snapshots,
        cfg.protected_zone.to_polygon(),
        clock,
    )

    summary = DetectionPipeline(
        config=cfg,
        frame_source=source,
        detector=detector,
        actuator=actuator,
        clock=clock,
        event_sink=event_sink,
        snapshot_store=broken_store,
    ).run()

    assert summary.pulses_fired == 1
    assert len(actuator.recorded_pulses) == 1
    records = _read_jsonl(cfg.observability.log_path)
    assert [r["event"] for r in records] == ["trigger"]
    assert records[0]["snapshot_path"] is None
    assert records[0]["error"] == f"Snapshot write failed ({type(snap_exc).__name__})."
    assert "secret-path" not in records[0]["error"]


def test_pipeline_snapshot_cv2_error_wrapped_and_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _pipeline_config(tmp_path, snapshots_enabled=True, max_activations_per_hour=2)
    start = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    clock = VirtualClock(start)
    source = FakeFrameSource(clock, [(start, 0.0), (start + timedelta(seconds=1), 1.0)])
    bird = Detection("bird", 0.9, BoundingBox(40.0, 40.0, 80.0, 80.0))
    actuator = DryRunActuator()
    event_sink = JsonlEventSink(cfg.observability.log_path, clock=clock)
    store = SnapshotStore(cfg.observability.snapshots, cfg.protected_zone.to_polygon(), clock)

    def _boom_encode(*_args: Any, **_kwargs: Any) -> Any:
        raise cv2.error("raw opencv failure")

    monkeypatch.setattr("anti_bird.observability.cv2.imencode", _boom_encode)

    summary = DetectionPipeline(
        config=cfg,
        frame_source=source,
        detector=ScriptedDetector({0: (bird,), 1: (bird,)}),
        actuator=actuator,
        clock=clock,
        event_sink=event_sink,
        snapshot_store=store,
    ).run()

    assert summary.pulses_fired == 1
    assert len(actuator.recorded_pulses) == 1
    records = _read_jsonl(cfg.observability.log_path)
    assert [r["event"] for r in records] == ["trigger"]
    assert records[0]["snapshot_path"] is None
    assert records[0]["error"] == "Snapshot write failed (RuntimeError)."


def test_snapshot_store_skips_dangling_symlink_and_emits_tz_aware_fallback_and_handles_broken_pipe(
    tmp_path: Path,
) -> None:
    from anti_bird.cli import _make_stream_error_handler

    snap_dir = tmp_path / "dangling"
    snap_dir.mkdir()
    clock = VirtualClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC))
    dangling = snap_dir / "20260601T120000_000000Z_trigger_000001.jpg"
    os.symlink(tmp_path / "nonexistent_target.jpg", dangling)
    store = SnapshotStore(
        SnapshotConfig(enabled=True, directory=snap_dir, max_total_mb=10.0),
        _test_zone(),
        clock,
    )
    saved = store.save_annotated(
        _textured_frame(clock, 0),
        EventKind.TRIGGER,
        (Detection("bird", 0.9, BoundingBox(30.0, 30.0, 70.0, 70.0)),),
    )
    assert saved is not None and saved != dangling
    assert dangling.is_symlink()

    log_path = tmp_path / "pipe.jsonl"
    sink = JsonlEventSink(log_path, max_bytes=4096, backup_count=1)
    sink.emit_error(EventKind.STREAM_ERROR, "fallback ts check")

    def _broken_stderr(_msg: str) -> None:
        raise BrokenPipeError("stderr closed")

    handler = _make_stream_error_handler(_broken_stderr, sink)
    handler("stream dropped on rtsp://u:sec@192.168.1.25:554/stream2")
    records = _read_jsonl(log_path)
    assert len(records) == 2
    assert datetime.fromisoformat(records[0]["timestamp"]).tzinfo is not None
    assert "rtsp://***:***@192.168.1.25:554/stream2" in records[1]["error"]


def test_cli_replay_wires_event_log_and_opt_in_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame_a = tmp_path / "a.png"
    frame_b = tmp_path / "b.png"
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    assert cv2.imwrite(str(frame_a), image)
    assert cv2.imwrite(str(frame_b), image)

    raw = _base_raw_config()
    raw["motion_gate"] = {"enabled": False}
    raw["observability"] = {
        "log_path": "audit/events.jsonl",
        "snapshots": {"enabled": True, "directory": "snaps"},
    }
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)
    bird = Detection("bird", 0.94, BoundingBox(40.0, 40.0, 80.0, 80.0))
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird,), 1: (bird,)}),
    )

    result = CliRunner().invoke(app, ["replay", str(tmp_path), "--config", str(cfg_file)])

    assert result.exit_code == 0, result.output
    log_path = (tmp_path / "audit" / "events.jsonl").resolve()
    snap_dir = (tmp_path / "snaps").resolve()
    assert f"Event log: {log_path}" in result.output
    assert f"Snapshots: enabled ({snap_dir})" in result.output
    records = _read_jsonl(log_path)
    assert [r["event"] for r in records] == ["trigger"]
    snap_path = records[0]["snapshot_path"]
    assert snap_path is not None and Path(snap_path).is_file()
    assert Path(snap_path).parent == snap_dir


def test_cli_run_logs_stream_errors_and_actuator_errors_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "camuser")
    monkeypatch.setenv("RTSP_PASSWORD", "rtsp-ultra-secret")
    monkeypatch.setenv("TAPO_USERNAME", "tapouser")
    monkeypatch.setenv("TAPO_PASSWORD", "tapo-ultra-secret")
    raw = _base_raw_config()
    raw["motion_gate"] = {"enabled": False}
    raw["camera"] = {"host": "192.168.1.25"}
    raw["actuator"] = {"tapo_host": "192.168.1.55"}
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)
    log_path = (tmp_path / "logs" / "events.jsonl").resolve()
    snap_dir = (tmp_path / "snapshots").resolve()

    class _ErroringSource:
        def __init__(self, on_error: StreamErrorCallback, *, raise_exc: Exception | None) -> None:
            self._on_error = on_error
            self._raise_exc = raise_exc

        def frames(self) -> Any:
            self._on_error(
                "RTSP retry on rtsp://camuser:rtsp-ultra-secret@192.168.1.25:554/stream2"
            )
            if self._raise_exc is not None:
                raise self._raise_exc
            now = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
            img = np.zeros((120, 160, 3), dtype=np.uint8)
            yield Frame(image=img, timestamp=now, monotonic_time=0.0, sequence=0)
            yield Frame(image=img, timestamp=now, monotonic_time=1.0, sequence=1)

        def close(self) -> None:
            return None

    bird = Detection("bird", 0.9, BoundingBox(40.0, 40.0, 80.0, 80.0))
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird,), 1: (bird,)}),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        lambda _cfg, _ep, _clk, _stop, on_err: _ErroringSource(
            on_err,
            raise_exc=RtspStreamError(
                "stream timed out at rtsp://camuser:rtsp-ultra-secret@192.168.1.25:554/stream2"
            ),
        ),
    )

    stream_fail = CliRunner().invoke(app, ["run", "--config", str(cfg_file), "--dry-run"])
    assert stream_fail.exit_code == 1
    assert f"Event log: {log_path}" in stream_fail.output
    assert "Snapshots: disabled (RAM-only)" in stream_fail.output
    assert "rtsp-ultra-secret" not in stream_fail.output
    assert "camuser" not in stream_fail.output
    assert not snap_dir.exists()
    raw_log = log_path.read_text(encoding="utf-8")
    assert "rtsp-ultra-secret" not in raw_log
    assert "camuser" not in raw_log
    stream_records = _read_jsonl(log_path)
    assert [r["event"] for r in stream_records] == ["stream_error", "stream_error"]
    assert "rtsp://***:***@192.168.1.25:554/stream2" in stream_records[0]["error"]
    assert "stream timed out at rtsp://***:***@192.168.1.25:554/stream2" in (
        stream_records[1]["error"]
    )
    # _SystemClock emits timezone-aware ISO-8601 timestamps.
    assert datetime.fromisoformat(stream_records[0]["timestamp"]).tzinfo is not None

    # Local pipeline OSError must NOT be mislabeled as stream_error, and URLs are redacted.
    log_path.unlink()
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        lambda _cfg, _ep, _clk, _stop, on_err: _ErroringSource(
            on_err,
            raise_exc=OSError(
                "local disk error near rtsp://camuser:rtsp-ultra-secret@192.168.1.25:554/stream2"
            ),
        ),
    )
    local_os_fail = CliRunner().invoke(app, ["run", "--config", str(cfg_file), "--dry-run"])
    assert local_os_fail.exit_code == 1
    assert "rtsp-ultra-secret" not in local_os_fail.output
    local_records = _read_jsonl(log_path)
    assert [r["event"] for r in local_records] == ["stream_error"]

    # Fresh log path for unconfirmed SignalInterruptedError -> actuator_error.
    log_path.unlink()

    class _UnconfirmedActuator:
        def startup_safe_off(self) -> None:
            return None

        def fire(self, _pulse: DeterrencePulse) -> None:
            raise SignalInterruptedError(signal.SIGINT, off_confirmed=False)

        def shutdown_off(self) -> None:
            return None

    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        lambda _cfg, _ep, _clk, _stop, on_err: _ErroringSource(on_err, raise_exc=None),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        lambda _cfg, _creds: _UnconfirmedActuator(),
    )
    sig_fail = CliRunner().invoke(app, ["run", "--config", str(cfg_file)])
    assert sig_fail.exit_code == 128 + signal.SIGINT
    sig_records = _read_jsonl(log_path)
    assert [r["event"] for r in sig_records] == ["stream_error", "trigger", "actuator_error"]
    assert "could not confirm OFF" in sig_records[2]["error"]

    # Pre-pipeline build failure with failing shutdown_off() also records actuator_error.
    log_path.unlink()

    class _FailingShutdownActuator:
        def startup_safe_off(self) -> None:
            return None

        def fire(self, _pulse: DeterrencePulse) -> None:
            return None

        def shutdown_off(self) -> None:
            raise ActuatorConnectionError("shutdown failed safely")

    def _boom_pipeline(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("pipeline init failed")

    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        lambda _cfg, _creds: _FailingShutdownActuator(),
    )
    monkeypatch.setattr("anti_bird.cli.DetectionPipeline", _boom_pipeline)
    pre_fail = CliRunner().invoke(app, ["run", "--config", str(cfg_file)])
    assert pre_fail.exit_code == 1
    pre_records = _read_jsonl(log_path)
    assert any(
        r["event"] == "actuator_error" and "shutdown failed safely" in (r["error"] or "")
        for r in pre_records
    )


def test_cli_snapshot_logs_stream_error_and_stays_clean_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "snap-pw-secret")
    raw = _base_raw_config()
    raw["camera"] = {"host": "192.168.1.25"}
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)
    log_path = (tmp_path / "logs" / "events.jsonl").resolve()
    out_path = tmp_path / "snap.png"

    class _OneShotSource:
        def __init__(
            self,
            on_error: StreamErrorCallback,
            emit_err: bool,
            raise_exc: Exception | None = None,
        ) -> None:
            self._on_error = on_error
            self._emit_err = emit_err
            self._raise_exc = raise_exc

        def read_one(self, timeout_seconds: float = 10.0) -> Frame:
            del timeout_seconds
            if self._emit_err:
                self._on_error("Retry rtsp://u:snap-pw-secret@192.168.1.25:554/stream2")
            if self._raise_exc is not None:
                raise self._raise_exc
            return Frame(
                image=np.zeros((64, 64, 3), dtype=np.uint8),
                timestamp=datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC),
                monotonic_time=0.0,
                sequence=0,
            )

        def close(self) -> None:
            return None

    def _clean_builder(
        _cfg: AppConfig,
        _ep: RtspEndpoint,
        _clk: Clock,
        _stop: threading.Event,
        on_err: StreamErrorCallback,
    ) -> Any:
        return _OneShotSource(on_err, emit_err=False)

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _clean_builder)
    clean = CliRunner().invoke(
        app, ["snapshot", "--config", str(cfg_file), "--output", str(out_path)]
    )
    assert clean.exit_code == 0, clean.output
    assert not log_path.exists()

    def _err_builder(
        _cfg: AppConfig,
        _ep: RtspEndpoint,
        _clk: Clock,
        _stop: threading.Event,
        on_err: StreamErrorCallback,
    ) -> Any:
        return _OneShotSource(on_err, emit_err=True)

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _err_builder)
    noisy = CliRunner().invoke(
        app, ["snapshot", "--config", str(cfg_file), "--output", str(out_path)]
    )
    assert noisy.exit_code == 0, noisy.output
    assert "snap-pw-secret" not in noisy.output
    raw_log = log_path.read_text(encoding="utf-8")
    assert "snap-pw-secret" not in raw_log
    records = _read_jsonl(log_path)
    assert [r["event"] for r in records] == ["stream_error"]
    assert "rtsp://***:***@192.168.1.25:554/stream2" in records[0]["error"]

    # read_one() raising RtspStreamError logs redacted stream_error and redacts stderr.
    log_path.unlink()

    def _raise_builder(
        _cfg: AppConfig,
        _ep: RtspEndpoint,
        _clk: Clock,
        _stop: threading.Event,
        on_err: StreamErrorCallback,
    ) -> Any:
        return _OneShotSource(
            on_err,
            emit_err=False,
            raise_exc=RtspStreamError(
                "timeout reading rtsp://u:snap-pw-secret@192.168.1.25:554/stream2"
            ),
        )

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _raise_builder)
    raised = CliRunner().invoke(
        app, ["snapshot", "--config", str(cfg_file), "--output", str(out_path)]
    )
    assert raised.exit_code == 1
    assert "snap-pw-secret" not in raised.output
    assert "rtsp://***:***@192.168.1.25:554/stream2" in raised.output
    raised_records = _read_jsonl(log_path)
    assert [r["event"] for r in raised_records] == ["stream_error"]
    assert "snap-pw-secret" not in raised_records[0]["error"]
    assert "rtsp://***:***@192.168.1.25:554/stream2" in raised_records[0]["error"]
