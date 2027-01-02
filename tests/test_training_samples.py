"""Tests for TrainingSampleStore capture, retention, curation, and safety validation."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

import anti_bird.training_samples as ts_module
from anti_bird.config import DetectorConfig, TrainingSampleConfig
from anti_bird.domain import BoundingBox, Detection, Frame
from anti_bird.training_samples import (
    CurationStatus,
    InvalidSampleIdError,
    SampleCategory,
    TrainingSampleStore,
)
from tests.fakes import VirtualClock

_START_WALL = datetime(2026, 6, 1, 9, 30, 0, tzinfo=UTC)


def _patterned_bgr(width: int = 160, height: int = 120) -> NDArray[np.uint8]:
    """Build a smooth gradient BGR image with zero pure-green/yellow overlay colors."""
    xs = np.linspace(20, 140, width, dtype=np.uint8)
    ys = np.linspace(30, 110, height, dtype=np.uint8)
    blue = np.broadcast_to(xs[None, :], (height, width)).copy()
    green = np.broadcast_to(ys[:, None], (height, width)).copy()
    red = np.full((height, width), 90, dtype=np.uint8)
    return np.stack([blue, green, red], axis=2)


def _make_frame(
    clock: VirtualClock,
    image: NDArray[np.uint8] | None = None,
    sequence: int = 0,
) -> Frame:
    return Frame(
        image=image if image is not None else _patterned_bgr(),
        timestamp=clock.now(),
        monotonic_time=clock.monotonic(),
        sequence=sequence,
    )


def _detector_config(
    *,
    model_path: Path | None = Path("/opt/models/yolov11n.onnx"),
    bird_class_ids: dict[int, str] | None = None,
    veto_class_ids: dict[int, str] | None = None,
) -> DetectorConfig:
    return DetectorConfig(
        model_path=model_path,
        input_size=640,
        confidence_threshold=0.3,
        bird_class_ids=bird_class_ids if bird_class_ids is not None else {14: "bird"},
        veto_class_ids=(
            veto_class_ids
            if veto_class_ids is not None
            else {0: "person", 15: "cat", 16: "dog"}
        ),
    )


def test_store_disabled_by_default_creates_no_directory_or_files(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.85, box=BoundingBox(10.0, 20.0, 50.0, 60.0))

    result = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])

    assert result is None
    assert not target.exists()


def test_save_sample_writes_clean_jpeg_yolo_labels_and_metadata(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target, jpeg_quality=95),
        detector_config=_detector_config(),
        clock=clock,
    )
    clean_img = _patterned_bgr(width=200, height=100)
    original_copy = clean_img.copy()
    frame = _make_frame(clock, image=clean_img)
    detections = [
        Detection(label="bird", confidence=0.82, box=BoundingBox(20.0, 10.0, 60.0, 50.0)),
        # Extends past right/bottom edges -> clamped to [180, 80, 200, 100]
        Detection(label="person", confidence=0.91, box=BoundingBox(180.0, 80.0, 250.0, 140.0)),
        # Degenerate after clamping completely outside right edge -> omitted from YOLO .txt
        Detection(label="cat", confidence=0.70, box=BoundingBox(220.0, 10.0, 260.0, 50.0)),
    ]

    record = store.save_sample(frame, SampleCategory.SAFETY_VETO, detections)

    assert record is not None
    assert np.array_equal(frame.image, original_copy)
    jpg_path = target / record.image_filename
    txt_path = target / record.label_filename
    json_path = target / record.metadata_filename
    assert jpg_path.is_file()
    assert txt_path.is_file()
    assert json_path.is_file()

    decoded = cv2.imread(str(jpg_path))
    assert decoded is not None
    assert decoded.shape == clean_img.shape
    diff = np.abs(decoded.astype(np.float32) - clean_img.astype(np.float32))
    assert float(np.mean(diff)) < 2.0
    # Ensure no bright green detection box overlay (0, 255, 0) was drawn onto pixels.
    green_mask = (decoded[:, :, 1] > 220) & (decoded[:, :, 0] < 40) & (decoded[:, :, 2] < 40)
    assert int(np.sum(green_mask)) == 0

    # bird: x1=20,y1=10,x2=60,y2=50 on 200x100 -> cx=0.2, cy=0.3, w=0.2, h=0.4
    # person: clamped [180,80,200,100] on 200x100 -> cx=0.95, cy=0.9, w=0.1, h=0.2
    label_lines = txt_path.read_text(encoding="utf-8").splitlines()
    assert label_lines == [
        "14 0.200000 0.300000 0.200000 0.400000",
        "0 0.950000 0.900000 0.100000 0.200000",
    ]

    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    assert metadata["sample_id"] == record.sample_id
    assert metadata["timestamp"] == _START_WALL.isoformat()
    assert metadata["category"] == "safety_veto"
    assert metadata["status"] == "unreviewed"
    assert metadata["image_width"] == 200
    assert metadata["image_height"] == 100
    assert metadata["model_path"] == "yolov11n.onnx"
    assert metadata["model_input_size"] == 640
    assert metadata["confidence_threshold"] == 0.3
    assert metadata["image_filename"] == f"{record.sample_id}.jpg"
    assert metadata["label_filename"] == f"{record.sample_id}.txt"
    assert metadata["metadata_filename"] == f"{record.sample_id}.json"
    assert metadata["detections"] == [
        {
            "label": "bird",
            "class_id": 14,
            "confidence": 0.82,
            "box": {"x1": 20.0, "y1": 10.0, "x2": 60.0, "y2": 50.0},
        },
        {
            "label": "person",
            "class_id": 0,
            "confidence": 0.91,
            "box": {"x1": 180.0, "y1": 80.0, "x2": 250.0, "y2": 140.0},
        },
        {
            "label": "cat",
            "class_id": 15,
            "confidence": 0.70,
            "box": {"x1": 220.0, "y1": 10.0, "x2": 260.0, "y2": 50.0},
        },
    ]
    assert record.category is SampleCategory.SAFETY_VETO
    assert record.status is CurationStatus.UNREVIEWED


def test_save_sample_picks_smallest_class_id_for_duplicate_labels_and_rejects_unmapped(
    tmp_path: Path,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(
            bird_class_ids={19: "bird", 7: "bird"},
            veto_class_ids={0: "person"},
        ),
        clock=clock,
    )
    bird = Detection(label="bird", confidence=0.8, box=BoundingBox(0.0, 0.0, 80.0, 60.0))
    record = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [bird])
    assert record is not None
    txt = (target / record.label_filename).read_text(encoding="utf-8").strip()
    assert txt.startswith("7 ")

    unknown = Detection(label="dragon", confidence=0.8, box=BoundingBox(0.0, 0.0, 80.0, 60.0))
    with pytest.raises(ValueError, match="dragon"):
        store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [unknown])
    # No orphan files from failed save.
    assert len(list(target.iterdir())) == 3


def test_save_sample_handles_duplicate_timestamps_and_cleans_up_partial_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.8, box=BoundingBox(10.0, 10.0, 50.0, 50.0))
    first = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    second = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert first is not None and second is not None
    assert first.sample_id != second.sample_id

    # Simulate failure replacing the metadata JSON (last file in atomic triplet commit).
    real_replace = Path.replace

    def _fail_on_json(self: Path, dest: Path | str) -> Path:
        if str(dest).endswith(".json"):
            raise OSError("simulated disk error")
        return real_replace(self, dest)

    monkeypatch.setattr(Path, "replace", _fail_on_json)
    with pytest.raises(OSError, match="simulated disk error"):
        store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])

    monkeypatch.undo()
    # Only the first two complete triplets (6 files) should exist — no orphans or .part temp files.
    files = sorted(p.name for p in target.iterdir())
    assert len(files) == 6
    assert all(not name.endswith(".part") for name in files)


def _triplet_size(directory: Path, sample_id: str) -> int:
    return sum(
        (directory / f"{sample_id}{suffix}").stat().st_size
        for suffix in (".jpg", ".txt", ".json")
    )


def _noisy_bgr(seed: int, width: int = 160, height: int = 120) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def test_uncertain_cooldown_is_monotonic_and_independent_of_trigger_and_veto(
    tmp_path: Path,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=True,
            directory=target,
            uncertain_cooldown_seconds=30.0,
        ),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.2, box=BoundingBox(10.0, 10.0, 50.0, 50.0))

    # First uncertain sample at monotonic=0.0 succeeds.
    u1 = store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det])
    assert u1 is not None

    # Wall clock jumping forward does not bypass monotonic cooldown.
    clock.advance_wall_only(120.0)
    clock.advance_monotonic_only(29.9)
    assert store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det]) is None

    # TRIGGER and SAFETY_VETO are unaffected by uncertain cooldown.
    assert store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det]) is not None
    assert store.save_sample(_make_frame(clock), SampleCategory.SAFETY_VETO, [det]) is not None

    # Once monotonic reaches 30.0s since u1, uncertain captures again.
    clock.advance_monotonic_only(0.1)
    u2 = store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det])
    assert u2 is not None
    assert u2.sample_id != u1.sample_id


def test_uncertain_cooldown_not_consumed_when_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=10.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=True,
            directory=target,
            uncertain_cooldown_seconds=30.0,
        ),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.2, box=BoundingBox(10.0, 10.0, 50.0, 50.0))
    real_replace = Path.replace

    def _boom(self: Path, dest: Path | str) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(OSError, match="disk full"):
        store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det])
    monkeypatch.setattr(Path, "replace", real_replace)

    # Same monotonic timestamp succeeds because previous write failed.
    assert store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det]) is not None


def test_retention_prunes_expired_first_then_unreviewed_before_curated(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    probe_dir = tmp_path / "probe"
    probe_store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=probe_dir, jpeg_quality=90),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.85, box=BoundingBox(10.0, 10.0, 80.0, 60.0))
    sample_sizes: list[int] = []
    for seed in (1, 2, 3, 4):
        rec = probe_store.save_sample(
            _make_frame(clock, image=_noisy_bgr(seed)),
            SampleCategory.TRIGGER,
            [det],
        )
        assert rec is not None
        sample_sizes.append(_triplet_size(probe_dir, rec.sample_id))
    # Budget holds any 2 samples comfortably, but never 3.
    budget_bytes = sum(sorted(sample_sizes, reverse=True)[:2]) + 100
    budget_mb = budget_bytes / (1024.0 * 1024.0)

    store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=True,
            directory=target,
            max_age_days=10.0,
            max_total_mb=budget_mb,
            jpeg_quality=90,
        ),
        detector_config=_detector_config(),
        clock=clock,
    )

    # 1. t=0: confirmed sample (will expire once clock passes 10 days).
    expired_curated = store.save_sample(
        _make_frame(clock, image=_noisy_bgr(1)),
        SampleCategory.TRIGGER,
        [det],
    )
    assert expired_curated is not None
    store.mark_confirmed(expired_curated.sample_id)

    # 2. t=1d: false_positive sample (curated, still within 10d at step 3 & 4).
    clock.advance(86400.0)
    curated_old = store.save_sample(
        _make_frame(clock, image=_noisy_bgr(2)),
        SampleCategory.TRIGGER,
        [det],
    )
    assert curated_old is not None
    store.mark_false_positive(curated_old.sample_id)

    # 3. t=10d+1s: expired_curated exceeds max_age_days -> deleted by age (even though curated).
    #    curated_old + unreviewed_fresh fit within the 2-sample disk budget.
    clock.advance(9 * 86400.0 + 1.0)
    unreviewed_fresh = store.save_sample(
        _make_frame(clock, image=_noisy_bgr(3)),
        SampleCategory.TRIGGER,
        [det],
    )
    assert unreviewed_fresh is not None
    after_step_3 = {rec.sample_id for rec in store.list_samples()[0]}
    assert after_step_3 == {curated_old.sample_id, unreviewed_fresh.sample_id}
    assert not (target / expired_curated.image_filename).exists()
    assert not (target / expired_curated.label_filename).exists()
    assert not (target / expired_curated.metadata_filename).exists()

    # 4. t=10d+2s: none expired, 3 samples exceed budget -> newer unreviewed_fresh is evicted
    #    BEFORE older curated_old.
    clock.advance(1.0)
    newest = store.save_sample(
        _make_frame(clock, image=_noisy_bgr(4)),
        SampleCategory.TRIGGER,
        [det],
    )
    assert newest is not None
    after_step_4 = {rec.sample_id for rec in store.list_samples()[0]}
    assert after_step_4 == {curated_old.sample_id, newest.sample_id}


def test_retention_skips_oversized_new_sample_while_still_pruning_expired(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    det = Detection(label="bird", confidence=0.85, box=BoundingBox(10.0, 10.0, 80.0, 60.0))

    seed_store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target, max_age_days=1.0),
        detector_config=_detector_config(),
        clock=clock,
    )
    old = seed_store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert old is not None

    tiny_store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=True,
            directory=target,
            max_age_days=1.0,
            max_total_mb=100.0 / (1024.0 * 1024.0),  # 100 bytes << JPEG triplet size
        ),
        detector_config=_detector_config(),
        clock=clock,
    )
    clock.advance(2 * 86400.0)
    result = tiny_store.save_sample(
        _make_frame(clock, image=_noisy_bgr(9)), SampleCategory.TRIGGER, [det]
    )

    assert result is None
    assert list(target.iterdir()) == []


def test_curation_round_trips_and_filtering_pagination(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=True,
            directory=target,
            uncertain_cooldown_seconds=0.0,
        ),
        detector_config=_detector_config(),
        clock=clock,
    )
    assert store.list_samples() == ([], 0)
    assert not target.exists()

    det = Detection(label="bird", confidence=0.8, box=BoundingBox(20.0, 10.0, 60.0, 50.0))
    s1 = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert s1 is not None
    # Same timestamp -> s2 gets higher sequence tie-break and sorts newer-first.
    s2 = store.save_sample(_make_frame(clock), SampleCategory.SAFETY_VETO, [det])
    assert s2 is not None
    clock.advance(5.0)
    s3 = store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det])
    assert s3 is not None

    original_mtime = (target / s1.metadata_filename).stat().st_mtime
    confirmed = store.mark_confirmed(s1.sample_id)
    assert confirmed.status is CurationStatus.CONFIRMED
    assert (target / s1.label_filename).read_text(encoding="utf-8").strip() != ""
    assert (target / s1.metadata_filename).stat().st_mtime == pytest.approx(original_mtime)
    fetched_s1 = store.get_sample(s1.sample_id)
    assert fetched_s1 == confirmed
    assert store.get_image_path(s1.sample_id) == (target / s1.image_filename).resolve()

    s2_mtime = (target / s2.metadata_filename).stat().st_mtime
    s2_jpg_before = (target / s2.image_filename).read_bytes()
    fp = store.mark_false_positive(s2.sample_id)
    assert fp.status is CurationStatus.FALSE_POSITIVE
    assert (target / s2.label_filename).read_text(encoding="utf-8") == ""
    assert (target / s2.image_filename).read_bytes() == s2_jpg_before
    assert fp.detections == s2.detections
    assert (target / s2.label_filename).stat().st_mtime == pytest.approx(s2_mtime)
    assert (target / s2.metadata_filename).stat().st_mtime == pytest.approx(s2_mtime)

    all_items, total = store.list_samples()
    assert total == 3
    assert [r.sample_id for r in all_items] == [s3.sample_id, s2.sample_id, s1.sample_id]

    page, page_total = store.list_samples(offset=1, limit=1)
    assert page_total == 3
    assert [r.sample_id for r in page] == [s2.sample_id]

    veto_fp, veto_fp_total = store.list_samples(
        status=CurationStatus.FALSE_POSITIVE,
        category=SampleCategory.SAFETY_VETO,
    )
    assert veto_fp_total == 1
    assert [r.sample_id for r in veto_fp] == [s2.sample_id]

    assert store.delete_sample(s3.sample_id) is True
    assert store.delete_sample(s3.sample_id) is False
    assert store.get_sample(s3.sample_id) is None
    assert not (target / s3.image_filename).exists()
    assert not (target / s3.label_filename).exists()
    assert not (target / s3.metadata_filename).exists()

    with pytest.raises(FileNotFoundError):
        store.get_image_path(s3.sample_id)
    with pytest.raises(FileNotFoundError):
        store.mark_confirmed(s3.sample_id)
    with pytest.raises(FileNotFoundError):
        store.mark_false_positive(s3.sample_id)


def test_mark_false_positive_rolls_back_label_when_metadata_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.8, box=BoundingBox(20.0, 10.0, 60.0, 50.0))
    sample = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert sample is not None
    original_label = (target / sample.label_filename).read_text(encoding="utf-8")

    real_replace = Path.replace

    def _fail_json(self: Path, dest: Path | str) -> Path:
        if str(dest).endswith(".json"):
            raise OSError("metadata write failed")
        return real_replace(self, dest)

    monkeypatch.setattr(Path, "replace", _fail_json)
    with pytest.raises(OSError, match="metadata write failed"):
        store.mark_false_positive(sample.sample_id)
    monkeypatch.setattr(Path, "replace", real_replace)

    assert (target / sample.label_filename).read_text(encoding="utf-8") == original_label
    loaded = store.get_sample(sample.sample_id)
    assert loaded is not None and loaded.status is CurationStatus.UNREVIEWED


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        ".",
        "..",
        "../secret",
        "a/b",
        "a\\b",
        "-leading",
        ".hidden",
        "bad..id",
        "valid\nid",
        "bad\x00id",
        "a" * 129,
    ],
)
def test_curation_apis_reject_invalid_and_traversal_sample_ids(
    tmp_path: Path,
    bad_id: str,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )

    with pytest.raises(InvalidSampleIdError):
        store.get_sample(bad_id)
    with pytest.raises(InvalidSampleIdError):
        store.get_image_path(bad_id)
    with pytest.raises(InvalidSampleIdError):
        store.mark_confirmed(bad_id)
    with pytest.raises(InvalidSampleIdError):
        store.mark_false_positive(bad_id)
    with pytest.raises(InvalidSampleIdError):
        store.delete_sample(bad_id)


def test_curation_apis_reject_symlinks_escaping_store_directory(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    target.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("do-not-touch", encoding="utf-8")

    (target / "linksample.jpg").symlink_to(outside)
    (target / "linksample.txt").symlink_to(outside)
    (target / "linksample.json").symlink_to(outside)

    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )

    with pytest.raises(InvalidSampleIdError):
        store.get_sample("linksample")
    with pytest.raises(InvalidSampleIdError):
        store.get_image_path("linksample")
    with pytest.raises(InvalidSampleIdError):
        store.mark_confirmed("linksample")
    with pytest.raises(InvalidSampleIdError):
        store.mark_false_positive("linksample")
    with pytest.raises(InvalidSampleIdError):
        store.delete_sample("linksample")
    assert outside.read_text(encoding="utf-8") == "do-not-touch"
    assert store.list_samples() == ([], 0)


def test_mark_confirmed_after_false_positive_restores_yolo_labels(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.8, box=BoundingBox(20.0, 10.0, 60.0, 50.0))
    frame = _make_frame(clock, image=_patterned_bgr(200, 100))
    sample = store.save_sample(frame, SampleCategory.TRIGGER, [det])
    assert sample is not None
    original_label = (target / sample.label_filename).read_text(encoding="utf-8")
    assert original_label.strip() == "14 0.200000 0.300000 0.200000 0.400000"

    fp = store.mark_false_positive(sample.sample_id)
    assert fp.status is CurationStatus.FALSE_POSITIVE
    assert (target / sample.label_filename).read_text(encoding="utf-8") == ""

    reconfirmed = store.mark_confirmed(sample.sample_id)
    assert reconfirmed.status is CurationStatus.CONFIRMED
    assert (target / sample.label_filename).read_text(encoding="utf-8") == original_label


def test_mark_false_positive_cleans_up_rollback_temp_file_on_double_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.8, box=BoundingBox(20.0, 10.0, 60.0, 50.0))
    sample = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert sample is not None

    real_replace = Path.replace
    calls = 0

    def _fail_meta_and_rollback(self: Path, dest: Path | str) -> Path:
        nonlocal calls
        calls += 1
        if str(dest).endswith(".json") or calls >= 3:
            raise OSError("replace failed")
        return real_replace(self, dest)

    monkeypatch.setattr(Path, "replace", _fail_meta_and_rollback)
    with pytest.raises(OSError, match="replace failed") as exc_info:
        store.mark_false_positive(sample.sample_id)
    monkeypatch.setattr(Path, "replace", real_replace)

    assert not any(p.name.endswith(".part") for p in target.iterdir())
    assert any("Label rollback failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    # Even though metadata stayed unreviewed while label was truncated, mark_confirmed self-heals.
    healed = store.mark_confirmed(sample.sample_id)
    assert healed.status is CurationStatus.CONFIRMED
    assert (target / sample.label_filename).read_text(encoding="utf-8").strip() != ""


def test_list_and_read_reject_partial_symlink_uppercase_json_fifo_oversized_and_redact_id(
    tmp_path: Path,
) -> None:
    target = tmp_path / "samples"
    target.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    clock = VirtualClock(_START_WALL)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.8, box=BoundingBox(20.0, 10.0, 60.0, 50.0))
    valid = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert valid is not None

    # Replace only .jpg sibling with a symlink -> list_samples and get_sample must reject it.
    (target / valid.image_filename).unlink()
    (target / valid.image_filename).symlink_to(outside)
    assert store.list_samples() == ([], 0)
    with pytest.raises(InvalidSampleIdError):
        store.get_sample(valid.sample_id)

    # Uppercase .JSON is ignored rather than enumerated and silently skipped.
    (target / "UPPER.JSON").write_text("{}", encoding="utf-8")
    assert store.list_samples() == ([], 0)

    # FIFO metadata file is rejected immediately without blocking.
    os.mkfifo(target / "fifosample.json")
    with pytest.raises(InvalidSampleIdError):
        store.get_sample("fifosample")

    # Oversized metadata (> 1 MiB) is rejected.
    (target / "hugesample.json").write_bytes(b" " * (1024 * 1024 + 16))
    with pytest.raises(ValueError, match="maximum allowed size"):
        store.get_sample("hugesample")

    # Non-finite JSON constants (NaN/Infinity) are rejected on load.
    nan_meta = json.dumps(valid.to_dict()).replace("0.8", "NaN")
    (target / "nansample.json").write_text(
        nan_meta.replace(valid.sample_id, "nansample"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite"):
        store.get_sample("nansample")

    # Invalid pagination parameters are rejected.
    with pytest.raises(ValueError, match="offset"):
        store.list_samples(offset=-1)
    with pytest.raises(ValueError, match="limit"):
        store.list_samples(limit=True)

    # Raw caller input is never echoed in InvalidSampleIdError.
    with pytest.raises(InvalidSampleIdError) as exc_info:
        store.get_sample("../secret-token-value")
    assert "secret-token-value" not in str(exc_info.value)


def test_retention_evicts_oldest_curated_when_no_unreviewed_remain(tmp_path: Path) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    probe_dir = tmp_path / "probe"
    probe_store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=probe_dir, jpeg_quality=90),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.85, box=BoundingBox(10.0, 10.0, 80.0, 60.0))
    sizes: list[int] = []
    for seed in (11, 12, 13):
        rec = probe_store.save_sample(
            _make_frame(clock, image=_noisy_bgr(seed)),
            SampleCategory.TRIGGER,
            [det],
        )
        assert rec is not None
        sizes.append(_triplet_size(probe_dir, rec.sample_id))
    budget_mb = (sum(sorted(sizes, reverse=True)[:2]) + 100) / (1024.0 * 1024.0)

    store = TrainingSampleStore(
        config=TrainingSampleConfig(
            enabled=True,
            directory=target,
            max_age_days=30.0,
            max_total_mb=budget_mb,
            jpeg_quality=90,
        ),
        detector_config=_detector_config(),
        clock=clock,
    )
    c1 = store.save_sample(_make_frame(clock, image=_noisy_bgr(11)), SampleCategory.TRIGGER, [det])
    assert c1 is not None
    store.mark_confirmed(c1.sample_id)

    clock.advance(60.0)
    c2 = store.save_sample(_make_frame(clock, image=_noisy_bgr(12)), SampleCategory.TRIGGER, [det])
    assert c2 is not None
    store.mark_false_positive(c2.sample_id)

    clock.advance(60.0)
    c3 = store.save_sample(_make_frame(clock, image=_noisy_bgr(13)), SampleCategory.TRIGGER, [det])
    assert c3 is not None

    remaining = {rec.sample_id for rec in store.list_samples()[0]}
    assert remaining == {c2.sample_id, c3.sample_id}


def test_metadata_overflow_write_caps_missing_label_heal_and_image_sibling_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "samples"
    clock = VirtualClock(_START_WALL, start_monotonic=0.0)
    store = TrainingSampleStore(
        config=TrainingSampleConfig(enabled=True, directory=target),
        detector_config=_detector_config(),
        clock=clock,
    )
    det = Detection(label="bird", confidence=0.8, box=BoundingBox(20.0, 10.0, 60.0, 50.0))
    valid = store.save_sample(_make_frame(clock), SampleCategory.TRIGGER, [det])
    assert valid is not None

    # 1. Boundary-year timestamp overflowing epoch seconds raises ValueError, never OverflowError.
    bad_ts = dict(valid.to_dict(), sample_id="overflowts", timestamp="0001-01-01T00:00:00+07:00")
    (target / "overflowts.json").write_text(json.dumps(bad_ts), encoding="utf-8")
    with pytest.raises(ValueError, match="timestamp"):
        store.get_sample("overflowts")

    # 2. Overflowing JSON float (1e400 -> inf), huge ints, extra keys, and inverted boxes rejected.
    bad_det = dict(valid.to_dict(), sample_id="infdet")
    bad_det["detections"] = [
        {
            "label": "bird",
            "class_id": 14,
            "confidence": 0.5,
            "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1},
        }
    ]
    raw_bad_det = json.dumps(bad_det).replace('"confidence": 0.5', '"confidence": 1e400')
    (target / "infdet.json").write_text(raw_bad_det, encoding="utf-8")
    with pytest.raises(ValueError, match="confidence"):
        store.get_sample("infdet")

    bad_int = dict(valid.to_dict(), sample_id="hugeint", confidence_threshold=10**400)
    (target / "hugeint.json").write_text(json.dumps(bad_int), encoding="utf-8")
    with pytest.raises(ValueError, match="confidence_threshold"):
        store.get_sample("hugeint")

    bad_dim = dict(valid.to_dict(), sample_id="hugedim", image_width=10**400)
    (target / "hugedim.json").write_text(json.dumps(bad_dim), encoding="utf-8")
    with pytest.raises(ValueError, match="image dimensions"):
        store.get_sample("hugedim")

    extra_key = dict(valid.to_dict(), sample_id="extrakey")
    extra_key["detections"] = [
        {
            "label": "bird",
            "class_id": 14,
            "confidence": 0.8,
            "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1},
            "extra": 1,
        }
    ]
    (target / "extrakey.json").write_text(json.dumps(extra_key), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid keys"):
        store.get_sample("extrakey")

    inverted_box = dict(valid.to_dict(), sample_id="invbox")
    inverted_box["detections"] = [
        {
            "label": "bird",
            "class_id": 14,
            "confidence": 0.8,
            "box": {"x1": 10, "y1": 0, "x2": 5, "y2": 1},
        }
    ]
    (target / "invbox.json").write_text(json.dumps(inverted_box), encoding="utf-8")
    with pytest.raises(ValueError, match="inverted"):
        store.get_sample("invbox")

    # list_samples safely skips all corrupt records and keeps only valid.
    listed, total = store.list_samples()
    assert total == 1
    assert [r.sample_id for r in listed] == [valid.sample_id]

    # 3. mark_confirmed self-heals a deleted/missing .txt file when detections exist.
    expected_label = (target / valid.label_filename).read_text(encoding="utf-8")
    (target / valid.label_filename).unlink()
    healed = store.mark_confirmed(valid.sample_id)
    assert healed.status is CurationStatus.CONFIRMED
    assert (target / valid.label_filename).read_text(encoding="utf-8") == expected_label

    # 4. get_image_path rejects a sample whose .txt sibling is a symlink or .json is a FIFO.
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    (target / valid.label_filename).unlink()
    (target / valid.label_filename).symlink_to(outside)
    with pytest.raises(InvalidSampleIdError):
        store.get_image_path(valid.sample_id)
    (target / valid.label_filename).unlink()
    (target / valid.label_filename).write_text(expected_label, encoding="utf-8")
    (target / "fifometa.jpg").write_bytes((target / valid.image_filename).read_bytes())
    os.mkfifo(target / "fifometa.json")
    with pytest.raises(InvalidSampleIdError):
        store.get_image_path("fifometa")

    # 5. save_sample converts boundary-year timestamp overflow into ValueError.
    with pytest.raises(ValueError, match="timestamp"):
        store.save_sample(
            _make_frame(clock),
            SampleCategory.TRIGGER,
            [det],
            timestamp=datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=7))),
        )

    # 6. Payload caps apply to save_sample AND curation rewrites (leaving existing sample intact).
    with monkeypatch.context() as mp:
        mp.setattr(ts_module, "_MAX_METADATA_BYTES", 64)
        fresh_dir = tmp_path / "capped"
        capped_store = TrainingSampleStore(
            config=TrainingSampleConfig(enabled=True, directory=fresh_dir),
            detector_config=_detector_config(),
            clock=clock,
        )
        with pytest.raises(ValueError, match="maximum allowed size"):
            capped_store.save_sample(_make_frame(clock), SampleCategory.UNCERTAIN, [det])
        assert not fresh_dir.exists()

    # Compact JSON under cap that expands past cap when status changes to false_positive.
    meta_len = len((target / valid.metadata_filename).read_bytes())
    with monkeypatch.context() as mp:
        mp.setattr(ts_module, "_MAX_METADATA_BYTES", meta_len + 1)
        with pytest.raises(ValueError, match="maximum allowed size"):
            store.mark_false_positive(valid.sample_id)
    still_valid = store.get_sample(valid.sample_id)
    assert still_valid is not None and still_valid.status is CurationStatus.CONFIRMED
