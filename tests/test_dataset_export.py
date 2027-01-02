"""Tests for zero-PyTorch YOLO dataset packaging and hard-negative export CLI."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from anti_bird.cli import app
from anti_bird.config import AppConfig, load_config
from anti_bird.dataset_export import DatasetExportError, export_dataset
from anti_bird.domain import BoundingBox, Detection, Frame
from anti_bird.training_samples import SampleCategory, TrainingSampleRecord, TrainingSampleStore

_BASE_CONFIG_YAML = """
protected_zone:
  vertices:
    - { x: 0, y: 0 }
    - { x: 100, y: 0 }
    - { x: 100, y: 100 }
    - { x: 0, y: 100 }
confirmed_presence:
  min_detections: 2
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 5
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 5.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 2
detector:
  input_size: 64
  confidence_threshold: 0.5
  iou_threshold: 0.45
  bird_class_ids:
    14: bird
  veto_class_ids:
    0: person
    15: cat
    16: dog
safety_veto:
  enabled: true
  veto_labels:
    - person
    - cat
    - dog
training_samples:
  enabled: true
  directory: training_samples
""".lstrip()


class _FixedClock:
    def __init__(self, moment: datetime) -> None:
        self._moment = moment
        self._mono = 0.0

    def now(self) -> datetime:
        return self._moment

    def monotonic(self) -> float:
        return self._mono


def _write_config(tmp_path: Path, content: str = _BASE_CONFIG_YAML) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(content, encoding="utf-8")
    return cfg


def _make_store(config: AppConfig) -> TrainingSampleStore:
    clock = _FixedClock(datetime(2027, 1, 2, 12, 0, 0, tzinfo=UTC))
    return TrainingSampleStore(config.training_samples, config.detector, clock)


def _save_sample(
    store: TrainingSampleStore,
    *,
    category: SampleCategory,
    detections: list[Detection],
    value: int = 10,
    minute: int = 0,
    second: int = 0,
) -> TrainingSampleRecord:
    image = np.full((64, 64, 3), value, dtype=np.uint8)
    ts = datetime(2027, 1, 2, 12, minute, second, tzinfo=UTC)
    frame = Frame(image=image, timestamp=ts, monotonic_time=float(minute * 60 + second), sequence=0)
    record = store.save_sample(frame, category, detections, timestamp=ts)
    assert record is not None
    return record


def _det(
    label: str,
    confidence: float = 0.9,
    box: tuple[float, float, float, float] = (8, 8, 40, 40),
) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(
        label=label,
        confidence=confidence,
        box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


def test_export_dataset_directory_layout_and_data_yaml(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)

    s1 = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        value=10,
        second=1,
    )
    s2 = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("person")],
        value=20,
        second=2,
    )
    s3 = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("cat")],
        value=30,
        second=3,
    )
    s4 = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("dog")],
        value=40,
        second=4,
    )
    s5 = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        value=50,
        second=5,
    )
    expected_ids = {s1.sample_id, s2.sample_id, s3.sample_id, s4.sample_id, s5.sample_id}

    out_dir = tmp_path / "dataset_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(out_dir)],
    )

    assert result.exit_code == 0, result.output
    umask = os.umask(0o077)
    os.umask(umask)
    expected_dir_mode = 0o777 & ~umask
    expected_file_mode = 0o666 & ~umask
    assert stat.S_IMODE(out_dir.stat().st_mode) == expected_dir_mode
    data_yaml_path = out_dir / "data.yaml"
    assert data_yaml_path.is_file()
    assert stat.S_IMODE(data_yaml_path.stat().st_mode) == expected_file_mode
    for sub in ("images", "images/train", "images/val", "labels", "labels/train", "labels/val"):
        assert stat.S_IMODE((out_dir / sub).stat().st_mode) == expected_dir_mode
    for file_path in (out_dir / "images" / "train").iterdir():
        assert stat.S_IMODE(file_path.stat().st_mode) == expected_file_mode
    for file_path in (out_dir / "labels" / "train").iterdir():
        assert stat.S_IMODE(file_path.stat().st_mode) == expected_file_mode
    descriptor = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    assert descriptor == {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person", 14: "bird", 15: "cat", 16: "dog"},
    }
    assert list(descriptor["names"].keys()) == [0, 14, 15, 16]

    train_imgs = sorted(p.stem for p in (out_dir / "images" / "train").iterdir())
    val_imgs = sorted(p.stem for p in (out_dir / "images" / "val").iterdir())
    train_lbls = sorted(p.stem for p in (out_dir / "labels" / "train").iterdir())
    val_lbls = sorted(p.stem for p in (out_dir / "labels" / "val").iterdir())
    assert len(train_imgs) == 4
    assert len(val_imgs) == 1
    assert train_imgs == train_lbls
    assert val_imgs == val_lbls
    assert set(train_imgs) | set(val_imgs) == expected_ids
    assert "train: 4" in result.stdout
    assert "val: 1" in result.stdout
    assert "WARNING:" not in result.output


@pytest.mark.parametrize("suffix", [".tar.gz", ".tgz"])
def test_export_dataset_archive_layout_and_determinism(tmp_path: Path, suffix: str) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)

    for idx, label in enumerate(("bird", "person", "cat", "dog", "bird"), start=1):
        _save_sample(
            store,
            category=SampleCategory.TRIGGER if label == "bird" else SampleCategory.SAFETY_VETO,
            detections=[_det(label)],
            value=idx * 10,
            second=idx,
        )

    archive_a = tmp_path / f"export_a{suffix}"
    archive_b = tmp_path / f"export_b{suffix}"
    runner = CliRunner()

    res_a = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(archive_a), "--seed", "99"],
    )
    res_b = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(archive_b), "--seed", "99"],
    )

    assert res_a.exit_code == 0, res_a.output
    assert res_b.exit_code == 0, res_b.output
    assert "(archive)" in res_a.stdout
    assert archive_a.read_bytes() == archive_b.read_bytes()
    umask = os.umask(0o077)
    os.umask(umask)
    assert stat.S_IMODE(archive_a.stat().st_mode) == (0o666 & ~umask)

    with tarfile.open(archive_a, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        assert names == sorted(names)
        for member in members:
            assert not member.name.startswith("/")
            assert ".." not in member.name.split("/")
            assert "\\" not in member.name
            assert member.uid == 0
            assert member.gid == 0
            assert member.uname == ""
            assert member.gname == ""
            assert member.mtime == 0
            assert member.mode == (0o755 if member.isdir() else 0o644)
        assert "data.yaml" in names
        data_member = tf.extractfile("data.yaml")
        assert data_member is not None
        descriptor = yaml.safe_load(data_member.read().decode("utf-8"))
        assert descriptor["names"] == {0: "person", 14: "bird", 15: "cat", 16: "dog"}
        train_imgs = [n for n in names if n.startswith("images/train/") and n.endswith(".jpg")]
        val_imgs = [n for n in names if n.startswith("images/val/") and n.endswith(".jpg")]
        train_lbls = [n for n in names if n.startswith("labels/train/") and n.endswith(".txt")]
        val_lbls = [n for n in names if n.startswith("labels/val/") and n.endswith(".txt")]
        assert len(train_imgs) == 4
        assert len(val_imgs) == 1
        assert len(train_lbls) == 4
        assert len(val_lbls) == 1


def test_export_dataset_archive_failure_preserves_existing_archive(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    sample = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        second=1,
    )

    archive_path = tmp_path / "existing.tar.gz"
    sentinel = b"existing-archive-sentinel"
    archive_path.write_bytes(sentinel)

    # Corrupt the sample label so export fails mid-flight after listing samples.
    label_path = config.training_samples.directory / sample.label_filename
    label_path.write_text("not-a-valid-yolo-line\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(archive_path)],
    )

    assert result.exit_code != 0
    assert archive_path.read_bytes() == sentinel
    assert not list(tmp_path.glob(".tmp_export_*"))
    assert not list(tmp_path.glob(".tmp_labels_*"))


def test_export_dataset_reproducible_seeded_split_and_small_n(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)

    # Start with n == 1: single sample goes to train, val dirs exist and stay empty.
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)
    runner = CliRunner()
    one_dir = tmp_path / "one"
    res_one = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(one_dir)],
    )
    assert res_one.exit_code == 0, res_one.output
    assert len(list((one_dir / "images" / "train").iterdir())) == 1
    assert len(list((one_dir / "images" / "val").iterdir())) == 0
    assert (one_dir / "images" / "val").is_dir()
    assert (one_dir / "labels" / "val").is_dir()

    # Add a second sample -> n == 2 splits 1 train / 1 val even at default val_ratio=0.2.
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=2)
    two_dir = tmp_path / "two"
    res_two = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(two_dir)],
    )
    assert res_two.exit_code == 0, res_two.output
    assert len(list((two_dir / "images" / "train").iterdir())) == 1
    assert len(list((two_dir / "images" / "val").iterdir())) == 1

    # Add 58 more samples (60 total > default store list limit=50) to verify full pagination
    # and reproducible seeded splits.
    for idx in range(3, 61):
        _save_sample(
            store,
            category=SampleCategory.TRIGGER,
            detections=[_det("bird")],
            minute=idx // 60,
            second=idx % 60,
        )

    out_s1_a = tmp_path / "s1_a"
    out_s1_b = tmp_path / "s1_b"
    out_s2 = tmp_path / "s2"
    for dest, seed in ((out_s1_a, "42"), (out_s1_b, "42"), (out_s2, "123")):
        res = runner.invoke(
            app,
            [
                "export-dataset",
                "--config",
                str(cfg_path),
                "--output",
                str(dest),
                "--val-ratio",
                "0.2",
                "--seed",
                seed,
            ],
        )
        assert res.exit_code == 0, res.output

    train_a = sorted(p.name for p in (out_s1_a / "images" / "train").iterdir())
    val_a = sorted(p.name for p in (out_s1_a / "images" / "val").iterdir())
    train_b = sorted(p.name for p in (out_s1_b / "images" / "train").iterdir())
    val_b = sorted(p.name for p in (out_s1_b / "images" / "val").iterdir())
    train_s2 = sorted(p.name for p in (out_s2 / "images" / "train").iterdir())
    val_s2 = sorted(p.name for p in (out_s2 / "images" / "val").iterdir())

    assert len(train_a) == 48
    assert len(val_a) == 12
    assert len(train_a) + len(val_a) == 60
    assert train_a == train_b
    assert val_a == val_b
    assert (train_a, val_a) != (train_s2, val_s2)
    assert set(train_a) | set(val_a) == set(train_s2) | set(val_s2)


def test_export_dataset_curated_only_and_hard_negative_preservation(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)

    confirmed_bird = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        second=1,
    )
    store.mark_confirmed(confirmed_bird.sample_id)

    confirmed_person = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("person")],
        second=2,
    )
    store.mark_confirmed(confirmed_person.sample_id)

    hard_negative = _save_sample(
        store,
        category=SampleCategory.UNCERTAIN,
        detections=[_det("bird", confidence=0.35)],
        second=3,
    )
    store.mark_false_positive(hard_negative.sample_id)

    unreviewed = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("cat"), _det("dog")],
        second=4,
    )

    out_dir = tmp_path / "curated_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "export-dataset",
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--curated-only",
            "--val-ratio",
            "0.3",
        ],
    )

    assert result.exit_code == 0, result.output
    exported_ids = {
        p.stem for p in (out_dir / "images" / "train").iterdir()
    } | {
        p.stem for p in (out_dir / "images" / "val").iterdir()
    }
    assert exported_ids == {
        confirmed_bird.sample_id,
        confirmed_person.sample_id,
        hard_negative.sample_id,
    }
    assert unreviewed.sample_id not in exported_ids

    # Hard negative must be preserved with an empty 0-byte .txt file.
    hn_labels = [
        p
        for p in (
            out_dir / "labels" / "train" / hard_negative.label_filename,
            out_dir / "labels" / "val" / hard_negative.label_filename,
        )
        if p.exists()
    ]
    assert len(hn_labels) == 1
    assert hn_labels[0].read_bytes() == b""

    assert "Total samples: 3" in result.stdout
    assert "Curated samples: 3" in result.stdout
    assert "Hard negatives (false_positive): 1" in result.stdout
    # cat and dog only appeared in the excluded unreviewed sample -> loud warning required.
    assert "WARNING:" in result.stderr
    assert "15: cat" in result.stderr
    assert "16: dog" in result.stderr
    assert "0: person" not in result.stderr


def test_export_dataset_custom_class_ids_and_image_fidelity(tmp_path: Path) -> None:
    custom_yaml = """
protected_zone:
  vertices:
    - { x: 0, y: 0 }
    - { x: 100, y: 0 }
    - { x: 100, y: 100 }
    - { x: 0, y: 100 }
confirmed_presence:
  min_detections: 2
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 5
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 5.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 2
detector:
  input_size: 64
  confidence_threshold: 0.5
  iou_threshold: 0.45
  bird_class_ids:
    42: pigeon
    7: sparrow
  veto_class_ids:
    99: person
    105: cat
safety_veto:
  enabled: true
  veto_labels:
    - person
    - cat
training_samples:
  enabled: true
  directory: training_samples
""".lstrip()
    cfg_path = _write_config(tmp_path, custom_yaml)
    config = load_config(cfg_path)
    store = _make_store(config)

    s1 = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("pigeon", box=(0, 0, 32, 32)), _det("sparrow", box=(32, 32, 64, 64))],
        value=12,
        second=1,
    )
    s2 = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("person", box=(4, 4, 60, 60))],
        value=24,
        second=2,
    )
    original_img_bytes = store.get_image_path(s1.sample_id).read_bytes()

    out_dir = tmp_path / "custom_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(out_dir)],
    )

    assert result.exit_code == 0, result.output
    descriptor = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert descriptor["names"] == {7: "sparrow", 42: "pigeon", 99: "person", 105: "cat"}
    assert list(descriptor["names"].keys()) == [7, 42, 99, 105]

    all_labels = {
        p.stem: p.read_text(encoding="utf-8").strip().splitlines()
        for split in ("train", "val")
        for p in (out_dir / "labels" / split).iterdir()
    }
    assert [line.split()[0] for line in all_labels[s1.sample_id]] == ["42", "7"]
    assert [line.split()[0] for line in all_labels[s2.sample_id]] == ["99"]

    exported_s1_img = [
        p
        for p in (
            out_dir / "images" / "train" / s1.image_filename,
            out_dir / "images" / "val" / s1.image_filename,
        )
        if p.exists()
    ]
    assert len(exported_s1_img) == 1
    assert exported_s1_img[0].read_bytes() == original_img_bytes

    assert "WARNING:" in result.stderr
    assert "105: cat" in result.stderr
    assert "99: person" not in result.stderr


@pytest.mark.parametrize("bad_ratio", ["0", "0.0", "1", "1.0", "-0.1", "1.5", "nan", "inf", "-inf"])
def test_export_dataset_rejects_invalid_val_ratio_cli(tmp_path: Path, bad_ratio: str) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)

    out_dir = tmp_path / "bad_ratio_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "export-dataset",
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--val-ratio",
            bad_ratio,
        ],
    )

    assert result.exit_code != 0
    assert "val_ratio" in result.stderr
    assert not out_dir.exists()


def test_export_dataset_rejects_bool_parameters_module_api(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)

    with pytest.raises(DatasetExportError, match="val_ratio"):
        export_dataset(config, tmp_path / "out_a", val_ratio=True)
    with pytest.raises(DatasetExportError, match="seed"):
        export_dataset(config, tmp_path / "out_b", seed=True)


def test_export_dataset_rejects_empty_and_missing_selections(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    runner = CliRunner()

    # Directory does not exist yet.
    res_missing = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(tmp_path / "out_missing")],
    )
    assert res_missing.exit_code != 0
    assert "not found" in res_missing.stderr.lower()

    # Empty directory exists.
    config.training_samples.directory.mkdir(parents=True)
    res_empty = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(tmp_path / "out_empty")],
    )
    assert res_empty.exit_code != 0
    assert "no training samples" in res_empty.stderr.lower()

    # Only unreviewed sample exists, --curated-only must fail clearly.
    store = _make_store(config)
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)
    res_curated = runner.invoke(
        app,
        [
            "export-dataset",
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "out_curated"),
            "--curated-only",
        ],
    )
    assert res_curated.exit_code != 0
    assert "no curated training samples" in res_curated.stderr.lower()


def test_export_dataset_rejects_url_and_bad_destinations(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)
    runner = CliRunner()

    # URL output rejected without echoing credentials or URL.
    secret_url = "https://alice:hunter2@example.com/bucket/dataset.tar.gz"
    res_url = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", secret_url],
    )
    assert res_url.exit_code != 0
    assert "local path" in res_url.stderr.lower()
    assert "hunter2" not in res_url.output
    assert "example.com" not in res_url.output

    # Existing regular file at directory destination.
    existing_file = tmp_path / "plain_file"
    existing_file.write_bytes(b"keep-me")
    res_file = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(existing_file)],
    )
    assert res_file.exit_code != 0
    assert existing_file.read_bytes() == b"keep-me"

    # Non-empty existing directory must not be clobbered.
    non_empty_dir = tmp_path / "non_empty"
    non_empty_dir.mkdir()
    keep_file = non_empty_dir / "user_file.txt"
    keep_file.write_text("do-not-delete", encoding="utf-8")
    res_non_empty = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(non_empty_dir)],
    )
    assert res_non_empty.exit_code != 0
    assert keep_file.read_text(encoding="utf-8") == "do-not-delete"

    # Existing directory at archive destination.
    dir_as_archive = tmp_path / "folder.tar.gz"
    dir_as_archive.mkdir()
    res_dir_arch = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(dir_as_archive)],
    )
    assert res_dir_arch.exit_code != 0
    assert dir_as_archive.is_dir()

    # Symlink output destination rejected cleanly.
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    symlink_dest = tmp_path / "link_out"
    symlink_dest.symlink_to(real_target)
    res_symlink = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(symlink_dest)],
    )
    assert res_symlink.exit_code != 0
    assert symlink_dest.is_symlink()


def test_dataset_export_imports_zero_torch_or_ultralytics() -> None:
    script = (
        "import sys; "
        "import anti_bird.dataset_export; "
        "forbidden = [m for m in sys.modules if m.split('.')[0] in {'torch', 'ultralytics'}]; "
        "assert not forbidden, f'forbidden imports: {forbidden}'"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_export_dataset_rejects_tampered_hard_negative_label(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    sample = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        second=1,
    )
    store.mark_false_positive(sample.sample_id)

    label_path = config.training_samples.directory / sample.label_filename
    label_path.write_text("0 0.500000 0.500000 0.500000 0.500000\n", encoding="utf-8")

    out_dir = tmp_path / "tampered_out"
    with pytest.raises(DatasetExportError, match="empty label file"):
        export_dataset(config, out_dir)
    assert not out_dir.exists()
    assert not list(tmp_path.glob(".tmp_export_*"))


def test_export_dataset_rejects_unmapped_class_id(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    sample = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        second=1,
    )

    label_path = config.training_samples.directory / sample.label_filename
    label_path.write_text("999 0.500000 0.500000 0.500000 0.500000\n", encoding="utf-8")

    out_dir = tmp_path / "unmapped_out"
    with pytest.raises(DatasetExportError, match="Unmapped YOLO class ID 999"):
        export_dataset(config, out_dir)
    assert not out_dir.exists()
    assert not list(tmp_path.glob(".tmp_export_*"))


@pytest.mark.parametrize("member_kind", ["image", "label", "metadata"])
def test_export_dataset_rejects_symlink_inside_sample_store(
    tmp_path: Path, member_kind: str
) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)
    victim = _save_sample(
        store,
        category=SampleCategory.SAFETY_VETO,
        detections=[_det("person")],
        second=2,
    )

    filename = {
        "image": victim.image_filename,
        "label": victim.label_filename,
        "metadata": victim.metadata_filename,
    }[member_kind]
    victim_path = config.training_samples.directory / filename
    external = tmp_path / f"external_{filename}"
    external.write_bytes(victim_path.read_bytes())
    victim_path.unlink()
    victim_path.symlink_to(external)

    out_dir = tmp_path / "symlink_store_out"
    with pytest.raises(DatasetExportError, match="Failed to scan Training Samples"):
        export_dataset(config, out_dir)
    assert not out_dir.exists()


def test_export_dataset_rejects_corrupt_metadata_and_cleans_dir_staging(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    s1 = _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)

    # Corrupt metadata fails closed.
    meta_path = config.training_samples.directory / s1.metadata_filename
    original_meta = meta_path.read_text(encoding="utf-8")
    meta_path.write_text("{not-json", encoding="utf-8")
    out_dir = tmp_path / "dir_fail_out"
    with pytest.raises(DatasetExportError, match="Failed to scan Training Samples"):
        export_dataset(config, out_dir)
    assert not out_dir.exists()
    assert not list(tmp_path.glob(".tmp_export_*"))

    # Restore metadata and corrupt label so directory staging cleans up mid-export.
    meta_path.write_text(original_meta, encoding="utf-8")
    (config.training_samples.directory / s1.label_filename).write_text("bad\n", encoding="utf-8")
    with pytest.raises(DatasetExportError, match="Malformed YOLO label"):
        export_dataset(config, out_dir)
    assert not out_dir.exists()
    assert not list(tmp_path.glob(".tmp_export_*"))


def test_export_dataset_dot_dir_and_edge_output_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)

    # Path(".") into an empty 0o700 working directory succeeds without widening its permissions.
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir(mode=0o700)
    os.chmod(empty_cwd, 0o700)
    monkeypatch.chdir(empty_cwd)
    report = export_dataset(config, Path("."))
    assert report.output_path == empty_cwd.resolve()
    assert (empty_cwd / "data.yaml").is_file()
    assert stat.S_IMODE(empty_cwd.stat().st_mode) == 0o700

    # Path(".") into non-empty working directory fails clearly (not "filesystem root").
    with pytest.raises(DatasetExportError, match="empty"):
        export_dataset(config, Path("."))

    # Blank --output "" and whitespace-only rejected before Path("") becomes ".".
    runner = CliRunner()
    for blank_output in ("", "   "):
        res_blank = runner.invoke(
            app,
            ["export-dataset", "--config", str(cfg_path), "--output", blank_output],
        )
        assert res_blank.exit_code != 0
        assert "blank" in res_blank.stderr.lower()

    # Trailing slash, backslash, /., or \. on archive path rejected in CLI.
    for bad_archive in (
        f"{tmp_path}/slash.tar.gz/",
        f"{tmp_path}/backslash.tar.gz\\",
        f"{tmp_path}/dot.tar.gz/.",
        f"{tmp_path}/dot_backslash.tar.gz\\.",
    ):
        res_slash = runner.invoke(
            app,
            ["export-dataset", "--config", str(cfg_path), "--output", bad_archive],
        )
        assert res_slash.exit_code != 0
        assert "path separator" in res_slash.stderr.lower()
    assert not (tmp_path / "slash.tar.gz").exists()
    assert not (tmp_path / "backslash.tar.gz").exists()
    assert not (tmp_path / "dot.tar.gz").exists()
    assert not (tmp_path / "dot_backslash.tar.gz").exists()

    # Trailing whitespace on archive path is stripped so archive mode is preserved.
    trimmed_archive = tmp_path / "trailing_ws.tar.gz"
    res_ws = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", f"{trimmed_archive} "],
    )
    assert res_ws.exit_code == 0, res_ws.output
    assert trimmed_archive.is_file()
    assert not (tmp_path / "trailing_ws.tar.gz ").exists()

    # Slashless URL with credentials (including whitespace before @) rejected without leaking.
    for bad_url in (
        "http:alice:hunter2@example.com/export.tar.gz",
        "http:a b:hunter2@example.com/export.tar.gz",
    ):
        res_slashless = runner.invoke(
            app,
            ["export-dataset", "--config", str(cfg_path), "--output", bad_url],
        )
        assert res_slashless.exit_code != 0
        assert "local path" in res_slashless.stderr.lower()
        assert "hunter2" not in res_slashless.output
        assert "example.com" not in res_slashless.output

    # Relative path with ':' and '@' after '/' is a valid local path, not a URL.
    tricky_rel = Path("backup:2027/user@host/out")
    tricky_base = tmp_path / "rel_cwd"
    tricky_base.mkdir()
    monkeypatch.chdir(tricky_base)
    res_tricky = runner.invoke(
        app,
        ["export-dataset", "--config", str(cfg_path), "--output", str(tricky_rel)],
    )
    assert res_tricky.exit_code == 0, res_tricky.output
    assert (tricky_base / tricky_rel / "data.yaml").is_file()

    # Overflow val_ratio raises DatasetExportError cleanly.
    with pytest.raises(DatasetExportError, match="val_ratio"):
        export_dataset(config, tmp_path / "overflow_out", val_ratio=10**400)

    # Non-bool curated_only rejected cleanly.
    with pytest.raises(DatasetExportError, match="curated_only"):
        export_dataset(config, tmp_path / "bad_curated", curated_only=1)  # type: ignore[arg-type]

    # Output parent path being a regular file raises DatasetExportError cleanly.
    file_parent = tmp_path / "parent_is_file"
    file_parent.write_bytes(b"block")
    with pytest.raises(DatasetExportError, match="parent directory"):
        export_dataset(config, file_parent / "dataset.tar.gz")


def test_export_dataset_respects_restrictive_umask_and_rejects_corrupt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    sample = _save_sample(
        store,
        category=SampleCategory.TRIGGER,
        detections=[_det("bird")],
        second=1,
    )

    old_umask = os.umask(0o077)
    try:
        out_dir = tmp_path / "private_dir"
        archive_path = tmp_path / "private.tar.gz"
        export_dataset(config, out_dir)
        export_dataset(config, archive_path)
        assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((out_dir / "data.yaml").stat().st_mode) == 0o600
        assert stat.S_IMODE((out_dir / "images").stat().st_mode) == 0o700
        assert stat.S_IMODE(archive_path.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)

    # Rollback when moving entries into an existing empty directory is interrupted by BaseException.
    empty_dest = tmp_path / "rollback_dest"
    empty_dest.mkdir()
    real_replace = os.replace
    calls = 0

    def _interrupt_second_move(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal calls
        if Path(dst).parent == empty_dest:
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt("simulated interrupt mid-commit")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _interrupt_second_move)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt mid-commit"):
        export_dataset(config, empty_dest)
    assert list(empty_dest.iterdir()) == []
    assert not list(tmp_path.glob(".tmp_export_*"))

    def _oserror_with_secret(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("failed on https://alice:hunter2@example.com/export.tar.gz")

    monkeypatch.setattr(os, "replace", _oserror_with_secret)
    with pytest.raises(DatasetExportError) as exc_info:
        export_dataset(config, tmp_path / "wrapped_oserror")
    assert "hunter2" not in str(exc_info.value)
    assert "***:***" in str(exc_info.value)
    assert not list(tmp_path.glob(".tmp_export_*"))
    monkeypatch.undo()

    # Over-length integer class_id (>4300 digits) raises DatasetExportError cleanly.
    label_path = config.training_samples.directory / sample.label_filename
    original_label = label_path.read_bytes()
    label_path.write_text(f"{'9' * 4500} 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(DatasetExportError, match="class_id exceeds supported integer length"):
        export_dataset(config, tmp_path / "huge_cid_out")

    # Underscore float literal is rejected cleanly.
    label_path.write_text("14 0.5_0 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(DatasetExportError, match="Malformed YOLO label"):
        export_dataset(config, tmp_path / "underscore_float_out")
    label_path.write_bytes(original_label)

    # 0-byte JPEG raises DatasetExportError cleanly.
    img_path = config.training_samples.directory / sample.image_filename
    img_path.write_bytes(b"")
    with pytest.raises(DatasetExportError, match="Empty JPEG image"):
        export_dataset(config, tmp_path / "empty_jpg_out")


def test_export_dataset_archive_preserves_hard_negative_empty_txt_and_sample_id_sort(
    tmp_path: Path,
) -> None:
    cfg_path = _write_config(tmp_path)
    config = load_config(cfg_path)
    store = _make_store(config)
    s1 = _save_sample(store, category=SampleCategory.TRIGGER, detections=[_det("bird")], second=1)
    s2 = _save_sample(
        store,
        category=SampleCategory.UNCERTAIN,
        detections=[_det("bird", confidence=0.3)],
        second=2,
    )
    store.mark_false_positive(s2.sample_id)

    # Rename s1 -> "a" and add "a-b" to verify '-' vs '.' sort order in list_all_samples & tar.
    samples_dir = config.training_samples.directory
    orig_meta = (samples_dir / s1.metadata_filename).read_text(encoding="utf-8")
    orig_img = (samples_dir / s1.image_filename).read_bytes()
    orig_lbl = (samples_dir / s1.label_filename).read_bytes()
    for fname in (s1.metadata_filename, s1.image_filename, s1.label_filename):
        (samples_dir / fname).unlink()
    for new_id in ("a", "a-b"):
        (samples_dir / f"{new_id}.jpg").write_bytes(orig_img)
        (samples_dir / f"{new_id}.txt").write_bytes(orig_lbl)
        (samples_dir / f"{new_id}.json").write_text(
            orig_meta.replace(s1.sample_id, new_id),
            encoding="utf-8",
        )

    listed_ids = [rec.sample_id for rec in store.list_all_samples()]
    assert listed_ids == sorted(listed_ids)

    archive_path = tmp_path / "hn_archive.tar.gz"
    # seed=0 with val_ratio=0.3 puts both "a-b" and "a" in train so tar '-' vs '.' order is tested.
    report = export_dataset(config, archive_path, val_ratio=0.3, seed=0)
    assert report.hard_negative_count == 1
    assert report.total_samples == 3
    assert report.curated_count == 1

    with tarfile.open(archive_path, "r:gz") as tf:
        names = [m.name for m in tf.getmembers()]
        assert names == sorted(names)
        assert names.index("images/train/a-b.jpg") < names.index("images/train/a.jpg")
        assert names.index("labels/train/a-b.txt") < names.index("labels/train/a.txt")
        hn_entries = [n for n in names if n.endswith(f"/{s2.sample_id}.txt")]
        assert len(hn_entries) == 1
        extracted = tf.extractfile(hn_entries[0])
        assert extracted is not None
        assert extracted.read() == b""
        for expected_id in ("a", "a-b"):
            bird_entries = [n for n in names if n.endswith(f"/{expected_id}.txt")]
            assert len(bird_entries) == 1
            bird_file = tf.extractfile(bird_entries[0])
            assert bird_file is not None
            assert bird_file.read().decode("utf-8").startswith("14 ")
