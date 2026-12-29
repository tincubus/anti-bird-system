from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from anti_bird.adapters.local_media_source import LocalMediaSource
from anti_bird.cli import app
from tests.fakes import VirtualClock

_VALID_CONFIG_YAML = """
protected_zone:
  vertices:
    - { x: 0, y: 0 }
    - { x: 100, y: 0 }
    - { x: 100, y: 100 }
    - { x: 0, y: 100 }
confirmed_presence:
  min_detections: 3
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 10
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 5.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 2
""".lstrip()


def _write_config(tmp_path: Path, content: str = _VALID_CONFIG_YAML) -> Path:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(content, encoding="utf-8")
    return config_file


def _write_solid_image(path: Path, blue_value: int, width: int = 32, height: int = 24) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = blue_value
    assert cv2.imwrite(str(path), image)


def _write_synthetic_video(path: Path, frame_count: int = 5, fps: float = 5.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (32, 24))
    assert writer.isOpened()
    try:
        for index in range(frame_count):
            frame = np.full((24, 32, 3), index * 30, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_cli_replay_processes_image_directory_and_prints_summary(tmp_path: Path) -> None:
    media_dir = tmp_path / "frames"
    media_dir.mkdir()
    _write_solid_image(media_dir / "b_frame.png", 20)
    _write_solid_image(media_dir / "a_frame.jpg", 10)
    _write_solid_image(media_dir / "c_frame.BMP", 30)
    (media_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(app, ["replay", str(media_dir), "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "Frames processed: 3" in result.output
    assert "Pulses fired: 0" in result.output
    assert "dry-run" in result.output
    assert "no_bird: 3" in result.output


def test_cli_replay_processes_synthetic_video(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.avi"
    _write_synthetic_video(video_path, frame_count=4, fps=4.0)
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(app, ["replay", str(video_path), "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "Frames processed: 4" in result.output
    assert "Pulses fired: 0" in result.output
    assert "no_bird: 4" in result.output


def test_cli_replay_processes_single_image(tmp_path: Path) -> None:
    image_path = tmp_path / "single.png"
    _write_solid_image(image_path, 40)
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(app, ["replay", str(image_path), "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "Frames processed: 1" in result.output
    assert "no_bird: 1" in result.output


def test_cli_replay_exits_nonzero_for_missing_path_empty_dir_and_bad_config(
    tmp_path: Path,
) -> None:
    config_file = _write_config(tmp_path)
    runner = CliRunner()

    missing = runner.invoke(
        app, ["replay", str(tmp_path / "missing.avi"), "--config", str(config_file)]
    )
    assert missing.exit_code != 0
    assert "not found" in missing.output.lower()

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = runner.invoke(app, ["replay", str(empty_dir), "--config", str(config_file)])
    assert empty.exit_code != 0
    assert "no supported image" in empty.output.lower()

    media_dir = tmp_path / "one"
    media_dir.mkdir()
    _write_solid_image(media_dir / "img.png", 10)
    bad_config = _write_config(tmp_path, _VALID_CONFIG_YAML + "tapo_password: secret\n")
    bad = runner.invoke(app, ["replay", str(media_dir), "--config", str(bad_config)])
    assert bad.exit_code != 0
    assert "tapo_password" in bad.output


def test_local_media_source_sorts_images_deterministically_and_advances_timestamps(
    tmp_path: Path,
) -> None:
    media_dir = tmp_path / "ordered"
    media_dir.mkdir()
    _write_solid_image(media_dir / "02.png", 200)
    _write_solid_image(media_dir / "01.png", 50)
    _write_solid_image(media_dir / "03.png", 125)
    clock = VirtualClock(start_wall=datetime(2026, 12, 29, 9, 0, 0), start_monotonic=10.0)

    source = LocalMediaSource(media_dir, clock=clock, frame_interval_seconds=2.0)
    try:
        frames = list(source.frames())
    finally:
        source.close()

    assert [frame.sequence for frame in frames] == [0, 1, 2]
    assert [frame.monotonic_time for frame in frames] == [10.0, 12.0, 14.0]
    assert [frame.timestamp for frame in frames] == [
        datetime(2026, 12, 29, 9, 0, 0),
        datetime(2026, 12, 29, 9, 0, 2),
        datetime(2026, 12, 29, 9, 0, 4),
    ]
    assert [int(frame.image[0, 0, 0]) for frame in frames] == [50, 200, 125]


def test_local_media_source_uses_video_fps_spacing_when_interval_omitted(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "fps_test.avi"
    _write_synthetic_video(video_path, frame_count=3, fps=2.0)
    clock = VirtualClock(start_wall=datetime(2026, 12, 29, 9, 0, 0), start_monotonic=5.0)

    source = LocalMediaSource(video_path, clock=clock)
    try:
        frames = list(source.frames())
    finally:
        source.close()

    assert len(frames) == 3
    assert [frame.monotonic_time for frame in frames] == [5.0, 5.5, 6.0]
