"""Local video file and image directory FrameSource adapter."""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_bird.domain import Frame
from anti_bird.ports import Clock

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
_DEFAULT_IMAGE_INTERVAL_SECONDS = 1.0


class LocalMediaSource:
    """Reads frames from a local video file, single image, or directory of images."""

    def __init__(
        self,
        path: Path,
        clock: Clock,
        frame_interval_seconds: float | None = None,
    ) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Media path not found: {path}")
        if frame_interval_seconds is not None and (
            not math.isfinite(frame_interval_seconds) or frame_interval_seconds <= 0.0
        ):
            raise ValueError("frame_interval_seconds must be finite and > 0.")

        self._path = path
        self._clock = clock
        self._frame_interval_seconds = frame_interval_seconds
        self._capture: Any | None = None
        self._image_paths: tuple[Path, ...] | None = None

        if path.is_dir():
            images = sorted(
                (
                    entry
                    for entry in path.iterdir()
                    if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                ),
                key=lambda entry: entry.name,
            )
            if not images:
                raise ValueError(f"No supported image files found in directory: {path}")
            self._image_paths = tuple(images)
        elif path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            self._image_paths = (path,)
        else:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                capture.release()
                raise ValueError(f"Unable to open video file: {path}")
            self._capture = capture

    def frames(self) -> Iterator[Frame]:
        """Yield frames sequentially with deterministic timestamp spacing."""
        base_wall = self._clock.now()
        base_mono = self._clock.monotonic()

        if self._image_paths is not None:
            interval = (
                self._frame_interval_seconds
                if self._frame_interval_seconds is not None
                else _DEFAULT_IMAGE_INTERVAL_SECONDS
            )
            for sequence, image_path in enumerate(self._image_paths):
                raw_image = cv2.imread(str(image_path))
                if raw_image is None:
                    raise ValueError(f"Unable to read image file: {image_path}")
                offset = sequence * interval
                yield Frame(
                    image=np.asarray(raw_image, dtype=np.uint8),
                    timestamp=base_wall + timedelta(seconds=offset),
                    monotonic_time=base_mono + offset,
                    sequence=sequence,
                )
            return

        if self._capture is None:
            return

        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        default_interval = (
            1.0 / fps if math.isfinite(fps) and fps > 0.0 else _DEFAULT_IMAGE_INTERVAL_SECONDS
        )
        interval = (
            self._frame_interval_seconds
            if self._frame_interval_seconds is not None
            else default_interval
        )
        sequence = 0
        while True:
            ok, raw_frame = self._capture.read()
            if not ok:
                break
            offset = sequence * interval
            yield Frame(
                image=np.asarray(raw_frame, dtype=np.uint8),
                timestamp=base_wall + timedelta(seconds=offset),
                monotonic_time=base_mono + offset,
                sequence=sequence,
            )
            sequence += 1

    def close(self) -> None:
        """Release any open OpenCV VideoCapture handle."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
