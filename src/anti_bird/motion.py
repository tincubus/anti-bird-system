"""Protected Zone motion gating with periodic heartbeat scan."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from anti_bird.config import MotionGateConfig
from anti_bird.domain import Frame, Polygon


class ProtectedZoneMotionGate:
    """Decides whether to run the ObjectDetector for a frame.

    Compares each frame against the immediately preceding frame so that once
    motion stops, subsequent idle frames skip inference immediately instead of
    comparing repeatedly against a stale baseline.
    """

    def __init__(self, config: MotionGateConfig, zone: Polygon) -> None:
        self._config = config
        self._zone = zone
        self._mask_shape: tuple[int, int] | None = None
        self._zone_mask: NDArray[np.bool_] | None = None
        self._zone_pixel_count = 0
        self._prev_gray: NDArray[np.uint8] | None = None
        self._last_inference_monotonic: float | None = None

    def should_run_detector(self, frame: Frame) -> bool:
        """Return True when the detector must run on this frame."""
        if not self._config.enabled:
            return True

        gray = self._preprocess(frame.image)
        shape = (int(gray.shape[0]), int(gray.shape[1]))
        prev_gray = self._prev_gray
        last_mono = self._last_inference_monotonic
        self._prev_gray = gray

        if prev_gray is None or last_mono is None or prev_gray.shape != gray.shape:
            self._last_inference_monotonic = frame.monotonic_time
            return True

        if (frame.monotonic_time - last_mono) >= self._config.heartbeat_seconds:
            self._last_inference_monotonic = frame.monotonic_time
            return True

        mask_bool, zone_pixel_count = self._ensure_mask(shape)
        if zone_pixel_count == 0:
            return False

        diff = cv2.absdiff(gray, prev_gray)
        changed_inside = int(np.count_nonzero((diff >= self._config.diff_threshold) & mask_bool))
        if (changed_inside / zone_pixel_count) >= self._config.min_changed_ratio:
            self._last_inference_monotonic = frame.monotonic_time
            return True

        return False

    def _ensure_mask(self, shape: tuple[int, int]) -> tuple[NDArray[np.bool_], int]:
        if self._mask_shape == shape and self._zone_mask is not None:
            return self._zone_mask, self._zone_pixel_count

        height, width = shape
        mask = np.zeros((height, width), dtype=np.uint8)
        raw_vertices = np.array(
            [[vertex.x, vertex.y] for vertex in self._zone.vertices],
            dtype=np.float64,
        )
        # Clip before casting so extreme finite coordinates cannot overflow int32.
        clipped = np.clip(np.rint(raw_vertices), -1_000_000_000.0, 1_000_000_000.0)
        polygon_points = clipped.astype(np.int32)
        cv2.fillPoly(mask, [polygon_points], color=1)
        mask_bool: NDArray[np.bool_] = mask.astype(bool)
        pixel_count = int(np.count_nonzero(mask_bool))
        self._mask_shape = shape
        self._zone_mask = mask_bool
        self._zone_pixel_count = pixel_count
        return mask_bool, pixel_count

    def _preprocess(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if image.ndim == 2:
            gray: NDArray[np.uint8] = image.copy()
        elif image.ndim == 3 and image.shape[2] == 1:
            gray = image[:, :, 0].copy()
        elif image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.uint8, copy=False)
        elif image.ndim == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY).astype(np.uint8, copy=False)
        else:
            raise ValueError("Unsupported frame image dimensions for motion gating.")

        if self._config.blur_kernel_size > 1:
            kernel = self._config.blur_kernel_size
            gray = cv2.GaussianBlur(gray, (kernel, kernel), 0).astype(np.uint8, copy=False)
        return gray
