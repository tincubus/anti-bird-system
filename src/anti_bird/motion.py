"""Protected Zone motion gating with periodic heartbeat scan."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from anti_bird.config import MotionGateConfig
from anti_bird.domain import Frame, Polygon

_Point2D = tuple[float, float]


def _clip_half_plane(
    polygon: list[_Point2D],
    is_inside: Callable[[_Point2D], bool],
    intersect: Callable[[_Point2D, _Point2D], _Point2D],
) -> list[_Point2D]:
    if not polygon:
        return []
    result: list[_Point2D] = []
    prev = polygon[-1]
    prev_in = is_inside(prev)
    for curr in polygon:
        curr_in = is_inside(curr)
        if curr_in:
            if not prev_in:
                result.append(intersect(prev, curr))
            result.append(curr)
        elif prev_in:
            result.append(intersect(prev, curr))
        prev = curr
        prev_in = curr_in
    return result


def _clip_polygon_to_rect(
    vertices: list[_Point2D],
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> list[_Point2D]:
    """Clip a polygon to an axis-aligned rectangle via Sutherland-Hodgman."""

    def _x_intersect(bound: float) -> Callable[[_Point2D, _Point2D], _Point2D]:
        def _calc(a: _Point2D, b: _Point2D) -> _Point2D:
            t = (bound - a[0]) / (b[0] - a[0])
            return (bound, a[1] + t * (b[1] - a[1]))

        return _calc

    def _y_intersect(bound: float) -> Callable[[_Point2D, _Point2D], _Point2D]:
        def _calc(a: _Point2D, b: _Point2D) -> _Point2D:
            t = (bound - a[1]) / (b[1] - a[1])
            return (a[0] + t * (b[0] - a[0]), bound)

        return _calc

    clipped = _clip_half_plane(vertices, lambda p: p[0] >= min_x, _x_intersect(min_x))
    clipped = _clip_half_plane(clipped, lambda p: p[0] <= max_x, _x_intersect(max_x))
    clipped = _clip_half_plane(clipped, lambda p: p[1] >= min_y, _y_intersect(min_y))
    return _clip_half_plane(clipped, lambda p: p[1] <= max_y, _y_intersect(max_y))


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
        self._zone_mask_f32: NDArray[np.float32] | None = None
        self._blur_den: NDArray[np.float32] | None = None
        self._zone_pixel_count = 0
        self._prev_gray: NDArray[np.float32] | None = None
        self._last_inference_monotonic: float | None = None

    def update_zone(self, zone: Polygon) -> None:
        """Swap the Protected Zone polygon and invalidate cached mask and baseline."""
        self._zone = zone
        self._mask_shape = None
        self._zone_mask = None
        self._zone_mask_f32 = None
        self._blur_den = None
        self._zone_pixel_count = 0
        self._prev_gray = None

    def should_run_detector(self, frame: Frame) -> bool:
        """Return True when the detector must run on this frame."""
        if not self._config.enabled:
            return True

        gray_raw = self._to_grayscale(frame.image)
        shape = (int(gray_raw.shape[0]), int(gray_raw.shape[1]))
        mask_bool, zone_pixel_count, mask_f32, blur_den = self._ensure_mask(shape)
        cur = self._blur_in_zone(gray_raw, mask_bool, zone_pixel_count, mask_f32, blur_den)

        prev_gray = self._prev_gray
        last_mono = self._last_inference_monotonic
        self._prev_gray = cur

        if (
            prev_gray is None
            or last_mono is None
            or prev_gray.shape != cur.shape
            or frame.monotonic_time < last_mono
        ):
            self._last_inference_monotonic = frame.monotonic_time
            return True

        if (frame.monotonic_time - last_mono) >= self._config.heartbeat_seconds:
            self._last_inference_monotonic = frame.monotonic_time
            return True

        if zone_pixel_count == 0:
            return False

        diff = np.abs(cur - prev_gray)
        changed_inside = int(np.count_nonzero((diff >= self._config.diff_threshold) & mask_bool))
        if (changed_inside / zone_pixel_count) >= self._config.min_changed_ratio:
            self._last_inference_monotonic = frame.monotonic_time
            return True

        return False

    def _ensure_mask(
        self,
        shape: tuple[int, int],
    ) -> tuple[NDArray[np.bool_], int, NDArray[np.float32] | None, NDArray[np.float32] | None]:
        if self._mask_shape == shape and self._zone_mask is not None:
            return (
                self._zone_mask,
                self._zone_pixel_count,
                self._zone_mask_f32,
                self._blur_den,
            )

        height, width = shape
        pixel_zone = self._zone.to_pixel_polygon(width, height)
        raw_vertices = [(vertex.x, vertex.y) for vertex in pixel_zone.vertices]
        clipped = _clip_polygon_to_rect(
            raw_vertices,
            min_x=-0.5,
            min_y=-0.5,
            max_x=width - 0.5,
            max_y=height - 0.5,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        if len(clipped) >= 3:
            polygon_points = np.rint(np.array(clipped, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(mask, [polygon_points], color=1)

        mask_bool: NDArray[np.bool_] = mask.astype(bool)
        pixel_count = int(np.count_nonzero(mask_bool))
        mask_f32: NDArray[np.float32] | None = None
        blur_den: NDArray[np.float32] | None = None
        if pixel_count > 0 and self._config.blur_kernel_size > 1:
            kernel = self._config.blur_kernel_size
            mask_f32 = mask_bool.astype(np.float32)
            blur_den = cv2.GaussianBlur(
                mask_f32,
                (kernel, kernel),
                0,
                borderType=cv2.BORDER_CONSTANT,
            ).astype(np.float32, copy=False)

        self._mask_shape = shape
        self._zone_mask = mask_bool
        self._zone_mask_f32 = mask_f32
        self._blur_den = blur_den
        self._zone_pixel_count = pixel_count
        return mask_bool, pixel_count, mask_f32, blur_den

    def _to_grayscale(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("Unsupported frame image dimensions for motion gating.")
        if image.ndim == 2:
            return image
        channels = image.shape[2]
        if channels == 1:
            return image[:, :, 0]
        if channels == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.uint8, copy=False)
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY).astype(np.uint8, copy=False)
        raise ValueError("Unsupported frame image dimensions for motion gating.")

    def _blur_in_zone(
        self,
        gray_raw: NDArray[np.uint8],
        mask_bool: NDArray[np.bool_],
        zone_pixel_count: int,
        mask_f32: NDArray[np.float32] | None,
        blur_den: NDArray[np.float32] | None,
    ) -> NDArray[np.float32]:
        gray_f32: NDArray[np.float32] = gray_raw.astype(np.float32)
        if (
            self._config.blur_kernel_size <= 1
            or zone_pixel_count == 0
            or mask_f32 is None
            or blur_den is None
        ):
            return gray_f32

        # Normalized masked Gaussian blur ensures outside-zone pixels contribute
        # exactly 0.0 to every inside-zone pixel, even when kernel > frame size.
        kernel = self._config.blur_kernel_size
        num = cv2.GaussianBlur(
            gray_f32 * mask_f32,
            (kernel, kernel),
            0,
            borderType=cv2.BORDER_CONSTANT,
        ).astype(np.float32, copy=False)
        blurred = np.zeros_like(num)
        np.divide(num, blur_den, out=blurred, where=mask_bool & (blur_den > 0.0))
        return blurred
