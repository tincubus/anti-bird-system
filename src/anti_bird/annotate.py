"""Frame annotation helpers for Protected Zone and detection overlays."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from anti_bird.domain import Detection, Polygon

_ZONE_COLOR_BGR = (0, 220, 255)
_ZONE_FILL_BGR = (0, 200, 255)
_ZONE_FILL_ALPHA = 0.18
_DETECTION_COLOR_BGR = (0, 255, 0)
_LABEL_BG_BGR = (0, 0, 0)
_LABEL_TEXT_BGR = (255, 255, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_FONT_THICKNESS = 1


def to_bgr_copy(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return a clean 3-channel uint8 BGR copy without mutating image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Frame image must not be empty.")
    if image.dtype != np.uint8:
        raise ValueError("Frame image must have dtype uint8.")
    if image.ndim == 2:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
        if channels == 3:
            return image.copy()
        if channels == 4:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2BGR), dtype=np.uint8)
    raise ValueError("Frame image must have 2D grayscale or 3D 1/3/4-channel shape.")


def _clamp_int(value: float, low: int, high: int) -> int:
    return max(low, min(high, round(value)))


def _draw_clamped_label(
    canvas: NDArray[np.uint8],
    text: str,
    anchor_x: int,
    anchor_y: int,
    border_color: tuple[int, int, int],
) -> None:
    height, width = canvas.shape[:2]
    (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICKNESS)
    pad = 2
    box_w = text_w + pad * 2
    box_h = text_h + baseline + pad * 2

    x1 = max(0, min(width - 1, anchor_x))
    if x1 + box_w > width:
        x1 = max(0, width - box_w)
    y1 = max(0, min(height - 1, anchor_y - box_h))
    if y1 + box_h > height:
        y1 = max(0, height - box_h)

    x2 = min(width - 1, x1 + box_w)
    y2 = min(height - 1, y1 + box_h)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), _LABEL_BG_BGR, thickness=-1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, thickness=1)

    text_x = max(0, min(width - 1, x1 + pad))
    text_y = max(0, min(height - 1, y1 + pad + text_h))
    cv2.putText(
        canvas,
        text,
        (text_x, text_y),
        _FONT,
        _FONT_SCALE,
        _LABEL_TEXT_BGR,
        _FONT_THICKNESS,
        cv2.LINE_AA,
    )


def annotate_frame(
    image: NDArray[np.uint8],
    zone: Polygon,
    detections: Sequence[Detection] = (),
) -> NDArray[np.uint8]:
    """Return a BGR copy overlaid with the Protected Zone polygon and optional detections."""
    canvas = to_bgr_copy(image)
    height, width = canvas.shape[:2]
    pixel_zone = zone.to_pixel_polygon(width, height)

    pts = np.array(
        [
            [_clamp_int(vertex.x, 0, width - 1), _clamp_int(vertex.y, 0, height - 1)]
            for vertex in pixel_zone.vertices
        ],
        dtype=np.int32,
    ).reshape((-1, 1, 2))

    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], color=_ZONE_FILL_BGR)
    cv2.addWeighted(overlay, _ZONE_FILL_ALPHA, canvas, 1.0 - _ZONE_FILL_ALPHA, 0.0, dst=canvas)
    cv2.polylines(
        canvas,
        [pts],
        isClosed=True,
        color=_ZONE_COLOR_BGR,
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    zone_anchor_x = int(pts[:, 0, 0].min())
    zone_anchor_y = int(pts[:, 0, 1].min())
    _draw_clamped_label(canvas, "Protected Zone", zone_anchor_x, zone_anchor_y, _ZONE_COLOR_BGR)

    for detection in detections:
        x1 = _clamp_int(detection.box.x1, 0, width - 1)
        y1 = _clamp_int(detection.box.y1, 0, height - 1)
        x2 = _clamp_int(detection.box.x2, 0, width - 1)
        y2 = _clamp_int(detection.box.y2, 0, height - 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _DETECTION_COLOR_BGR, thickness=2)
        label = f"{detection.label} {detection.confidence:.2f}"
        _draw_clamped_label(canvas, label, x1, y1, _DETECTION_COLOR_BGR)

    return canvas
