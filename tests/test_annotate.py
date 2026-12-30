from __future__ import annotations

import numpy as np
import pytest

from anti_bird.annotate import annotate_frame
from anti_bird.domain import BoundingBox, Detection, Point, Polygon


def _zone() -> Polygon:
    return Polygon(
        vertices=(
            Point(x=20.0, y=20.0),
            Point(x=100.0, y=20.0),
            Point(x=100.0, y=80.0),
            Point(x=20.0, y=80.0),
        )
    )


def test_annotate_frame_draws_protected_zone_without_mutating_caller_frame() -> None:
    original = np.zeros((120, 160, 3), dtype=np.uint8)
    snapshot_copy = original.copy()

    annotated = annotate_frame(original, _zone())

    assert np.array_equal(original, snapshot_copy)
    assert annotated.shape == (120, 160, 3)
    assert annotated.dtype == np.uint8
    # Polygon border and interior should be visibly painted.
    assert np.any(annotated[20, 60] != 0)
    assert np.any(annotated[50, 60] != 0)
    # Far corner well outside polygon and label should remain untouched.
    assert np.array_equal(annotated[115, 155], np.array([0, 0, 0], dtype=np.uint8))


def test_annotate_frame_draws_detections_and_clamps_to_tiny_and_edge_bounds() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    det_inside = Detection(
        label="bird",
        confidence=0.87,
        box=BoundingBox(x1=110.0, y1=10.0, x2=150.0, y2=60.0),
    )
    det_edge = Detection(
        label="person",
        confidence=0.95,
        box=BoundingBox(x1=0.0, y1=0.0, x2=200.0, y2=200.0),
    )

    annotated = annotate_frame(frame, _zone(), detections=(det_inside, det_edge))

    assert np.array_equal(frame, np.zeros((120, 160, 3), dtype=np.uint8))
    # Inside detection top edge (y=10, x=130) must be painted.
    assert np.any(annotated[10, 130] != 0)
    # Clamped edge detection corner (0, 0) and bottom-right (119, 159) must be painted.
    assert np.any(annotated[0, 0] != 0)
    assert np.any(annotated[119, 159] != 0)

    # Tiny frame must not crash when clamping labels.
    tiny = np.zeros((6, 6, 3), dtype=np.uint8)
    tiny_zone = Polygon(
        vertices=(Point(x=0.0, y=0.0), Point(x=5.0, y=0.0), Point(x=5.0, y=5.0))
    )
    tiny_out = annotate_frame(tiny, tiny_zone, detections=(det_edge,))
    assert tiny_out.shape == (6, 6, 3)


def test_annotate_frame_converts_grayscale_single_channel_and_bgra_to_bgr() -> None:
    zone = _zone()
    gray_2d = np.full((120, 160), 30, dtype=np.uint8)
    gray_3d = np.full((120, 160, 1), 30, dtype=np.uint8)
    bgra = np.full((120, 160, 4), 30, dtype=np.uint8)

    for image in (gray_2d, gray_3d, bgra):
        original_copy = image.copy()
        out = annotate_frame(image, zone)
        assert out.shape == (120, 160, 3)
        assert out.dtype == np.uint8
        assert np.array_equal(image, original_copy)
        assert np.any(out[20, 60] != np.array([30, 30, 30], dtype=np.uint8))


def test_annotate_frame_rejects_empty_wrong_dtype_and_invalid_channels() -> None:
    zone = _zone()
    bad_images: tuple[object, ...] = (
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((20, 20, 3), dtype=np.float32),
        np.zeros((20, 20, 2), dtype=np.uint8),
        np.zeros((20,), dtype=np.uint8),
    )
    for bad in bad_images:
        with pytest.raises(ValueError):
            annotate_frame(bad, zone)  # type: ignore[arg-type]


def test_annotate_frame_handles_1x1_and_read_only_arrays() -> None:
    one_by_one = np.zeros((1, 1, 3), dtype=np.uint8)
    one_by_one_zone = Polygon(
        vertices=(Point(x=0.0, y=0.0), Point(x=0.0, y=0.0), Point(x=0.0, y=0.0))
    )
    det = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=0.0, y1=0.0, x2=0.0, y2=0.0),
    )
    out_1x1 = annotate_frame(one_by_one, one_by_one_zone, detections=(det,))
    assert out_1x1.shape == (1, 1, 3)
    assert out_1x1.dtype == np.uint8

    readonly = np.zeros((120, 160, 3), dtype=np.uint8)
    readonly.flags.writeable = False
    out_ro = annotate_frame(readonly, _zone(), detections=(det,))
    assert out_ro.shape == (120, 160, 3)
    assert out_ro.flags.writeable is True
    assert np.any(out_ro[20, 60] != 0)
