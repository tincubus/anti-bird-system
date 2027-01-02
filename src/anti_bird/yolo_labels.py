"""Shared stdlib-only parser for normalized YOLO detection label lines."""

from __future__ import annotations

import math
import re

_NON_NEG_INT_PATTERN = re.compile(r"[0-9]+")


def parse_yolo_line(raw_line: str) -> tuple[int, float, float, float, float] | None:
    """Parse one YOLO label line into `(class_id, cx, cy, box_w, box_h)`.

    Returns `None` for blank lines and raises `ValueError` with a short detail
    string on malformed fields, oversized class IDs, underscore float literals,
    non-finite values, or out-of-range normalized box coordinates.
    """
    stripped = raw_line.strip()
    if not stripped:
        return None
    parts = stripped.split()
    if len(parts) != 5:
        raise ValueError("expected 5 fields")
    raw_class_id = parts[0]
    if not _NON_NEG_INT_PATTERN.fullmatch(raw_class_id):
        raise ValueError("class_id must be a non-negative integer")
    try:
        class_id = int(raw_class_id)
    except ValueError:
        raise ValueError("class_id exceeds supported integer length") from None
    coord_tokens = parts[1:]
    if any("_" in token for token in coord_tokens):
        raise ValueError("coordinates must be finite numbers")
    try:
        cx, cy, box_w, box_h = (float(token) for token in coord_tokens)
    except ValueError:
        raise ValueError("coordinates must be finite numbers") from None
    if not all(math.isfinite(val) for val in (cx, cy, box_w, box_h)):
        raise ValueError("coordinates must be finite numbers")
    if not (
        0.0 <= cx <= 1.0
        and 0.0 <= cy <= 1.0
        and 0.0 < box_w <= 1.0
        and 0.0 < box_h <= 1.0
    ):
        raise ValueError("normalized cx/cy must be in [0, 1] and w/h in (0, 1]")
    return class_id, cx, cy, box_w, box_h
