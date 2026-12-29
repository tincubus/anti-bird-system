"""No-op offline ObjectDetector placeholder until the ONNX detector is wired."""

from __future__ import annotations

from collections.abc import Sequence

from anti_bird.domain import Detection, Frame


class StubDetector:
    """Returns no detections; placeholder used by offline replay until ONNX support lands."""

    def detect(self, frame: Frame) -> Sequence[Detection]:
        del frame
        return ()
