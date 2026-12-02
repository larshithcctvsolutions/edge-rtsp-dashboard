"""Person crops with context padding so the head is not clipped at the bbox edge.

A detector box is tight around the visible body. Cropping it exactly for a face
attempt or a review thumbnail often leaves the forehead or the whole head out,
especially when a person enters from the top of the frame. Adding context above
the box (and a little at the sides/bottom) keeps the face inside the crop that
YuNet and the operator see.
"""

from typing import Optional, Sequence, Tuple

import numpy as np

SIDE_PAD = 0.16
TOP_PAD = 0.38
BOTTOM_PAD = 0.10


def padded_bbox(
    bbox: Sequence[float],
    frame_shape: Tuple[int, ...],
    side: float = SIDE_PAD,
    top: float = TOP_PAD,
    bottom: float = BOTTOM_PAD,
) -> Optional[Tuple[int, int, int, int]]:
    """Return an (x, y, w, h) box expanded around a person detection."""
    if bbox is None or len(bbox) != 4 or len(frame_shape) < 2:
        return None
    try:
        x, y, w, h = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite([x, y, w, h])) or w <= 1 or h <= 1:
        return None
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    x1 = max(0, int(round(x - w * max(0.0, side))))
    y1 = max(0, int(round(y - h * max(0.0, top))))
    x2 = min(frame_w, int(round(x + w + w * max(0.0, side))))
    y2 = min(frame_h, int(round(y + h + h * max(0.0, bottom))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2 - x1, y2 - y1


def padded_person_crop(
    frame: np.ndarray,
    bbox: Sequence[float],
    side: float = SIDE_PAD,
    top: float = TOP_PAD,
    bottom: float = BOTTOM_PAD,
) -> Optional[np.ndarray]:
    """Crop a person with head-room padding; returns None for an unusable crop."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if bbox is None or len(bbox) != 4:
        return frame
    box = padded_bbox(bbox, frame.shape[:2], side=side, top=top, bottom=bottom)
    if box is None:
        return None
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w]
    return crop if crop.size else None


def padded_person_view(
    frame: np.ndarray,
    bbox: Sequence[float],
    side: float = 0.45,
    top: float = 0.50,
    bottom: float = 0.12,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float, float, float]]]:
    """Crop a person and return the person box in the crop's coordinates.

    Wide side padding is needed when a detector box lags a turning person: the
    face can sit just outside the body box even though it is the same person.
    Callers pair the returned ``near_box`` with head-zone face association so
    an adjacent person's face is still rejected.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None, None
    if bbox is None or len(bbox) != 4:
        return None, None
    box = padded_bbox(bbox, frame.shape[:2], side=side, top=top, bottom=bottom)
    if box is None:
        return None, None
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w]
    if not crop.size:
        return None, None
    bx, by, bw, bh = (float(value) for value in bbox)
    return crop, (bx - x, by - y, bw, bh)
