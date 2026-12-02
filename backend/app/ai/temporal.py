"""Multi-frame temporal confirmation and flame flicker filtering for critical hazards."""

from collections import deque
import threading
import time
from typing import Dict, Tuple, Optional

import cv2
import numpy as np


HAZARD_CLASSES = frozenset({"fire", "smoke", "gun", "knife", "stick", "weapon", "scissors", "falldown", "fall"})


def _crop_warm_signature(frame: Optional[np.ndarray], bbox) -> Optional[np.ndarray]:
    if frame is None or not bbox or len(bbox) < 4:
        return None
    fh, fw = frame.shape[:2]
    x, y, w, h = [int(float(v)) for v in bbox[:4]]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + max(4, w))
    y2 = min(fh, y + max(4, h))
    if x2 <= x1 + 3 or y2 <= y1 + 3:
        return None
    crop = cv2.resize(frame[y1:y2, x1:x2], (16, 16), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _center_dist_norm(b1, b2) -> float:
    x1, y1, w1, h1 = [float(v) for v in b1[:4]]
    x2, y2, w2, h2 = [float(v) for v in b2[:4]]
    dx = (x1 + w1 / 2.0) - (x2 + w2 / 2.0)
    dy = (y1 + h1 / 2.0) - (y2 + h2 / 2.0)
    scale = max(24.0, w1, h1, w2, h2)
    return float(np.hypot(dx, dy) / scale)


class HazardConfirmationGate:
    """Require consistent multi-frame sightings before escalating single-frame hazard spikes."""

    def __init__(self):
        self._lock = threading.Lock()
        self._history: Dict[Tuple[str, str], deque] = {}

    def clear(self, camera_id: Optional[str] = None):
        with self._lock:
            if camera_id is None:
                self._history.clear()
            else:
                for k in [k for k in self._history if k[0] == camera_id]:
                    self._history.pop(k, None)

    def should_confirm(
        self,
        camera_id: str,
        class_name: str,
        bbox,
        frame: Optional[np.ndarray] = None,
        *,
        now: Optional[float] = None,
        min_hits: int = 2,
        window_seconds: float = 3.0,
        confidence: float = 0.0,
    ) -> Tuple[bool, str]:
        """Return (confirmed, reason). High-confidence static warm blobs for fire are checked for flicker."""
        cls_l = (class_name or "").strip().lower()
        if cls_l not in HAZARD_CLASSES:
            return True, "non_hazard"
        t = time.time() if now is None else float(now)
        hits_needed = max(1, int(min_hits))
        if hits_needed <= 1:
            return True, "single_frame"

        sig = _crop_warm_signature(frame, bbox) if cls_l == "fire" else None
        key = (camera_id, "fire" if cls_l == "fire" else cls_l)
        with self._lock:
            buf = self._history.setdefault(key, deque(maxlen=16))
            # Prune stale hits outside the sliding window
            while buf and (t - buf[0]["t"]) > window_seconds:
                buf.popleft()
            buf.append({"t": t, "bbox": list(bbox or [0, 0, 0, 0]), "sig": sig, "conf": float(confidence or 0.0)})

            # Count hits spatially near the latest detection
            nearby = [h for h in buf if not bbox or not h["bbox"] or _center_dist_norm(h["bbox"], bbox) <= 1.5]
            if len(nearby) < hits_needed:
                return False, f"awaiting_temporal_consensus ({len(nearby)}/{hits_needed})"

            # Static orange objects indoors (blankets/lamps) stay pixel-identical across frames; real flames flicker.
            if cls_l == "fire" and float(confidence or 0.0) < 0.88:
                sigs = [h["sig"] for h in nearby if h["sig"] is not None]
                if len(sigs) >= 2:
                    mean_delta = max(float(np.mean(np.abs(sigs[-1] - s))) for s in sigs[:-1])
                    if mean_delta < 1.8:
                        return False, f"static_warm_object (delta={mean_delta:.2f})"

            return True, f"confirmed ({len(nearby)}/{hits_needed})"


hazard_confirmation_gate = HazardConfirmationGate()
