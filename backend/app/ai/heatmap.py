"""Activity heatmap accumulator: records person centroids per camera and
renders a coloured heatmap PNG. Pure CPU, no model changes.

Kept in-process (resets on restart) to stay lightweight; a future
enhancement could persist counts to SQLite for cross-session history.
"""

import time
import threading
import numpy as np
import cv2


class _Accumulator:
    def __init__(self, max_points: int = 5000, decay_seconds: float = 3600.0):
        self.max_points = max_points
        self.decay_seconds = decay_seconds
        self.points = []  # list of (t, cx, cy) in normalised 0..1 coords
        self.lock = threading.Lock()

    def add(self, cx: float, cy: float, now: float = None):
        now = now if now is not None else time.time()
        with self.lock:
            self.points.append((now, float(cx), float(cy)))
            # Trim old + overflow
            cutoff = now - self.decay_seconds
            self.points = [p for p in self.points if p[0] >= cutoff]
            if len(self.points) > self.max_points:
                self.points = self.points[-self.max_points:]

    def render(self, width: int, height: int) -> "np.ndarray":
        with self.lock:
            pts = list(self.points)
        heat = np.zeros((height, width), dtype=np.float32)
        if not pts:
            colored = np.full((height, width, 3), 20, dtype=np.uint8)
            return colored

        now = time.time()
        r = max(8, min(width, height) // 25)
        # Precompute Gaussian kernel once
        k_size = 2 * r + 1
        ky, kx = np.ogrid[-r:r+1, -r:r+1]
        kernel = np.exp(-(kx * kx + ky * ky) / (2.0 * (r / 2.5) ** 2)).astype(np.float32)

        for t, cx, cy in pts:
            age = now - t
            weight = max(0.05, 1.0 - age / self.decay_seconds)
            px = int(cx * (width - 1))
            py = int(cy * (height - 1))
            if 0 <= px < width and 0 <= py < height:
                y0, y1 = max(0, py - r), min(height, py + r + 1)
                x0, x1 = max(0, px - r), min(width, px + r + 1)
                ky0, ky1 = (y0 - (py - r)), (y1 - (py - r))
                kx0, kx1 = (x0 - (px - r)), (x1 - (px - r))
                heat[y0:y1, x0:x1] += kernel[ky0:ky1, kx0:kx1] * weight

        if heat.max() > 0:
            heat = heat / heat.max()
        heat_u8 = (heat * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        # Make zero regions transparent-ish by darkening
        mask = (heat_u8 == 0)
        colored[mask] = (20, 20, 20)
        return colored


class HeatmapAccumulator:
    def __init__(self):
        self._accs = {}
        self._lock = threading.Lock()

    def _get(self, camera_id: str) -> _Accumulator:
        with self._lock:
            if camera_id not in self._accs:
                self._accs[camera_id] = _Accumulator()
            return self._accs[camera_id]

    def add(self, camera_id: str, cx: float, cy: float, now: float = None):
        self._get(camera_id).add(cx, cy, now)

    def render(self, camera_id: str, width: int = 640, height: int = 360) -> "np.ndarray":
        return self._get(camera_id).render(width, height)

    def clear(self, camera_id: str = None):
        with self._lock:
            if camera_id is None:
                self._accs.clear()
            else:
                self._accs.pop(camera_id, None)


heatmap = HeatmapAccumulator()
"""Module-level singleton used by main.py and the API."""
