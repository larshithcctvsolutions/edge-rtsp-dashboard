"""
Active Camera Tamper & Lens Health Diagnostics.

Monitors video feeds for physical tampering, intentional occlusion,
defocus, blinding, and ambient lighting transitions:
1. Occlusion (spray-paint, lens cover, cardboard): near-zero luminance variance.
2. Blinding / Direct Glare (laser, spotlight): sustained extreme overexposure.
3. Severe Defocus / Smeared Lens: Laplacian blur variance below focus threshold.
4. Ambient Lux Estimation: day, dusk, night, or IR illuminator mode.

Maintains temporal persistence to avoid false alarms from transient shadows.
"""

import time
import cv2
import numpy as np
import threading
from typing import Dict, Any, Optional, Tuple


class CameraTamperDetector:
    def __init__(self, persistence_seconds: float = 3.0):
        self.persistence_seconds = persistence_seconds
        # State per camera: { camera_id -> {"start_ts": float, "type": str, "alerted": bool} }
        self._tamper_states: Dict[str, Dict[str, Any]] = {}
        self._last_checked: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._angle_reference = {}
        self._orb = None

    def _angle_changed(self, camera_id, gray, ambient_mode):
        if self._orb is None:
            self._orb = cv2.ORB_create(nfeatures=320)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 35:
            return False
        current = (np.float32([point.pt for point in keypoints]), descriptors)
        baseline = self._angle_reference.get(camera_id)
        if baseline is None or baseline[0] != ambient_mode:
            self._angle_reference[camera_id] = (ambient_mode, *current)
            return False

        _, old_points, old_desc = baseline
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(old_desc, descriptors, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
        if len(matches) < 24:
            return False
        source = np.float32([old_points[match.queryIdx] for match in matches])
        target = np.float32([current[0][match.trainIdx] for match in matches])
        transform, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if transform is None or inliers is None or int(inliers.sum()) < 20:
            return False
        fixed_points = source[inliers.ravel().astype(bool)]
        spread = np.ptp(fixed_points, axis=0)
        height, width = gray.shape
        if spread[0] < width * .35 or spread[1] < height * .25:
            return False
        center = np.array([width / 2, height / 2])
        shift = np.linalg.norm(transform[:, :2] @ center + transform[:, 2] - center)
        angle = abs(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
        return bool(shift >= min(width, height) * .075 or angle >= 5)

    def analyze_frame(self, camera_id: str, frame: np.ndarray,
                      now: Optional[float] = None) -> Dict[str, Any]:
        """
        Analyze an RTSP video frame for visual tampering and ambient lighting.
        Uses a downscaled grayscale thumbnail (160x90) for sub-millisecond execution.
        """
        current_time = time.time() if now is None else now
        if frame is None or frame.size == 0:
            return {"tampered": False, "tamper_type": None, "ambient_mode": "offline"}

        with self._lock:
            # Throttle analysis to once every 1.0 second per camera
            last_t = self._last_checked.get(camera_id, 0.0)
            if current_time - last_t < 1.0 and camera_id in self._tamper_states:
                cached = self._tamper_states[camera_id]
                return {
                    "tampered": cached.get("confirmed", False),
                    "tamper_type": cached.get("type"),
                    "detail": cached.get("detail", ""),
                    "ambient_mode": cached.get("ambient_mode", "day")
                }

            self._last_checked[camera_id] = current_time

        try:
            # Downscale for ultra-fast diagnostics (< 0.5ms)
            thumb = cv2.resize(frame, (320, 180))
            if len(thumb.shape) == 3:
                gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
            else:
                gray = thumb

            mean_lum = float(gray.mean())
            std_lum = float(gray.std())
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            # ── 1. Ambient Lighting Classification ──
            if mean_lum < 35.0:
                ambient_mode = "night"
            elif mean_lum < 75.0:
                ambient_mode = "dusk"
            else:
                ambient_mode = "day"

            # ── 2. Tamper Heuristics ──
            raw_tamper_type = None
            detail = ""

            # Check A: Total Occlusion / Spray Paint (near-zero contrast or total black)
            if std_lum < 6.5 and mean_lum < 40.0:
                raw_tamper_type = "lens_covered"
                detail = f"Camera lens is covered or spray-painted (variance {std_lum:.1f})"
            elif std_lum < 4.0:
                raw_tamper_type = "lens_obscured"
                detail = f"Uniform obstruction detected (uniformity std={std_lum:.1f})"
            # Check B: Blinding / High-Power Glare
            elif mean_lum > 248.0 and std_lum < 8.0:
                raw_tamper_type = "camera_blinded"
                detail = f"Direct blinding glare detected (brightness {mean_lum:.1f})"
            # Check C: Severe Defocus (blurred or knocked out of alignment during daytime/dusk)
            elif ambient_mode in ("day", "dusk") and laplacian_var < 15.0 and std_lum > 15.0:
                raw_tamper_type = "severe_defocus"
                detail = f"Severe optical defocus / smear (focus score {laplacian_var:.1f})"

            if not raw_tamper_type and self._angle_changed(camera_id, gray, ambient_mode):
                raw_tamper_type = "camera_angle_changed"
                detail = "Persistent shift in fixed scene features"

            with self._lock:
                # ── 3. Multi-second Persistence Filter ──
                state = self._tamper_states.setdefault(camera_id, {
                    "start_ts": 0.0,
                    "type": None,
                    "confirmed": False,
                    "detail": "",
                    "ambient_mode": ambient_mode
                })
                state["ambient_mode"] = ambient_mode

                if raw_tamper_type:
                    if state["type"] == raw_tamper_type:
                        elapsed = current_time - state["start_ts"]
                        if elapsed >= self.persistence_seconds:
                            state["confirmed"] = True
                            state["detail"] = detail
                    else:
                        state["type"] = raw_tamper_type
                        state["start_ts"] = current_time
                        state["confirmed"] = False
                        state["detail"] = detail
                else:
                    # Scene returned to normal
                    state["type"] = None
                    state["start_ts"] = 0.0
                    state["confirmed"] = False
                    state["detail"] = ""

                return {
                    "tampered": state["confirmed"],
                    "tamper_type": state["type"] if state["confirmed"] else None,
                    "detail": state["detail"],
                    "ambient_mode": ambient_mode,
                    "mean_lum": round(mean_lum, 1),
                    "std_lum": round(std_lum, 1),
                    "laplacian_var": round(laplacian_var, 1)
                }

        except Exception as exc:
            return {"tampered": False, "tamper_type": None, "ambient_mode": "day", "error": str(exc)}

    def reset(self, camera_id: Optional[str] = None):
        with self._lock:
            if camera_id:
                self._tamper_states.pop(camera_id, None)
                self._last_checked.pop(camera_id, None)
                self._angle_reference.pop(camera_id, None)
            else:
                self._tamper_states.clear()
                self._last_checked.clear()
                self._angle_reference.clear()


camera_tamper_detector = CameraTamperDetector()
