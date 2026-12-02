"""
Open-Source Person Re-Identification (ReID) & Multi-Camera Deduplication Engine.

Provides robust, real-time cross-camera person tracking and duplicate alert suppression
without requiring clear frontal faces. Uses multi-zone spatial HSV color pyramids,
clothing appearance descriptors, and spatio-temporal transit tracking.
"""

import time
import threading
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
import cv2
import numpy as np


_neural_reid_model = None
_neural_reid_lock = threading.Lock()
_neural_reid_attempted = False


def _get_neural_reid_model():
    """Lazily load the OpenVINO Deep ReID 512-d feature descriptor."""
    global _neural_reid_model, _neural_reid_attempted
    if _neural_reid_attempted:
        return _neural_reid_model
    with _neural_reid_lock:
        if not _neural_reid_attempted:
            _neural_reid_attempted = True
            try:
                import openvino as ov
                from app.core.config import PROJECT_ROOT
                xml = PROJECT_ROOT / "weights" / "reid" / "reid.xml"
                bin_f = PROJECT_ROOT / "weights" / "reid" / "reid.bin"
                if xml.is_file():
                    core = ov.Core()
                    model = core.read_model(model=str(xml), weights=str(bin_f) if bin_f.is_file() else None)
                    _neural_reid_model = core.compile_model(model, "CPU")
                    print(f"[ReID] Loaded Deep Neural ReID model from {xml}")
            except Exception as e:
                print(f"[ReID] OpenVINO neural ReID not available ({e}), using HSV spatial pyramid")
                _neural_reid_model = None
    return _neural_reid_model


def extract_appearance_features(person_crop: np.ndarray, bbox: Optional[List[float]] = None) -> Optional[Dict[str, Any]]:
    """
    Extract a normalized appearance descriptor and clothing colors from a person crop.
    Uses deep neural ReID (512-d embedding) when available, combined with multi-zone HSV color pyramids.
    """
    if person_crop is None or person_crop.size == 0:
        return None

    h, w = person_crop.shape[:2]
    if h < 24 or w < 12:
        return None

    # ── 0. Deep Neural ReID Embedding (OpenVINO 512-d) ──────────────────────────
    neural_vector = None
    neural_model = _get_neural_reid_model()
    if neural_model is not None and h >= 32 and w >= 16:
        try:
            # ReID model input: (1, 3, 256, 128) float32 RGB
            reid_crop = cv2.resize(person_crop, (128, 256), interpolation=cv2.INTER_LINEAR)
            rgb_crop = cv2.cvtColor(reid_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb_crop, (2, 0, 1))[None, ...]
            res = neural_model([blob])
            neural_out = res[0].flatten() if 0 in res or isinstance(res, (list, tuple)) else list(res.values())[0].flatten()
            neural_out = np.nan_to_num(neural_out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            n_norm = np.linalg.norm(neural_out)
            if n_norm > 1e-6 and np.isfinite(n_norm):
                neural_vector = (neural_out / n_norm).astype(np.float32)
        except Exception:
            neural_vector = None

    # Resize to standard aspect ratio for invariant histogram spatial bins
    standard_crop = cv2.resize(person_crop, (64, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(standard_crop, cv2.COLOR_BGR2HSV)

    # ── 1. Vertical Multi-Zone Decomposition (Head/Shoulders, Torso/Waist, Legs/Shoes) ──
    # Zone 1: Upper body (Head / Shoulders / Chest) ~ 5% to 40%
    # Zone 2: Middle body (Torso / Waist / Hips)    ~ 40% to 75%
    # Zone 3: Lower body (Legs / Pants / Shoes)     ~ 75% to 98%
    z1 = hsv[int(128 * 0.05):int(128 * 0.40), 8:56]
    z2 = hsv[int(128 * 0.40):int(128 * 0.75), 8:56]
    z3 = hsv[int(128 * 0.75):int(128 * 0.98), 8:56]
    # Torso/garment sampling: 18% to 50% for chest/torso (avoids head/hair),
    # and 54% to 88% for lower body/pants (avoids shoes and ground shadow)
    z1_bgr = standard_crop[int(128 * 0.18):int(128 * 0.50), 10:54]
    z3_bgr = standard_crop[int(128 * 0.54):int(128 * 0.88), 10:54]

    def _zone_hist(zone_img: np.ndarray) -> np.ndarray:
        if zone_img.size == 0:
            return np.zeros(136, dtype=np.float32)
        # 2D Joint Hue-Saturation histogram (16 Hue bins x 8 Saturation bins = 128 bins)
        hs_hist = cv2.calcHist([zone_img], [0, 1], None, [16, 8], [0, 180, 0, 256])
        # Apply Gaussian smoothing to absorb camera white-balance and lighting variations
        hs_smoothed = cv2.GaussianBlur(hs_hist, (3, 3), 1.0).flatten()

        # 1D Value histogram (8 bins) to distinguish light/dark clothing
        v_hist = cv2.calcHist([zone_img], [2], None, [8], [0, 256]).flatten()
        v_smoothed = np.convolve(v_hist, [0.25, 0.5, 0.25], mode="same")

        combined = np.concatenate([hs_smoothed, v_smoothed]).astype(np.float32)
        norm = np.linalg.norm(combined)
        return combined / norm if norm > 1e-6 else combined

    feat1 = _zone_hist(z1)
    feat2 = _zone_hist(z2)
    feat3 = _zone_hist(z3)
    full_vector = np.concatenate([feat1, feat2, feat3])
    vector_norm = np.linalg.norm(full_vector)
    if vector_norm > 1e-6:
        full_vector = full_vector / vector_norm

    # ── 2. Dominant Clothing Colors ──
    from app.ai.attributes import dominant_garment_color, illuminant_gains
    gains = illuminant_gains(person_crop)

    def _dominant_color_name(zone_bgr: np.ndarray) -> str:
        return dominant_garment_color(zone_bgr, gains=gains) or "unknown"

    upper_color = _dominant_color_name(z1_bgr)
    lower_color = _dominant_color_name(z3_bgr)

    aspect_ratio = round(float(h) / max(1.0, float(w)), 2)

    return {
        "vector": full_vector,
        "neural_vector": neural_vector,
        "upper_color": upper_color,
        "lower_color": lower_color,
        "aspect_ratio": aspect_ratio,
        "crop_area": int(h * w),
    }


def compute_appearance_similarity(feat1: Dict[str, Any], feat2: Dict[str, Any]) -> float:
    """
    Compute comprehensive appearance similarity score [0.0 to 1.0] between two person detections.
    Combines deep neural ReID embeddings (or spatial HSV color pyramids) with discrete clothing color agreements.
    """
    if not feat1 or not feat2:
        return 0.0

    # 1. Upper and lower body clothing color compatibility
    _COMPATIBLE_PAIRS = {
        frozenset({"black", "gray"}),
        frozenset({"white", "gray"}),
        frozenset({"blue", "black"}),
        frozenset({"blue", "purple"}),
        frozenset({"red", "orange"}),
        frozenset({"red", "pink"}),
        frozenset({"orange", "brown"}),
        frozenset({"red", "brown"}),
        frozenset({"yellow", "orange"}),
        frozenset({"green", "gray"}),
    }

    u1 = str(feat1.get("upper_color", "unknown")).lower()
    u2 = str(feat2.get("upper_color", "unknown")).lower()
    l1 = str(feat1.get("lower_color", "unknown")).lower()
    l2 = str(feat2.get("lower_color", "unknown")).lower()

    if u1 != "unknown" and u2 != "unknown":
        if u1 == u2:
            c_upper_match = 1.0
            conflict_penalty = 0.0
        elif frozenset({u1, u2}) in _COMPATIBLE_PAIRS:
            c_upper_match = 0.5
            conflict_penalty = 0.0
        else:
            c_upper_match = 0.0
            conflict_penalty = 0.15
    else:
        c_upper_match = 0.0
        conflict_penalty = 0.0

    lower_conflict_penalty = 0.0
    if l1 != "unknown" and l2 != "unknown":
        if l1 == l2:
            c_lower_match = 1.0
        elif frozenset({l1, l2}) in _COMPATIBLE_PAIRS:
            c_lower_match = 0.5
        else:
            c_lower_match = 0.0
            lower_conflict_penalty = 0.10 if conflict_penalty > 0 else 0.05
    else:
        c_lower_match = 0.0

    # 2. Aspect ratio consistency (prevents matching children with adults or extreme angles)
    ar1 = feat1.get("aspect_ratio", 2.0)
    ar2 = feat2.get("aspect_ratio", 2.0)
    ar_diff = abs(ar1 - ar2)
    ar_penalty = max(0.0, (ar_diff - 0.6) * 0.15) if ar_diff > 0.6 else 0.0

    # 3. Deep Neural ReID Cosine Similarity if both features have neural vectors
    nv1 = feat1.get("neural_vector")
    nv2 = feat2.get("neural_vector")
    if nv1 is not None and nv2 is not None:
        try:
            nv1_clean = np.nan_to_num(np.asarray(nv1, dtype=np.float32), nan=0.0)
            nv2_clean = np.nan_to_num(np.asarray(nv2, dtype=np.float32), nan=0.0)
            norm1 = float(np.linalg.norm(nv1_clean))
            norm2 = float(np.linalg.norm(nv2_clean))
            if norm1 > 1e-6 and norm2 > 1e-6:
                neural_sim = float(np.dot(nv1_clean / norm1, nv2_clean / norm2))
            else:
                neural_sim = 0.0
            neural_sim = max(0.0, min(1.0, neural_sim))
            # Deep neural embedding is the primary invariant metric descriptor.
            # When neural_sim is confident (>= 0.70), color conflict penalty is halved
            total_color_penalty = conflict_penalty + lower_conflict_penalty
            effective_penalty = total_color_penalty * 0.5 if neural_sim >= 0.70 else total_color_penalty
            # Strictly bounded convex combination to prevent score inflation
            total_score = (0.80 * neural_sim) + (0.12 * c_upper_match) + (0.08 * c_lower_match) - ar_penalty - effective_penalty
            return round(float(max(0.0, min(1.0, total_score))), 3)
        except Exception:
            pass

    # 4. Fallback: Cosine similarity of multi-zone color pyramids
    v1 = feat1.get("vector")
    v2 = feat2.get("vector")
    if v1 is None or v2 is None:
        return 0.0

    cosine_sim = float(np.dot(v1, v2))
    cosine_sim = max(0.0, min(1.0, cosine_sim))

    # Convex combination for multi-zone color histograms: prevents arbitrary false matches
    total_score = (0.75 * cosine_sim) + (0.15 * c_upper_match) + (0.10 * c_lower_match) - ar_penalty - conflict_penalty - lower_conflict_penalty
    return round(float(max(0.0, min(1.0, total_score))), 3)


def _get_camera_stream(cam_id: str) -> str:
    try:
        from app.core.config import settings
        cam = next((c for c in getattr(settings, 'cameras', []) if c.id == cam_id), None)
        return str(getattr(cam, 'rtsp_url', '')) if cam else ''
    except Exception:
        return ''


class ReIDDeduplicator:
    """
    Site-wide real-time person deduplication across all edge cameras.
    Keeps a rolling buffer of recent person appearances and transit times.
    """

    def __init__(self, max_history: int = 1000):
        self._lock = threading.Lock()
        # Rolling window of recent person detections: list of records
        self._history = deque(maxlen=max_history)

    def check_duplicate(
        self,
        camera_id: str,
        feat: Dict[str, Any],
        subject_id: Optional[str] = None,
        now: Optional[float] = None,
        cross_cam_cooldown: float = 120.0,
        same_cam_cooldown: float = 900.0,
        sim_threshold: float = 0.60,
        site_wide_mode: bool = False,
        direction: Optional[str] = None
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Check if the person is a duplicate of a recently alerted person on ANY camera.

        Returns:
            (is_duplicate: bool, matched_event_id: Optional[str], match_reason: Optional[str])
        """
        if now is None:
            now = time.time()

        current_stream = _get_camera_stream(camera_id)

        with self._lock:
            # 1. Verified facial identity or face cluster match across cameras
            if subject_id:
                for rec in reversed(self._history):
                    if rec.get("subject_id") != subject_id:
                        continue
                    rec_stream = _get_camera_stream(rec["camera_id"])
                    is_same_cam = (rec["camera_id"] == camera_id) or (
                        bool(current_stream) and current_stream == rec_stream
                    )
                    cooldown = same_cam_cooldown if is_same_cam else cross_cam_cooldown
                    if (now - rec["timestamp"]) > cooldown:
                        continue
                    # Simultaneous camera guard: Two people on different cameras within 8s
                    # cannot be the same physical individual UNLESS cameras share the same RTSP stream
                    # or site_wide_mode is enabled.
                    if not is_same_cam and not site_wide_mode and (now - rec["timestamp"] < 8.0):
                        continue
                    if direction and rec.get("direction") and direction != rec["direction"]:
                        # The same person crossing the tripwire the other way is
                        # the exit of this visit, not a duplicate alert.
                        continue
                    scope = "Same camera" if is_same_cam else f"Cross-camera ({rec['camera_id']})"
                    return True, rec["event_id"], f"{scope} identity match ({subject_id})"

            if not feat:
                return False, None, None

            # 2. Appearance-based cross-camera & same-camera check
            best_match = None
            best_score = 0.0

            for rec in reversed(self._history):
                elapsed = now - rec["timestamp"]
                rec_stream = _get_camera_stream(rec["camera_id"])
                is_same_cam = (rec["camera_id"] == camera_id) or (
                    bool(current_stream) and current_stream == rec_stream
                )

                cooldown_limit = same_cam_cooldown if is_same_cam else cross_cam_cooldown
                if elapsed > cooldown_limit:
                    continue

                if not is_same_cam:
                    # If not same stream and not site-wide mode, enforce transit guard and subject_id check
                    if not site_wide_mode:
                        if elapsed < 8.0:
                            continue
                        if not subject_id:
                            continue

                if direction and rec.get("direction") and direction != rec["direction"]:
                    continue

                sim = compute_appearance_similarity(feat, rec["features"])
                effective_threshold = sim_threshold if is_same_cam else max(sim_threshold, 0.70)
                if sim >= effective_threshold and sim > best_score:
                    best_score = sim
                    best_match = rec

            if best_match:
                rec_stream = _get_camera_stream(best_match["camera_id"])
                is_same_cam = (best_match["camera_id"] == camera_id) or (
                    bool(current_stream) and current_stream == rec_stream
                )
                scope = "Same camera" if is_same_cam else f"Cross-camera ({best_match['camera_id']})"
                reason = f"{scope} ReID match ({int(best_score * 100)}% sim, {best_match['features'].get('upper_color')}/{best_match['features'].get('lower_color')})"
                return True, best_match["event_id"], reason

            return False, None, None

    def same_camera_continuation(self, camera_id, features, start, now, active_ids, verified_subject):
        """Find a recent, unambiguous passage on this camera using a neural descriptor."""
        if not features or features.get("neural_vector") is None:
            return None
        with self._lock:
            active_roots = {
                record["passage"]["root"] for record in self._history
                if record.get("passage") and record["event_id"] in active_ids
            }
            scores = {}
            passages = {}
            for record in self._history:
                passage = record.get("passage")
                if (not passage or record["camera_id"] != camera_id
                        or passage["root"] in active_roots
                        or not 0 <= start - passage["start"] < 900
                        or not 0 <= now - record["timestamp"] < 900
                        or record["features"].get("neural_vector") is None):
                    continue
                old_subject = passage["verified_subject"]
                if old_subject and verified_subject and old_subject != verified_subject:
                    continue
                score = compute_appearance_similarity(features, record["features"])
                root = passage["root"]
                if score > scores.get(root, 0):
                    scores[root] = score
                    passages[root] = passage
            ranked = sorted(scores, key=scores.get, reverse=True)
            if not ranked or scores[ranked[0]] < 0.90:
                return None
            if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < 0.08:
                return None
            return passages[ranked[0]].copy()

    def register_alert(
        self,
        event_id: str,
        camera_id: str,
        feat: Dict[str, Any],
        subject_id: Optional[str] = None,
        timestamp: Optional[float] = None,
        direction: Optional[str] = None,
        passage: Optional[Dict[str, Any]] = None,
    ):
        """Register a confirmed alert, or refresh a still-active presence.

        Updating in place (instead of appending) keeps one record per presence:
        a track that fragments after several minutes is still suppressed, while
        the history cannot fill up with the same event id.
        """
        if timestamp is None:
            timestamp = time.time()

        with self._lock:
            for record in self._history:
                if record["event_id"] == event_id:
                    record.update(camera_id=camera_id, features=feat,
                                  subject_id=subject_id or record.get("subject_id"),
                                  timestamp=timestamp,
                                  direction=direction or record.get("direction"))
                    if passage:
                        record["passage"] = passage
                    return
            self._history.append({
                "event_id": event_id,
                "camera_id": camera_id,
                "features": feat,
                "subject_id": subject_id,
                "timestamp": timestamp,
                "direction": direction,
                "passage": passage or {},
            })

    def clear(self):
        with self._lock:
            self._history.clear()


# Global Singleton Deduplicator instance
reid_deduplicator = ReIDDeduplicator()
