"""
Model-aware detection filter.

Filters detections based on:
1. Whether the model is active (enabled in settings.active_models)
2. Per-model confidence threshold
3. Per-model alert class whitelist (if configured)
4. Legacy person/vehicle class-level filtering for the base model
"""

from typing import List, Dict, Any
import cv2
from app.core.config import settings
from app.ai.model_registry import MODEL_REGISTRY
from app.tracking.tracker import PERSON_CLASSES
from app.ai.attributes import person_weapon_candidate

MIN_FIRE_CONFIDENCE = 0.55


def night_state(cam, frame) -> bool:
    """Resolve a camera's day/night state; auto uses frame brightness (IR video).

    The frame is downscaled to a thumbnail so this costs well under a millisecond
    on the Pi, even at 1080p.
    """
    mode = getattr(cam, 'night_mode', 'auto') if cam is not None else 'auto'
    if mode == 'night':
        return True
    if mode == 'day' or frame is None:
        return False
    try:
        import cv2
        small = cv2.resize(frame, (160, 90))
        # Handle already-grayscale / IR frames (1-channel)
        if len(small.shape) == 2 or small.shape[2] == 1:
            gray = small if len(small.shape) == 2 else small[:, :, 0]
        else:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) < 55.0:
            return True
        # IR cameras can produce bright monochrome frames with dark subjects.
        if float(gray.std()) < 8.0:
            return False
        return small.ndim == 2 or small.shape[2] == 1 or (
            float(cv2.absdiff(small[:, :, 0], small[:, :, 1]).mean()) < 2.0
            and float(cv2.absdiff(small[:, :, 1], small[:, :, 2]).mean()) < 2.0
        )
    except Exception:
        return False


def enhance_night_frame(frame, clahe):
    """Lift local contrast while retaining the original image for evidence."""
    if frame.ndim == 2 or frame.shape[2] == 1:
        gray = frame if frame.ndim == 2 else frame[:, :, 0]
        return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    light, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((clahe.apply(light), a, b)), cv2.COLOR_LAB2BGR)


class DetectionFilter:
    def __init__(self):
        pass  # Re-reads settings live to pick up changes without restart

    def filter_detections(self, detections: List[Dict[str, Any]], camera_id: str = None,
                          frame_shape: tuple = None, is_night: bool = False) -> List[Dict[str, Any]]:
        """
        Filter a list of detections from ALL models.
        Each detection must have a 'model_id' key.
        Returns only detections that pass all filters.
        """
        # Determine allowed models, allowed classes, and active zones for this camera
        allowed_models = set(settings.active_models or ["person_vehicle"])
        allowed_classes = None
        blocked_scene_classes = set()
        exclusion_boxes = []
        cam_zones = []
        has_tripwires = False
        cam_cfg = None
        person_confidence_override = None
        min_height_ratio = 0.0
        max_aspect_ratio = 0.0
        if camera_id:
            for cam in settings.cameras:
                if cam.id == camera_id:
                    cam_cfg = cam
                    if cam.model_ids is not None:
                        allowed_models = set(cam.model_ids)
                    if cam.allowed_classes is not None:
                        allowed_classes = {c.lower() for c in cam.allowed_classes}
                    else:
                        scene_profile = (getattr(cam, 'scene_profile', 'custom') or 'custom').lower()
                        if scene_profile == 'indoor':
                            blocked_scene_classes = {
                                'car', 'motorcycle', 'truck', 'bus', 'bicycle',
                                'airplane', 'train', 'boat',
                            }
                        elif scene_profile == 'warehouse':
                            blocked_scene_classes = {
                                'cat', 'dog', 'bird', 'horse', 'sheep', 'cow',
                                'elephant', 'bear', 'zebra', 'giraffe',
                                'airplane', 'train', 'boat',
                            }
                    exclusion_boxes = list(getattr(cam, 'exclusion_boxes', []) or [])
                    cam_zones = getattr(cam, 'zones', [])
                    has_tripwires = bool(getattr(cam, 'tripwires', []))
                    person_confidence_override = (
                        getattr(cam, 'night_person_confidence', None) if is_night
                        else getattr(cam, 'day_person_confidence', None))
                    min_height_ratio = float(getattr(cam, 'min_person_height_ratio', 0.0) or 0.0)
                    max_aspect_ratio = float(getattr(cam, 'max_person_aspect_ratio', 0.0) or 0.0)
                    break

        from app.ai.zones import FULL_FRAME_ALERT_CLASSES, ZoneEvaluator

        filtered = []
        person_boxes = [
            d["bbox"] for d in detections
            if d.get("model_id") == "person_vehicle"
            and d.get("class_name", "").lower() in PERSON_CLASSES
            and d.get("confidence", 0) >= 0.50
            and len(d.get("bbox") or []) == 4
        ]
        for det in detections:
            model_id = det.get("model_id", "person_vehicle")
            class_name = det.get("class_name", "").lower()
            conf = det.get("confidence", 0.0)
            if class_name in {"gun", "knife", "stick", "weapon", "scissors"} and not person_weapon_candidate(det, person_boxes):
                continue

            # Skip detections from models not allowed on this camera
            if model_id not in allowed_models:
                continue

            if blocked_scene_classes and class_name in blocked_scene_classes:
                continue

            # Strict camera-level class whitelist (e.g. only persons for indoor cameras)
            if allowed_classes is not None and class_name not in allowed_classes:
                # If 'person' is in allowed_classes, also allow person roles, sub-classes, and face/pose detections
                is_person_match = (
                    'person' in allowed_classes
                    and (class_name in PERSON_CLASSES or class_name in ('face', 'persondetected', 'falldown', 'fall'))
                )
                if not is_person_match:
                    continue

            model_info = MODEL_REGISTRY.get(model_id, {})
            model_cfg = settings.model_configs.get(model_id)

            cfg_enabled = model_cfg.get('enabled', True) if isinstance(model_cfg, dict) else getattr(model_cfg, 'enabled', True)
            if not cfg_enabled:
                continue

            # Per-model confidence threshold. A camera-level day/night person
            # threshold replaces it for that camera only, so IR footage can use a
            # lower cutoff without weakening every other camera and class.
            if class_name in PERSON_CLASSES and person_confidence_override is not None:
                min_conf = float(person_confidence_override)
            elif model_cfg:
                min_conf = model_cfg.get('confidence_threshold') if isinstance(model_cfg, dict) else getattr(model_cfg, 'confidence_threshold', 0.45)
            else:
                min_conf = model_info.get("confidence_threshold", 0.45)

            if conf < min_conf:
                continue
            if model_id == "fire_smoke" and class_name == "fire" and conf < MIN_FIRE_CONFIDENCE:
                continue

            # Per-model alert class whitelist
            cfg_alerts = model_cfg.get('alert_classes') if isinstance(model_cfg, dict) else getattr(model_cfg, 'alert_classes', None)
            if cfg_alerts is not None:
                whitelist = [c.lower() for c in cfg_alerts]
                if class_name not in whitelist:
                    continue
            elif model_info.get("alert_classes") is not None:
                whitelist = [c.lower() for c in model_info["alert_classes"]]
                if class_name not in whitelist:
                    continue

            # ── Per-class filtering for base person_vehicle / person_hailo_hq models ──────
            if model_id in ("person_vehicle", "person_hailo_hq"):
                if class_name in PERSON_CLASSES or class_name in ("person", "persondetected"):
                    if not settings.detection.person.enabled:
                        continue
                    if person_confidence_override is None and conf < settings.detection.person.confidence:
                        continue
                elif class_name in ("car", "motorcycle", "truck", "bus", "bicycle"):
                    if not settings.detection.vehicle.enabled:
                        continue
                    vehicle_classes = [c.lower() for c in (settings.detection.vehicle.classes or [])]
                    if vehicle_classes and class_name not in vehicle_classes:
                        continue
                    if conf < settings.detection.vehicle.confidence:
                        continue
                elif class_name in ("backpack", "handbag", "suitcase", "bag", "carry_bag"):
                    # Baggage & luggage tracking
                    if conf < 0.30:
                        continue
                else:
                    # Unknown class from base model – skip
                    continue

            # ── Per-camera & global false-positive quality guards ────────────
            # Reject microscopic noise, extreme aspect ratio distortions,
            # full-frame camera blinding, and border clipping artifacts.
            if frame_shape and det.get("bbox") and len(det["bbox"]) == 4:
                try:
                    box_w, box_h = float(det["bbox"][2]), float(det["bbox"][3])
                    bx, by = float(det["bbox"][0]), float(det["bbox"][1])
                    frame_h = float(frame_shape[0]) or 720.0
                    frame_w = float(frame_shape[1]) or 1280.0

                    # 1. Reject tiny sensor/compression noise (< 12px or < 200 sq px)
                    if box_w < 12.0 or box_h < 12.0 or (box_w * box_h) < 200.0:
                        continue

                    # 2. Reject extreme full-frame occlusions (spider/lens cover/glare)
                    if box_w >= 0.96 * frame_w and box_h >= 0.96 * frame_h:
                        continue

                    # 3. Person height and aspect ratio checks
                    if class_name in PERSON_CLASSES:
                        if min_height_ratio > 0 and box_h / frame_h < min_height_ratio:
                            continue
                        if max_aspect_ratio > 0 and box_h > 0 and box_w / box_h > max_aspect_ratio:
                            continue
                        # Sanity check: allow horizontal posture for fallen/lying persons (up to 5.5:1 aspect ratio)
                        if max_aspect_ratio <= 0.0 and box_h > 0 and (box_w / box_h) > 5.5:
                            continue
                        # Suppress small ground clutter (fire extinguishers, traffic cones, floor clutter)
                        # Low-lying floor objects below 0.55*H with height < 40px and confidence < 0.80 are non-human clutter
                        if by > (0.55 * frame_h) and box_h < 40.0 and conf < 0.80:
                            continue

                    # 4. Animal vs Person disambiguation
                    # Quadruped animals (dogs, cats) have horizontal posture.
                    # A tall vertical entity (height >= 100px, aspect ratio < 0.8) is a human, not a dog
                    if class_name in ("dog", "cat"):
                        if box_h >= 100.0 and (box_w / max(1.0, box_h)) < 0.80:
                            det["class_name"] = "person"
                            class_name = "person"

                    # 5. Baggage vs floor clutter (shoes/slippers on floor)
                    # Isolated floor objects detected as backpack/handbag must meet minimum confidence & size
                    if class_name in ("backpack", "handbag", "suitcase"):
                        if conf < 0.72 or (box_w * box_h) < 1600.0:
                            continue

                    # 4. Perimeter border-clipping quality check
                    is_on_border = (bx <= 2.0 or by <= 2.0 or (bx + box_w) >= (frame_w - 2.0) or (by + box_h) >= (frame_h - 2.0))
                    if is_on_border:
                        # Reject tiny border edge fragments
                        if box_h < 28.0 or box_w < 20.0:
                            continue
                        # Require +0.08 confidence for border-touching detections to avoid edge flickering
                        if conf < (min_conf + 0.08) and person_confidence_override is None:
                            continue

                except (TypeError, ValueError, IndexError):
                    pass

            # ── Zone filtering (Inclusion / Exclusion) ──────────────────────
            # If camera has tripwires, do not discard detections before tracking unless in exclusion zone
            if cam_zones and class_name not in FULL_FRAME_ALERT_CLASSES and det.get("bbox"):
                ref_shape = frame_shape or (720, 1280)
                allowed, zone_id, zone_name = ZoneEvaluator.evaluate_detection_zones(
                    det["bbox"], class_name, cam_zones, ref_shape
                )
                if not allowed:
                    # An explicit exclusion zone returns the exclusion zone's id/name;
                    # an inclusion zone miss returns (False, None, None).
                    is_exclusion_reject = bool(zone_id or zone_name)
                    if has_tripwires and not is_exclusion_reject:
                        pass
                    else:
                        continue
                if zone_id:
                    det["zone_id"] = zone_id
                    det["zone_name"] = zone_name

            # Stationary false-positive suppression rectangles (normalized [l, t, r, b])
            if (exclusion_boxes and det.get("bbox") and len(det["bbox"]) >= 4
                    and class_name not in {'fire', 'smoke', 'gun', 'knife', 'stick', 'weapon', 'scissors', 'falldown', 'fall', 'cameratemper'}):
                ref_h, ref_w = frame_shape if frame_shape else (720, 1280)
                bx, by, bw, bh = [float(v) for v in det["bbox"][:4]]
                cx_n = (bx + bw / 2.0) / max(1.0, float(ref_w))
                cy_n = (by + bh / 2.0) / max(1.0, float(ref_h))
                if any(float(l) <= cx_n <= float(r) and float(t) <= cy_n <= float(b)
                       for l, t, r, b in exclusion_boxes):
                    continue

            filtered.append(det)

        # Cross-model deduplication for duplicate person detections
        final_filtered = []
        person_dets = []
        other_dets = []
        for d in filtered:
            if d.get("class_name", "").lower() in PERSON_CLASSES:
                if d.get("bbox") and len(d["bbox"]) >= 4:
                    person_dets.append(d)
            else:
                other_dets.append(d)

        # Merge overlapping person detections
        def _iou(b1, b2):
            try:
                x1, y1, w1, h1 = [float(v) for v in b1[:4]]
                x2, y2, w2, h2 = [float(v) for v in b2[:4]]
                xi1 = max(x1, x2)
                yi1 = max(y1, y2)
                xi2 = min(x1 + w1, x2 + w2)
                yi2 = min(y1 + h1, y2 + h2)
                inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
                union = (w1 * h1) + (w2 * h2) - inter
                return float(inter / union) if union > 0 else 0.0
            except Exception:
                return 0.0

        merged_persons = []
        for pd in person_dets:
            matched = False
            for mp in merged_persons:
                if _iou(pd["bbox"], mp["bbox"]) > 0.55:
                    matched = True
                    # If the new detection has a more specific gender/role, update the class name
                    c_low = pd.get("class_name", "").lower()
                    if c_low in ("male", "female", "customer_male", "customer_female", "staff_male", "staff_female") and float(pd.get("confidence", 0)) >= 0.50:
                        mp["class_name"] = pd["class_name"].capitalize()
                        mp["model_id"] = pd["model_id"]
                    if pd.get("confidence", 0) > mp.get("confidence", 0):
                        mp["confidence"] = pd["confidence"]
                    break
            if not matched:
                merged_persons.append(dict(pd))

        final_filtered.extend(merged_persons)
        final_filtered.extend(other_dets)
        return final_filtered
