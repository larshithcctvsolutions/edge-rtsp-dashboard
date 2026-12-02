"""
Multi-Model Detection Runner.

Loads selected models and runs them serially with a bounded CPU thread budget.
Each model's detections are tagged with the model ID so downstream
filtering and alerting can be model-aware.
"""

import os
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
os.environ["OV_TELEMETRY_OPTOUT"] = "1"

import sys
import pathlib
import threading
import time
from collections import Counter, deque
from typing import List, Dict, Any, Optional
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

# Cross-platform patch: allow loading Linux-trained PyTorch models on Windows
if sys.platform == "win32":
    pathlib.PosixPath = pathlib.WindowsPath

from app.ai.model_registry import MODEL_REGISTRY, resolve_model_info
from app.core.config import settings
from app.tracking.tracker import PERSON_CLASSES, box_iou


def selected_model_variant(model_id: str):
    """Read the configured variant for a model slot, tolerating dict/object configs."""
    cfg = settings.model_configs.get(model_id)
    if isinstance(cfg, dict):
        return cfg.get('variant')
    return getattr(cfg, 'variant', None)


def _bbox_iou(a, b) -> float:
    try:
        if not a or not b or len(a) < 4 or len(b) < 4:
            return 0.0
        ax, ay, aw, ah = [float(v) for v in a[:4]]
        bx, by, bw, bh = [float(v) for v in b[:4]]
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
        return float(inter / union) if union > 0 else 0.0
    except Exception:
        return 0.0


def deduplicate_model_detections(model_id: str, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Suppresses duplicate boxes for a single model without collapsing distinct
    objects of the same class.

    1. Per-class IoU NMS (> 0.60) removes overlapping duplicate detections
       while keeping every distinct person/vehicle in the frame.
    2. Resolves binary/complementary PPE conflicts (Helmet vs No Helmet, etc.)
       only when the opposing detections overlap; the higher confidence wins.
    """
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    for det in ordered:
        cname = str(det.get("class_name", "")).strip().lower()
        if not cname:
            continue
        bbox = det.get("bbox")
        duplicate = False
        for prev in kept:
            if str(prev.get("class_name", "")).strip().lower() != cname:
                continue
            prev_bbox = prev.get("bbox")
            if bbox and prev_bbox and len(bbox) >= 4 and len(prev_bbox) >= 4:
                if _bbox_iou(bbox, prev_bbox) > 0.60:
                    duplicate = True
                    break
            else:
                # No spatial information: keep one detection per class.
                duplicate = True
                break
        if not duplicate:
            kept.append(det)

    conflict_pairs = [
        ("helmet", "no helmet"),
        ("safety vest", "no safety vest"),
        ("gloves", "no gloves"),
        ("shoes", "no shoes"),
        ("mask", "no-mask"),
        ("mask", "no mask"),
    ]

    drop = set()
    for pos, neg in conflict_pairs:
        for i, det in enumerate(kept):
            if i in drop:
                continue
            cname = str(det.get("class_name", "")).strip().lower()
            if cname not in (pos, neg):
                continue
            opposite = neg if cname == pos else pos
            for j, other in enumerate(kept):
                if i == j or j in drop:
                    continue
                if str(other.get("class_name", "")).strip().lower() != opposite:
                    continue
                a, b = det.get("bbox"), other.get("bbox")
                overlaps = (not a or not b or len(a) < 4 or len(b) < 4
                            or _bbox_iou(a, b) > 0.30)
                if not overlaps:
                    continue
                # Prefer positive gear detections (Shoes) over false-negative noise
                # unless the negative is overwhelmingly confident.
                pos_bonus = 0.0
                if cname in ("shoes", "no shoes"):
                    pos_bonus = 0.15 if cname == pos else -0.15
                eff_conf_i = float(det.get("confidence", 0.0)) + pos_bonus
                eff_conf_j = float(other.get("confidence", 0.0)) - pos_bonus
                loser = i if eff_conf_i < eff_conf_j else j
                drop.add(loser)
                if loser == i:
                    break

    return [d for i, d in enumerate(kept) if i not in drop]


# ── Cross-Model Semantic Deduplication ──────────────────────────────────────────
SEMANTIC_FAMILIES = {
    # Persons & Humans
    "person": "person",
    "persondetected": "person",
    "male": "person",
    "female": "person",
    "m_face": "person",
    "f_face": "person",
    "m_side_face": "person",
    "f_side_face": "person",
    "head": "person",
    "customer_male": "person",
    "customer_female": "person",
    "staff_male": "person",
    "staff_female": "person",
    "security": "person",
    # Vehicles
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "auto": "vehicle",
    "pick-up-van": "vehicle",
    "tractor": "vehicle",
    # Animals & Pets
    "dog": "animal",
    "cat": "animal",
    "cow": "animal",
    "horse": "animal",
    "sheep": "animal",
    "bird": "animal",
    "bear": "animal",
    "animal": "animal",
}


def deduplicate_cross_model_detections(detections: List[Dict[str, Any]], iou_thresh: float = 0.50) -> List[Dict[str, Any]]:
    """
    Suppresses cross-model duplicate bounding boxes across all active models in a frame.

    When primary detectors (person_vehicle / Hailo NPU) and secondary auxiliary models
    (pose_estimation, atm_security, hygiene_compliance, vehicle_attributes)
    both output bounding boxes for the same physical person or vehicle,
    this resolves the duplicate down to a single canonical detection.

    The primary detector's box takes precedence; secondary model metadata
    (e.g., pose keypoints, specific vehicle sub-class) is preserved onto the canonical detection.
    """
    if not detections or len(detections) <= 1:
        return detections

    def _priority(d):
        mid = d.get("model_id", "")
        conf = float(d.get("confidence", 0.0) or 0.0)
        is_primary = 2 if mid == "person_vehicle" else (1 if d.get("confidence_kind") == "hailo_hardware_detection" else 0)
        return (is_primary, conf)

    ordered = sorted(detections, key=_priority, reverse=True)
    clear_pets = [
        d for d in ordered
        if str(d.get("class_name", "")).strip().lower() in {"dog", "cat"}
        and float(d.get("confidence") or 0) >= 0.75
        and d.get("bbox")
    ]
    kept: List[Dict[str, Any]] = []

    for det in ordered:
        cname = str(det.get("class_name", "")).strip().lower()
        family = SEMANTIC_FAMILIES.get(cname)
        bbox = det.get("bbox")

        # Full-frame classifications or unmapped classes stay kept
        if not family or not bbox or len(bbox) < 4:
            kept.append(det)
            continue

        if cname in ("person", "persondetected", "male", "female") and any(
            float(pet["confidence"]) - float(det.get("confidence") or 0) >= 0.20
            and _bbox_iou(bbox, pet["bbox"]) >= 0.70
            for pet in clear_pets
        ):
            continue

        # Cross-family conflict: Person vs Animal
        # If an animal (dog, cat, pet) overlaps significantly with a person detection,
        # the PERSON always takes precedence (humans bending, sitting, or resting are not dogs).
        if cname in ("dog", "cat", "pet", "animal"):
            person_conflict = False
            for prev in kept:
                if str(prev.get("class_name", "")).strip().lower() in ("person", "persondetected", "male", "female", "head"):
                    prev_bbox = prev.get("bbox")
                    if prev_bbox and len(prev_bbox) >= 4:
                        iou = _bbox_iou(bbox, prev_bbox)
                        ax, ay, aw, ah = [float(v) for v in bbox[:4]]
                        bx, by, bw, bh = [float(v) for v in prev_bbox[:4]]
                        inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
                        inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
                        inter_area = inter_w * inter_h
                        overlap_ratio = inter_area / max(1.0, min(aw * ah, bw * bh))
                        if iou >= 0.25 or overlap_ratio >= 0.35:
                            person_conflict = True
                            break
            if person_conflict:
                continue

        if cname in ("person", "persondetected", "male", "female"):
            # If an animal was already kept that overlaps with this person, remove the animal
            kept = [k for k in kept if not (
                str(k.get("class_name", "")).strip().lower() in ("dog", "cat", "pet", "animal")
                and k.get("bbox") and _bbox_iou(bbox, k["bbox"]) >= 0.25
            )]

        duplicate = False
        for prev in kept:
            prev_cname = str(prev.get("class_name", "")).strip().lower()
            prev_family = SEMANTIC_FAMILIES.get(prev_cname)
            if prev_family != family:
                continue
            prev_bbox = prev.get("bbox")
            if prev_bbox and len(prev_bbox) >= 4:
                iou = _bbox_iou(bbox, prev_bbox)
                ax, ay, aw, ah = [float(v) for v in bbox[:4]]
                bx, by, bw, bh = [float(v) for v in prev_bbox[:4]]
                inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
                inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
                inter_area = inter_w * inter_h
                min_area = min(aw * ah, bw * bh)
                overlap_ratio = inter_area / max(1.0, min_area)

                if iou >= iou_thresh or overlap_ratio >= 0.70:
                    # Merge keypoints / vehicle details onto the canonical detection
                    if "keypoints" in det and "keypoints" not in prev:
                        prev["keypoints"] = det["keypoints"]
                    if family == "vehicle" and prev.get("class_name", "").lower() in ("car", "vehicle") and cname in ("bus", "truck", "motorcycle", "auto", "tractor"):
                        prev["detailed_vehicle_type"] = det.get("class_name")
                    if family == "person" and (cname in ("male", "female", "m_face", "f_face", "m_side_face", "f_side_face") or det.get("model_id") == "gender"):
                        gender_val = "Female" if ("female" in cname or "f_" in cname) else "Male"
                        prev["gender"] = gender_val
                        prev["gender_confidence"] = det.get("confidence")
                    # Gender model deduplication: let normal dedup apply so the
                    # canonical detection retains gender metadata, preventing
                    # duplicate person tracks. The gender assignment above ensures
                    # the kept detection carries the gender info.
                    duplicate = True
                    break
        if not duplicate:
            kept.append(det)

    return kept


# ── Event-image routing ────────────────────────────────────────────────────────
# Models answer different questions about an event, so they must not all be fed
# the same crop. Fire/smoke and animals are properties of the scene: cropping
# them to the detected object's bounding box guaranteed empty results forever.
# Face models need the head, while PPE/weapon/posture need the whole body.
SCENE_MODELS = {'fire_smoke', 'animal', 'pet'}
FULL_FRAME_MODELS = SCENE_MODELS | {'person_vehicle', 'fall_detection'}
HEAD_MODELS = {'face_detection', 'age_estimation', 'mask'}


def small_flame_crop(frame):
    """Propose one close-up for a small bright region with a colored halo."""
    h, w = frame.shape[:2]
    if min(h, w) < 640:
        return None
    reduced = cv2.resize(frame, (320, round(h * 320 / w)), interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(reduced)
    peak = np.maximum(np.maximum(red, green), blue)
    halo = ((red >= 180) & (red.astype(np.int16) - green >= 25)).astype(np.float32)
    score = cv2.boxFilter(halo, -1, (9, 9)) * (peak >= 240)
    _, best, _, (cx, cy) = cv2.minMaxLoc(score)
    if best < 0.10:
        return None
    x, y = round(cx * w / reduced.shape[1]), round(cy * h / reduced.shape[0])
    side = min(320, h, w)
    x0, y0 = min(w - side, max(0, x - side // 2)), min(h - side, max(0, y - side // 2))
    return frame[y0:y0 + side, x0:x0 + side], (x0, y0)


def event_model_crop(model_id: str, frame, bbox):
    """Return (sample, offset) for analysing one event with one model.

    ``offset`` is the (x, y) origin of the crop in frame coordinates so
    detections can be mapped back, or None when the whole frame is used.
    """
    if frame is None or not getattr(frame, 'size', 0):
        return frame, None
    if model_id in FULL_FRAME_MODELS or not bbox or len(bbox) != 4:
        return frame, None
    try:
        x, y, w, h = [int(float(v)) for v in bbox]
    except (TypeError, ValueError):
        return frame, None
    frame_h, frame_w = frame.shape[:2]
    if model_id in HEAD_MODELS:
        # Head and shoulders: a face classifier cannot read a whole body.
        x1 = max(0, x - int(w * 0.10))
        x2 = min(frame_w, x + w + int(w * 0.10))
        y1 = max(0, y - int(h * 0.05))
        y2 = min(frame_h, y + int(h * 0.45))
    else:
        x1 = max(0, x - int(w * 0.15))
        x2 = min(frame_w, x + w + int(w * 0.15))
        y1 = max(0, y - int(h * 0.15))
        y2 = min(frame_h, y + h + int(h * 0.15))
    if x2 <= x1 or y2 <= y1:
        return frame, None
    return frame[y1:y2, x1:x2], (x1, y1)


class ModelRunner:
    """Wrapper that runs a single model (YOLOv5 pt or YOLOv8 pt/hef)."""

    _shared_hailo_engine = None
    _shared_hailo_lock = threading.Lock()

    @classmethod
    def stop_shared_hailo(cls):
        with cls._shared_hailo_lock:
            if cls._shared_hailo_engine is not None:
                try:
                    cls._shared_hailo_engine.stop()
                except Exception:
                    pass
                cls._shared_hailo_engine = None

    def __init__(self, model_id: str, *, force_cpu=False):
        self.model_id = model_id
        self.force_cpu = force_cpu
        self.variant = selected_model_variant(model_id)
        self.info = resolve_model_info(model_id, self.variant)
        if not self.info:
            raise ValueError(f"Unknown model ID: {model_id}")
        self.variant = self.info.get('active_variant')
        self._model = None
        self.backend = None
        self.last_error = None
        self.frames_processed = 0
        self.last_inference_ms = None
        self.started_at = time.monotonic()
        self.samples = deque(maxlen=5000)
        self._lock = threading.Lock()
        self.cpu_backup = None
        self.failover_reason = None
        self.hailo_retry_at = 0.0
        self._failover_lock = threading.Lock()

    # ── Load ───────────────────────────────────────────────────────────────────
    def load(self):
        model_type = self.info.get("model_type", "yolov8_coco")

        if model_type == "yolov8_coco":
            self._load_yolov8_or_hailo()
        elif model_type == 'onnx_age':
            from app.ai.age import AgeEstimator
            self.backend = 'cpu'
            self._model = AgeEstimator(self.info['weight_path'])
        elif model_type == 'yunet_face':
            from app.ai.face_detector import YuNetFaceDetector
            weight_path = self.info.get('weight_path')
            if not weight_path or not os.path.isfile(weight_path):
                raise FileNotFoundError(
                    f"[ModelRunner:{self.model_id}] YuNet weights not found: {weight_path}")
            self.backend = 'cpu'
            self.fallback_reason = None
            self._model = YuNetFaceDetector(weight_path)
        elif model_type == 'openvino_mask':
            try:
                from app.ai.mask import MaskDetector
                self.backend = 'cpu'
                xml_path = self.info.get('weight_path')
                bin_path = self.info.get('bin_path') or (os.path.splitext(xml_path)[0] + '.bin' if xml_path else None)
                self._model = MaskDetector(xml_path, bin_path)
                print(f"[ModelRunner:{self.model_id}] Loaded custom OpenVINO MaskDetector successfully from {xml_path}")
            except Exception as e:
                print(f"[ModelRunner:{self.model_id}] OpenVINO MaskDetector load failed: {e}")
                raise
        elif model_type == 'yolov8_custom':
            hef = self.info.get("hef_path")
            cfg = settings.model_configs.get(self.model_id)
            backend_pref = (cfg.get('backend') if isinstance(cfg, dict) else getattr(cfg, 'backend', None)) or settings.inference.backend or 'auto'
            if not self.force_cpu and backend_pref.lower() in ('hailo', 'auto') and hef and os.path.isfile(hef):
                try:
                    self._load_yolov8_or_hailo()
                except Exception as e:
                    print(f"[ModelRunner:{self.model_id}] Hailo load failed ({e}), falling back to CPU YOLO")
                    wp = self.info.get('weight_path')
                    if wp and os.path.isfile(wp):
                        from ultralytics import YOLO
                        self.backend = 'cpu'
                        self._model = YOLO(wp)
                    else:
                        self.backend = 'cpu'
                        self.fallback_reason = f"Hailo unavailable ({e}) and no CPU weights"
            else:
                wp = self.info.get('weight_path')
                if wp and os.path.isfile(wp):
                    from ultralytics import YOLO
                    self.backend = 'cpu'
                    self._model = YOLO(wp)
                else:
                    self.backend = 'cpu'
                    self.fallback_reason = "No CPU weight path configured for this variant"
        elif model_type in (
            "openvino_yolo", "openvino_classifier", "openvino_face_det",
            "openvino_attribute", "openvino_embedding", "openvino_pose",
        ):
            hef = self.info.get("hef_path")
            cfg = settings.model_configs.get(self.model_id)
            backend_pref = (cfg.get('backend') if isinstance(cfg, dict) else getattr(cfg, 'backend', None)) or settings.inference.backend or 'auto'
            if not self.force_cpu and backend_pref.lower() in ('hailo', 'auto') and hef and os.path.isfile(hef):
                try:
                    self._load_yolov8_or_hailo()
                    return
                except Exception as e:
                    print(f"[ModelRunner:{self.model_id}] Hailo load failed ({e}), falling back to OpenVINO CPU")
            self._load_openvino()
        elif model_type in ("yolov5_custom", "yolov5_seg"):
            self._load_yolov5()
        else:
            print(f"[ModelRunner:{self.model_id}] Unknown model type '{model_type}', trying YOLOv5...")
            self._load_yolov5()

    def _load_openvino(self):
        """Load an OpenVINO IR model (xml + bin) via openvino-runtime on CPU."""
        self.backend = "cpu"
        xml_path = self.info.get("weight_path")
        bin_path = self.info.get("bin_path") or (
            os.path.splitext(xml_path)[0] + ".bin" if xml_path else None
        )
        if not xml_path or not os.path.isfile(xml_path):
            raise FileNotFoundError(
                f"[ModelRunner:{self.model_id}] OpenVINO XML not found: {xml_path}"
            )
        if bin_path and not os.path.isfile(bin_path):
            alt_bin = os.path.splitext(xml_path)[0] + ".bin" if xml_path else None
            if alt_bin and os.path.isfile(alt_bin):
                bin_path = alt_bin
            else:
                from app.core.config import PROJECT_ROOT
                proj_bin = PROJECT_ROOT / "weights" / bin_path
                if proj_bin.is_file():
                    bin_path = str(proj_bin)
        if bin_path and not os.path.isfile(bin_path):
            raise FileNotFoundError(
                f"[ModelRunner:{self.model_id}] OpenVINO BIN not found: {bin_path}"
            )
        try:
            import openvino as ov
            core = ov.Core()
            try:
                core.set_property("CPU", {"INFERENCE_NUM_THREADS": 1})
            except Exception:
                pass
            if bin_path and os.path.isfile(bin_path):
                ov_model = core.read_model(model=xml_path, weights=bin_path)
            else:
                ov_model = core.read_model(model=xml_path)
            compiled = core.compile_model(ov_model, device_name="CPU")
            self._model = compiled
            self._ov_xml = xml_path
            if self.model_id == "gender":
                self.info["classes"] = {
                    0: "Male",
                    1: "Female",
                    2: "M_face",
                    3: "F_face",
                    4: "m_side_face",
                    5: "blur_face",
                    6: "f_side_face",
                }
                self.info["allowed_output_classes"] = ["Male", "Female", "M_face", "F_face", "m_side_face", "f_side_face"]
            print(
                f"[ModelRunner:{self.model_id}] OpenVINO model loaded from {xml_path}"
            )
        except ImportError:
            raise RuntimeError(
                f"[ModelRunner:{self.model_id}] openvino package not installed. "
                "Install with: pip install openvino"
            )
        except Exception as e:
            print(f"[ModelRunner:{self.model_id}] OpenVINO load failed: {e}")
            raise

    def _load_yolov8_or_hailo(self):
        """Load model on Hailo NPU first (sharing single device), then fallback to CPU YOLOv8.

        Architecture notes:
        - The Hailo-8 can only run ONE compiled HEF at a time on the shared device.
        - All COCO-based models (person_vehicle, animal) share the
          COCO-trained HEF (yolov8s_h8.hef) and filter outputs via allowed_output_classes.
        - Custom-class models (PPE/Helmet with ppe_best.hef) have a different HEF with
          different class indices. Since the COCO HEF is already occupying the shared engine,
          they would incorrectly get COCO classes (person=0, car=2 ...) instead of PPE classes.
          These models MUST use CPU .pt weights to get correct detections.
        """
        cfg = settings.model_configs.get(self.model_id)
        if isinstance(cfg, dict):
            model_backend = cfg.get('backend')
        elif cfg is not None:
            model_backend = getattr(cfg, 'backend', None)
        else:
            model_backend = None
        backend = 'cpu' if self.force_cpu else (model_backend or settings.inference.backend or 'auto').lower()

        if backend in ('hailo', 'auto'):
            from app.ai.model_registry import hef_candidates, hailo_arch_suffix
            from app.ai.hailo import HailoInferenceEngine

            model_hef = self.info.get('hef_path') or ''
            coco_hef_candidates = hef_candidates()
            is_coco_model = self.info.get('model_type') == 'yolov8_coco' or self.model_id in ('person_vehicle', 'animal', 'person_hailo_hq')
            is_scrfd = (self.variant == 'scrfd') or os.path.basename(model_hef or '').startswith('scrfd_')

            if is_scrfd:
                scrfd_candidates = [
                    p for p in [
                        model_hef,
                        '/usr/share/hailo-models/scrfd_2.5g_h8l.hef',
                        '/usr/share/hailo-models/scrfd_2.5g_h8.hef',
                    ] if p
                ]
                conf = self.info.get('confidence_threshold', 0.45)
                scrfd_errors = []
                for path in scrfd_candidates:
                    if not os.path.isfile(path):
                        continue
                    try:
                        from app.ai.scrfd import SCRFDDetector
                        scrfd = SCRFDDetector(path, conf_threshold=conf)
                        scrfd.start()
                        self._model = scrfd
                        self.backend = 'hailo'
                        self.fallback_reason = None
                        print(f'[ModelRunner:{self.model_id}] Hailo SCRFD engine started with HEF: {path}')
                        return
                    except Exception as exc:
                        scrfd_errors.append(f'{path}: {exc}')
                self.fallback_reason = '; '.join(scrfd_errors) or 'SCRFD HEF not installed'
                print(f'[ModelRunner:{self.model_id}] Hailo SCRFD unavailable: {self.fallback_reason}')
                if backend == 'hailo':
                    raise RuntimeError(self.fallback_reason)
                fallback_info = resolve_model_info('face_detection', 'yunet')
                yunet_wp = fallback_info.get('weight_path')
                if yunet_wp and os.path.isfile(yunet_wp):
                    from app.ai.face_detector import YuNetFaceDetector
                    self.backend = 'cpu'
                    self.info = {**self.info, 'model_type': 'yunet_face', 'weight_path': yunet_wp}
                    self._model = YuNetFaceDetector(yunet_wp)
                    print(f'[ModelRunner:{self.model_id}] CPU fallback loaded YuNet: {yunet_wp}')
                    return

            # 1. Custom HEF model (PPE, Face Detection, etc.) accelerated via Hailo Model Scheduler
            if not is_scrfd and model_hef and os.path.isfile(model_hef) and not is_coco_model:
                classes_dict = self.info.get('classes') or {}
                class_names = [classes_dict[i] for i in range(len(classes_dict))] if classes_dict else None
                conf = self.info.get('confidence_threshold', 0.25)
                engine = HailoInferenceEngine(model_hef, class_names=class_names, conf_threshold=conf)
                try:
                    engine.start()
                    self._model = engine
                    self.backend = 'hailo'
                    self.fallback_reason = None
                    print(f'[ModelRunner:{self.model_id}] Hailo custom engine started with HEF: {model_hef}')
                    return
                except Exception as exc:
                    self.fallback_reason = f'{model_hef}: {exc}'
                    print(f'[ModelRunner:{self.model_id}] Hailo custom load failed: {exc}, falling back to CPU')

            # 2. General COCO model (person_vehicle, animal)
            elif is_coco_model:
                candidates = list(coco_hef_candidates)
                if model_hef and model_hef not in candidates and os.path.isfile(model_hef):
                    candidates.insert(0, model_hef)

                errors = []
                for path in candidates:
                    conf = self.info.get('confidence_threshold', 0.25)
                    engine = HailoInferenceEngine(path, class_names=None, conf_threshold=conf)
                    try:
                        engine.start()
                        self._model = engine
                        self.backend = 'hailo'
                        self.fallback_reason = None
                        print(f'[ModelRunner:{self.model_id}] Hailo COCO engine started with HEF: {path}')
                        return
                    except Exception as exc:
                        errors.append(f'{path}: {exc}')
                self.fallback_reason = '; '.join(errors) or 'No detection HEF installed; set HAILO_HEF_PATH'
                print(f'[ModelRunner:{self.model_id}] Hailo unavailable: {self.fallback_reason}')

        if backend == "hailo":
            raise RuntimeError("Hailo requested but no compatible HEF was loaded; set HAILO_HEF_PATH")
        self.backend = "cpu"
        # CPU fallback: prefer dedicated custom weight_path, then pt_path
        weight_path = self.info.get('weight_path')
        if weight_path and str(weight_path).endswith('.xml'):
            self._load_openvino()
            return
        if self.model_id == 'gender':
            self._load_openvino()
            return
        pt_path = self.info.get('pt_path', 'yolov8n.pt')
        load_path = weight_path if (weight_path and os.path.isfile(weight_path)) else pt_path
        if self.force_cpu and not os.path.isfile(load_path):
            raise FileNotFoundError(f"Local CPU weights missing for {self.model_id}: {load_path}")
        try:
            from ultralytics import YOLO
            print(f"[ModelRunner:{self.model_id}] Loading YOLOv8/custom from {load_path}...")
            self._model = YOLO(load_path)
            print(f"[ModelRunner:{self.model_id}] YOLOv8/custom loaded OK.")
        except Exception as e:
            print(f"[ModelRunner:{self.model_id}] YOLOv8 load failed ({load_path}): {e}")
            raise

    def _load_yolov5(self):
        """Load a custom YOLOv5 .pt model via torch hub or ultralytics."""
        self.backend = "cpu"
        weight_path = self.info.get("weight_path")
        if not weight_path or not os.path.exists(weight_path):
            raise FileNotFoundError(f"[ModelRunner:{self.model_id}] Weight file not found: {weight_path}")

        import torch
        from app.core.config import PROJECT_ROOT
        source = pathlib.Path(os.getenv('YOLOV5_SOURCE', str(PROJECT_ROOT / 'runtime' / 'yolov5')))
        if not (source / 'hubconf.py').is_file():
            raise RuntimeError('YOLOv5 runtime missing. Run scripts/install_legacy_models.py with the service Python.')
        os.environ['YOLOv5_AUTOINSTALL'] = 'false'
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        self._model = torch.hub.load(str(source), 'custom', path=weight_path, source='local')
        self._model.eval()


    # ── Detect ─────────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Run inference on a frame, return list of detection dicts."""
        if self._model is None:
            return []

        model_cfg = settings.model_configs.get(self.model_id)
        if isinstance(model_cfg, dict):
            conf_thresh = model_cfg.get("confidence_threshold", self.info.get("confidence_threshold", 0.45))
        elif model_cfg is not None:
            conf_thresh = getattr(model_cfg, "confidence_threshold", self.info.get("confidence_threshold", 0.45))
        else:
            conf_thresh = self.info.get("confidence_threshold", 0.45)

        # Lock only during inference to allow safe concurrent reads while reload modifies _runners
        with self._lock:
            if self._model is None:
                return []
            results = self._run_inference(frame, conf_thresh)
            allowed = self.info.get('allowed_output_classes')
            return [d for d in results if not allowed or d['class_name'].lower() in {v.lower() for v in allowed}]

    def _run_inference(self, frame: np.ndarray, conf_thresh: float) -> List[Dict[str, Any]]:
        model = self._model
        if model is None:
            return []

        # ── Hailo engine (takes precedence when running on Hailo NPU) ───────
        try:
            from app.ai.hailo import HailoInferenceEngine
            if isinstance(model, HailoInferenceEngine):
                model.conf_threshold = conf_thresh
                raw = model.detect(frame)
                detections = []
                for det in raw:
                    det["model_id"] = self.model_id
                    detections.append(det)
                return detections
        except ImportError:
            pass

        try:
            from app.ai.scrfd import SCRFDDetector
            if isinstance(model, SCRFDDetector):
                raw = model.detect(frame, conf_threshold=conf_thresh)
                detections = []
                for det in raw:
                    det["model_id"] = self.model_id
                    detections.append(det)
                return detections
        except ImportError:
            pass

        if self.info.get('model_type') == 'onnx_age':
            return model.detect(frame)
        if self.info.get('model_type') == 'yunet_face':
            return [{**detection, 'model_id': self.model_id}
                    for detection in model.detect(frame, conf_thresh)]
        if self.info.get('model_type') == 'openvino_mask':
            return model.detect(frame, conf_thresh=conf_thresh)
        if self.info.get('model_type') in (
            "openvino_yolo", "openvino_classifier", "openvino_face_det",
            "openvino_attribute", "openvino_embedding", "openvino_pose",
        ):
            return self._run_openvino_inference(model, frame, conf_thresh)
        detections = []

        # ── ultralytics YOLO (v5 or v8) ────────────────────────────────────
        try:
            from ultralytics import YOLO as UltralyticsYOLO
            if isinstance(model, UltralyticsYOLO):
                import torch
                torch.set_num_threads(settings.inference.cpu_threads)
                with torch.inference_mode():
                    results = model(frame, verbose=False, conf=conf_thresh, device="cpu", imgsz=settings.inference.image_size)
                class_map = self.info.get("classes")  # int -> str override

                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        # Use registry class map if provided, else model's own names
                        if class_map and cls_id in class_map:
                            class_name = class_map[cls_id]
                        elif isinstance(getattr(model, "names", None), (list, tuple)):
                            class_name = model.names[cls_id] if 0 <= cls_id < len(model.names) else f"cls_{cls_id}"
                        elif isinstance(getattr(model, "names", None), dict):
                            class_name = model.names.get(cls_id, f"cls_{cls_id}")
                        else:
                            class_name = f"cls_{cls_id}"

                        x_center, y_center, w, h = box.xywh[0].tolist()
                        x = x_center - w / 2
                        y = y_center - h / 2

                        detections.append({
                            "class_name": class_name,
                            "confidence": conf,
                            "bbox": [x, y, w, h],
                            "model_id": self.model_id,
                        })
                return detections
        except ImportError:
            pass
        except Exception as e:
            raise RuntimeError("Ultralytics inference failed") from e

        # ── torch hub YOLOv5 (AutoShape or raw SegmentationModel) ─────────────
        try:
            import torch
            torch.set_num_threads(settings.inference.cpu_threads)
            class_map = self.info.get("classes")

            # Case A: AutoShape wrapper
            if hasattr(model, 'pt') or hasattr(model, 'names'):
                try:
                    with torch.inference_mode():
                        results = model(frame[:, :, ::-1])
                    if hasattr(results, 'xyxy') and len(results.xyxy) > 0:
                        for row in results.xyxy[0].tolist():
                            if len(row) < 6:
                                continue
                            x1, y1, x2, y2, conf, cls_id = row[:6]
                            if conf < conf_thresh:
                                continue
                            cls_id = int(cls_id)
                            conf = float(conf)
                            if class_map and cls_id in class_map:
                                class_name = class_map[cls_id]
                            elif hasattr(results, 'names') and cls_id in results.names:
                                class_name = results.names[cls_id]
                            elif hasattr(model, 'names') and cls_id in model.names:
                                class_name = model.names[cls_id]
                            else:
                                class_name = f"cls_{cls_id}"

                            detections.append({
                                "class_name": class_name,
                                "confidence": conf,
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "model_id": self.model_id,
                            })
                        return detections
                except Exception:
                    pass

            # Case B: Raw SegmentationModel or Module without AutoShape
            import cv2
            orig_h, orig_w = frame.shape[:2]
            img = cv2.cvtColor(cv2.resize(frame, (640, 640)), cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            with torch.inference_mode():
                out = model(img_t)
            from utils.general import non_max_suppression
            pred = out[0] if isinstance(out, (tuple, list)) else out

            # For YOLOv5 SegmentationModel, out is (pred, proto) and pred contains 32 mask coefficients.
            is_seg = (
                type(model).__name__ == "SegmentationModel"
                or "segment" in type(model).__name__.lower()
                or (isinstance(out, (tuple, list)) and len(out) > 1)
            )
            network = getattr(model, 'model', model)
            layers = getattr(network, 'model', None)
            nm = int(getattr(layers[-1], 'nm', 0)) if layers is not None else 0

            nms_out = non_max_suppression(pred, conf_thres=conf_thresh, iou_thres=0.45, nm=nm)
            if len(nms_out) > 0 and len(nms_out[0]) > 0:
                sx = orig_w / 640.0
                sy = orig_h / 640.0
                for det in nms_out[0]:
                    x1, y1, x2, y2, conf, cls_id = det.tolist()[:6]
                    cls_id = int(cls_id)
                    rx1, ry1, rw, rh = x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy
                    if class_map and cls_id in class_map:
                        class_name = class_map[cls_id]
                    elif hasattr(model, 'names') and cls_id in model.names:
                        class_name = model.names[cls_id]
                    else:
                        class_name = f"cls_{cls_id}"
                    detections.append({
                        "class_name": class_name,
                        "confidence": float(conf),
                        "bbox": [rx1, ry1, rw, rh],
                        "model_id": self.model_id,
                    })
            return detections
        except Exception as e:
            raise RuntimeError("YOLOv5 inference failed") from e

        return detections

    def _run_openvino_inference(self, compiled_model, frame: np.ndarray, conf_thresh: float) -> List[Dict[str, Any]]:
        """Run OpenVINO compiled model inference and return structured detections."""
        import cv2 as _cv2
        model_type = self.info.get("model_type", "openvino_yolo")
        class_map = self.info.get("classes")
        detections: List[Dict[str, Any]] = []

        try:
            orig_h, orig_w = frame.shape[:2]

            # ── Determine input size from model ──────────────────────────────
            input_layer = compiled_model.input(0)
            pshape = input_layer.partial_shape
            dims = [d.get_length() if d.is_static else -1 for d in pshape]

            # find spatial dimensions: try NCHW then NHWC
            if len(dims) == 4:
                if dims[1] == 3:          # NCHW
                    inp_h, inp_w = dims[2], dims[3]
                    channel_first = True
                elif dims[3] == 3:        # NHWC
                    inp_h, inp_w = dims[1], dims[2]
                    channel_first = False
                else:
                    inp_h, inp_w = 320, 320
                    channel_first = True
            else:
                inp_h, inp_w = 320, 320
                channel_first = True

            # Guard against -1 dynamic dims
            if inp_h <= 0: inp_h = 320
            if inp_w <= 0: inp_w = 320

            resized = _cv2.resize(frame, (inp_w, inp_h))
            if self.model_id in ("age_gender_retail", "emotion_detection", "face_detection"):
                # Intel Open Model Zoo retail Caffe models expect BGR float32 in native [0.0, 255.0]
                blob_f32 = resized.astype(np.float32)
            else:
                rgb = _cv2.cvtColor(resized, _cv2.COLOR_BGR2RGB)
                blob_f32 = rgb.astype(np.float32) / 255.0

            if channel_first:
                blob = np.transpose(blob_f32, (2, 0, 1))[None, ...]  # NCHW
            else:
                blob = blob_f32[None, ...]  # NHWC

            results = compiled_model([blob])

            # ── Dedicated Age & Gender Recognition ────────────────────────────
            if self.model_id == "age_gender_retail":
                prob_layer = None
                age_layer = None
                for out_node in compiled_model.outputs:
                    name = out_node.get_any_name()
                    if "prob" in name:
                        prob_layer = out_node
                    elif "age" in name:
                        age_layer = out_node

                if prob_layer is not None:
                    prob = results[prob_layer].flatten()
                    female_prob = float(prob[0])
                    male_prob = float(prob[1]) if len(prob) > 1 else (1.0 - female_prob)
                else:
                    prob = results[compiled_model.output(0)].flatten()
                    female_prob = float(prob[0])
                    male_prob = float(prob[1]) if len(prob) > 1 else 0.5

                if age_layer is not None:
                    raw_age = float(results[age_layer].flatten()[0]) * 100.0
                    est_age = int(round(raw_age))
                    est_age = max(1, min(100, est_age))
                else:
                    est_age = None

                # Determine gender without false male bias
                if male_prob >= 0.55 and male_prob > female_prob:
                    gender_cls = "Male"
                    gender_conf = male_prob
                elif female_prob >= 0.55 and female_prob > male_prob:
                    gender_cls = "Female"
                    gender_conf = female_prob
                else:
                    gender_cls = "Female" if female_prob > male_prob else "Male"
                    gender_conf = max(male_prob, female_prob)

                detections.append({
                    "class_name": gender_cls,
                    "confidence": round(gender_conf, 4),
                    "bbox": [0, 0, orig_w, orig_h],
                    "model_id": self.model_id,
                    "confidence_kind": "openvino_classification",
                    "estimated_age": est_age,
                    "scores": [round(female_prob, 4), round(male_prob, 4)],
                })
                return detections

            # ── OpenVINO Pose Estimation (YOLO-Pose fp16/int8) ───────────────
            if model_type == "openvino_pose":
                output_layer = compiled_model.output(0)
                raw_out = results[output_layer]
                pose_dets = []
                # Format A: [1, 56, 8400] (YOLOv8/11 Pose)
                if raw_out.ndim == 3 and raw_out.shape[1] == 56:
                    out = raw_out[0].T  # [8400, 56]
                    scale_x = orig_w / float(inp_w)
                    scale_y = orig_h / float(inp_h)
                    boxes_nms = []
                    scores_nms = []
                    kpts_list = []
                    for row in out:
                        score = float(row[4])
                        if score < conf_thresh:
                            continue
                        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        x1 = int(max(0, (cx - bw / 2.0) * scale_x))
                        y1 = int(max(0, (cy - bh / 2.0) * scale_y))
                        w = int(min(orig_w - x1, bw * scale_x))
                        h = int(min(orig_h - y1, bh * scale_y))
                        if w <= 1 or h <= 1:
                            continue
                        boxes_nms.append([x1, y1, w, h])
                        scores_nms.append(score)
                        kpts = row[5:56].reshape(17, 3)
                        kpts_scaled = [[round(float(k[0]) * scale_x, 1), round(float(k[1]) * scale_y, 1), round(float(k[2]), 2)] for k in kpts]
                        kpts_list.append(kpts_scaled)
                    if boxes_nms:
                        indices = _cv2.dnn.NMSBoxes(boxes_nms, scores_nms, conf_thresh, 0.45)
                        if indices is not None and len(indices) > 0:
                            idx_list = indices.flatten() if hasattr(indices, 'flatten') else [i[0] for i in indices]
                            for idx in idx_list:
                                pose_dets.append({
                                    "class_name": "person",
                                    "confidence": round(scores_nms[idx], 4),
                                    "bbox": boxes_nms[idx],
                                    "model_id": self.model_id,
                                    "confidence_kind": "openvino_pose",
                                    "keypoints": kpts_list[idx],
                                })
                    return pose_dets

                # Format B: [1, 300, 57] (Pre-NMS quantized Pose)
                elif raw_out.ndim == 3 and raw_out.shape[2] == 57:
                    scale_x = orig_w / float(inp_w)
                    scale_y = orig_h / float(inp_h)
                    for row in raw_out[0]:
                        score = float(row[4])
                        if score < conf_thresh:
                            continue
                        x1 = int(max(0, float(row[0]) * scale_x))
                        y1 = int(max(0, float(row[1]) * scale_y))
                        x2 = int(min(orig_w, float(row[2]) * scale_x))
                        y2 = int(min(orig_h, float(row[3]) * scale_y))
                        w, h = max(1, x2 - x1), max(1, y2 - y1)
                        kpts = row[6:57].reshape(17, 3)
                        kpts_scaled = [[round(float(k[0]) * scale_x, 1), round(float(k[1]) * scale_y, 1), round(float(k[2]), 2)] for k in kpts]
                        pose_dets.append({
                            "class_name": "person",
                            "confidence": round(score, 4),
                            "bbox": [x1, y1, w, h],
                            "model_id": self.model_id,
                            "confidence_kind": "openvino_pose",
                            "keypoints": kpts_scaled,
                        })
                    return pose_dets

            # ── OpenVINO Deep ReID Embeddings ─────────────────────────────────
            if model_type == "openvino_embedding":
                output_layer = compiled_model.output(0)
                out = results[output_layer][0]
                emb = out.flatten().astype(np.float32)
                emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
                norm = float(np.linalg.norm(emb))
                if norm > 1e-6 and np.isfinite(norm):
                    normed = [round(float(v), 6) for v in (emb / norm)]
                else:
                    normed = [0.0] * len(emb)
                detections.append({
                    "class_name": "reid_feature",
                    "confidence": 1.0,
                    "bbox": [0, 0, orig_w, orig_h],
                    "model_id": self.model_id,
                    "confidence_kind": "openvino_embedding",
                    "embedding": normed,
                })
                return detections

            # ── General Classifier / Attribute ────────────────────────────────
            if model_type in ("openvino_classifier", "openvino_attribute"):
                output_layer = compiled_model.output(0)
                out = results[output_layer][0]   # shape: (num_classes,) or (N,)
                out_flat = out.flatten().tolist()
                if model_type == "openvino_classifier":
                    arr = np.array(out_flat, dtype=np.float32)
                    if arr.max() > 1.0 or arr.min() < 0.0 or not (0.95 <= float(arr.sum()) <= 1.05):
                        # Convert unnormalized logits to probabilities via stable softmax
                        shifted = arr - np.max(arr)
                        exp_arr = np.exp(shifted)
                        probs = exp_arr / np.sum(exp_arr)
                    else:
                        probs = arr
                    best_idx = int(np.argmax(probs))
                    best_conf = float(probs[best_idx])
                    if best_conf < conf_thresh:
                        return []
                    if class_map and best_idx in class_map:
                        class_name = class_map[best_idx]
                    else:
                        class_name = f"cls_{best_idx}"
                    detections.append({
                        "class_name": class_name,
                        "confidence": round(best_conf, 4),
                        "bbox": [0, 0, orig_w, orig_h],
                        "model_id": self.model_id,
                        "confidence_kind": "openvino_classification",
                        "scores": [round(float(p), 4) for p in probs.tolist()],
                    })
                else:
                    detections.append({
                        "class_name": self.model_id,
                        "confidence": 1.0,
                        "bbox": [0, 0, orig_w, orig_h],
                        "model_id": self.model_id,
                        "confidence_kind": f"openvino_{model_type.split('_', 1)[-1]}",
                        "scores": out_flat,
                    })
                return detections

            # ── Detection model (openvino_yolo / openvino_face_det) ───────────
            output_layer = compiled_model.output(0)
            raw_out = results[output_layer]

            # Intel SSD format: shape [1, 1, N, 7] -> [image_id, label, conf, xmin, ymin, xmax, ymax]
            if raw_out.ndim == 4 and raw_out.shape[0] == 1 and raw_out.shape[1] == 1 and raw_out.shape[3] == 7:
                ssd_rows = raw_out[0, 0]
                for r in ssd_rows:
                    conf = float(r[2])
                    if conf < conf_thresh:
                        continue
                    cls_id = int(r[1])
                    x1 = int(np.clip(r[3], 0.0, 1.0) * orig_w)
                    y1 = int(np.clip(r[4], 0.0, 1.0) * orig_h)
                    x2 = int(np.clip(r[5], 0.0, 1.0) * orig_w)
                    y2 = int(np.clip(r[6], 0.0, 1.0) * orig_h)
                    w = max(1, x2 - x1)
                    h = max(1, y2 - y1)
                    if class_map and cls_id in class_map:
                        class_name = class_map[cls_id]
                    else:
                        class_name = class_map.get(0, "face") if class_map else "face"
                    detections.append({
                        "class_name": class_name,
                        "confidence": round(conf, 4),
                        "bbox": [x1, y1, w, h],
                        "model_id": self.model_id,
                        "confidence_kind": "openvino_detection",
                    })
                return detections

            out = raw_out[0]  # shape: (num_anchors, 5 + num_classes) or (5 + num_classes, num_anchors)
            scale_x = orig_w / float(inp_w)
            scale_y = orig_h / float(inp_h)

            num_classes = len(class_map) if class_map else max(1, out.shape[-1] - 5)

            boxes_nms = []
            confidences_nms = []
            class_ids_nms = []

            # Support both [N, 5+C] and [5+C, N] layouts
            if out.ndim == 2 and out.shape[0] < out.shape[1]:
                out = out.T  # transpose to [N, feat_dim]

            feat_dim = out.shape[-1] if out.ndim >= 2 else 0
            # YOLOv8/v11 format has [cx, cy, w, h, p0, p1, ...] (no obj_score, feat_dim == 4 + num_classes)
            # YOLOv5 format has [cx, cy, w, h, obj_score, p0, p1, ...] (feat_dim == 5 + num_classes)
            is_yolov8_format = (feat_dim == 4 + num_classes) or ("yolov8" in str(self.info.get("model_type", "")).lower())

            for row in out:
                if row.shape[0] < 4:
                    continue
                if is_yolov8_format:
                    cls_scores = row[4:4 + num_classes] if row.shape[0] > 4 else np.array([1.0])
                    if len(cls_scores) == 0:
                        continue
                    cls_id = int(np.argmax(cls_scores))
                    conf = float(cls_scores[cls_id])
                    if conf < conf_thresh:
                        continue
                else:
                    if row.shape[0] < 5:
                        continue
                    obj_score = float(row[4])
                    if obj_score < conf_thresh:
                        continue
                    cls_scores = row[5:5 + num_classes] if row.shape[0] > 5 else np.array([1.0])
                    cls_id = int(np.argmax(cls_scores))
                    conf = obj_score * float(cls_scores[cls_id])
                    if conf < conf_thresh:
                        continue
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= bw <= 1.0 and 0.0 <= bh <= 1.0:
                    x1 = int((cx - bw / 2.0) * orig_w)
                    y1 = int((cy - bh / 2.0) * orig_h)
                    w = int(bw * orig_w)
                    h = int(bh * orig_h)
                else:
                    x1 = int((cx - bw / 2.0) * scale_x)
                    y1 = int((cy - bh / 2.0) * scale_y)
                    w = int(bw * scale_x)
                    h = int(bh * scale_y)
                x1 = max(0, min(orig_w - 1, x1))
                y1 = max(0, min(orig_h - 1, y1))
                w = max(1, min(orig_w - x1, w))
                h = max(1, min(orig_h - y1, h))
                boxes_nms.append([x1, y1, w, h])
                confidences_nms.append(float(conf))
                class_ids_nms.append(cls_id)

            if not boxes_nms:
                return []

            nms_indices = _cv2.dnn.NMSBoxes(
                boxes_nms, confidences_nms,
                score_threshold=conf_thresh, nms_threshold=0.45
            )
            if nms_indices is not None and len(nms_indices) > 0:
                idx_list = nms_indices.flatten() if hasattr(nms_indices, 'flatten') else [i[0] for i in nms_indices]
                for idx in idx_list:
                    cid = class_ids_nms[idx]
                    if class_map and cid in class_map:
                        class_name = class_map[cid]
                    else:
                        class_name = f"cls_{cid}"
                    detections.append({
                        "class_name": class_name,
                        "confidence": round(confidences_nms[idx], 4),
                        "bbox": boxes_nms[idx],
                        "model_id": self.model_id,
                        "confidence_kind": "openvino_detection",
                    })
        except Exception as e:
            print(f"[ModelRunner:{self.model_id}] OpenVINO inference error: {e}")
            import traceback; traceback.print_exc()

        return detections

    def stop(self):
        with self._lock:
            if self._model is not None:
                if self._model is not ModelRunner._shared_hailo_engine:
                    try:
                        if hasattr(self._model, 'stop'):
                            self._model.stop()
                    except Exception:
                        pass
                self._model = None


# ── Multi-Model Manager ────────────────────────────────────────────────────────

class MultiModelRunner:
    """
    Manages multiple ModelRunner instances.
    Detect is called once per frame and runs all active models.
    Each detection is tagged with model_id.

    Thread safety: uses copy-on-read so detect() never holds the management
    lock during inference (which can be slow), preventing deadlocks with reload.
    """

    def __init__(self):
        self._runners: Dict[str, ModelRunner] = {}
        self.errors = {}
        self._last_run = {}
        self.frame_status = {}
        self.camera_diagnostics = {}
        self._cpu_frames = {}
        self._cpu_results = {}
        self._prev_gray = {}
        self._cpu_lock = threading.Lock()
        self._cpu_stop = threading.Event()
        self._cpu_thread = None
        self._event_jobs = deque()
        self.event_jobs_dropped = 0
        self._reload_lock = threading.Lock()
        self._mgmt_lock = threading.Lock()  # Only held during load/unload, not during detect
        self._hailo_pose_active = False

    def set_hailo_pose_active(self, active: bool):
        """Indicate whether Hailo hardware PoseEstimator owns primary fall analysis."""
        self._hailo_pose_active = bool(active)

    def start(self):
        """Load all models listed in settings.active_models."""
        try:
            import torch
            torch.set_num_threads(settings.inference.cpu_threads)
        except ImportError:
            pass
        active = self._desired_models()
        print(f"[MultiModelRunner] Loading models: {active}")

        for model_id in active:
            self._load_model(model_id)

    def _load_model(self, model_id: str):
        with self._mgmt_lock:
            if model_id in self._runners:
                return

        try:
            runner = ModelRunner(model_id)
            runner.load()
            with self._mgmt_lock:
                self._runners[model_id] = runner
                self.errors.pop(model_id, None)
            print(f"[MultiModelRunner] Model '{model_id}' loaded successfully.")
        except Exception as e:
            self.errors[model_id] = str(e)
            print(f"[MultiModelRunner] Failed to load model '{model_id}': {e}")

    def reload_models(self):
        with self._reload_lock:
            self._reload_models_locked()

    def _reload_models_locked(self):
        """Reload models based on current settings (called after config change)."""
        ordered = self._desired_models()
        active = set(ordered)

        with self._mgmt_lock:
            current = set(self._runners.keys())
            variant_changed = any(
                getattr(self._runners.get(mid), 'variant', None)
                != resolve_model_info(mid, selected_model_variant(mid)).get('active_variant')
                for mid in current & active
            )

        if variant_changed:
            # Swapping a variant replaces the weights behind a slot. Unload all
            # runners so a shared Hailo engine cannot keep serving the old HEF,
            # then load one runner per slot in priority order.
            print("[MultiModelRunner] Model variant changed — reloading all runners...")
            for mid in list(current):
                with self._mgmt_lock:
                    runner = self._runners.pop(mid, None)
                if runner:
                    try:
                        runner.stop()
                    except Exception:
                        pass
            ModelRunner.stop_shared_hailo()
            for mid in ordered:
                self._load_model(mid)
            self.errors = {mid: error for mid, error in self.errors.items()
                           if mid in active}
            return

        # Unload removed models (outside lock to allow stop() to complete)
        for mid in current - active:
            print(f"[MultiModelRunner] Unloading model '{mid}'...")
            runner = None
            with self._mgmt_lock:
                runner = self._runners.pop(mid, None)
            if runner:
                try:
                    runner.stop()
                except Exception:
                    pass

        # Reload existing models if user changed their backend setting (CPU <-> Hailo)
        for mid in current & active:
            runner = self._runners.get(mid)
            if runner:
                cfg = settings.model_configs.get(mid)
                if isinstance(cfg, dict):
                    user_backend = cfg.get('backend', 'auto')
                elif cfg is not None:
                    user_backend = getattr(cfg, 'backend', 'auto')
                else:
                    user_backend = 'auto'

                is_cpu_requested = user_backend == 'cpu'
                hef = runner.info.get('hef_path')
                supports_hailo = bool((hef and os.path.isfile(hef)) or mid in ('person_vehicle', 'animal', 'ppe', 'face_detection'))
                is_hailo_requested = user_backend in ('hailo', 'auto') and supports_hailo

                if is_cpu_requested and runner.backend != 'cpu':
                    print(f"[MultiModelRunner] Backend changed to CPU for '{mid}', reloading immediately...")
                    with self._mgmt_lock:
                        self._runners.pop(mid, None)
                    runner.stop()
                    self._load_model(mid)
                elif is_hailo_requested and runner.backend != 'hailo':
                    print(f"[MultiModelRunner] Backend changed to Hailo for '{mid}', reloading immediately...")
                    with self._mgmt_lock:
                        self._runners.pop(mid, None)
                    runner.stop()
                    self._load_model(mid)

        self.errors = {mid: error for mid, error in self.errors.items() if mid in active}

        # Load new models
        for mid in active - current:
            self._load_model(mid)

    def _cpu_fallback(self, runner, frame):
        try:
            with runner._failover_lock:
                if runner.cpu_backup is None:
                    backup = ModelRunner(runner.model_id, force_cpu=True)
                    try:
                        backup.load()
                    except Exception:
                        backup._model = None
                    if backup._model is None and runner.model_id == 'face_detection':
                        # Hailo face variant has no CPU weight; fall back cleanly to YuNet CPU detector.
                        yunet_info = resolve_model_info('face_detection', 'yunet')
                        if yunet_info:
                            backup.variant = 'yunet'
                            backup.info = yunet_info
                            backup.load()
                    if backup._model is None:
                        raise RuntimeError("No CPU weights loaded")
                    runner.cpu_backup = backup
            detections, status = self._run_timed(runner.cpu_backup, frame)
        except Exception as exc:
            detections, status = [], {'state': 'unavailable', 'error': str(exc)}
        return detections, dict(status, failover_reason=runner.failover_reason)

    def _run_timed(self, runner, frame):
        if runner.backend == 'hailo' and time.monotonic() < runner.hailo_retry_at:
            return self._cpu_fallback(runner, frame)
        cfg = settings.model_configs.get(runner.model_id)
        if isinstance(cfg, dict):
            threshold = cfg.get('confidence_threshold', runner.info.get('confidence_threshold', .45))
        elif cfg is not None:
            threshold = getattr(cfg, 'confidence_threshold', runner.info.get('confidence_threshold', .45))
        else:
            threshold = runner.info.get('confidence_threshold', .45)
        status = {'state': 'ok', 'threshold': threshold, 'backend': runner.backend, 'timestamp': time.time()}
        started = time.monotonic()
        try:
            detections = runner.detect(frame)
            runner.last_inference_ms = round((time.monotonic() - started) * 1000, 2)
            runner.frames_processed += 1
            runner.samples.append((time.monotonic(), runner.last_inference_ms / 1000))
            runner.last_error = None
            if runner.backend == 'hailo':
                runner.failover_reason = None
            status.update(count=len(detections), inference_ms=runner.last_inference_ms)
            if runner.info.get("model_type") == "onnx_age" and not detections:
                status["note"] = getattr(runner._model, "last_skip_reason", None) or "No usable age estimate"
            for det in detections:
                det['threshold'] = threshold
            return detections, status
        except Exception as exc:
            runner.last_error = str(exc)
            if runner.backend == 'hailo':
                runner.failover_reason = str(exc) or "Hailo inference timed out"
                runner.hailo_retry_at = time.monotonic() + 5.0
                return self._cpu_fallback(runner, frame)
            status.update(state='error', error=str(exc))
            return [], status

    def enqueue_event(self, event, frame, model_ids, *, source_time=None, on_complete=None):
        """Finish enabled model columns from the event's exact image, without delaying its alert."""
        if frame is None:
            return
        pending = [mid for mid in dict.fromkeys(model_ids)
                   if not MODEL_REGISTRY.get(mid, {}).get('camera_calibration')
                   and (mid != 'age_estimation' or event.get('object_type') == 'person')]
        if not pending:
            return
        with self._cpu_lock:
            if len(self._event_jobs) >= 8:
                self.event_jobs_dropped += 1
                from app.storage.database import db_queue
                db_queue.put({'action':'update_event', 'data':{'event_id':event['event_id'],
                    'model_status':{mid:{'state':'not_analyzed','error':'Event analysis queue full'} for mid in pending}}})
                return False
            self._event_jobs.append({'event_id':event['event_id'], 'camera_id':event['camera_id'],
                'frame':frame.copy(), 'bbox':list(event['bbox']) if event.get('bbox') else [], 'models':pending,
                'source_time':source_time if source_time is not None else event['start_time'],
                'statuses': {}, 'on_complete': on_complete,
                'retried': set(),
                'is_person': event.get('object_type') == 'person'})
            if self._cpu_thread is None:
                self._cpu_thread = threading.Thread(target=self._cpu_loop, daemon=True, name='CPUFeatures')
                self._cpu_thread.start()
        return True

    def _process_event_job(self, runners):
        from app.core.schedule import monitoring_active
        from app.ai.attributes import associated_results, helmet_observation, person_weapon_candidate
        from app.storage.database import db_queue
        with self._cpu_lock:
            if not self._event_jobs:
                return False
            job = self._event_jobs[0]
            mid = job['models'].pop(0)
            complete = not job['models']
            if complete:
                self._event_jobs.popleft()
        camera = next((c for c in settings.cameras if c.id == job['camera_id']), None)
        allowed = camera.model_ids if camera and camera.model_ids is not None else settings.active_models
        runner = runners.get(mid)
        status = {'state':'not_analyzed', 'error':'Model or monitoring schedule disabled'}
        detections = []
        started = time.monotonic()
        if runner and camera and monitoring_active(camera) and mid in allowed:
            crop_bbox = job['bbox'] if job['is_person'] else None
            sample, offset = event_model_crop(mid, job['frame'], crop_bbox)
            if sample is not None and sample.size:
                detections, status = self._run_timed(runner, sample)
                if (mid in {'age_estimation', 'helmet', 'mask', 'weapon', 'gender'}
                        and crop_bbox and status.get('state') in {'error', 'sampled', 'skipped', 'unavailable'}
                        and mid not in job['retried']):
                    job['retried'].add(mid)
                    # Retry this model once after the remaining models for this image.
                    with self._cpu_lock:
                        job['models'].append(mid)
                        if complete:
                            self._event_jobs.appendleft(job)
                    self._yield_cpu(time.monotonic()-started)
                    return True
            else:
                status = {'state': 'error', 'error': 'Empty event image'}
            if offset:
                for detection in detections:
                    detection['bbox'][0] += offset[0]
                    detection['bbox'][1] += offset[1]
            if mid == 'weapon' and crop_bbox:
                detections = [d for d in detections if person_weapon_candidate(d, [crop_bbox])]
            if mid == 'helmet' and crop_bbox:
                detections = [item for d in detections if (item := helmet_observation(d, crop_bbox)) is not None]
            if mid == "fire_smoke":
                from app.ai.filter import MIN_FIRE_CONFIDENCE
                detections = [d for d in detections if d.get("class_name", "").lower() != "fire"
                              or d.get("confidence", 0) >= MIN_FIRE_CONFIDENCE]
            # Scene-level models (fire_smoke, animal) are not anchored
            # to the event box, so overlap filtering would discard their hits.
            unanchored = mid in SCENE_MODELS or not job['is_person']
            if not unanchored and job.get('bbox'):
                detections = associated_results({mid: detections}, job['bbox'])[mid]
            detections = deduplicate_model_detections(mid, detections)
            # Never report an inference failure as a successful empty result.
            if status.get('state') != 'ok':
                detections = []
        status['count'] = len(detections)
        if mid in job['retried']:
            status['retried'] = True
        if detections:
            strongest = max(detections, key=lambda detection: detection.get('confidence', 0))
            status['best_detection'] = {
                'class_name': strongest['class_name'], 'confidence': strongest['confidence'],
            }
            if strongest.get('confidence_kind'):
                status['best_detection']['confidence_kind'] = strongest['confidence_kind']
        status.update(source_time=job['source_time'], source='event_image', timestamp=time.time())
        job['statuses'][mid] = status
        db_queue.put({'action':'update_event', 'data':{'event_id':job['event_id'],
            'model_results':{mid:detections}, 'model_status':{mid:status}}})
        try:
            from app.api.server import broadcast_event
            broadcast_event({
                'action': 'update_event',
                'event_id': job['event_id'],
                'model_results': {mid: detections},
                'model_status': {mid: status}
            })
        except Exception:
            pass
        if complete and job['on_complete']:
            try:
                job['on_complete'](job['statuses'])
            except Exception as exc:
                print(f"[EventEvidence] Snapshot annotation failed for {job['event_id']}: {exc}")
        self._yield_cpu(time.monotonic()-started)
        return True

    def _yield_cpu(self, elapsed, *, active=False):
        raw_budget = settings.inference.cpu_feature_budget_percent
        if active:
            raw_budget = min(90, max(raw_budget, 75))
        budget = max(0.10, min(0.95, raw_budget / 100.0))
        wait_s = elapsed * (1.0 - budget) / budget
        if active:
            wait_s = min(0.12, wait_s)
        self._cpu_stop.wait(wait_s)

    def _cpu_loop(self):
        while not self._cpu_stop.wait(.05):
            with self._cpu_lock:
                cameras = dict(self._cpu_frames)
            with self._mgmt_lock:
                runners = dict(self._runners)
            now = time.monotonic()
            choices = []
            from app.core.schedule import monitoring_active
            monitoring = {c.id for c in settings.cameras if monitoring_active(c)}
            for cid, frame_info in cameras.items():
                submitted = frame_info[0]
                frame = frame_info[1]
                ids = frame_info[2]
                person_boxes = frame_info[3] if len(frame_info) > 3 else []
                vehicle_boxes = frame_info[4] if len(frame_info) > 4 else []
                if now - submitted > 4 or cid not in monitoring:
                    continue

                # Lightweight motion estimation on 64x64 sub-sampled grayscale (~0.05ms)
                has_motion = True
                try:
                    gray_thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 64))
                    prev_thumb = self._prev_gray.get(cid)
                    if prev_thumb is not None:
                        diff = cv2.absdiff(gray_thumb, prev_thumb)
                        motion_ratio = float(np.count_nonzero(diff > 18)) / 4096.0
                        has_motion = motion_ratio >= 0.005  # True if >= 0.5% pixels shifted
                    self._prev_gray[cid] = gray_thumb
                except Exception:
                    has_motion = True

                for mid in ids:
                    runner = runners.get(mid)
                    if not runner or runner.backend == 'hailo' or mid == 'person_vehicle' or runner.info.get('event_only'):
                        continue
                    # Fast responsive polling whenever a person/motion is in scene so every
                    # attribute model (helmet, mask, gender, weapon, age) runs on active frames.
                    if mid in ('face_detection', 'weapon', 'gender', 'helmet', 'mask', 'age_estimation'):
                        default_int = 0.25 if person_boxes else (1.5 if has_motion else 6.0)
                    elif mid == 'fall_detection':
                        default_int = 15.0 if self._hailo_pose_active else (2.0 if (person_boxes or has_motion) else 6.0)
                    elif mid in ('fire_smoke',):
                        static_fire_int = float(getattr(settings.events, 'fire_smoke_static_interval_seconds', 12.0) or 12.0)
                        default_int = 1.5 if (person_boxes or has_motion) else static_fire_int
                    else:
                        default_int = 1.5 if (person_boxes or vehicle_boxes or has_motion) else 8.0

                    cfg = settings.model_configs.get(mid)
                    if isinstance(cfg, dict):
                        interval = cfg.get('interval_seconds') or default_int
                    elif cfg is not None:
                        interval = getattr(cfg, 'interval_seconds', None) or default_int
                    else:
                        interval = default_int
                    if mid == 'fall_detection' and self._hailo_pose_active:
                        interval = max(15.0, float(interval))
                    if mid == 'gender' and any(r.failover_reason for r in runners.values()):
                        interval = max(12.0, interval)

                    if mid == 'age_estimation' and not person_boxes:
                        continue
                    last = self._last_run.get((cid, mid), 0)
                    if now - last >= interval:
                        choices.append((last, cid, mid, runner, frame, submitted, person_boxes, vehicle_boxes, has_motion))
            has_active_person_work = any(choice[6] for choice in choices)
            priority = [choice for choice in choices if choice[2] == 'fire_smoke'] if not has_active_person_work else []
            if not priority and self._process_event_job(runners):
                continue
            if not choices:
                time.sleep(0.05)
                continue
            _, cid, mid, runner, frame, submitted, person_boxes, vehicle_boxes, has_motion = min(priority or choices, key=lambda item: item[0])
            self._last_run[(cid, mid)] = now

            # ── Two-Stage Hierarchical Inference (RoI Cascading) ──────────────
            # Attribute models that strictly require an existing detected person RoI crop
            person_roi_models = (
                'weapon', 'helmet', 'mask', 'age_estimation', 'gender',
            )

            if mid == 'gender' and not person_boxes:
                # No person or motion present: skip gender surveillance pass to conserve CPU
                detections = []
                status = {'state': 'ok', 'backend': runner.backend, 'count': 0, 'cascade': 'skipped_no_person', 'latency_ms': 0.1}
            elif mid in person_roi_models and not person_boxes:
                # Stage 1 found no persons: skip person attribute extraction on CPU
                detections = []
                status = {'state': 'ok', 'backend': runner.backend, 'count': 0, 'cascade': 'skipped_no_person', 'latency_ms': 0.1}
            elif (mid in person_roi_models or (mid == 'face_detection' and person_boxes)) and person_boxes:
                # Stage 2: High-resolution crop-and-zoom on detected person RoIs
                detections = []
                fh, fw = frame.shape[:2]
                for pbox in person_boxes[:4]:  # limit to top 4 persons to bound CPU budget
                    px, py, pw, ph = [int(v) for v in pbox]
                    if mid == 'weapon':
                        # Crop person with 25% side and 15% vertical margin so held weapons/arms are included
                        y1 = max(0, py - int(ph * 0.15))
                        y2 = min(fh, py + ph + int(ph * 0.15))
                        x1 = max(0, px - int(pw * 0.25))
                        x2 = min(fw, px + pw + int(pw * 0.25))
                    elif mid in HEAD_MODELS:
                        # Crop upper 45% (head & face region) with 10% side padding
                        y1 = max(0, py - int(ph * 0.05))
                        y2 = min(fh, py + int(ph * 0.45))
                        x1 = max(0, px - int(pw * 0.10))
                        x2 = min(fw, px + pw + int(pw * 0.10))
                    else:
                        # Crop entire person with 10% padding
                        y1 = max(0, py - int(ph * 0.10))
                        y2 = min(fh, py + ph + int(ph * 0.10))
                        x1 = max(0, px - int(pw * 0.10))
                        x2 = min(fw, px + pw + int(pw * 0.10))
                    if x2 > x1 + 15 and y2 > y1 + 15:
                        crop = frame[y1:y2, x1:x2]
                        cdets, cstat = self._run_timed(runner, crop)
                        for cd in cdets:
                            cd['bbox'][0] += x1
                            cd['bbox'][1] += y1
                            if mid == 'helmet':
                                from app.ai.attributes import helmet_observation
                                cd = helmet_observation(cd, pbox)
                                if cd is None:
                                    continue
                            detections.append(cd)
                status = {'state': 'ok', 'backend': runner.backend, 'count': len(detections), 'cascade': 'roi_crop'}
            elif mid == 'fall_detection':
                # If frame has no person and no motion, skip fall detection to save CPU
                if not person_boxes and not has_motion:
                    detections = []
                    status = {'state': 'ok', 'backend': runner.backend, 'count': 0, 'cascade': 'skipped_static_scene', 'latency_ms': 0.1}
                else:
                    # Always downscale high-res frames to max 640px for fast OpenVINO pose/fall inference
                    fh, fw = frame.shape[:2]
                    scale = min(640.0 / fw, 640.0 / fh, 1.0)
                    if scale < 0.95:
                        dw, dh = int(round(fw * scale)), int(round(fh * scale))
                        small_frame = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
                        sdets, status = self._run_timed(runner, small_frame)
                        detections = []
                        inv_scale = 1.0 / scale
                        for sd in sdets:
                            sd['bbox'][0] *= inv_scale
                            sd['bbox'][1] *= inv_scale
                            sd['bbox'][2] *= inv_scale
                            sd['bbox'][3] *= inv_scale
                            detections.append(sd)
                    else:
                        detections, status = self._run_timed(runner, frame)
            else:
                detections, status = self._run_timed(runner, frame)
                if mid == "fire_smoke" and not any(
                    str(det.get("class_name", "")).lower() == "fire" for det in detections
                ):
                    proposal = small_flame_crop(frame)
                    if proposal is not None:
                        crop, (x0, y0) = proposal
                        focused, _ = self._run_timed(runner, crop)
                        for det in focused:
                            if str(det.get("class_name", "")).lower() == "fire":
                                x, y, w, h = det["bbox"]
                                detections.append({**det, "bbox": [x + x0, y + y0, w, h]})
                        status["count"] = len(detections)
            status['source_time'] = time.time() - (time.monotonic() - submitted)
            with self._cpu_lock:
                self._cpu_results[(cid, mid)] = (detections, status)
                # Drop removed cameras and stale metadata instead of accumulating indefinitely.
                active = {c.id for c in settings.cameras if c.enabled}
                self._cpu_frames = {key: value for key, value in self._cpu_frames.items() if key in active}
                self._cpu_results = {key: value for key, value in self._cpu_results.items() if key[0] in active}
            self._yield_cpu(time.monotonic()-now, active=bool(person_boxes))

    def detect_doorway_people(self, frame, roi, full_frame_detections):
        """Give small people at a calibrated opening a second, closer pass."""
        with self._mgmt_lock:
            runner = self._runners.get("person_vehicle")
        if runner is None:
            return []
        height, width = frame.shape[:2]
        left, top, right, bottom = roi
        padding = (right - left) * 0.55
        x1, x2 = max(0, round((left - padding) * width)), min(width, round((right + padding) * width))
        y1, y2 = max(0, round((top - 0.035) * height)), min(height, round((bottom + 0.04) * height))
        if x2 - x1 < 32 or y2 - y1 < 32:
            return []
        people = [d["bbox"] for d in full_frame_detections
                  if d.get("model_id") == "person_vehicle" and d.get("bbox")
                  and d.get("class_name", "").lower() in PERSON_CLASSES]
        nearby = [box for box in people if left - padding / 2
                  <= (box[0] + box[2] / 2) / width <= right + padding / 2]
        if len(nearby) >= 2:
            return []
        crop = frame[y1:y2, x1:x2]
        detections, _ = self._run_timed(runner, crop)
        recovered = []
        for detection in detections:
            if detection.get("class_name", "").lower() not in PERSON_CLASSES or not detection.get("bbox"):
                continue
            x, y, w, h = detection["bbox"]
            box = [x + x1, y + y1, w, h]
            if not left - padding / 2 <= (box[0] + w / 2) / width <= right + padding / 2:
                continue
            if any(box_iou(box, other) >= 0.45 for other in people):
                continue
            recovered.append({**detection, "model_id": "person_vehicle", "bbox": box})
            people.append(box)
        return recovered

    def detect(self, frame: np.ndarray, model_ids: Optional[List[str]] = None, camera_id: str = 'default') -> List[Dict[str, Any]]:
        requested = model_ids if model_ids is not None else self.active_model_ids
        with self._mgmt_lock:
            runners = {mid: r for mid, r in self._runners.items() if mid in requested}
        all_detections = []
        self.frame_status = {mid: {'state': 'unavailable', 'error': self.errors.get(mid, 'Model disabled or not loaded')}
                             for mid in requested}
        if any(r.backend != 'hailo' and mid != 'person_vehicle' for mid, r in runners.items()):
            with self._cpu_lock:
                self._cpu_frames[camera_id] = (time.monotonic(), frame.copy(), list(requested))
                if self._cpu_thread is None:
                    self._cpu_thread = threading.Thread(target=self._cpu_loop, daemon=True, name='CPUFeatures')
                    self._cpu_thread.start()
        hailo_raw_cache = {}
        for mid, runner in runners.items():
            if runner.info.get('event_only'):
                self.frame_status[mid] = {'state': 'event_only', 'backend': runner.backend}
                continue
            cfg = settings.model_configs.get(mid)
            if isinstance(cfg, dict):
                user_backend = cfg.get('backend', 'auto')
            elif cfg is not None:
                user_backend = getattr(cfg, 'backend', 'auto')
            else:
                user_backend = 'auto'
            wants_hailo = user_backend != 'cpu'

            if runner.backend == 'hailo' and time.monotonic() < runner.hailo_retry_at:
                detections, status = self._cpu_fallback(runner, frame)
            elif runner.backend == 'hailo' and wants_hailo:
                from app.ai.hailo import HailoInferenceEngine
                if isinstance(getattr(runner, '_model', None), HailoInferenceEngine):
                    hef_key = getattr(runner._model, 'hef_path', 'default')
                    if hef_key not in hailo_raw_cache:
                        t0 = time.monotonic()
                        try:
                            raw = runner._model.detect(frame)
                            ms = round((time.monotonic() - t0) * 1000, 1)
                            hailo_raw_cache[hef_key] = (raw, ms)
                        except Exception as ex:
                            hailo_raw_cache[hef_key] = (None, str(ex) or "Hailo inference timed out")

                    raw_dets, hailo_ms = hailo_raw_cache.get(hef_key, (None, 0.0))

                    if raw_dets is not None:
                        # Extract person and vehicle bounding boxes for Two-Stage RoI Cascading on CPU features
                        person_boxes = [d["bbox"] for d in raw_dets if d.get("class_name", "").lower() in ("person", "male", "female") and d.get("confidence", 0) >= 0.35]
                        vehicle_boxes = [d["bbox"] for d in raw_dets if d.get("class_name", "").lower() in ("car", "truck", "bus", "motorcycle", "bicycle", "vehicle") and d.get("confidence", 0) >= 0.35]
                        if mid == 'person_vehicle':
                            with self._cpu_lock:
                                if camera_id in self._cpu_frames:
                                    old_t, old_f, old_ids = self._cpu_frames[camera_id][:3]
                                    self._cpu_frames[camera_id] = (old_t, old_f, old_ids, person_boxes, vehicle_boxes)
                        elif mid == 'face_detection' and raw_dets:
                            face_people = [
                                d["bbox"] for d in raw_dets
                                if d.get("class_name", "").lower() == "person" and d.get("confidence", 0) >= 0.45
                            ]
                            if not face_people:
                                # Expand clear faces into approximate person body RoIs if primary detector missed them
                                fh_f, fw_f = frame.shape[:2]
                                for d in raw_dets:
                                    if d.get("class_name", "").lower() in ("face", "m_face", "f_face", "side_face") and d.get("confidence", 0) >= 0.55:
                                        fx, fy, fw_b, fh_b = [float(v) for v in d["bbox"][:4]]
                                        px_b = max(0.0, fx - fw_b * 0.45)
                                        py_b = max(0.0, fy - fh_b * 0.1)
                                        face_people.append([
                                            px_b, py_b,
                                            min(float(fw_f) - px_b, fw_b * 1.9),
                                            min(float(fh_f) - py_b, fh_b * 4.2),
                                        ])
                            if face_people:
                                with self._cpu_lock:
                                    if camera_id in self._cpu_frames:
                                        old = self._cpu_frames[camera_id]
                                        existing_p = list(old[3]) if len(old) > 3 else []
                                        if not existing_p:
                                            existing_v = list(old[4]) if len(old) > 4 else []
                                            self._cpu_frames[camera_id] = (old[0], old[1], old[2], face_people, existing_v)

                        conf_thresh = cfg.get("confidence_threshold") if isinstance(cfg, dict) else getattr(cfg, "confidence_threshold", None)
                        if conf_thresh is None:
                            conf_thresh = runner.info.get("confidence_threshold", 0.45)
                        if camera_id and mid in ("person_vehicle", "person_hailo_hq", "person_640s"):
                            for cam in settings.cameras:
                                if cam.id == camera_id:
                                    from app.ai.filter import night_state
                                    is_night = night_state(cam, frame)
                                    override = (getattr(cam, "night_person_confidence", None) if is_night
                                                else getattr(cam, "day_person_confidence", None))
                                    if override is not None:
                                        conf_thresh = min(conf_thresh, float(override))
                                    break
                        allowed = runner.info.get('allowed_output_classes')
                        allowed_set = {v.lower() for v in allowed} if allowed else None
                        detections = []
                        for d in raw_dets:
                            if d.get("confidence", 0) >= conf_thresh:
                                cls = d.get("class_name", "").lower()
                                if not allowed_set or cls in allowed_set:
                                    cd = dict(d)
                                    cd["model_id"] = mid
                                    detections.append(cd)
                        status = {'state': 'ok', 'backend': 'hailo', 'count': len(detections), 'latency_ms': hailo_ms}
                        runner.frames_processed += 1
                        runner.last_error = runner.failover_reason = None
                        runner.last_inference_ms = hailo_ms
                        runner.samples.append((time.monotonic(), hailo_ms / 1000.0))
                    else:
                        runner.failover_reason = hailo_ms
                        runner.hailo_retry_at = time.monotonic() + 5.0
                        detections, status = self._cpu_fallback(runner, frame)
                else:
                    detections, status = self._run_timed(runner, frame)
            elif mid == 'person_vehicle':
                # When user explicitly selected CPU for primary model, run directly on CPU without waiting
                detections, status = self._run_timed(runner, frame)
                person_boxes = [d["bbox"] for d in detections if d.get("class_name", "").lower() in ("person", "male", "female") and d.get("confidence", 0) >= 0.35]
                vehicle_boxes = [d["bbox"] for d in detections if d.get("class_name", "").lower() in ("car", "truck", "bus", "motorcycle", "bicycle", "vehicle") and d.get("confidence", 0) >= 0.35]
                with self._cpu_lock:
                    if camera_id in self._cpu_frames:
                        old_t, old_f, old_ids = self._cpu_frames[camera_id][:3]
                        self._cpu_frames[camera_id] = (old_t, old_f, old_ids, person_boxes, vehicle_boxes)
            else:
                with self._cpu_lock:
                    result = self._cpu_results.get((camera_id, mid))
                detections, status = result or ([], {'state': 'sampled', 'backend': runner.backend})
                if result and time.time() - status.get('source_time', 0) > 10.0:
                    detections = []
                    status = dict(status, state='stale', note='Result exceeded 10.0-second freshness limit')
            if mid == 'person_vehicle' and status.get('failover_reason'):
                with self._cpu_lock:
                    if camera_id in self._cpu_frames:
                        old_t, old_f, old_ids = self._cpu_frames[camera_id][:3]
                        self._cpu_frames[camera_id] = (
                            old_t, old_f, old_ids,
                            [d['bbox'] for d in detections if d.get('class_name', '').lower() in PERSON_CLASSES],
                            [d['bbox'] for d in detections if d.get('class_name', '').lower() in ('car', 'truck', 'bus', 'motorcycle', 'bicycle')],
                        )
            detections = deduplicate_model_detections(mid, detections)
            self.frame_status[mid] = status
            all_detections.extend(detections)

        # Cross-model semantic deduplication across all runners to prevent duplicate tracks and save CPU downstream
        all_detections = deduplicate_cross_model_detections(all_detections)
        return all_detections

    def update_camera_person_boxes(self, camera_id: str, boxes: List[Any]):
        """Ensure recovered persons (from face/pose models) are visible to CPU RoI models."""
        if not boxes:
            return
        with self._cpu_lock:
            entry = self._cpu_frames.get(camera_id)
            if entry is not None:
                old_t, old_f, old_ids = entry[:3]
                existing_p = list(entry[3]) if len(entry) > 3 else []
                existing_v = list(entry[4]) if len(entry) > 4 else []
                if not existing_p:
                    self._cpu_frames[camera_id] = (old_t, old_f, old_ids, list(boxes), existing_v)

    def record_camera_diagnostics(self, camera_id, raw, accepted, night):
        raw_counts = Counter(d.get('model_id') for d in raw)
        accepted_counts = Counter(d.get('model_id') for d in accepted)
        previous = self.camera_diagnostics.get(camera_id, {}).get('models', {})
        models = {}
        for model_id, status in self.frame_status.items():
            observed_at = time.time()
            success = status.get('source_time') or status.get('timestamp') or observed_at
            completed = status.get('state') == 'ok' and not str(status.get('cascade', '')).startswith('skipped')
            last_success = success if completed else previous.get(model_id, {}).get('last_success')
            previous_model = previous.get(model_id, {})
            samples = [sample for sample in previous_model.get("completion_samples", [])
                       if observed_at - sample <= 10]
            if completed:
                if success != previous_model.get("last_success"):
                    samples.append(success)
            models[model_id] = {
                "completion_samples": samples[-600:], "observed_result_fps_10s": len(samples) / 10,
                **status, 'last_success': last_success, 'candidates': raw_counts[model_id],
                'accepted': accepted_counts[model_id],
                'filtered': max(0, raw_counts[model_id] - accepted_counts[model_id]),
            }
        self.camera_diagnostics[camera_id] = {'night': night, 'updated_at': time.time(), 'models': models}

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict[str, Any]]]:
        """Run detection on a batch of frames."""
        return [self.detect(f) for f in frames]

    def stop(self):
        self._cpu_stop.set()
        if self._cpu_thread:
            self._cpu_thread.join(timeout=15)
        with self._mgmt_lock:
            runners = list(self._runners.values())
            self._runners.clear()

        for runner in runners:
            try:
                runner.stop()
            except Exception:
                pass
        ModelRunner.stop_shared_hailo()

    def _desired_models(self):
        ids = set(settings.active_models)
        for camera in settings.cameras:
            if camera.enabled and camera.model_ids is not None:
                ids.update(camera.model_ids)
        result = []
        for mid in ids:
            if MODEL_REGISTRY.get(mid, {}).get('camera_calibration'):
                continue
            cfg = settings.model_configs.get(mid)
            if cfg is None:
                result.append(mid)
            elif isinstance(cfg, dict):
                if cfg.get('enabled', True):
                    result.append(mid)
            elif getattr(cfg, 'enabled', True):
                result.append(mid)
        # Ensure person_vehicle and person_hailo_hq are ALWAYS loaded first so shared Hailo engine is initialized with standard COCO classes
        priority = {"person_vehicle": 0, "person_hailo_hq": 1}
        return sorted(result, key=lambda m: (priority.get(m, 10), m))

    def status(self):
        with self._mgmt_lock:
            result = {mid: {'backend': 'cpu' if r.failover_reason and r.cpu_backup else r.backend, 'frames_processed': r.frames_processed,
                            'last_inference_ms': r.last_inference_ms, 'error': r.last_error,
                            'variant': r.variant,
                            'fallback_reason': r.failover_reason or getattr(r, 'fallback_reason', None),
                            'cpu_failover_active': bool(r.failover_reason and r.cpu_backup),
                            **self._performance(r)}
                      for mid, r in self._runners.items()}
            result.update({mid: {'backend': None, 'error': error} for mid, error in self.errors.items()})
            return result

    @staticmethod
    def _performance(runner):
        now = time.monotonic()
        samples = [s for s in list(runner.samples) if now - s[0] <= 60]
        window = max(1, min(60, now - runner.started_at))
        return {'fps_last_minute': round(len(samples)/window, 2),
                'application_busy_percent': round(min(100, sum(s[1] for s in samples)/window*100), 1)}

    @property
    def active_model_ids(self) -> List[str]:
        with self._mgmt_lock:
            return list(self._runners.keys())
