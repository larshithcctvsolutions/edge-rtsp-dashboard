"""
Model Registry - All available detection models with their metadata.
Each model is a 'feature' that can be enabled/disabled from the dashboard.
All models are consolidated in the weights/ directory with clear functional folder names.
"""

import os

# Base path for weights relative to backend directory
_WEIGHTS_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../weights"))

_ARCH_CACHE = {"value": None, "checked_at": 0.0}


def hailo_arch_suffix() -> str:
    """Return the HailoRT hardware suffix ('h8', 'h8l', 'h10') or ''.

    HEFs are compiled for a specific architecture: a Hailo-8 HEF will not run
    on a 13 TOPS Hailo-8L (and vice versa). Override with HAILO_ARCH when the
    CLI is unavailable.
    """
    import time
    explicit = (os.getenv("HAILO_ARCH") or "").strip().lower()
    explicit = explicit.replace("hailo-", "h").replace("hailo", "h")
    explicit = explicit.replace("-", "").replace("_", "").replace(" ", "")
    if explicit in ("h8", "h8l", "h10"):
        return explicit
    now = time.monotonic()
    if _ARCH_CACHE["value"] is not None and now - _ARCH_CACHE["checked_at"] < 300:
        return _ARCH_CACHE["value"]
    arch = ""
    try:
        import subprocess
        res = subprocess.run(
            ["hailortcli", "fw-control", "identify"],
            capture_output=True, text=True, timeout=6,
        )
        text = f"{res.stdout or ''}\n{res.stderr or ''}".lower()
        if "hailo8l" in text or "hailo-8l" in text:
            arch = "h8l"
        elif "hailo10" in text or "hailo-10" in text:
            arch = "h10"
        elif "hailo8" in text or "hailo-8" in text:
            arch = "h8"
    except Exception:
        arch = ""
    _ARCH_CACHE["value"] = arch
    _ARCH_CACHE["checked_at"] = now
    return arch


def hef_candidates():
    """Return installed, architecture-compatible detection HEFs first.

    HailoRT still validates the device on load, but ordering compatible files
    first avoids a failed VDevice configure cycle on 13 TOPS (Hailo-8L) units.
    """
    explicit = os.getenv('HAILO_HEF_PATH')
    if explicit:
        return [explicit]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
    arch = hailo_arch_suffix()

    preferred = [f'yolov11s_{arch}.hef', f'yolov8s_{arch}.hef',
                 f'yolov11n_{arch}.hef', f'yolov8n_{arch}.hef'] if arch else []
    generic = [
        'yolov11s_h8.hef', 'yolov11s_h8l.hef', 'yolov11n_h8.hef', 'yolov11n_h8l.hef',
        'yolov8s_h8.hef', 'yolov8s_h8l.hef', 'yolov8n_h8.hef', 'yolov8n_h8l.hef',
        'yolov6n_h8.hef', 'yolov6n_h8l.hef',
        'person-gender-640-highaccuracy.hef', 'person-640s.hef', 'person-320s.hef',
    ]
    names = preferred + [n for n in generic if n not in preferred]
    folders = [
        '/usr/share/hailo-models',
        os.path.join(root, 'weights', 'person-detection'),
        os.path.join(root, 'weights', 'hailo'),
        os.path.join(root, 'weights'),
        os.path.join(root, 'backend'),
        root,
    ]
    return [os.path.join(folder, name)
            for name in names
            for folder in folders if os.path.isfile(os.path.join(folder, name))]


def _wp(*parts) -> str:
    """Return absolute path to a weight file (weights/ dir)."""
    return os.path.join(_WEIGHTS_BASE, *parts)


def _resolve_weight_path(path, arch=None):
    """Resolve a registry path, including per-architecture HEF mappings."""
    if not path:
        return path
    if isinstance(path, dict):
        arch = arch or hailo_arch_suffix() or 'h8'
        chosen = path.get(arch) or path.get('generic')
        if not chosen:
            return ''
        path = chosen
    if os.path.isabs(path):
        return path
    return _wp(path)


def variant_catalog(model_id: str) -> list:
    """Describe the selectable variants of a model slot.

    A variant is an alternative weight set for the same feature. Only one
    variant runs at a time because the runner is keyed by the model slot, not
    by the variant.
    """
    info = MODEL_REGISTRY.get(model_id, {})
    variants = info.get('variants') or {}
    catalog = []
    for key, spec in variants.items():
        merged = {**info, **spec}
        hef = _resolve_weight_path(merged.get('hef_path'))
        weight = _resolve_weight_path(merged.get('weight_path'))
        available = bool(
            (hef and os.path.isfile(hef))
            or (weight and os.path.isfile(weight))
            or (not hef and not weight)
        )
        if spec.get("unavailable_reason"):
            available = False
        catalog.append({
            'key': key,
            'label': spec.get('label', key),
            'description': spec.get('description', ''),
            'available': available,
            'unavailable_reason': spec.get("unavailable_reason"),
            'backend': 'hailo' if (hef and os.path.isfile(hef)) else 'cpu',
            'recommended': key == info.get('default_variant'),
        })
    return catalog


def resolve_model_info(model_id: str, selected_variant: str = None) -> dict:
    """Return the registry entry merged with the selected variant.

    Unknown or missing selections fall back to the declared default, so a
    stale config from an older release cannot prevent the model from loading.
    """
    info = MODEL_REGISTRY.get(model_id)
    if not info:
        return {}
    variants = info.get('variants') or {}
    if not variants:
        return dict(info)
    key = selected_variant if selected_variant in variants else info.get('default_variant')
    if key not in variants:
        key = next(iter(variants))
    spec = variants[key]
    merged = dict(info)
    merged.update({k: v for k, v in spec.items()
                   if k not in ('label', 'description')})
    merged['hef_path'] = _resolve_weight_path(merged.get('hef_path'))
    merged['weight_path'] = _resolve_weight_path(merged.get('weight_path'))
    merged['bin_path'] = _resolve_weight_path(merged.get('bin_path'))
    merged['active_variant'] = key
    merged['variant_label'] = spec.get('label', key)
    merged['variant_description'] = spec.get('description', '')
    return merged


# ── Model Registry ─────────────────────────────────────────────────────────────
# Consolidated registry: Clear, unique functional folder names under weights/

MODEL_REGISTRY = {
    "helmet": {
        "id": "helmet",
        "name": "Helmet Detection",
        "description": "Detects helmets on people in the camera view.",
        "icon": "⛑️",
        "weight_path": _wp("helmet-detection", "edge-detection.xml"),
        "bin_path": _wp("helmet-detection", "edge-detection.bin"),
        "model_type": "openvino_yolo",
        "classes": {
            0: "person", 1: "helmet", 2: "atm", 3: "Chest_Door_Open",
            4: "box", 5: "paper", 6: "head", 7: "chair", 8: "fan", 9: "dustbin",
        },
        "allowed_output_classes": ["helmet"],
        "confidence_threshold": 0.65,
        "category": "safety",
    },
    "mask": {
        "id": "mask",
        "name": "Face Mask Detection",
        "description": "Classifies visible faces as wearing a mask or without a mask.",
        "icon": "😷",
        "weight_path": _wp("mask-detection", "mask.xml"),
        "bin_path": _wp("mask-detection", "mask.bin"),
        "model_type": "openvino_mask",
        "classes": {0: "Mask", 1: "No Mask"},
        "confidence_threshold": 0.65,
        "category": "safety",
    },
    "door_state": {
        "id": "door_state",
        "name": "Door & shutter open / close",
        "description": "Records open and close transitions for calibrated camera regions.",
        "icon": "🚪",
        "model_type": "door_calibration",
        "category": "monitoring",
        "camera_calibration": True,
    },

    # ── 1. General Person & Vehicle (Hailo NPU primary / CPU fallback) ─────────
    "person_vehicle": {
        "id": "person_vehicle",
        "name": "Person & Vehicle",
        "description": "General person and vehicle detection accelerated on Hailo-8 NPU",
        "icon": "👤🚗",
        "weight_path": None,
        "hef_path": _wp("person-detection", "yolov8s_h8.hef"),
        "pt_path": os.path.join(os.path.dirname(__file__), "../../../yolov8n.pt"),
        "model_type": "yolov8_coco",
        "classes": {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            24: "backpack",
            26: "handbag",
            28: "suitcase",
        },
        "allowed_output_classes": ["person", "car", "motorcycle", "truck", "bus", "bicycle", "backpack", "handbag", "suitcase"],
        "alert_classes": ["person", "car", "motorcycle", "truck", "bus", "bicycle"],
        "confidence_threshold": 0.35,
        "category": "general",
        "default_variant": "yolov11s",
        "variants": {
            "yolov11s": {
                "label": "YOLO11s -- Hailo (recommended)",
                "description": "Hailo Model Zoo v2.18 COCO detector: 45.1 mAP at 640 px, "
                               "a direct accuracy upgrade over YOLOv8s (43.9 mAP).",
                "hef_path": {
                    "h8": "person-detection/yolov11s_h8.hef",
                    "h8l": "person-detection/yolov11s_h8l.hef",
                },
                "model_type": "yolov8_coco",
            },
            "yolov8s": {
                "label": "YOLOv8s -- Hailo (backup)",
                "description": "Previous production HEF (43.9 mAP). Stays installed as "
                               "the fallback if the new detector must be rolled back.",
                "hef_path": {
                    "h8": "person-detection/yolov8s_h8.hef",
                    "h8l": "/usr/share/hailo-models/yolov8s_h8l.hef",
                },
                "model_type": "yolov8_coco",
            },
            "person_gender_640": {
                "label": "Person & Gender 640 -- Hailo",
                "description": "Joint person and gender classification at 640px resolution on Hailo NPU.",
                "hef_path": "person-detection/person-gender-640-highaccuracy.hef",
                "model_type": "yolov8_coco",
                "classes": {
                    0: "person",
                    1: "male",
                    2: "female",
                },
                "allowed_output_classes": ["person", "male", "female"],
                "alert_classes": ["person", "male", "female"],
            },
            "person_640s": {
                "label": "Person 640s -- Hailo (Standard)",
                "description": "Standard 640x640 dedicated person detector compiled for Hailo NPU.",
                "hef_path": "person-detection/person-640s.hef",
                "model_type": "yolov8_coco",
            },
            "person_320s": {
                "label": "Person 320s -- Hailo (High-FPS Edge)",
                "description": "Lightweight 320x320 person detector optimized for high multi-stream FPS.",
                "hef_path": "person-detection/person-320s.hef",
                "model_type": "yolov8_coco",
            },
        },
    },



    # ── 4. Face Detection (Hailo NPU primary / CPU fallback) ───────────────────
    "face_detection": {
        "id": "face_detection",
        "name": "Face Detection",
        "description": "High-accuracy face detection accelerated on Hailo-8 NPU",
        "icon": "👤",
        "weight_path": _wp("face-detection", "yunet.onnx"),
        "hef_path": _wp("face-detection", "yolov5s_personface_h8.hef"),
        "model_type": "yolov8_custom",
        "classes": {0: "person", 1: "face"},
        "allowed_output_classes": ["face", "person"],
        "alert_classes": ["face", "person"],
        "confidence_threshold": 0.45,
        "category": "analytics",
        "default_variant": "yunet",
        "variants": {
            "scrfd": {
                "label": "SCRFD 2.5G — Hailo (SOTA Face Detector)",
                "description": "InsightFace SOTA face detector compiled for Hailo NPU. Highest precision on small, distant, and side faces with zero CPU overhead.",
                "hef_path": {
                    "h8": "face-detection/scrfd_2.5g_h8.hef",
                    "h8l": "face-detection/scrfd_2.5g_h8l.hef",
                },
                "weight_path": None,
                "model_type": "yolov8_custom",
                "classes": {0: "face"},
                "allowed_output_classes": ["face"],
                "alert_classes": ["face"],
            },
            "hailo_face": {
                "label": "YOLOv5s PersonFace — Hailo (recommended)",
                "description": "Hailo-8 hardware-accelerated joint person and face detector running at 60+ FPS.",
                "hef_path": {
                    "h8": "face-detection/yolov5s_personface_h8.hef",
                    "h8l": "/usr/share/hailo-models/yolov5s_personface_h8l.hef",
                },
                "weight_path": None,
                "model_type": "yolov8_custom",
                "classes": {0: "person", 1: "face"},
                "allowed_output_classes": ["face", "person"],
                "alert_classes": ["face", "person"],
            },
            "yunet": {
                "label": "YuNet — OpenCV (CPU backup)",
                "description": "OpenCV YuNet 2023 detector, stronger on side faces and "
                               "small faces than the 2018 Intel retail model. Runs on CPU.",
                "weight_path": "face-detection/yunet.onnx",
                "bin_path": None,
                "hef_path": None,
                "model_type": "yunet_face",
                "classes": {0: "face"},
                "allowed_output_classes": ["face"],
                "alert_classes": ["face"],
            },
            "retail_0004": {
                "label": "Intel Retail 0004 (OpenVINO CPU)",
                "description": "Previous production OpenVINO face detector, kept as "
                               "the rollback option.",
                "weight_path": "face-detection/face-detection-retail-0004.xml",
                "bin_path": "face-detection/face-detection-retail-0004.bin",
                "hef_path": None,
                "model_type": "openvino_face_det",
                "classes": {0: "face"},
                "allowed_output_classes": ["face"],
                "alert_classes": ["face"],
            },
        },
    },

    # ── 3. Weapon Detection (OpenVINO CPU) ─────────────────────────────────────
    "weapon": {
        "id": "weapon",
        "name": "Weapon Detection",
        "description": "Detects firearms, guns, and sticks (excludes unarmed persons & bags)",
        "icon": "🔫",
        "weight_path": _wp("weapon-detection", "weapon.xml"),
        "bin_path": _wp("weapon-detection", "weapon.bin"),
        "model_type": "openvino_yolo",
        "classes": {
            0: "Stick",
            1: "Person",
            2: "Gun",
            3: "Bag",
        },
        "allowed_output_classes": ["Gun", "Stick"],
        "alert_classes": ["Gun", "Stick"],
        "confidence_threshold": 0.70,
        "category": "security",
    },

    # -- 9. Fire & Smoke Detection (OpenVINO / PyTorch / ONNX) -----------------
    "fire_smoke": {
        "id": "fire_smoke",
        "name": "Fire & Smoke Detection",
        "description": "Detects fire, smoke and heat hazards in camera feed",
        "icon": "🔥",
        "weight_path": _wp("fire-smoke-detection", "fire-smoke.xml"),
        "bin_path": _wp("fire-smoke-detection", "fire-smoke.bin"),
        "model_type": "openvino_yolo",
        "classes": {
            0: "Person",
            1: "Fire",
            2: "Helmet",
            3: "Head",
            4: "Light_reflection",
            5: "Smoke",
        },
        "allowed_output_classes": ["Fire", "Smoke"],
        "alert_classes": ["Fire", "Smoke"],
        "confidence_threshold": 0.50,
        "category": "safety",
        "default_variant": "openvino_fp16",
        "variants": {
            "openvino_fp16": {
                "label": "OpenVINO FP16 (Standard)",
                "description": "Production FP16 OpenVINO detector for fire and smoke.",
                "weight_path": "fire-smoke-detection/fire-smoke.xml",
                "bin_path": "fire-smoke-detection/fire-smoke.bin",
                "model_type": "openvino_yolo",
            },
            "openvino_int8": {
                "label": "OpenVINO INT8 (High Speed CPU)",
                "description": "Quantized INT8 OpenVINO model for 2x faster CPU inference.",
                "weight_path": "fire-smoke-detection/fire-smoke-int8.xml",
                "bin_path": "fire-smoke-detection/fire-smoke-int8.bin",
                "model_type": "openvino_yolo",
            },
            "yolo_pytorch": {
                "label": "PyTorch YOLO (CPU/GPU)",
                "description": "Ultralytics YOLO checkpoint for Fire and Smoke detection.",
                "weight_path": "fire-smoke-detection/fire-smoke-yolo.pt",
                "pt_path": "fire-smoke-detection/fire-smoke-yolo.pt",
                "model_type": "yolov8_custom",
            },
            "onnx": {
                "label": "ONNX Runtime",
                "description": "ONNX export for Fire and Smoke detection.",
                "weight_path": "fire-smoke-detection/fire-smoke.onnx",
                "model_type": "onnx_yolo",
            },
        },
    },

    # ── 10. Fall Down & Safety Detection (OpenVINO CPU) ───────────────────────
    "fall_detection": {
        "id": "fall_detection",
        "name": "Fall Down Detection",
        "description": "Detects persons falling, lying, abnormal bending, or camera tampering",
        "icon": "🧍",
        "weight_path": _wp("fall-detection", "fallDown.xml"),
        "bin_path": _wp("fall-detection", "fallDown.bin"),
        "model_type": "openvino_yolo",
        "classes": {
            0: "Person",
            1: "Sitting",
            2: "Bending",
            3: "FallDown",
            4: "CameraTemper",
            5: "Train",
            6: "Train_Side_View",
        },
        "allowed_output_classes": ["FallDown", "CameraTemper", "Sitting", "Bending"],
        "alert_classes": ["FallDown", "CameraTemper"],
        "confidence_threshold": 0.70,
        "category": "safety",
        "default_variant": "openvino_falldown",
        "variants": {
            "openvino_falldown": {
                "label": "FallDown Standard (OpenVINO CPU)",
                "description": "Production OpenVINO model for falling, sitting, bending, and camera tampering.",
                "weight_path": "fall-detection/fallDown.xml",
                "bin_path": "fall-detection/fallDown.bin",
                "model_type": "openvino_yolo",
            },
            "pose_int8": {
                "label": "YOLO Pose INT8 (High-Speed Keypoints)",
                "description": "Quantized INT8 640px Pose Estimation model for 2x faster action and posture analysis.",
                "weight_path": "fall-detection/pose_int8.xml",
                "bin_path": "fall-detection/pose_int8.bin",
                "model_type": "openvino_pose",
            },
        },
    },

    # ── 11. Animal & Pet Detection (Hailo NPU primary / CPU fallback) ─────────
    "animal": {
        "id": "animal",
        "name": "Animal & Pet Detection",
        "description": "Detects stray animals, cattle, cows, dogs, cats, and pets accelerated on Hailo NPU",
        "icon": "🐾",
        "weight_path": _wp("animal-detection", "animal.xml"),
        "bin_path": _wp("animal-detection", "animal.bin"),
        "hef_path": _wp("person-detection", "yolov8s_h8.hef"),
        "pt_path": os.path.join(os.path.dirname(__file__), "../../../yolov8n.pt"),
        "model_type": "openvino_yolo",
        "classes": {
            14: "bird",
            15: "cat",
            16: "dog",
            17: "horse",
            18: "sheep",
            19: "cow",
            20: "elephant",
            21: "bear",
            22: "zebra",
            23: "giraffe",
        },
        "allowed_output_classes": ["cat", "dog", "cow", "horse", "sheep", "bird", "bear"],
        "alert_classes": ["cat", "dog", "cow", "horse", "sheep"],
        "confidence_threshold": 0.40,
        "category": "monitoring",
    },

    # ── 12. Gender Classification (Hailo NPU / OpenVINO CPU) ─────────────────
    "age_estimation": {
        "id": "age_estimation",
        "name": "Estimated age",
        "description": "Estimated age range for clear frontal faces during tracking and on event snapshots.",
        "icon": "🎂",
        "weight_path": _wp("age", "model.onnx"),
        "model_type": "onnx_age",
        "alert_classes": [],
        "confidence_threshold": 0.90,
        "category": "analytics",
    },
    "gender": {
        "id": "gender",
        "name": "Gender Classification",
        "description": "Estimates gender and face orientation. The installed variant runs on the CPU.",
        "icon": "⚧",
        "weight_path": _wp("gender-detection", "gender.xml"),
        "bin_path": _wp("gender-detection", "gender.bin"),
        "hef_path": _wp("person-detection", "person-gender-640-highaccuracy.hef"),
        "model_type": "openvino_yolo",
        "classes": {
            0: "Male",
            1: "Female",
            2: "M_face",
            3: "F_face",
            4: "m_side_face",
            5: "blur_face",
            6: "f_side_face",
        },
        "allowed_output_classes": ["Male", "Female", "M_face", "F_face", "m_side_face", "f_side_face"],
        "alert_classes": [],
        "confidence_threshold": 0.25,
        "category": "analytics",
        "default_variant": "openvino_gender",
        "variants": {
            "openvino_gender": {
                "label": "OpenVINO 7-Class (CPU surveillance)",
                "description": "Dedicated OpenVINO 7-class model for Male, Female, and facial orientations.",
                "weight_path": "gender-detection/gender.xml",
                "bin_path": "gender-detection/gender.bin",
                "hef_path": None,
                "model_type": "openvino_yolo",
                "classes": {
                    0: "Male",
                    1: "Female",
                    2: "M_face",
                    3: "F_face",
                    4: "m_side_face",
                    5: "blur_face",
                    6: "f_side_face",
                },
                "allowed_output_classes": ["Male", "Female", "M_face", "F_face", "m_side_face", "f_side_face"],
                "alert_classes": [],
            },
            "hailo_gender": {
                "label": "Legacy Hailo-8L export",
                "description": "Requires a separate multi-input decoder.",
                "unavailable_reason": "Hailo-8L multi-input export is unsupported by the current runtime.",
                "hef_path": "person-detection/person-gender-640-highaccuracy.hef",
                "weight_path": "gender-detection/gender.xml",
                "bin_path": "gender-detection/gender.bin",
                "model_type": "openvino_yolo",
                "classes": {
                    0: "Male",
                    1: "Female",
                    2: "M_face",
                    3: "F_face",
                    4: "m_side_face",
                    5: "blur_face",
                    6: "f_side_face",
                },
                "allowed_output_classes": ["Male", "Female", "M_face", "F_face", "m_side_face", "f_side_face"],
                "alert_classes": [],
            },
        },
    },

}


def get_model_info(model_id: str) -> dict:
    """Return registry entry for a given model ID."""
    return MODEL_REGISTRY.get(model_id, {})


def list_available_models():
    """Return list of all model IDs with name and availability status."""
    result = []
    openvino_types = {
        "openvino_yolo", "openvino_classifier", "openvino_face_det",
        "openvino_attribute", "openvino_embedding", "openvino_pose", "openvino_mask",
    }
    for mid, info in MODEL_REGISTRY.items():
        wp = info.get("weight_path")
        hef = info.get("hef_path")
        hef_exists = bool(hef and os.path.exists(hef))
        mtype = info.get("model_type", "")
        supports_hailo = bool(hef_exists or mid in (
            "person_vehicle", "animal", "face_detection"
        ))

        if mtype in openvino_types:
            available = bool(wp and os.path.exists(wp))
        elif info.get("hailo_only"):
            available = hef_exists
        else:
            available = (wp is None) or bool(wp and os.path.exists(wp)) or hef_exists

        variants = variant_catalog(mid)
        result.append({
            "id": mid,
            "name": info["name"],
            "description": info["description"],
            "icon": info["icon"],
            "category": info["category"],
            "model_type": mtype,
            "hailo_only": bool(info.get("hailo_only")),
            "available": available,
            "weight_path": wp,
            "hef_path": hef if hef_exists else None,
            "supports_hailo": supports_hailo,
            "default_variant": info.get("default_variant"),
            "camera_calibration": bool(info.get("camera_calibration")),
            "variants": variants,
        })
    return result
