"""
Hailo-8 NPU Service & Official Examples Discovery.

Provides non-intrusive hardware diagnostics, model inspection, and examples catalog
for official Hailo-8 pipelines (detection, pose estimation, instance segmentation, depth)
without disrupting active camera RTSP pipelines or background inferencing.
"""

import os
import glob
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional

try:
    from hailo_platform import HEF
    HAILO_PLATFORM_AVAILABLE = True
except ImportError:
    HAILO_PLATFORM_AVAILABLE = False


HAILO_MODELS_DIR = "/usr/share/hailo-models"
HAILO_EXAMPLES_DIR = "/home/pi/hailo-rpi5-examples"


import time

_hailo_hw_cache: Optional[Dict[str, Any]] = None
_hailo_hw_cache_time: float = 0.0


def get_hailo_hardware_status(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Query Hailo hardware link, firmware, and driver status.
    Auto-detects architecture (Hailo-8, Hailo-8L, Hailo-10) and TOPS (13 TOPS vs 26 TOPS).
    Uses hailortcli if installed or system device files.
    """
    global _hailo_hw_cache, _hailo_hw_cache_time
    now = time.time()
    if not force_refresh and _hailo_hw_cache is not None and (now - _hailo_hw_cache_time) < 15.0:
        return _hailo_hw_cache

    status: Dict[str, Any] = {
        "device_name": "Hailo AI Acceleration Module",
        "architecture": "Hailo-8",
        "compute_tops": 26,
        "interconnect": "PCIe Gen 2.0 x1",
        "driver_status": "Unknown",
        "firmware_version": "Unknown",
        "device_bdf": "0001:01:00.0",
        "hailort_available": HAILO_PLATFORM_AVAILABLE,
        "device_present": False,
        "active_pipeline": "edge-rtsp-ai (Hailo PCIe VDevice)",
    }

    # Check for /dev/hailo* character devices
    hailo_devs = [f"/dev/{d}" for d in ["hailo0", "hailo1"] if os.path.exists(f"/dev/{d}")]
    if hailo_devs:
        status["device_present"] = True
        status["driver_status"] = "Operational (PCIe Link Ready)"
        status["device_file"] = hailo_devs[0]

    # Inspect Raspberry Pi HAT device-tree (e.g. Raspberry Pi AI Kit HAT)
    hat_product = ""
    for dt_path in ["/proc/device-tree/hat/product", "/sys/firmware/devicetree/base/hat/product"]:
        if os.path.exists(dt_path):
            try:
                with open(dt_path, "r", errors="ignore") as f:
                    hat_product = f.read().strip("\x00 \r\n")
                    if hat_product:
                        status["hat_product"] = hat_product
                        break
            except Exception:
                pass

    raw_cli_output = ""
    # Query hailortcli if available
    try:
        res = subprocess.run(
            ["hailortcli", "fw-control", "identify"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=2.0
        )
        if res.returncode == 0:
            status["device_present"] = True
            raw_cli_output = res.stdout
            for line in res.stdout.splitlines():
                line_str = line.strip()
                if not line_str or ":" not in line_str:
                    continue
                k, v = [part.strip() for part in line_str.split(":", 1)]
                k_lower = k.lower()
                if "firmware version" in k_lower:
                    status["firmware_version"] = v
                elif k_lower == "device":
                    status["device_bdf"] = v
                elif "board name" in k_lower:
                    status["board_name"] = v
                elif "device architecture" in k_lower:
                    status["device_architecture"] = v
                elif "product name" in k_lower:
                    status["product_name"] = v
                elif "part number" in k_lower:
                    status["part_number"] = v
                elif "operating mode" in k_lower:
                    status["operating_mode"] = v
    except Exception:
        pass

    # If hailortcli not found or failed, try lspci
    if not raw_cli_output and os.path.exists("/dev/hailo0"):
        try:
            res_lspci = subprocess.run(
                ["lspci", "-nn"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=2.0
            )
            if res_lspci.returncode == 0:
                for line in res_lspci.stdout.splitlines():
                    if "hailo" in line.lower() or "1e60" in line.lower():
                        raw_cli_output += "\n" + line
                        parts = line.split(None, 1)
                        if len(parts) > 1:
                            status["device_bdf"] = parts[0]
        except Exception:
            pass

    # Determine architecture & compute TOPS from gathered diagnostics
    arch_str = status.get("device_architecture", "").strip().upper()
    board_str = status.get("board_name", "").strip().upper()
    prod_str = status.get("product_name", "").strip().upper()
    part_str = status.get("part_number", "").strip().upper()

    combined_info = " ".join([
        arch_str,
        board_str,
        prod_str,
        part_str,
        hat_product,
        raw_cli_output
    ]).upper()

    if "HAILO8L" in arch_str or "8L" in arch_str or "8L" in board_str or "8L" in prod_str or "HM21L" in part_str or "AI KIT" in hat_product.upper():
        status["architecture"] = "Hailo-8L"
        status["compute_tops"] = 13
        status["device_name"] = "Hailo-8L AI Acceleration Module"
    elif "HAILO10" in arch_str or "10" in board_str or "HAILO10" in combined_info:
        status["architecture"] = "Hailo-10"
        status["compute_tops"] = 40
        status["device_name"] = "Hailo-10 AI Acceleration Module"
    elif "HAILO8" in arch_str or "HAILO-8" in combined_info or "HM218" in combined_info:
        status["architecture"] = "Hailo-8"
        status["compute_tops"] = 26
        status["device_name"] = "Hailo-8 AI Acceleration Module"
    else:
        # Default fallback
        status["architecture"] = "Hailo-8"
        status["compute_tops"] = 26
        status["device_name"] = "Hailo-8 AI Acceleration Module"

    status["board"] = f"{status['architecture']} ({status['compute_tops']} TOPS)" if status["device_present"] else "Inactive"
    status["active_pipeline"] = f"edge-rtsp-ai ({status['architecture']} PCIe VDevice)"

    _hailo_hw_cache = status
    _hailo_hw_cache_time = now
    return status


def list_installed_hef_models() -> List[Dict[str, Any]]:
    """
    List all compiled Hailo Executable Files (.hef) present in standard directories.
    """
    models = []
    search_dirs = [
        HAILO_MODELS_DIR,
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../weights/person-detection")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../weights/ppe-detection")),
    ]

    seen_filenames = set()
    for directory in search_dirs:
        if not os.path.isdir(directory):
            continue
        for hef_file in glob.glob(os.path.join(directory, "*.hef")):
            filename = os.path.basename(hef_file)
            if filename in seen_filenames:
                continue
            seen_filenames.add(filename)
            size_mb = round(os.path.getsize(hef_file) / (1024 * 1024), 2)
            
            # Infer task type and compatibility from filename
            task = "Object Detection"
            category = "general"
            active_purpose = None
            if filename in ("yolov11s_h8.hef", "yolov11s_h8l.hef"):
                task = "Person, Vehicle & Animal Detection"
                active_purpose = "Powers Person, Vehicle & Animal (Active default)"
            elif filename in ("yolov8s_h8.hef", "yolov8s_h8l.hef"):
                task = "Person, Vehicle & Animal Detection"
                active_purpose = "Backup detector for Person, Vehicle & Animal (selectable)"
            elif filename == "ppe_best.hef":
                task = "PPE & Safety Gear Detection"
                category = "safety"
                active_purpose = "Powers Safety Helmet & Vest Detection (Active)"
            elif "pose" in filename.lower():
                task = "Human Pose Estimation (17 Keypoints)"
                category = "pose"
            elif "seg" in filename.lower():
                task = "Instance Segmentation (Polygons)"
                category = "segmentation"
            elif "face" in filename.lower() or "scrfd" in filename.lower():
                task = "Face Detection"
                category = "face"
            elif "ppe" in filename.lower():
                task = "PPE & Safety Gear Detection"
                category = "safety"

            models.append({
                "filename": filename,
                "path": hef_file,
                "size_mb": size_mb,
                "task": task,
                "category": category,
                "architecture": "Hailo-8" if "_h8." in filename or "ppe_" in filename else "Hailo-8 / 8L",
                "in_use": bool(active_purpose),
                "active_purpose": active_purpose,
            })

    return sorted(models, key=lambda m: (not m["in_use"], m["filename"]))


def list_official_examples() -> List[Dict[str, Any]]:
    """
    Catalog of official Hailo Raspberry Pi 5 examples with technical specs.
    """
    has_examples_repo = os.path.isdir(HAILO_EXAMPLES_DIR)

    examples = [
        {
            "id": "pose_estimation",
            "name": "Human Pose Estimation",
            "icon": "🤸",
            "hef_model": "yolov8s_pose_h8.hef",
            "task": "17 Skeletal Keypoints Tracking",
            "description": "Estimates 17 human anatomical keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles) in real time for posture and ergonomic analysis.",
            "pipeline_type": "GStreamer + HailoRT Post-Process",
            "script": "basic_pipelines/pose_estimation.py",
            "script_path": os.path.join(HAILO_EXAMPLES_DIR, "basic_pipelines/pose_estimation.py") if has_examples_repo else None,
            "input_resolution": "640x640 RGB",
            "output_format": "Keypoint Heatmaps + Joint Coordinates",
            "fps_target": "30 FPS",
            "ready": os.path.exists(os.path.join(HAILO_MODELS_DIR, "yolov8s_pose_h8.hef")),
        },
        {
            "id": "instance_segmentation",
            "name": "Instance Segmentation",
            "icon": "🧩",
            "hef_model": "yolov5n_seg_h8.hef",
            "task": "Pixel-Level Polygon Masking",
            "description": "Generates precise polygon segmentation masks for each detected entity across standard COCO categories with Proto mask coefficients.",
            "pipeline_type": "GStreamer + HailoRT Post-Process",
            "script": "basic_pipelines/instance_segmentation.py",
            "script_path": os.path.join(HAILO_EXAMPLES_DIR, "basic_pipelines/instance_segmentation.py") if has_examples_repo else None,
            "input_resolution": "640x640 RGB",
            "output_format": "Bounding Boxes + 32-dim Proto Mask Coeffs",
            "fps_target": "30 FPS",
            "ready": os.path.exists(os.path.join(HAILO_MODELS_DIR, "yolov5n_seg_h8.hef")),
        },
        {
            "id": "detection",
            "name": "Real-Time Object Detection",
            "icon": "🚀",
            "hef_model": "yolov11s_h8.hef",
            "task": "80-Class General Object Detection",
            "description": "High-throughput 80-class detection pipeline featuring Hailo hardware NMS acceleration (powers our primary live person & vehicle pipeline). YOLOv8s remains installed as the backup variant.",
            "pipeline_type": "GStreamer / Native HailoRT VDevice",
            "script": "basic_pipelines/detection.py",
            "script_path": os.path.join(HAILO_EXAMPLES_DIR, "basic_pipelines/detection.py") if has_examples_repo else None,
            "input_resolution": "640x640 RGB",
            "output_format": "Native HAILO_NMS [ymin, xmin, ymax, xmax, score]",
            "fps_target": "30+ FPS",
            "ready": any(os.path.exists(os.path.join(folder, name))
                         for folder in (HAILO_MODELS_DIR,
                                        os.path.abspath(os.path.join(
                                            os.path.dirname(__file__),
                                            "../../../weights/person-detection")))
                         for name in ("yolov11s_h8.hef", "yolov8s_h8.hef")),
        },
        {
            "id": "face_detection",
            "name": "SCRFD Face Detection",
            "icon": "👤",
            "hef_model": "scrfd_2.5g_h8l.hef",
            "task": "High-Density Facial Bounding Boxes",
            "description": "Deep face detector designed for challenging retail and surveillance angles with low false-positive rate.",
            "pipeline_type": "HailoRT Inference",
            "script": "basic_pipelines/detection_simple.py",
            "script_path": os.path.join(HAILO_EXAMPLES_DIR, "basic_pipelines/detection_simple.py") if has_examples_repo else None,
            "input_resolution": "640x640 RGB",
            "output_format": "Face Rectangles + 5 Facial Landmarks",
            "fps_target": "30 FPS",
            "ready": os.path.exists(os.path.join(HAILO_MODELS_DIR, "scrfd_2.5g_h8l.hef")),
        },
        {
            "id": "depth_estimation",
            "name": "Monocular Depth Estimation",
            "icon": "🌊",
            "hef_model": "fast_depth_h8.hef",
            "task": "Per-Pixel Distance Estimation",
            "description": "Estimates continuous scene depth and distance gradients directly from standard 2D camera frames.",
            "pipeline_type": "GStreamer + Depth Post-Process",
            "script": "basic_pipelines/depth.py",
            "script_path": os.path.join(HAILO_EXAMPLES_DIR, "basic_pipelines/depth.py") if has_examples_repo else None,
            "input_resolution": "Variable RGB",
            "output_format": "Grayscale Depth Distance Map",
            "fps_target": "25 FPS",
            "ready": has_examples_repo,
        },
    ]

    return examples


def inspect_hef_model(hef_identifier: str) -> Dict[str, Any]:
    """
    Safely inspect input and output virtual streams of a HEF file
    without allocating VDevice resources or disrupting live streaming.
    """
    if not hef_identifier or "\x00" in hef_identifier:
        return {"success": False, "error": "Invalid HEF identifier."}

    weights_root = (Path(__file__).resolve().parents[3] / "weights").resolve()
    allowed_roots = [
        Path(HAILO_MODELS_DIR).resolve(),
        (weights_root / "person-detection").resolve(),
        (weights_root / "ppe-detection").resolve(),
        weights_root,
    ]

    def _is_allowed_hef(candidate: Path) -> Optional[str]:
        try:
            resolved = candidate.resolve()
        except OSError:
            return None
        if resolved.suffix.lower() != ".hef" or not resolved.is_file():
            return None
        if any(resolved.is_relative_to(root) for root in allowed_roots):
            return str(resolved)
        return None

    target_path = None
    if os.path.isabs(hef_identifier):
        target_path = _is_allowed_hef(Path(hef_identifier))
    else:
        names = [hef_identifier] if hef_identifier.lower().endswith(".hef") else [hef_identifier, f"{hef_identifier}.hef"]
        for root in allowed_roots:
            for name in names:
                found = _is_allowed_hef(root / name)
                if found:
                    target_path = found
                    break
            if target_path:
                break

    if not target_path:
        return {
            "success": False,
            "error": f"HEF model '{hef_identifier}' was not found in installed model directories.",
        }

    result = {
        "success": True,
        "filename": os.path.basename(target_path),
        "path": target_path,
        "size_bytes": os.path.getsize(target_path),
        "size_mb": round(os.path.getsize(target_path) / (1024 * 1024), 2),
        "input_streams": [],
        "output_streams": [],
        "hailort_inspected": False,
    }

    if HAILO_PLATFORM_AVAILABLE:
        try:
            hef = HEF(target_path)
            for s in hef.get_input_vstream_infos():
                result["input_streams"].append({
                    "name": s.name,
                    "shape": list(s.shape),
                    "format": str(s.format.type) if hasattr(s, "format") else "UINT8",
                })
            for s in hef.get_output_vstream_infos():
                result["output_streams"].append({
                    "name": s.name,
                    "shape": list(s.shape),
                    "format": str(s.format.type) if hasattr(s, "format") else "FLOAT32",
                    "order": str(s.format.order) if hasattr(s, "format") else "Unknown",
                })
            result["hailort_inspected"] = True
        except Exception as ex:
            result["inspection_note"] = f"Basic metadata parsed (HailoRT HEF read note: {ex})"
    else:
        result["inspection_note"] = "hailo_platform not available in local environment (running in simulation mode)"

    return result
