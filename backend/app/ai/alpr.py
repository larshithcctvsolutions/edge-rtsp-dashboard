"""Lightweight vehicle license plate ROI extractor and optional local OCR."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT, settings


VEHICLE_CLASSES = frozenset({"car", "motorcycle", "truck", "bus"})
_PLATE_PATTERN = re.compile(r"^[A-Z0-9]{4,10}$")
_ocr_session = None
_ocr_attempted = False


def extract_plate_roi(frame: Optional[np.ndarray], vehicle_bbox) -> Optional[Dict[str, Any]]:
    """Locate a likely license plate rectangle in the lower region of a detected vehicle."""
    if frame is None or not getattr(frame, "size", 0) or not vehicle_bbox or len(vehicle_bbox) < 4:
        return None
    fh, fw = frame.shape[:2]
    vx, vy, vw, vh = [int(float(v)) for v in vehicle_bbox[:4]]
    if vw < 60 or vh < 40:
        return None
    # Restrict search to bottom 65% of the vehicle bounding box where plates mount
    rx1 = max(0, vx + int(vw * 0.12))
    rx2 = min(fw, vx + int(vw * 0.88))
    ry1 = max(0, vy + int(vh * 0.35))
    ry2 = min(fh, vy + vh)
    if rx2 - rx1 < 36 or ry2 - ry1 < 18:
        return None

    roi = frame[ry1:ry2, rx1:rx2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    sobel_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad = cv2.convertScaleAbs(sobel_x)
    _, thresh = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = 0.0
    roi_h, roi_w = gray.shape[:2]
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 30 or h < 10 or w > roi_w * 0.85 or h > roi_h * 0.65:
            continue
        aspect = w / max(1.0, float(h))
        if not (1.8 <= aspect <= 6.2):
            continue
        area = w * h
        edge_density = float(np.mean(grad[y:y + h, x:x + w]))
        score = edge_density * min(1.0, area / max(1.0, roi_w * roi_h * 0.12))
        if score > best_score:
            best_score = score
            pad_x = max(2, int(w * 0.08))
            pad_y = max(2, int(h * 0.12))
            px1 = max(0, rx1 + x - pad_x)
            py1 = max(0, ry1 + y - pad_y)
            px2 = min(fw, rx1 + x + w + pad_x)
            py2 = min(fh, ry1 + y + h + pad_y)
            best = {
                "bbox": [float(px1), float(py1), float(px2 - px1), float(py2 - py1)],
                "score": round(float(score), 3),
                "crop": frame[py1:py2, px1:px2],
            }
    return best


def _run_tesseract(crop: np.ndarray) -> Optional[str]:
    binary = shutil.which("tesseract")
    if not binary or crop is None or not getattr(crop, "size", 0):
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        cv2.imwrite(tmp_path, bw)
        res = subprocess.run(
            [binary, tmp_path, "stdout", "--psm", "7", "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
            capture_output=True, text=True, timeout=1.5,
        )
        cleaned = re.sub(r"[^A-Z0-9]", "", (res.stdout or "").upper())
        return cleaned if _PLATE_PATTERN.match(cleaned) else None
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _run_onnx_plate_ocr(crop: np.ndarray) -> Optional[str]:
    global _ocr_session, _ocr_attempted
    onnx_path = PROJECT_ROOT / "weights" / "alpr" / "plate_ocr.onnx"
    if not _ocr_attempted:
        _ocr_attempted = True
        if onnx_path.is_file():
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                _ocr_session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception:
                _ocr_session = None
    if _ocr_session is None or crop is None or not getattr(crop, "size", 0):
        return None
    try:
        alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        inp = _ocr_session.get_inputs()[0]
        _, c, h, w = inp.shape
        resized = cv2.resize(crop, (int(w), int(h)), interpolation=cv2.INTER_AREA)
        if int(c) == 1:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[:, :, None]
        else:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        arr = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        logits = _ocr_session.run(None, {inp.name: arr})[0]
        indices = np.argmax(logits[0], axis=-1).tolist()
        chars = []
        prev = -1
        for idx in indices:
            if idx != prev and 0 < idx <= len(alphabet):
                chars.append(alphabet[idx - 1])
            prev = idx
        cleaned = "".join(chars)
        return cleaned if _PLATE_PATTERN.match(cleaned) else None
    except Exception:
        return None


def match_plate_policy(plate_text: Optional[str], allowlist: Optional[List[str]] = None,
                       blocklist: Optional[List[str]] = None) -> Optional[str]:
    if not plate_text:
        return None
    norm = re.sub(r"[^A-Z0-9]", "", plate_text.upper())
    allow = {re.sub(r"[^A-Z0-9]", "", p.upper()) for p in (allowlist or []) if p}
    block = {re.sub(r"[^A-Z0-9]", "", p.upper()) for p in (blocklist or []) if p}
    if norm in block:
        return "blocklist"
    if norm in allow:
        return "allowlist"
    return None


def detect_vehicle_plate(frame: Optional[np.ndarray], vehicle_bbox) -> Optional[Dict[str, Any]]:
    """Return plate ROI bbox and recognized plate_text (when local OCR engine is installed)."""
    roi = extract_plate_roi(frame, vehicle_bbox)
    if roi is None:
        return None
    crop = roi.get("crop")
    text = _run_onnx_plate_ocr(crop) or _run_tesseract(crop)
    policy = match_plate_policy(
        text,
        getattr(settings.events, "plate_allowlist", []),
        getattr(settings.events, "plate_blocklist", []),
    )
    return {
        "bbox": roi["bbox"],
        "score": roi["score"],
        "plate_text": text,
        "plate_policy": policy,
    }
