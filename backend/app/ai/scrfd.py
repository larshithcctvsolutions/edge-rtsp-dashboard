"""Hailo-8/8L SCRFD 2.5G face & 5-landmark detector.

Runs ``scrfd_2.5g_h8l.hef`` / ``scrfd_2.5g_h8.hef`` on the shared Hailo
VDevice and decodes multi-scale raw anchor outputs (strides 8, 16, 32)
into native-frame face boxes and 5-point landmarks.
"""

import os
import threading
import cv2
import numpy as np

from app.ai.hailo import HailoDeviceManager


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= iou_thr]
    return keep


class SCRFDDetector:
    """Decode Hailo SCRFD raw feature maps into face + 5-landmark detections."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, hef_path: str, conf_threshold: float = 0.45):
        self.hef_path = hef_path
        self.conf_threshold = conf_threshold
        self._entry = None
        self._mgr = HailoDeviceManager.get_instance()
        self._lock = threading.Lock()
        self._anchor_cache = {}

    @property
    def ready(self) -> bool:
        return self._entry is not None

    def start(self):
        if not os.path.isfile(self.hef_path):
            raise FileNotFoundError(self.hef_path)
        from hailo_platform import HEF, ConfigureParams, FormatType, HailoStreamInterface, InputVStreamParams, OutputVStreamParams
        vdevice = self._mgr.acquire_device()
        hef = HEF(self.hef_path)
        inputs = hef.get_input_vstream_infos()
        cfg = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        groups = vdevice.configure(hef, cfg)
        if not groups:
            raise RuntimeError(f"Failed to configure SCRFD HEF: {self.hef_path}")
        group = groups[0]
        ip = InputVStreamParams.make(group, quantized=True, format_type=FormatType.UINT8)
        op = OutputVStreamParams.make(group, quantized=False, format_type=FormatType.FLOAT32)
        self._entry = {
            "hef": hef,
            "group": group,
            "ip": ip,
            "op": op,
            "input_name": inputs[0].name,
            "shape": inputs[0].shape,
            "lock": threading.Lock(),
        }

    def stop(self):
        if self._entry is not None:
            try:
                with self._mgr._lock:
                    self._mgr._ref_count = max(0, self._mgr._ref_count - 1)
            except Exception:
                pass
            self._entry = None

    def _anchors_for(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        cached = self._anchor_cache.get(key)
        if cached is None:
            ys, xs = np.mgrid[:feat_h, :feat_w]
            centers = np.stack([xs * stride, ys * stride], axis=-1).astype(np.float32)
            # Expand cleanly for NUM_ANCHORS=2 per spatial location
            centers = np.repeat(centers[:, :, None, :], self.NUM_ANCHORS, axis=2)
            cached = centers
            self._anchor_cache[key] = cached
        return cached

    def decode_outputs(self, raw: dict, fw: int, fh: int, scale: float,
                       left: int, top: int, iw: int, ih: int, conf_threshold: float):
        """Decode raw SCRFD dict outputs into frame-coordinate face dicts."""
        by_size = {}
        for arr in raw.values():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 4:
                a = a[0]
            if a.ndim != 3:
                continue
            by_size.setdefault(a.shape[0], {})[a.shape[-1]] = a

        boxes_list = []
        scores_list = []
        kpts_list = []

        for stride in self.STRIDES:
            fh_s = ih // stride
            fw_s = iw // stride
            tensors = by_size.get(fh_s)
            if not tensors:
                continue
            cls_t = tensors.get(self.NUM_ANCHORS)
            box_t = tensors.get(self.NUM_ANCHORS * 4)
            kpt_t = tensors.get(self.NUM_ANCHORS * 10)
            if cls_t is None or box_t is None:
                continue

            # Apply sigmoid only if raw logits fall outside [0, 1]
            c_min, c_max = float(cls_t.min()), float(cls_t.max())
            probs = (1.0 / (1.0 + np.exp(-np.clip(cls_t, -20.0, 20.0)))) if (c_min < 0.0 or c_max > 1.0) else cls_t
            hits = np.argwhere(probs >= conf_threshold)
            if len(hits) == 0:
                continue

            anchors = self._anchors_for(fh_s, fw_s, stride)
            box_reshaped = box_t.reshape(fh_s, fw_s, self.NUM_ANCHORS, 4) * stride
            kpt_reshaped = (kpt_t.reshape(fh_s, fw_s, self.NUM_ANCHORS, 5, 2) * stride) if kpt_t is not None else None

            for iy, ix, ia in hits:
                score = float(probs[iy, ix, ia])
                cx, cy = anchors[iy, ix, ia]
                l, t, r, b = box_reshaped[iy, ix, ia]
                x1 = max(0.0, min(float(fw), (float(cx - l) - left) / scale))
                y1 = max(0.0, min(float(fh), (float(cy - t) - top) / scale))
                x2 = max(0.0, min(float(fw), (float(cx + r) - left) / scale))
                y2 = max(0.0, min(float(fh), (float(cy + b) - top) / scale))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                boxes_list.append([x1, y1, x2, y2])
                scores_list.append(score)
                if kpt_reshaped is not None:
                    pts = []
                    for kp in kpt_reshaped[iy, ix, ia]:
                        px = (float(cx + kp[0]) - left) / scale
                        py = (float(cy + kp[1]) - top) / scale
                        pts.append([px, py])
                    kpts_list.append(pts)
                else:
                    kpts_list.append([])

        if not boxes_list:
            return []
        boxes_np = np.array(boxes_list, dtype=np.float32)
        scores_np = np.array(scores_list, dtype=np.float32)
        keep = _nms(boxes_np, scores_np, iou_thr=0.4)
        out = []
        for idx in keep:
            x1, y1, x2, y2 = boxes_np[idx].tolist()
            det = {
                "class_name": "face",
                "confidence": round(float(scores_np[idx]), 4),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "confidence_kind": "hailo_hardware_detection",
            }
            if kpts_list[idx]:
                det["landmarks"] = kpts_list[idx]
            out.append(det)
        return out

    def detect(self, frame: np.ndarray, conf_threshold: float | None = None):
        if self._entry is None:
            raise RuntimeError("SCRFDDetector not started")
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        entry = self._entry
        ih, iw, _ = entry["shape"]
        fh, fw = frame.shape[:2]
        scale = min(iw / fw, ih / fh)
        nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
        left, top = (iw - nw) // 2, (ih - nh) // 2
        canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
        with entry["lock"]:
            from hailo_platform import InferVStreams
            with InferVStreams(entry["group"], entry["ip"], entry["op"]) as pipeline:
                raw = pipeline.infer({entry["input_name"]: np.expand_dims(canvas, 0)})
        return self.decode_outputs(raw, fw, fh, scale, left, top, iw, ih, thresh)
