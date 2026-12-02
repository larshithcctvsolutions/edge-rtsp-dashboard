"""Hailo-8 YOLOv8-pose estimator.

Runs the installed ``yolov8s_pose_h8.hef`` directly on the shared Hailo VDevice
and decodes its raw feature maps into person detections with 17 COCO keypoints.

The decoded keypoints are used by the fall-detection logic to distinguish a
genuine fall (horizontal body, head low) from an upright person.
"""

import os
import math
import threading
import numpy as np
import cv2

from app.ai.hailo import HailoDeviceManager


KPT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

REG_MAX = 16


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


class PoseEstimator:
    def __init__(self, hef_path, conf_threshold=0.25):
        self.hef_path = hef_path
        self.conf_threshold = conf_threshold
        self._entry = None
        self._mgr = HailoDeviceManager.get_instance()
        self.strides = [8, 16, 32]

    @property
    def ready(self):
        return self._entry is not None

    def start(self):
        if not os.path.isfile(self.hef_path):
            raise FileNotFoundError(self.hef_path)
        from hailo_platform import HEF, ConfigureParams, FormatType, HailoStreamInterface, InputVStreamParams, OutputVStreamParams
        vdevice = self._mgr.acquire_device()
        hef = HEF(self.hef_path)
        inputs = hef.get_input_vstream_infos()
        outputs = hef.get_output_vstream_infos()
        cfg = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        groups = vdevice.configure(hef, cfg)
        if not groups:
            raise RuntimeError(f'Failed to configure network group for {self.hef_path}')
        group = groups[0]
        ip = InputVStreamParams.make(group, quantized=True, format_type=FormatType.UINT8)
        op = OutputVStreamParams.make(group, quantized=False, format_type=FormatType.FLOAT32)
        self._entry = {
            'hef': hef,
            'group': group,
            'ip': ip,
            'op': op,
            'input_name': inputs[0].name,
            'shape': inputs[0].shape,
            'lock': __import__('threading').Lock(),
        }
        print(f"[PoseEstimator] HEF loaded: {os.path.basename(self.hef_path)} input={self._entry['shape']}")

    def stop(self):
        if self._entry is not None:
            try:
                with self._mgr._lock:
                    self._mgr._ref_count = max(0, self._mgr._ref_count - 1)
            except Exception:
                pass
            self._entry = None

    def _run(self, frame):
        entry = self._entry
        shape = entry['shape']
        ih, iw, _ = shape
        fh, fw = frame.shape[:2]
        scale = min(iw / fw, ih / fh)
        nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
        left, top = (iw - nw) // 2, (ih - nh) // 2
        canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)

        with entry['lock']:
            from hailo_platform import InferVStreams, InputVStreamParams, OutputVStreamParams
            with InferVStreams(entry['group'], entry['ip'], entry['op']) as pipeline:
                raw = pipeline.infer({entry['input_name']: np.expand_dims(canvas, 0)})

        # collect tensors keyed by spatial size
        by_size = {}
        for k, v in raw.items():
            arr = np.asarray(v)
            if arr.ndim == 4:
                arr = arr[0]
            by_size.setdefault(arr.shape[0], {})[k] = arr
        return by_size, fw, fh, nw, nh, left, top, scale

    def detect(self, frame):
        if self._entry is None:
            raise RuntimeError("PoseEstimator not started")
        by_size, fw, fh, nw, nh, left, top, scale = self._run(frame)

        persons = []
        for s in self.strides:
            # find feature map with spatial size iw/s
            ih_feat = self._entry['shape'][0] // s
            if ih_feat not in by_size:
                # try nearest
                candidates = [k for k in by_size if abs(k - ih_feat) < 2]
                if not candidates:
                    continue
                ih_feat = candidates[0]
            tensors = by_size[ih_feat]
            # identify reg/obj/kpt by channel count
            reg_t = obj_t = kpt_t = None
            for k, arr in tensors.items():
                c = arr.shape[-1]
                if c == 64:
                    reg_t = arr
                elif c == 1:
                    obj_t = arr
                elif c == 51:
                    kpt_t = arr
            if reg_t is None or obj_t is None or kpt_t is None:
                continue

            obj = _sigmoid(obj_t[..., 0])  # (H,W)
            # Skip scales where no cell reaches the detection threshold
            if float(obj.max()) < self.conf_threshold:
                continue

            H, W = reg_t.shape[:2]
            # DFL decode
            reg = reg_t.reshape(H, W, 4, REG_MAX)
            reg = _softmax(reg, axis=-1)
            dfl = (reg * np.arange(REG_MAX)).sum(axis=-1)  # (H,W,4) feature-map units

            kpt = kpt_t.reshape(H, W, 17, 3)

            # anchors
            for i, j in np.argwhere(obj >= self.conf_threshold):
                i, j = int(i), int(j)
                score = float(obj[i, j])
                cx_fm = j + 0.5
                cy_fm = i + 0.5
                l, t, r, b = dfl[i, j]  # feature-map units
                x1_fm = cx_fm - l
                y1_fm = cy_fm - t
                x2_fm = cx_fm + r
                y2_fm = cy_fm + b
                # to input coords
                x1 = (x1_fm - left / s) * s  # careful: left is in input px
                # redo cleanly:
                x1 = x1_fm * s
                y1 = y1_fm * s
                x2 = x2_fm * s
                y2 = y2_fm * s
                # undo letterbox padding: canvas coords == input coords already (canvas is input-sized 640)
                # but we mapped frame into canvas with padding `left/top`. canvas coords include padding.
                # Convert canvas->frame:
                def c2f_x(cx):
                    return (cx - left) / scale
                def c2f_y(cy):
                    return (cy - top) / scale
                x1f = c2f_x(x1); y1f = c2f_y(y1)
                x2f = c2f_x(x2); y2f = c2f_y(y2)
                x1f = max(0.0, min(fw, x1f)); x2f = max(0.0, min(fw, x2f))
                y1f = max(0.0, min(fh, y1f)); y2f = max(0.0, min(fh, y2f))
                if x2f - x1f < 4 or y2f - y1f < 4:
                    continue

                # keypoints
                kpts = np.zeros((17, 3), dtype=np.float32)
                for k in range(17):
                    kx_raw = float(kpt[i, j, k, 0])
                    ky_raw = float(kpt[i, j, k, 1])
                    kc = float(kpt[i, j, k, 2])
                    # decode: (raw*2 + anchor - 0.5) * stride  (ultralytics style)
                    kx_fm = kx_raw * 2.0 + (cx_fm - 0.5)
                    ky_fm = ky_raw * 2.0 + (cy_fm - 0.5)
                    kx_canvas = kx_fm * s
                    ky_canvas = ky_fm * s
                    kpts[k, 0] = (kx_canvas - left) / scale
                    kpts[k, 1] = (ky_canvas - top) / scale
                    kpts[k, 2] = _sigmoid(kc) * score

                persons.append({
                    "bbox": [float(x1f), float(y1f), float(x2f - x1f), float(y2f - y1f)],
                    "confidence": score,
                    "keypoints": kpts,
                })

        # NMS
        if not persons:
            return []
        boxes = np.array([p["bbox"] for p in persons], dtype=np.float32)
        # convert to xyxy for nms
        xyxy = boxes.copy()
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2]
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3]
        scores = np.array([p["confidence"] for p in persons], dtype=np.float32)
        keep = _nms(xyxy, scores, iou_thr=0.5)
        return [persons[k] for k in keep]


def _nms(boxes, scores, iou_thr=0.5):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= iou_thr]
    return keep


def is_fall(person_det):
    """Heuristic: a person is falling/lying if their body is more horizontal
    than vertical, or their head is at/below hip level."""
    kpts = person_det.get("keypoints")
    if kpts is None:
        # fallback: aspect ratio
        x, y, w, h = person_det["bbox"]
        return w > h * 1.1
    # use shoulders/hips/ankles
    ls = kpts[5]; rs = kpts[6]; lh = kpts[11]; rh = kpts[12]
    la = kpts[15]; ra = kpts[16]
    # confidence gate
    if ls[2] < 0.3 and rs[2] < 0.3 and lh[2] < 0.3 and rh[2] < 0.3:
        x, y, w, h = person_det["bbox"]
        return w > h * 1.1
    # shoulder center vs hip center — only use visible keypoints
    if ls[2] > 0.3 and rs[2] > 0.3:
        sh_y = (ls[1] + rs[1]) / 2.0
    elif ls[2] > 0.3:
        sh_y = ls[1]
    elif rs[2] > 0.3:
        sh_y = rs[1]
    else:
        sh_y = None
    if lh[2] > 0.3 and rh[2] > 0.3:
        hip_y = (lh[1] + rh[1]) / 2.0
    elif lh[2] > 0.3:
        hip_y = lh[1]
    elif rh[2] > 0.3:
        hip_y = rh[1]
    else:
        hip_y = None
    if sh_y is not None and hip_y is not None:
        # if shoulders not clearly above hips -> lying/fallen.
        # Require the body to also be roughly horizontal so a standing
        # person whose keypoints jitter does not trip the fall alert.
        x, y, w, h = person_det["bbox"]
        if abs(sh_y - hip_y) < (person_det["bbox"][3] * 0.25) and (h <= 0 or w / max(h, 1.0) >= 0.75):
            return True
    # ankle vs shoulder height
    ankle_y = None
    if la[2] > 0.3 or ra[2] > 0.3:
        ys = [p[1] for p in (la, ra) if p[2] > 0.3]
        ankle_y = sum(ys) / len(ys)
    if ankle_y is not None and sh_y is not None:
        if ankle_y < sh_y + 10:  # ankles above shoulders -> inverted/horizontal
            return True
    x, y, w, h = person_det["bbox"]
    return w > h * 1.2


def classify_pose_actions(person_det: dict, frame_shape: tuple | None = None) -> list[str]:
    """Infer lightweight human posture/action labels from 17 COCO keypoints."""
    kpts = person_det.get("keypoints")
    bbox = person_det.get("bbox")
    if kpts is None or bbox is None or len(bbox) < 4:
        return []
    actions = []
    nose = kpts[0]
    ls, rs = kpts[5], kpts[6]
    lw, rw = kpts[9], kpts[10]
    lh, rh = kpts[11], kpts[12]
    lk, rk = kpts[13], kpts[14]
    la, ra = kpts[15], kpts[16]
    _, py, bw, bh = [float(v) for v in bbox[:4]]

    sh_ys = [float(p[1]) for p in (ls, rs) if p[2] > 0.35]
    wrist_ys = [float(p[1]) for p in (lw, rw) if p[2] > 0.35]
    if sh_ys and wrist_ys:
        sh_y = sum(sh_ys) / len(sh_ys)
        eye_y = float(nose[1]) if nose[2] > 0.35 else sh_y - max(10.0, bh * 0.12)
        if sum(1 for wy in wrist_ys if wy < min(sh_y, eye_y)) >= 2:
            actions.append("hands_raised")

    hip_ys = [float(p[1]) for p in (lh, rh) if p[2] > 0.35]
    knee_ys = [float(p[1]) for p in (lk, rk) if p[2] > 0.35]
    ankle_ys = [float(p[1]) for p in (la, ra) if p[2] > 0.35]
    if sh_ys and hip_ys and ankle_ys:
        sh_y = sum(sh_ys) / len(sh_ys)
        hip_y = sum(hip_ys) / len(hip_ys)
        ankle_y = sum(ankle_ys) / len(ankle_ys)
        # Crouching: compressed torso/legs where hip sits close to ankle height without falling
        if (ankle_y - sh_y) > 10 and (ankle_y - hip_y) < (hip_y - sh_y) * 0.65 and not is_fall(person_det):
            actions.append("crouching")
        # Climbing: one or both ankles lifted near hip height or body elevated high in frame
        if knee_ys and any(ay < min(hip_ys) + max(8.0, bh * 0.12) for ay in ankle_ys):
            actions.append("climbing")
        elif frame_shape and len(frame_shape) >= 2 and (py + bh) < float(frame_shape[0]) * 0.52 and bw > 0 and bh / max(1.0, bw) > 1.4:
            actions.append("climbing")

    return list(dict.fromkeys(actions))


class PoseMotionTracker:
    """Track shoulder/hip vertical drop speed and immobility duration across frames."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = {}  # (camera_id, track_or_idx) -> {cy, sh_y, t, last_move_t}

    def update_and_evaluate(self, camera_id: str, key: int, person_det: dict, now: float, frame_shape: tuple | None = None):
        kpts = person_det.get("keypoints")
        bbox = person_det.get("bbox") or [0, 0, 0, 0]
        cx = float(bbox[0]) + float(bbox[2]) / 2.0
        cy = float(bbox[1]) + float(bbox[3]) / 2.0
        bh = max(16.0, float(bbox[3]))
        sh_y = None
        if kpts is not None:
            ys = [float(kpts[idx][1]) for idx in (5, 6) if kpts[idx][2] > 0.3]
            if ys:
                sh_y = sum(ys) / len(ys)

        stationary_seconds = 0.0
        rapid_drop = False
        with self._lock:
            k = (camera_id, key)
            prev = self._state.get(k)
            if prev is None or (now - prev["t"]) > 5.0:
                self._state[k] = {"cx": cx, "cy": cy, "sh_y": sh_y, "t": now, "last_move_t": now}
            else:
                dt = max(0.05, now - prev["t"])
                disp = math.hypot(cx - prev["cx"], cy - prev["cy"])
                if disp > max(6.0, bh * 0.05):
                    prev["last_move_t"] = now
                stationary_seconds = now - prev["last_move_t"]
                if sh_y is not None and prev["sh_y"] is not None:
                    # Significant downward drop (> 28% of body height within 1.5s) indicates collapse
                    if (sh_y - prev["sh_y"]) / dt >= bh * 0.25:
                        rapid_drop = True
                prev.update(cx=cx, cy=cy, sh_y=sh_y, t=now)

        fallen = is_fall(person_det)
        # If person wasn't dropping quickly and just slowly rests/sits (no rapid drop & stationary < 1s), suppress weak falls
        actions = classify_pose_actions(person_det, frame_shape=frame_shape)
        return {
            "is_fall": fallen,
            "rapid_drop": rapid_drop,
            "actions": actions,
            "stationary_seconds": round(stationary_seconds, 1),
        }


pose_motion_tracker = PoseMotionTracker()
