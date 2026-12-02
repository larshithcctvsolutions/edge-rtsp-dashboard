"""HailoRT Hailo-8/8L adapter for detection HEFs with built-in HAILO_NMS.

Supports concurrent execution of multiple HEF models via the HailoRT Model Scheduler
(HailoSchedulingAlgorithm.ROUND_ROBIN).
"""
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
import cv2
import numpy as np
from app.ai.engine import InferenceEngine

try:
    from hailo_platform import (
        HEF, ConfigureParams, FormatType, HailoStreamInterface,
        InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice,
        HailoSchedulingAlgorithm
    )
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def _parse_hailo_output(raw_outputs, frame_w, frame_h, class_names, conf_threshold):
    """Native HAILO_NMS: batch -> class -> [ymin,xmin,ymax,xmax,score]."""
    detections = []
    for output in raw_outputs.values():
        if len(output) != 1:
            raise ValueError('Only batch size 1 HAILO_NMS is supported')
        for cls_id, boxes in enumerate(output[0]):
            boxes = np.asarray(boxes)
            if boxes.size == 0:
                continue
            if boxes.ndim != 2 or boxes.shape[1] != 5:
                raise ValueError('Expected per-class NMS boxes with five fields')
            for ymin, xmin, ymax, xmax, score in boxes:
                if not np.isfinite([ymin, xmin, ymax, xmax, score]).all() or score < conf_threshold:
                    continue
                x1, x2 = np.clip([xmin, xmax], 0, 1) * frame_w
                y1, y2 = np.clip([ymin, ymax], 0, 1) * frame_h
                if x2 <= x1 or y2 <= y1:
                    continue
                cls_label = class_names[cls_id] if cls_id < len(class_names) else f'cls_{cls_id}'
                detections.append({
                    'class_name': cls_label,
                    'confidence': float(score),
                    'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                })
    return detections


class HailoDeviceManager:
    """Manages the shared Hailo VDevice and allows multi-model scheduling."""
    _instance = None
    _lock = threading.RLock()

    def __init__(self):
        self.vdevice = None
        self.networks = {}  # hef_path -> dict of {hef, group, ip, op, input_name, shape, lock}
        self._ref_count = 0

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def acquire_device(self):
        with self._lock:
            if self.vdevice is None:
                if not HAILO_AVAILABLE:
                    raise RuntimeError('HailoRT hailo_platform bindings are not installed')
                params = VDevice.create_params()
                if 'HailoSchedulingAlgorithm' in globals() and hasattr(HailoSchedulingAlgorithm, 'ROUND_ROBIN'):
                    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
                self.vdevice = VDevice(params)
                print("[HailoDeviceManager] Initialized shared VDevice with ROUND_ROBIN scheduler.")
            self._ref_count += 1
            return self.vdevice

    def configure_hef(self, hef_path: str):
        with self._lock:
            if hef_path in self.networks:
                return self.networks[hef_path]
            vdevice = self.acquire_device()
            hef = HEF(hef_path)
            inputs = hef.get_input_vstream_infos()
            outputs = hef.get_output_vstream_infos()
            if len(inputs) != 1 or len(inputs[0].shape) != 3 or inputs[0].shape[2] != 3:
                raise ValueError(f'HEF must have one HWC RGB input: {hef_path}')
            if not outputs or any('NMS' not in str(out.format.order) or 'MASK' in str(out.format.order) for out in outputs):
                raise ValueError(f'HEF must include detection NMS postprocessing: {hef_path}')

            cfg = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
            groups = vdevice.configure(hef, cfg)
            if not groups:
                raise ValueError(f"Failed to configure network group for {hef_path}")
            group = groups[0]
            ip = InputVStreamParams.make(group, quantized=True, format_type=FormatType.UINT8)
            op = OutputVStreamParams.make(group, quantized=False, format_type=FormatType.FLOAT32)

            entry = {
                'hef': hef,
                'group': group,
                'ip': ip,
                'op': op,
                'input_name': inputs[0].name,
                'shape': inputs[0].shape,
                'lock': threading.Lock(),
            }
            self.networks[hef_path] = entry
            print(f"[HailoDeviceManager] Configured network on shared device: {os.path.basename(hef_path)} (input: {entry['shape']})")
            return entry

    def release_hef(self, hef_path: str):
        with self._lock:
            self._ref_count = max(0, self._ref_count - 1)
            if self._ref_count == 0 and self.vdevice is not None:
                self.networks.clear()
                try:
                    self.vdevice.release()
                except Exception:
                    pass
                self.vdevice = None
                print("[HailoDeviceManager] Released shared VDevice.")


class HailoInferenceEngine(InferenceEngine):
    def __init__(self, hef_path, class_names=None, conf_threshold=0.25):
        self.hef_path = hef_path
        self.class_names = class_names or COCO_NAMES
        self.conf_threshold = conf_threshold
        self._lock = threading.Lock()
        self._entry = None
        self._pipeline = None
        self._shape = None
        self._input_name = None
        self._pending_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._pending = None
        self._executor = None
        self._mgr = HailoDeviceManager.get_instance()

    def start(self):
        if not HAILO_AVAILABLE:
            raise RuntimeError('HailoRT hailo_platform bindings are not installed')
        if not os.path.isfile(self.hef_path):
            raise FileNotFoundError(f'Configured HEF does not exist: {self.hef_path}')
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HailoInference")
            if self._entry is None:
                self._entry = self._mgr.configure_hef(self.hef_path)
                self._shape = self._entry['shape']
                self._input_name = self._entry['input_name']
                print(f"[Hailo] HEF loaded: {os.path.basename(self.hef_path)} "
                      f"input={self._shape} classes={len(self.class_names)}")

    def stop(self):
        with self._pending_lock:
            if self._pending is not None and not self._pending.done():
                return
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False)
        with self._lock:
            if self._entry is not None:
                self._entry = None
                self._mgr.release_hef(self.hef_path)

    def detect(self, frame, model_ids=None):
        # Serialize concurrent callers (main AI worker and event-image jobs)
        # while failing fast if a prior hardware call remained wedged past timeout.
        if not self._call_lock.acquire(timeout=2.0):
            raise TimeoutError("Previous Hailo inference is still pending")
        try:
            with self._pending_lock:
                if self._pending is not None and not self._pending.done():
                    raise TimeoutError("Previous Hailo inference is still pending")
                threshold = self.conf_threshold
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HailoInference")
                result = self._pending = self._executor.submit(self._detect, frame, threshold)
            return result.result(timeout=2.0)
        finally:
            self._call_lock.release()

    def _detect(self, frame, threshold):
        with self._lock:
            if self._entry is None and self._pipeline is None:
                raise RuntimeError('Hailo engine is not started')

            shape = self._entry['shape'] if self._entry is not None else self._shape
            input_name = self._entry['input_name'] if self._entry is not None else self._input_name

            ih, iw, _ = shape
            fh, fw = frame.shape[:2]
            scale = min(iw / fw, ih / fh)
            nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
            left, top = (iw - nw) // 2, (ih - nh) // 2
            canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
            canvas[top:top+nh, left:left+nw] = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)

            if self._pipeline is not None:
                raw = self._pipeline.infer({input_name: np.expand_dims(canvas, 0)})
            else:
                entry = self._entry
                with entry['lock']:
                    with InferVStreams(entry['group'], entry['ip'], entry['op']) as pipeline:
                        raw = pipeline.infer({input_name: np.expand_dims(canvas, 0)})

            detections = _parse_hailo_output(raw, iw, ih, self.class_names, threshold)
            mapped = []
            for det in detections:
                x, y, w, h = det['bbox']
                x1, x2 = np.clip([(x-left)*fw/nw, (x+w-left)*fw/nw], 0, fw)
                y1, y2 = np.clip([(y-top)*fh/nh, (y+h-top)*fh/nh], 0, fh)
                if x2 > x1 and y2 > y1:
                    det['bbox'] = [float(x1), float(y1), float(x2-x1), float(y2-y1)]
                    mapped.append(det)

            return [dict(d) for d in mapped]
