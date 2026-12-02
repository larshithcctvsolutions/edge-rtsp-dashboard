"""Custom OpenVINO Mask / No-Mask detector running directly in-process via openvino-runtime.
Zero IPC pipe overhead and no background multiprocessing child processes.
"""
import os
import threading
import cv2
import numpy as np


class MaskDetector:
    def __init__(self, xml_path: str, bin_path: str = None):
        if bin_path is None:
            bin_path = os.path.splitext(xml_path)[0] + ".bin"
        if not os.path.isfile(xml_path) or not os.path.isfile(bin_path):
            raise FileNotFoundError(f"Mask model files not found: {xml_path}, {bin_path}")

        self.xml_path = xml_path
        self.bin_path = bin_path
        self._lock = threading.Lock()
        self.input_size = 320

        import openvino as ov
        core = ov.Core()
        model = core.read_model(model=xml_path, weights=bin_path)
        self._compiled = core.compile_model(model=model, device_name="CPU")
        self._output_layer = self._compiled.output(0)

    def detect(self, frame: np.ndarray, conf_thresh: float = 0.40) -> list:
        if frame is None or frame.size == 0:
            return []

        with self._lock:
            try:
                orig_h, orig_w = frame.shape[:2]
                resized = cv2.resize(frame, (self.input_size, self.input_size))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

                results = self._compiled([blob])
                out = results[self._output_layer][0]

                obj_scores = out[:, 4]
                cls_scores = out[:, 5:7]

                mask_conf = obj_scores * cls_scores[:, 0]
                no_mask_conf = obj_scores * cls_scores[:, 1]
                best_conf = np.maximum(mask_conf, no_mask_conf)

                candidate_indices = np.where(best_conf >= conf_thresh)[0]
                if len(candidate_indices) == 0:
                    return []

                boxes = []
                confidences = []
                class_ids = []

                scale_x = orig_w / float(self.input_size)
                scale_y = orig_h / float(self.input_size)

                for idx in candidate_indices:
                    cx, cy, bw, bh = out[idx, :4]
                    x1 = int((cx - bw / 2.0) * scale_x)
                    y1 = int((cy - bh / 2.0) * scale_y)
                    w = int(bw * scale_x)
                    h = int(bh * scale_y)

                    x1 = max(0, min(orig_w - 1, x1))
                    y1 = max(0, min(orig_h - 1, y1))
                    w = max(1, min(orig_w - x1, w))
                    h = max(1, min(orig_h - y1, h))

                    is_mask = mask_conf[idx] >= no_mask_conf[idx]
                    conf = float(mask_conf[idx] if is_mask else no_mask_conf[idx])

                    boxes.append([x1, y1, w, h])
                    confidences.append(conf)
                    class_ids.append(0 if is_mask else 1)

                nms_indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=conf_thresh, nms_threshold=0.45)
                detections = []
                if len(nms_indices) > 0:
                    indices = nms_indices.flatten() if hasattr(nms_indices, 'flatten') else [i[0] for i in nms_indices]
                    for idx in indices:
                        cid = class_ids[idx]
                        class_name = "Mask" if cid == 0 else "NO-Mask"
                        detections.append({
                            "class_name": class_name,
                            "confidence": round(confidences[idx], 4),
                            "bbox": boxes[idx],
                            "model_id": "mask",
                            "threshold": conf_thresh,
                            "confidence_kind": "openvino_custom_detection",
                        })

                return detections
            except Exception as e:
                print(f"[MaskDetector] Inference error: {e}")
                return []

    def stop(self):
        pass
