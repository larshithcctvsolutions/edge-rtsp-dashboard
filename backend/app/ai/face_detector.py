"""YuNet face detector for the optional Face Detection model slot."""

import threading

import cv2
import numpy as np


class YuNetFaceDetector:
    """Thin CPU wrapper so Face Detection can use a current open model."""

    def __init__(self, model_path, max_side=960):
        self.model_path = model_path
        self.max_side = max_side
        self._detector = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                self.model_path, '', (320, 320), 0.5, 0.3, 5000)

    def detect(self, frame, conf_threshold=0.5):
        with self._lock:
            self._ensure()
            height, width = frame.shape[:2]
            scale = min(1.0, self.max_side / max(height, width))
            image = (cv2.resize(frame, None, fx=scale, fy=scale)
                     if scale < 1 else frame)
            self._detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self._detector.detect(image)
            detections = []
            if faces is None:
                return detections
            inverse = 1.0 / scale
            for face in faces:
                score = float(face[14])
                if score < conf_threshold:
                    continue
                x, y, w, h = [float(value) * inverse for value in face[:4]]
                if w < 8 or h < 8:
                    continue
                detections.append({
                    'class_name': 'face',
                    'confidence': round(score, 4),
                    'bbox': [x, y, w, h],
                })
            return detections
