from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

class Detection(ABC):
    def __init__(self, class_name: str, confidence: float, bbox: List[float]):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox # [x, y, w, h] normalized or pixel? Let's use normalized for tracking ease or pixel if preferred. Wait, pixel is better for drawing. Let's use [x, y, w, h] pixel format.

class InferenceEngine(ABC):
    @abstractmethod
    def start(self):
        """Initialize the inference engine"""
        pass
        
    @abstractmethod
    def stop(self):
        """Release resources"""
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray, model_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Run inference on a frame and return a list of detections.
        Each detection is a dict with keys: 'class_name', 'confidence', 'bbox' ([x, y, w, h]).
        """
        pass
