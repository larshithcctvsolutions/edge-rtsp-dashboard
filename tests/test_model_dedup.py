import os
import sys
import unittest

# Add backend to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../backend")))

from app.ai.multi_runner import deduplicate_cross_model_detections
from app.ai.model_registry import list_available_models, MODEL_REGISTRY


class ModelDedupTests(unittest.TestCase):
    def test_small_flame_closeup_requires_a_colored_halo(self):
        import numpy as np
        from app.ai.multi_runner import small_flame_crop

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[300:344, 510:554] = 255
        self.assertIsNone(small_flame_crop(frame))
        frame[288:356, 498:566] = (30, 70, 250)
        frame[309:329, 520:540] = 255
        crop, (x, y) = small_flame_crop(frame)
        self.assertEqual(crop.shape, (320, 320, 3))
        self.assertTrue(x <= 530 < x + 320 and y <= 320 < y + 320)

    def test_model_catalog(self):
        models = list_available_models()
        expected = {
            "person_vehicle", "face_detection", "animal", "weapon",
            "fire_smoke", "fall_detection", "gender", "age_estimation",
            "door_state", "helmet", "mask",
        }
        self.assertEqual({model["id"] for model in models}, expected)
        self.assertEqual(set(MODEL_REGISTRY.keys()), expected)
        self.assertEqual(MODEL_REGISTRY["person_vehicle"]["model_type"], "yolov8_coco")
        self.assertEqual(MODEL_REGISTRY["face_detection"]["model_type"], "yolov8_custom")
        self.assertEqual(MODEL_REGISTRY["weapon"]["model_type"], "openvino_yolo")
        self.assertEqual(MODEL_REGISTRY["fire_smoke"]["model_type"], "openvino_yolo")
        self.assertEqual(MODEL_REGISTRY["fall_detection"]["model_type"], "openvino_yolo")
        self.assertEqual(MODEL_REGISTRY["animal"]["model_type"], "openvino_yolo")
        self.assertEqual(MODEL_REGISTRY["gender"]["model_type"], "openvino_yolo")

    def test_cross_model_deduplication(self):
        dets = [
            {"class_name": "person", "confidence": 0.88, "bbox": [100, 100, 80, 200], "model_id": "person_vehicle"},
            {"class_name": "persondetected", "confidence": 0.82, "bbox": [102, 98, 78, 202], "model_id": "face_detection"},
            {"class_name": "car", "confidence": 0.90, "bbox": [400, 300, 150, 100], "model_id": "person_vehicle"},
            {"class_name": "dog", "confidence": 0.75, "bbox": [600, 400, 60, 40], "model_id": "animal"},
        ]
        deduped = deduplicate_cross_model_detections(dets)
        self.assertEqual(len(deduped), 3)
        person = next(d for d in deduped if d["class_name"] == "person")
        self.assertEqual(person["model_id"], "person_vehicle")


if __name__ == "__main__":
    unittest.main()
