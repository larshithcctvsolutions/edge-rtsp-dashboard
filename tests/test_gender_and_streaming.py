import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
os.environ.setdefault('CONFIG_PATH', str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml'))

import unittest
from app.ai.model_registry import MODEL_REGISTRY, resolve_model_info
from app.ai.attributes import assign_results
from app.pipeline.mediamtx import mediamtx_manager


class TestGenderAndStreaming(unittest.TestCase):

    def test_gender_model_registry_configuration(self):
        gender_info = MODEL_REGISTRY.get("gender")
        self.assertIsNotNone(gender_info)
        self.assertEqual(gender_info["classes"][0], "Male")
        self.assertEqual(gender_info["classes"][1], "Female")
        self.assertIn("f_side_face", gender_info["classes"].values())
        self.assertLessEqual(gender_info["confidence_threshold"], 0.35)

    def test_assign_results_gender_to_person(self):
        results = {
            "gender": [
                {
                    "class_name": "Female",
                    "confidence": 0.88,
                    "bbox": [100, 100, 80, 160],
                    "model_id": "gender"
                }
            ]
        }
        tracked_objects = {
            "obj_1": {
                "bbox": [90, 80, 100, 200],
                "disappeared": 0,
                "class_name": "person"
            },
            "obj_2": {
                "bbox": [400, 100, 80, 200],
                "disappeared": 0,
                "class_name": "person"
            }
        }
        assigned = assign_results(results, tracked_objects)
        self.assertEqual(len(assigned["obj_1"]["gender"]), 1)
        self.assertEqual(assigned["obj_1"]["gender"][0]["class_name"], "Female")
        self.assertEqual(len(assigned["obj_2"]["gender"]), 0)

    def test_mediamtx_config_generation(self):
        mediamtx_manager.generate_config()
        import os, yaml
        self.assertTrue(os.path.isfile(mediamtx_manager.config_path))
        with open(mediamtx_manager.config_path, "r") as f:
            cfg = yaml.safe_load(f)
        self.assertTrue(cfg.get("hls"))
        self.assertEqual(cfg.get("hlsAddress"), "127.0.0.1:8888")
        self.assertTrue(cfg.get("webrtc"))
        self.assertEqual(cfg.get("webrtcAddress"), "127.0.0.1:8889")
        self.assertNotIn("webrtcAllowOrigin", cfg)
        self.assertNotIn("hlsAllowOrigin", cfg)
        self.assertIsInstance(cfg.get("webrtcAdditionalHosts"), list)
