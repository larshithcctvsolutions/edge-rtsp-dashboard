import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
runtime_dir = Path(__file__).resolve().parents[1] / 'runtime'
runtime_dir.mkdir(exist_ok=True)
if 'DATA_DIR' not in os.environ:
    os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir)
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

import numpy as np

from app.ai.multi_runner import (HEAD_MODELS, SCENE_MODELS, event_model_crop)


class EventModelCropTests(unittest.TestCase):
    """The event pipeline used to feed every model a tight person crop.

    Scene models (fire/smoke, animals) then had no chance of ever reporting a
    detection, and face models received a whole-body crop. These tests pin the
    region each model is analysed on.
    """

    def setUp(self):
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # A standing person roughly 100 px wide by 300 px tall.
        self.bbox = [800, 400, 100, 300]

    def test_scene_models_see_the_whole_frame(self):
        for mid in ('fire_smoke', 'animal'):
            self.assertIn(mid, SCENE_MODELS)
            sample, offset = event_model_crop(mid, self.frame, self.bbox)
            self.assertIsNone(offset, f'{mid} must not be cropped to the event bbox')
            self.assertIs(sample, self.frame)

    def test_face_models_get_the_head_region(self):
        for mid in ('face_detection',):
            self.assertIn(mid, HEAD_MODELS)
            sample, offset = event_model_crop(mid, self.frame, self.bbox)
            self.assertEqual(offset, (790, 385), f'{mid} head crop offset')
            # Head crop is the upper 45% of the person plus padding, not the body.
            self.assertEqual(sample.shape[0], 150)
            self.assertEqual(sample.shape[1], 120)

    def test_person_models_get_the_padded_body_crop(self):
        sample, offset = event_model_crop('weapon', self.frame, self.bbox)
        self.assertEqual(offset, (785, 355))
        self.assertEqual(sample.shape[0], 390)
        self.assertEqual(sample.shape[1], 130)

    def test_missing_bbox_falls_back_to_the_frame(self):
        for mid in ('weapon', 'face_detection'):
            sample, offset = event_model_crop(mid, self.frame, [])
            self.assertIsNone(offset)
            self.assertIs(sample, self.frame)

    def test_crop_is_clipped_to_the_frame(self):
        edge_bbox = [0, 0, 60, 90]
        sample, offset = event_model_crop('face_detection', self.frame, edge_bbox)
        self.assertEqual(offset, (0, 0))
        self.assertEqual(sample.shape[1], 66)
        self.assertEqual(sample.shape[0], 40)


if __name__ == '__main__':
    unittest.main()
