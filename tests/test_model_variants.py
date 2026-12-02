import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
os.environ.setdefault(
    'CONFIG_PATH',
    str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml'))

from app.ai.model_registry import resolve_model_info, variant_catalog
from app.ai.multi_runner import ModelRunner
from app.core.config import ModelFeatureConfig, settings


class ModelVariantRegistryTests(unittest.TestCase):
    def test_person_detector_defaults_to_yolo11s_with_yolov8s_backup(self):
        default = resolve_model_info('person_vehicle')
        backup = resolve_model_info('person_vehicle', 'yolov8s')

        self.assertEqual(default['active_variant'], 'yolov11s')
        self.assertIn('yolov11s_h8', default['hef_path'])
        self.assertEqual(backup['active_variant'], 'yolov8s')
        self.assertIn('yolov8s', backup['hef_path'])
        self.assertEqual(default['classes'], backup['classes'])

    def test_face_detector_offers_yunet_and_backup(self):
        default = resolve_model_info('face_detection')
        backup = resolve_model_info('face_detection', 'retail_0004')

        self.assertEqual(default['active_variant'], 'yunet')
        self.assertEqual(default['model_type'], 'yunet_face')
        self.assertEqual(backup['model_type'], 'openvino_face_det')
        self.assertTrue(backup['weight_path'].endswith('.xml'))

    def test_unknown_variant_falls_back_to_the_declared_default(self):
        resolved = resolve_model_info('person_vehicle', 'does-not-exist')
        self.assertEqual(resolved['active_variant'], 'yolov11s')

    def test_variants_are_single_slot_choices(self):
        catalog = variant_catalog('person_vehicle')
        self.assertEqual({item['key'] for item in catalog}, {'yolov11s', 'yolov8s', 'person_gender_640', 'person_640s', 'person_320s'})
        self.assertTrue(all(item['available'] for item in catalog))
        self.assertEqual(sum(1 for item in catalog if item['recommended']), 1)

    def test_runner_uses_the_selected_variant_only(self):
        with patch.object(settings, 'model_configs',
                          {'person_vehicle': ModelFeatureConfig(variant='yolov8s')}):
            runner = ModelRunner('person_vehicle')
        self.assertEqual(runner.variant, 'yolov8s')
        self.assertIn('yolov8s_h8', runner.info['hef_path'])
        self.assertIsNone(runner._model)

    def test_face_detector_offers_scrfd_sota_hailo(self):
        scrfd = resolve_model_info('face_detection', 'scrfd')
        self.assertEqual(scrfd['active_variant'], 'scrfd')
        self.assertIn('scrfd_2.5g_h8', scrfd['hef_path'])
        self.assertEqual(scrfd['model_type'], 'yolov8_custom')
        self.assertEqual(scrfd['classes'], {0: 'face'})

    def test_gender_offers_hailo_hardware_acceleration(self):
        hailo_gen = resolve_model_info('gender', 'hailo_gender')
        self.assertEqual(hailo_gen['active_variant'], 'hailo_gender')
        self.assertIn('person-gender-640', hailo_gen['hef_path'])
        ov_gen = resolve_model_info('gender', 'openvino_gender')
        self.assertEqual(ov_gen['active_variant'], 'openvino_gender')
        self.assertTrue(ov_gen['weight_path'].endswith('gender.xml'))

    def test_fall_detection_offers_pose_int8_quantization(self):
        pose = resolve_model_info('fall_detection', 'pose_int8')
        self.assertEqual(pose['active_variant'], 'pose_int8')
        self.assertTrue(pose['weight_path'].endswith('pose_int8.xml'))


if __name__ == '__main__':
    unittest.main()
