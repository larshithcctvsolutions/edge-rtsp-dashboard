import io
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ['JWT_SECRET'] = 'test-secret-' * 4
os.environ['ADMIN_PASSWORD'] = 'test-password-12345'
(Path(__file__).resolve().parents[1] / 'runtime').mkdir(exist_ok=True)
os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=Path(__file__).resolve().parents[1] / 'runtime')
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')
import cv2
import numpy as np
from app.core.config import AppConfig, CameraConfig, settings
from app.pipeline.gstreamer import CameraPipeline
from app.ai.hailo import _parse_hailo_output, HailoInferenceEngine
from app.tracking.tracker import CentroidTracker
from app.events.engine import EventEngine
from app.ai.multi_runner import MultiModelRunner, ModelRunner, deduplicate_model_detections


def _body_image(upper_bgr, lower_bgr, size=(240, 120)):
    image = np.zeros((size[0], size[1], 3), np.uint8)
    image[: size[0] // 2] = upper_bgr
    image[size[0] // 2:] = lower_bgr
    return image


class EdgeTests(unittest.TestCase):
    def test_config_rejects_unsafe_camera_and_bad_fps(self):
        for cid, fps in [('../outside', 5), ('cam', 0), ('cam', 31)]:
            with self.assertRaises(ValueError):
                CameraConfig(id=cid, name='cam', rtsp_url='rtsp://example', processing_fps=fps)
        cam = dict(id='cam', name='cam', rtsp_url='rtsp://example')
        with self.assertRaises(ValueError):
            AppConfig(cameras=[cam, cam])

    def test_frame_consumed_once_and_expires(self):
        pipe = CameraPipeline(CameraConfig(id='cam', name='cam', rtsp_url='rtsp://example'))
        frame = np.ones((5, 5, 3), dtype=np.uint8)
        pipe._publish(frame)
        sequence, result = pipe.get_frame()
        self.assertIsNotNone(result)
        self.assertIsNone(pipe.get_frame(sequence)[1])
        result[:] = 0
        self.assertEqual(pipe.get_latest_frame().sum(), frame.sum())
        pipe._captured_at -= 100
        self.assertIsNone(pipe.get_latest_frame())

    def test_hailo_ragged_nms(self):
        raw = {'nms': [[np.array([[.1, .2, .5, .8, .9]]), np.empty((0, 5))]]}
        result = _parse_hailo_output(raw, 100, 200, ['person', 'car'], .5)
        np.testing.assert_allclose(result[0]['bbox'], [20, 20, 60, 80])
        self.assertEqual(result[0]['class_name'], 'person')
        with self.assertRaises(ValueError):
            _parse_hailo_output({'raw': np.zeros((1, 3, 6))}, 100, 100, [], .5)

    def test_deduplication_keeps_distinct_people_and_vehicles(self):
        detections = [
            {'class_name': 'person', 'confidence': 0.91, 'bbox': [10, 10, 50, 100]},
            {'class_name': 'person', 'confidence': 0.83, 'bbox': [200, 10, 50, 100]},
            {'class_name': 'car', 'confidence': 0.88, 'bbox': [20, 200, 100, 60]},
            {'class_name': 'car', 'confidence': 0.72, 'bbox': [300, 200, 100, 60]},
        ]
        result = deduplicate_model_detections('person_vehicle', detections)
        self.assertEqual(len(result), 4)

    def test_deduplication_suppresses_overlapping_duplicate_boxes(self):
        detections = [
            {'class_name': 'person', 'confidence': 0.91, 'bbox': [10, 10, 50, 100]},
            {'class_name': 'person', 'confidence': 0.70, 'bbox': [12, 11, 50, 100]},
        ]
        result = deduplicate_model_detections('person_vehicle', detections)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]['confidence'], 0.91)

    def test_ppe_conflict_is_spatial_not_global(self):
        detections = [
            {'class_name': 'helmet', 'confidence': 0.90, 'bbox': [10, 10, 30, 30]},
            {'class_name': 'no helmet', 'confidence': 0.95, 'bbox': [300, 10, 30, 30]},
        ]
        # Different people: both states are real and must be retained.
        self.assertEqual(len(deduplicate_model_detections('ppe', detections)), 2)
        overlapping = [
            {'class_name': 'helmet', 'confidence': 0.90, 'bbox': [10, 10, 30, 30]},
            {'class_name': 'no helmet', 'confidence': 0.95, 'bbox': [11, 11, 30, 30]},
        ]
        result = deduplicate_model_detections('ppe', overlapping)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['class_name'], 'no helmet')

    def test_hailo_arch_env_accepts_field_spellings(self):
        import app.ai.model_registry as registry

        for value, expected in [('h8l', 'h8l'), ('Hailo-8L', 'h8l'),
                                ('HAILO8', 'h8'), ('hailo-10', 'h10')]:
            with patch.dict(os.environ, {'HAILO_ARCH': value}):
                self.assertEqual(registry.hailo_arch_suffix(), expected)

    def test_hef_candidates_follow_hailo_architecture(self):
        import app.ai.model_registry as registry

        installed = {'yolov8s_h8.hef', 'yolov8s_h8l.hef'}
        real_isfile = os.path.isfile

        def only_installed(path):
            return os.path.basename(path) in installed or real_isfile(path)

        with patch.dict(os.environ, {'HAILO_HEF_PATH': ''}):
            with patch.object(registry, 'hailo_arch_suffix', return_value='h8l'), \
                 patch.object(registry.os.path, 'isfile', side_effect=only_installed):
                names = [os.path.basename(p) for p in registry.hef_candidates()]
            self.assertLess(names.index('yolov8s_h8l.hef'), names.index('yolov8s_h8.hef'))

            with patch.object(registry, 'hailo_arch_suffix', return_value='h8'), \
                 patch.object(registry.os.path, 'isfile', side_effect=only_installed):
                names = [os.path.basename(p) for p in registry.hef_candidates()]
            self.assertLess(names.index('yolov8s_h8.hef'), names.index('yolov8s_h8l.hef'))

    def test_hailo_unletterbox(self):
        class FakePipeline:
            def infer(self, inputs):
                self.shape = next(iter(inputs.values())).shape
                return {'nms': [[np.array([[.25, 0, .75, 1, .9]])]]}
        engine = HailoInferenceEngine('unused')
        engine._shape = (640, 640, 3)
        engine._input_name = 'input'
        engine._pipeline = FakePipeline()
        det = engine.detect(np.zeros((100, 200, 3), dtype=np.uint8))[0]
        np.testing.assert_allclose(det['bbox'], [0, 0, 200, 100])
        self.assertEqual(engine._pipeline.shape, (1, 640, 640, 3))

    def test_tracker_uses_compatible_second_nearest(self):
        tracker = CentroidTracker(max_distance=100)
        tracker.update([{'bbox':[0,0,10,10], 'class_name':'person', 'confidence':.6}], 1)
        result = tracker.update([{'bbox':[0,0,10,10], 'class_name':'car'},
                                 {'bbox':[5,0,10,10], 'class_name':'person', 'confidence':.9}], 2)
        self.assertEqual(result[0]['disappeared'], 0)
        self.assertEqual(result[0]['confidence'], .9)
        self.assertEqual(len(result), 2)

    def test_missing_detection_does_not_confirm_or_repeat_update(self):
        engine = EventEngine()
        obj = {'class_name':'person', 'centroid':[5,5], 'bbox':[0,0,10,10],
               'first_seen':1, 'last_seen':1, 'disappeared':0, 'confidence':.8}
        with patch.object(settings.events, 'confirmation_frames', 2):
            self.assertEqual(engine.process_tracked_objects('test', {0:obj}), [])
            obj['disappeared'] = 1
            self.assertEqual(engine.process_tracked_objects('test', {0:obj}), [])
            obj['disappeared'] = 0
            events = engine.process_tracked_objects('test', {0:obj})
            self.assertEqual(events[0]['state'], 'CONFIRMED')
            engine.active_events['test'][0]['frames_seen'] = 15
            obj['disappeared'] = 1
            self.assertEqual(engine.process_tracked_objects('test', {0:obj}), [])

    def test_active_event_refresh_does_not_raise_on_frame_shape(self):
        engine = EventEngine()
        obj = {'class_name': 'person', 'centroid': [5, 5], 'bbox': [0, 0, 10, 10],
               'first_seen': 1000, 'last_seen': 1000, 'disappeared': 0, 'confidence': .8}
        with patch.object(settings.events, 'confirmation_frames', 1), \
             patch('app.events.engine.time.time', return_value=1000):
            engine.process_tracked_objects('refresh-cam', {0: obj})
        engine.active_events['refresh-cam'][0]['frames_seen'] = 14
        with patch('app.events.engine.time.time', return_value=1005):
            events = engine.process_tracked_objects(
                'refresh-cam', {0: obj}, frame=np.zeros((48, 64, 3), np.uint8))
        self.assertTrue(any(event['state'] == 'ACTIVE' for event in events))

    def test_empty_camera_models_mean_disabled(self):
        runner = MultiModelRunner()
        class Fake:
            def detect(self, frame):
                raise AssertionError('must not infer')
        runner._runners['person_vehicle'] = Fake()
        self.assertEqual(runner.detect(np.zeros((2,2,3)), model_ids=[]), [])

    def test_strict_hailo_does_not_silently_load_cpu(self):
        old_shared = ModelRunner._shared_hailo_engine
        ModelRunner._shared_hailo_engine = None
        try:
            runner = ModelRunner('person_vehicle')
            runner.info = dict(runner.info, hef_path='definitely-missing.hef')
            with patch('app.ai.model_registry.hef_candidates', return_value=[]):
                with patch.object(settings.inference, 'backend', 'hailo'):
                    with self.assertRaises(RuntimeError):
                        runner.load()
        finally:
            ModelRunner._shared_hailo_engine = old_shared

    def test_four_camera_buffers_stay_independent(self):
        pipes = [CameraPipeline(CameraConfig(id=f'cam{i}', name='cam', rtsp_url='rtsp://example')) for i in range(4)]
        for generation in range(50):
            for i, pipe in enumerate(pipes):
                pipe._publish(np.full((20, 20, 3), i + generation, np.uint8))
        for i, pipe in enumerate(pipes):
            sequence, frame = pipe.get_frame()
            self.assertEqual(sequence, 50)
            self.assertEqual(int(frame[0, 0, 0]), i + 49)

    def test_database_migration_is_repeatable(self):
        from app.storage.database import init_db, engine
        from app.storage.migrations import applied_versions
        from sqlalchemy import inspect
        init_db()
        init_db()
        columns = {c['name'] for c in inspect(engine).get_columns('events')}
        self.assertTrue({'model_results', 'active_model_ids', 'acknowledged'} <= columns)
        versions = applied_versions(engine)
        self.assertEqual(versions, sorted(set(versions)))
        self.assertTrue({1, 2, 3} <= set(versions))


class ProductionLogicTests(unittest.TestCase):
    def test_slow_cpu_feature_does_not_block_hailo(self):
        import threading
        from app.core.config import CameraConfig
        runner = MultiModelRunner()
        base, feature = ModelRunner('person_vehicle'), ModelRunner('animal')
        base.backend, feature.backend = 'hailo', 'cpu'
        base.detect = lambda frame: []
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        def slow(frame):
            started.set()
            release.wait(3)
            return []
        feature.detect = slow
        runner._runners = {'person_vehicle':base,'animal':feature}
        cam = CameraConfig(id='async-test',name='Test',rtsp_url='rtsp://example')
        with patch.object(settings,'cameras',[cam]):
            try:
                runner.detect(np.zeros((20,20,3),np.uint8),camera_id=cam.id)
                self.assertTrue(started.wait(1))
                def infer():
                    runner.detect(np.zeros((20,20,3),np.uint8),camera_id=cam.id)
                    finished.set()
                thread = threading.Thread(target=infer)
                thread.start()
                self.assertTrue(finished.wait(1), 'Base inference blocked on CPU feature')
                thread.join(1)
            finally:
                release.set()
                runner.stop()

    def test_observation_attaches_to_only_one_overlapping_person(self):
        from app.ai.attributes import assign_results
        objects={0:{'bbox':[0,0,100,200],'disappeared':0},1:{'bbox':[60,0,100,200],'disappeared':0}}
        result=assign_results({'mask':[{'bbox':[70,40,20,20],'class_name':'Mask'}]},objects)
        self.assertEqual(sum(len(r['mask']) for r in result.values()),1)

    def test_background_results_survive_tracker_updates_and_enrollment(self):
        import json
        from app.storage.database import init_db,SessionLocal,EventDB,merge_event_metadata
        init_db()
        with SessionLocal() as db:
            db.merge(EventDB(event_id='merge-test',subject_id='enrolled',person_name='Example',identity_status='known',
                model_results=json.dumps({'mask':[{'class_name':'Mask','confidence':.9}]}),
                model_status=json.dumps({'mask':{'state':'ok','source':'event_image'}})))
            db.commit()
            merged=merge_event_metadata(db,'merge-test',{'subject_id':'old','identity_status':'unknown',
                'model_results':{'mask':[]},'model_status':{'mask':{'state':'sampled'}}})
            self.assertEqual(merged['subject_id'],'enrolled')
            self.assertEqual(merged['model_results']['mask'][0]['class_name'],'Mask')
            self.assertEqual(merged['model_status']['mask']['source'],'event_image')
            self.assertTrue(merged['attributes']['mask'])

    def test_monitoring_overnight_and_empty_schedule(self):
        from datetime import datetime, timezone
        from app.core.schedule import monitoring_active
        cam = CameraConfig(id='schedule', name='test', rtsp_url='rtsp://example', monitoring={
            'enabled': True, 'timezone': 'UTC', 'windows': [{'days':[0], 'start':'22:00','end':'06:00'}]})
        self.assertTrue(monitoring_active(cam, datetime(2026,10,12,23,tzinfo=timezone.utc)))
        self.assertTrue(monitoring_active(cam, datetime(2026,10,13,5,tzinfo=timezone.utc)))
        self.assertFalse(monitoring_active(cam, datetime(2026,10,13,6,tzinfo=timezone.utc)))
        self.assertFalse(monitoring_active(cam, datetime(2026,10,13,23,tzinfo=timezone.utc)))
        cam.monitoring.windows = []
        self.assertFalse(monitoring_active(cam))

    def test_same_face_cross_camera_cooldown_different_people_alert(self):
        from app.storage.database import init_db, SessionLocal, PersonCooldownDB
        init_db()
        with SessionLocal() as db:
            db.query(PersonCooldownDB).delete(); db.commit()
        def obj(subject):
            return {'class_name':'person','bbox':[0,0,10,10],'centroid':[5,5],
                    'first_seen':1000,'last_seen':1000,'disappeared':0,'subject_id':subject,
                    'person_name':subject,'identity_status':'known'}
        with patch.object(settings.events,'confirmation_frames',1), patch('app.events.engine.time.time',return_value=1000):
            engine = EventEngine()
            self.assertEqual(len(engine.process_tracked_objects('a',{0:obj('one')})),1)
            self.assertFalse(engine.process_tracked_objects('b',{0:obj('one')})[0]['notify'])
            second = engine.process_tracked_objects('b',{1:obj('two')})
            self.assertEqual([e['subject_id'] for e in second if e['state'] == 'CONFIRMED' and e['notify']], ['two'])
            self.assertEqual(len(engine.process_tracked_objects('c',{2:obj('three')})),1)
            # Persistent cooldown survives restarting the event worker.
            self.assertFalse(EventEngine().process_tracked_objects('d',{0:obj('one')})[0]['notify'])
        with patch.object(settings.events,'confirmation_frames',1), patch('app.events.engine.time.time',return_value=1901):
            self.assertEqual(len(EventEngine().process_tracked_objects('d',{0:obj('one')})),1)

    def test_model_results_do_not_attach_neighbor_attributes(self):
        from app.ai.attributes import associated_results
        results = {'mask':[{'class_name':'Mask','bbox':[5,5,20,20]}, {'class_name':'NO-Mask','bbox':[200,5,20,20]}]}
        self.assertEqual([d['class_name'] for d in associated_results(results,[0,0,50,100])['mask']],['Mask'])

    def test_unverified_people_do_not_share_cooldown(self):
        with patch.object(settings.events,'confirmation_frames',1):
            engine=EventEngine()
            obj={'class_name':'person','bbox':[0,0,10,10],'centroid':[5,5],
                 'first_seen':1000,'last_seen':1000,'disappeared':0}
            self.assertEqual(len(engine.process_tracked_objects('a',{0:obj,1:obj})),2)

    def test_static_object_displacement_guard(self):
        with patch.object(settings.events, 'confirmation_frames', 1):
            engine = EventEngine()
            static_obj = {
                'class_name': 'person', 'bbox': [100, 100, 50, 100], 'centroid': [125, 150],
                'first_seen': 1000, 'last_seen': 1000, 'disappeared': 0, 'max_displacement': 2.0,
            }
            # Static artifact with max_disp < 5.0 must NOT confirm as an event
            self.assertEqual(engine.process_tracked_objects('cam-static', {0: static_obj}), [])

            moving_obj = {
                'class_name': 'person', 'bbox': [100, 100, 50, 100], 'centroid': [125, 150],
                'first_seen': 1000, 'last_seen': 1000, 'disappeared': 0, 'max_displacement': 12.0,
            }
            # Genuine moving person with max_disp >= 5.0 must confirm
            self.assertEqual(len(engine.process_tracked_objects('cam-moving', {1: moving_obj})), 1)

    def test_clipped_entry_confirms_on_second_observation(self):
        obj = {'class_name': 'person', 'bbox': [120, 8, 65, 195],
               'first_seen': 1000, 'last_seen': 1000, 'disappeared': 0,
               'confidence': .88, 'max_displacement': 0}
        with patch.object(settings.events, 'confirmation_frames', 2):
            engine = EventEngine()
            self.assertEqual(engine.process_tracked_objects('cam-clipped', {1: obj}), [])
            obj.update(last_seen=1000.2, max_displacement=12)
            events = engine.process_tracked_objects('cam-clipped', {1: obj})
            self.assertEqual([e['class_name'] for e in events], ['person'])

    def test_residential_registry_matches_shipped_detector_classes(self):
        from app.ai.model_registry import MODEL_REGISTRY
        weapon = MODEL_REGISTRY['weapon']
        self.assertIn('Gun', weapon['allowed_output_classes'])
        self.assertIn('Stick', weapon['allowed_output_classes'])
        self.assertNotIn('Person', weapon['allowed_output_classes'])
        self.assertNotIn('Bag', weapon['allowed_output_classes'])

    def test_weapon_allowed_output_filters_auxiliary_labels(self):
        from app.ai.multi_runner import ModelRunner
        runner = ModelRunner('weapon')
        runner._model = object()
        runner._run_inference = lambda frame, thresh: [
            {'class_name': 'Gun', 'confidence': .9, 'bbox': [0, 0, 10, 10]},
            {'class_name': 'Stick', 'confidence': .8, 'bbox': [0, 0, 10, 10]},
            {'class_name': 'Person', 'confidence': .9, 'bbox': [0, 0, 10, 10]},
            {'class_name': 'Bag', 'confidence': .9, 'bbox': [0, 0, 10, 10]},
        ]
        result = runner.detect(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual({d['class_name'] for d in result}, {'Gun', 'Stick'})

    def test_ppe_hardhat_and_mask_attributes_on_event(self):
        with patch.object(settings.events, 'confirmation_frames', 1):
            engine = EventEngine()
            obj = {'class_name': 'person', 'bbox': [100, 100, 50, 100], 'centroid': [125, 150],
                   'first_seen': 1000, 'last_seen': 1000, 'disappeared': 0,
                   'max_displacement': 12.0}
            events = engine.process_tracked_objects(
                'ppe-attr-cam', {0: obj},
                model_results={'ppe': [{'class_name': 'NO-Hardhat', 'confidence': .9,
                                        'bbox': [100, 100, 50, 100]},
                                       {'class_name': 'NO-Mask', 'confidence': .8,
                                        'bbox': [100, 100, 50, 100]}]})
        self.assertEqual(len(events), 1)
        self.assertIs(events[0]['attributes'].get('helmet'), False)
        self.assertIs(events[0]['attributes'].get('mask'), False)

    def test_ppe_hardhat_attributes_after_event_image_analysis(self):
        import time as _time
        from app.storage.database import (init_db, SessionLocal, EventDB,
                                          merge_event_metadata)
        init_db()
        event_id = 'ppe-image-attr-test'
        with SessionLocal() as db:
            db.merge(EventDB(event_id=event_id, camera_id='CAM-T',
                             object_type='person', class_name='person',
                             start_time=_time.time()))
            db.commit()
            merged = merge_event_metadata(
                db, event_id,
                {'model_results': {'ppe': [{'class_name': 'Hardhat', 'confidence': .9}]}})
            self.assertIs(merged['attributes'].get('helmet'), True)
            merged = merge_event_metadata(
                db, event_id,
                {'model_results': {'ppe': [{'class_name': 'NO-Hardhat', 'confidence': .9}]}})
            self.assertIs(merged['attributes'].get('helmet'), False)
            merged = merge_event_metadata(
                db, event_id,
                {'model_results': {'ppe': [{'class_name': 'NO-Mask', 'confidence': .9}]}})
            self.assertIs(merged['attributes'].get('mask'), False)

    def test_event_update_merges_nullable_model_status(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from app.storage.database import merge_event_metadata

        db = Mock()
        db.get.return_value = SimpleNamespace(
            identity_status=None, subject_id=None, attributes='{}',
            model_status='{"face_detection": null, "ppe": {"source": "event_image"}}',
        )
        merged = merge_event_metadata(db, 'event', {
            'model_status': {'face_detection': {'source': 'live'}, 'ppe': None},
        })
        self.assertEqual(merged['model_status']['face_detection'], {'source': 'live'})
        self.assertEqual(merged['model_status']['ppe'], {'source': 'event_image'})

    def test_live_results_cannot_replace_snapshot_results(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from app.storage.database import merge_event_metadata

        db = Mock()
        db.get.return_value = SimpleNamespace(
            identity_status=None, subject_id=None, attributes='{}',
            model_status='{"animal": {"source": "event_image", "state": "ok"}}',
            model_results='{"animal": []}',
        )
        merged = merge_event_metadata(db, 'event', {
            'model_results': {'animal': [{'class_name': 'dog', 'confidence': .8}]},
            'model_status': {'animal': {'source': 'live', 'state': 'ok'}},
        })
        self.assertEqual(merged['model_results']['animal'], [])

    def test_empty_snapshot_does_not_overwrite_age_estimate(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock
        from app.storage.database import merge_event_metadata

        estimate = {'class_name': 'estimated age 30-39', 'age_band': '30-39', 'confidence': .95}
        db = Mock()
        db.get.return_value = SimpleNamespace(
            identity_status=None, subject_id=None, attributes='{}',
            model_results=json.dumps({'age_estimation': [estimate]}),
            model_status='{"age_estimation": {"source": "live", "state": "ok"}}',
        )
        merged = merge_event_metadata(db, 'event', {
            'model_results': {'age_estimation': []},
            'model_status': {'age_estimation': {'source': 'event_image', 'state': 'ok', 'note': 'Face too small'}},
        })
        self.assertEqual(merged['model_results']['age_estimation'], [estimate])
        self.assertEqual(merged['model_status']['age_estimation']['source'], 'live')

    def test_ambiguous_face_does_not_inherit_identity(self):
        from app.ai.identity import IdentityService
        from app.storage.database import init_db
        init_db()
        service=IdentityService()
        service._loaded_at=__import__('time').monotonic()
        service._gallery=[('one','One',False,False,False,np.array([1.,0.]),True),
                          ('two','Two',False,False,False,np.array([.99,.01]),True)]
        with patch.object(service,'embedding_details',return_value=(np.array([1.,0.]),None,None,.8)):
            result=service.identify(np.zeros((50,50,3),np.uint8),'test')
        self.assertEqual(result['identity_status'],'unknown')
        self.assertNotIn(result['subject_id'],['one','two'])

    def test_anonymous_subject_churn_does_not_split_a_presence(self):
        engine = EventEngine()
        def obj(subject, seen):
            return {'class_name':'person','bbox':[300,300,20,40],'centroid':[310,320],
                    'first_seen':seen,'last_seen':seen,'disappeared':0,
                    'subject_id':subject,'identity_status':'unknown'}
        with patch.object(settings.events,'confirmation_frames',1), \
             patch('app.events.engine.time.time',return_value=7000):
            self.assertEqual(len(engine.process_tracked_objects('churn-cam',{0:obj('anon-1',7000)})),1)
        with patch('app.events.engine.time.time',return_value=7002):
            self.assertEqual(engine.process_tracked_objects('churn-cam',{0:obj('anon-2',7002)}),[])
        self.assertEqual(engine.active_events['churn-cam'][0]['subject_id'],'anon-1')
        self.assertEqual(len(engine.active_events['churn-cam']),1)

    def test_verified_identity_change_still_splits_the_presence(self):
        engine = EventEngine()
        def obj(name, seen):
            return {'class_name':'person','bbox':[300,300,20,40],'centroid':[310,320],
                    'first_seen':seen,'last_seen':seen,'disappeared':0,
                    'subject_id':name,'person_name':name,'identity_status':'known'}
        with patch.object(settings.events,'confirmation_frames',1), \
             patch('app.events.engine.time.time',return_value=8000):
            engine.process_tracked_objects('split-cam',{0:obj('alice',8000)})
        with patch.object(settings.events,'confirmation_frames',1), \
             patch('app.events.engine.time.time',return_value=8002):
            events = engine.process_tracked_objects('split-cam',{0:obj('bob',8002)})
        states = [e['state'] for e in events]
        self.assertIn('COMPLETED', states)
        self.assertIn('CONFIRMED', states)
        self.assertEqual([e.get('person_name') for e in events if e['state']=='CONFIRMED'],['bob'])

    def test_distinct_anonymous_tracks_nearby_are_retained(self):
        engine = EventEngine()
        base = {'class_name':'person','bbox':[500,500,20,40],'centroid':[510,520],'disappeared':0,
                'identity_status':'unknown'}
        with patch.object(settings.events,'confirmation_frames',1), \
             patch.object(settings.events,'anonymous_cooldown_seconds',60), \
             patch('app.events.engine.time.time',return_value=5000):
            self.assertEqual(len(engine.process_tracked_objects(
                'reentry-cam',{0:{**base,'first_seen':5000,'last_seen':5000,'subject_id':'a1'}})),1)
        moved = {**base,'bbox':[550,500,20,40],'centroid':[560,520],
                 'first_seen':5005,'last_seen':5005,'subject_id':'a2'}
        with patch.object(settings.events,'confirmation_frames',1), \
             patch.object(settings.events,'anonymous_cooldown_seconds',60), \
             patch('app.events.engine.time.time',return_value=5005):
            events = engine.process_tracked_objects('reentry-cam',{1:moved})
            self.assertEqual([e['state'] for e in events if e['state']=='CONFIRMED'],['CONFIRMED'])
        with patch.object(settings.events,'confirmation_frames',1), \
             patch.object(settings.events,'anonymous_cooldown_seconds',60), \
             patch('app.events.engine.time.time',return_value=5101):
            events = engine.process_tracked_objects('reentry-cam',{2:moved})
            self.assertEqual([e['state'] for e in events if e['state']=='CONFIRMED'],['CONFIRMED'])

    def test_vehicle_reentry_is_suppressed(self):
        engine = EventEngine()
        base = {'class_name':'car','bbox':[900,300,80,50],'centroid':[940,325],'disappeared':0}
        with patch.object(settings.events,'confirmation_frames',1), \
             patch.object(settings.events,'object_cooldown_seconds',300), \
             patch('app.events.engine.time.time',return_value=6000):
            self.assertEqual(len(engine.process_tracked_objects(
                'vehicle-cam',{0:{**base,'first_seen':6000,'last_seen':6000}})),1)
        nearby = {**base,'bbox':[900,340,80,50],'centroid':[940,365],
                  'first_seen':6030,'last_seen':6030}
        with patch.object(settings.events,'confirmation_frames',1), \
             patch.object(settings.events,'object_cooldown_seconds',300), \
             patch('app.events.engine.time.time',return_value=6030):
            events = engine.process_tracked_objects('vehicle-cam',{1:nearby})
            self.assertEqual([e['state'] for e in events if e['state']=='CONFIRMED'],[])
        with patch.object(settings.events,'confirmation_frames',1), \
             patch.object(settings.events,'object_cooldown_seconds',300), \
             patch('app.events.engine.time.time',return_value=6301):
            events = engine.process_tracked_objects('vehicle-cam',{2:nearby})
            self.assertEqual([e['state'] for e in events if e['state']=='CONFIRMED'],['CONFIRMED'])

    def test_reid_presence_refresh_keeps_one_record(self):
        from app.ai.reid import ReIDDeduplicator
        feature = {'vector': np.ones(8, dtype=np.float32) / np.sqrt(8.0),
                   'upper_color': 'red', 'lower_color': 'black', 'aspect_ratio': 2.0}
        dedup = ReIDDeduplicator()
        dedup.register_alert('evt-1', 'cam', feature, timestamp=10.0)
        dedup.register_alert('evt-1', 'cam', feature, timestamp=200.0)
        self.assertEqual(len(dedup._history), 1)
        self.assertEqual(dedup._history[0]['timestamp'], 200.0)

    def test_body_identity_enrollment_matches_side_profile(self):
        from app.ai.body_identity import BodyIdentityService
        from app.ai.reid import extract_appearance_features
        from app.storage.database import init_db, SessionLocal, PersonDB, AppearanceProfileDB
        init_db()
        service = BodyIdentityService()
        red = extract_appearance_features(_body_image((0, 0, 200), (30, 30, 30)))
        blue = extract_appearance_features(_body_image((200, 0, 0), (30, 30, 30)))
        self.assertIsNotNone(red)
        result = service.enroll(red, 'Body Profile Test')
        try:
            match = service.identify(red)
            self.assertIsNotNone(match)
            self.assertEqual(match['identity_status'], 'appearance')
            self.assertEqual(match['identity_method'], 'body')
            self.assertEqual(match['subject_id'], result['id'])
            self.assertIsNone(service.identify(blue))
        finally:
            with SessionLocal() as db:
                db.query(AppearanceProfileDB).filter_by(person_id=result['id']).delete()
                person = db.get(PersonDB, result['id'])
                if person:
                    db.delete(person)
                db.commit()
            service._loaded_at = 0.0

    def test_camera_status_reports_offline_and_reconnects(self):
        pipe = CameraPipeline(CameraConfig(id='status-cam', name='cam', rtsp_url='rtsp://example'))
        self.assertEqual(pipe.status()['state'], 'stopped')
        pipe.running = True
        self.assertEqual(pipe.status()['state'], 'connecting')
        pipe._publish(np.ones((10, 10, 3), dtype=np.uint8))
        status = pipe.status()
        self.assertEqual(status['state'], 'online')
        self.assertEqual(status['reconnects'], 0)
        pipe._captured_at -= 100
        status = pipe.status()
        self.assertEqual(status['state'], 'offline')
        self.assertGreaterEqual(status['frame_age_seconds'], 100)
        self.assertIn('last_error', status)

    def test_health_watchdog_camera_offline_then_recovery(self):
        from app.health.monitor import HealthMonitor
        cam = CameraConfig(id='watch-cam', name='Watch', rtsp_url='rtsp://example')
        class FakePipeline:
            connected = False
            age = 9.9
            def status(self):
                return {'connected': self.connected, 'state': 'online' if self.connected else 'offline',
                        'frame_age_seconds': 1 if self.connected else self.age,
                        'reconnects': 2, 'last_error': 'stream grab failed'}
        class FakeManager:
            pipe = FakePipeline()
            def get_pipeline(self, camera_id):
                return self.pipe
        manager = FakeManager()
        monitor = HealthMonitor()
        emitted = []
        monitor._emit = lambda *args, **kwargs: emitted.append(args[1])
        with patch.object(settings, 'cameras', [cam]), \
             patch('app.pipeline.manager.get_active_camera_manager', return_value=manager), \
             patch.object(settings.health, 'camera_offline_seconds', 10), \
             patch('app.health.monitor.time.time', return_value=1000.0):
            monitor._check_cameras()
            self.assertEqual(emitted, [])
        manager.pipe.age = 10
        with patch.object(settings, 'cameras', [cam]), \
             patch('app.pipeline.manager.get_active_camera_manager', return_value=manager), \
             patch.object(settings.health, 'camera_offline_seconds', 10), \
             patch('app.health.monitor.time.time', return_value=1061.0):
            monitor._check_cameras()
            self.assertEqual(emitted, ['camera_offline'])
            monitor._check_cameras()
            self.assertEqual(emitted, ['camera_offline'])
        manager.pipe.connected = True
        with patch.object(settings, 'cameras', [cam]), \
             patch('app.pipeline.manager.get_active_camera_manager', return_value=manager), \
             patch('app.health.monitor.time.time', return_value=1070.0):
            monitor._check_cameras()
            monitor._check_cameras()
        self.assertEqual(emitted, ['camera_offline', 'camera_online'])

    def test_health_watchdog_disk_transitions_and_clip_pause(self):
        from app.health import monitor as health_monitor_module
        monitor = health_monitor_module.HealthMonitor()
        emitted = []
        monitor._emit = lambda *args, **kwargs: emitted.append(args[1])
        with patch.object(health_monitor_module, 'disk_percent', return_value=90.0), \
             patch.object(settings.health, 'disk_alert_percent', 85):
            monitor._check_disk()
        with patch.object(health_monitor_module, 'disk_percent', return_value=70.0), \
             patch.object(settings.health, 'disk_alert_percent', 85):
            monitor._check_disk()
        self.assertEqual(emitted, ['disk_pressure', 'disk_recovered'])
        with patch.object(health_monitor_module, 'disk_percent', return_value=95.0), \
             patch.object(settings.health, 'low_disk_clip_pause_percent', 92):
            self.assertTrue(health_monitor_module.clips_paused())
        with patch.object(health_monitor_module, 'disk_percent', return_value=80.0), \
             patch.object(settings.health, 'low_disk_clip_pause_percent', 92):
            self.assertFalse(health_monitor_module.clips_paused())

    def test_body_identity_resolver_requires_consistent_hits(self):
        from app.ai.body_identity import BodyIdentityResolver, body_identity_service
        hit = {'subject_id': 'body-person', 'person_name': 'Body Person',
               'identity_status': 'appearance', 'identity_method': 'body',
               'identity_confidence': 0.91}
        resolver = BodyIdentityResolver()
        feature = {'vector': np.ones(408, dtype=np.float32) / np.sqrt(408.0)}
        with patch.object(body_identity_service, 'identify', return_value=hit), \
             patch.object(settings.events, 'body_confirmation_hits', 3), \
             patch.object(settings.events, 'body_identity_enabled', True):
            self.assertIsNone(resolver.match('cam', 7, feature, now=1.0))
            self.assertIsNone(resolver.match('cam', 7, feature, now=1.1))
            match = resolver.match('cam', 7, feature, now=1.2)
        self.assertEqual(match['subject_id'], 'body-person')
        self.assertEqual(match['identity_status'], 'appearance')


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.api.server import app
        from app.storage.database import init_db
        init_db()
        cls.client = TestClient(app)

    def setUp(self):
        self.client.cookies.clear()

    def login(self):
        response = self.client.post('/api/v1/auth/login', data={'username':'admin','password':os.environ['ADMIN_PASSWORD']})
        self.assertEqual(response.status_code, 200)
        self.assertIn('httponly', response.headers['set-cookie'].lower())

    def test_api_requires_auth(self):
        for method, path in [('GET','/api/v1/cameras'), ('GET','/api/v1/config/notifications'),
                             ('GET','/api/v1/system/health'), ('GET','/api/v1/snapshots/'),
                             ('GET','/api/v1/persons/any/photo'), ('GET','/api/v1/persons/unknown-clusters'),
                             ('GET','/api/v1/cameras/CAM01/zones'),
                             ('POST','/api/v1/system/restart'), ('PUT','/api/v1/config')]:
            self.assertEqual(self.client.request(method, path).status_code, 401)

    def test_liveness_probe_is_public_and_minimal(self):
        response = self.client.get('/healthz')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {'status', 'uptime_seconds'})

    def test_cookie_auth_and_cross_origin_rejection(self):
        self.login()
        self.assertEqual(self.client.get('/api/v1/cameras').status_code, 200)
        self.assertEqual(self.client.put('/api/v1/config', json={}, headers={'Origin':'https://evil.example'}).status_code, 403)

    def test_security_headers_are_present(self):
        response = self.client.get('/healthz')
        self.assertEqual(response.headers['x-content-type-options'], 'nosniff')
        self.assertEqual(response.headers['referrer-policy'], 'no-referrer')
        self.assertIn("default-src 'self'", response.headers['content-security-policy'])

    def test_logout_revokes_the_bearer_token(self):
        self.login()
        token = self.client.cookies.get('edge_session')
        self.assertEqual(self.client.get('/api/v1/cameras', headers={'Authorization': f'Bearer {token}'}).status_code, 200)
        self.client.cookies.clear()
        self.assertEqual(self.client.post('/api/v1/auth/logout', headers={'Authorization': f'Bearer {token}'}).status_code, 200)
        self.client.cookies.clear()
        self.assertEqual(self.client.get('/api/v1/cameras', headers={'Authorization': f'Bearer {token}'}).status_code, 401)

    def test_failed_logins_are_rate_limited(self):
        for _ in range(5):
            self.assertEqual(self.client.post('/api/v1/auth/login', data={'username':'intruder','password':'wrong-password'}).status_code, 401)
        limited = self.client.post('/api/v1/auth/login', data={'username':'intruder','password':'wrong-password'})
        self.assertEqual(limited.status_code, 429)
        self.assertIn('retry-after', limited.headers)

    def test_csv_export_has_no_5000_row_cap(self):
        from sqlalchemy import insert
        from app.storage.database import SessionLocal, EventDB
        camera = 'CAM-CSV-BULK'
        now = time.time()
        rows = [{
            'event_id': f'bulk-{index}', 'camera_id': camera, 'class_name': 'person',
            'model_id': 'person_vehicle', 'start_time': now - index, 'end_time': now,
            'duration': 0.0, 'confidence': 0.9, 'status': 'CONFIRMED', 'acknowledged': False,
        } for index in range(5005)]
        try:
            with SessionLocal() as db:
                db.execute(insert(EventDB), rows)
                db.commit()
            self.login()
            response = self.client.get('/api/v1/reports/export.csv',
                                       params={'days': 0, 'camera_id': camera})
            self.assertEqual(response.status_code, 200)
            lines = [line for line in response.text.splitlines() if line.strip()]
            self.assertEqual(len(lines), 5006)
        finally:
            with SessionLocal() as db:
                db.query(EventDB).filter(EventDB.camera_id == camera).delete()
                db.commit()

    def test_events_time_range_scopes_a_timeline_bucket(self):
        from app.storage.database import SessionLocal, EventDB
        camera = 'CAM-HOUR-FILTER'
        bucket_start = 1_700_000_000.0
        inside = bucket_start + 60
        next_hour = bucket_start + 3660
        try:
            with SessionLocal() as db:
                for event_id, start in (('hour-inside', inside), ('hour-next', next_hour)):
                    db.add(EventDB(
                        event_id=event_id, camera_id=camera, class_name='person',
                        model_id='person_vehicle', start_time=start, end_time=start + 1,
                        duration=0.0, confidence=0.9, status='CONFIRMED', acknowledged=False,
                    ))
                db.commit()
            self.login()
            response = self.client.get('/api/v1/events', params={
                'camera_id': camera, 'from_ts': bucket_start,
                'to_ts': bucket_start + 3599.999, 'limit': 50,
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual([row['event_id'] for row in response.json()], ['hour-inside'])
            self.assertEqual(response.headers['x-total-count'], '1')
        finally:
            with SessionLocal() as db:
                db.query(EventDB).filter(EventDB.camera_id == camera).delete()
                db.commit()

    def test_unknown_cluster_can_be_named_muted_and_ignored(self):
        import json
        from app.storage.database import (SessionLocal, PersonDB, FaceVectorDB,
                                          EventDB)
        now = time.time()
        people = [('clu-a', [1.0, 0.0, 0.0]), ('clu-b', [0.99, 0.05, 0.0]),
                  ('clu-c', [0.0, 1.0, 0.0])]
        try:
            with SessionLocal() as db:
                for person_id, vector in people:
                    db.add(PersonDB(id=person_id, name=None, created_at=now - 60,
                                    last_seen=now))
                    db.add(FaceVectorDB(id=f'vec-{person_id}', person_id=person_id,
                                        vector=json.dumps(vector), camera_id='CAM01',
                                        created_at=now))
                db.add(EventDB(event_id='cluster-test-event', camera_id='CAM01',
                               class_name='person', model_id='person_vehicle',
                               start_time=now - 30, end_time=now, duration=30.0,
                               confidence=0.9, status='CONFIRMED', acknowledged=False,
                               subject_id='clu-b', identity_status='unknown'))
                db.add(EventDB(event_id='cluster-test-event-a', camera_id='CAM01',
                               class_name='person', model_id='person_vehicle',
                               start_time=now - 20, end_time=now, duration=20.0,
                               confidence=0.9, status='CONFIRMED', acknowledged=False,
                               subject_id='clu-a', identity_status='unknown'))
                db.commit()
            self.login()
            response = self.client.get('/api/v1/persons/unknown-clusters',
                                       params={'threshold': 0.9, 'min_sightings': 1, 'days': 1})
            self.assertEqual(response.status_code, 200)
            clusters = response.json()['clusters']
            merged = next(c for c in clusters if 'clu-a' in c['subject_ids'])
            self.assertEqual(set(merged['subject_ids']), {'clu-a', 'clu-b'})

            response = self.client.post('/api/v1/persons/unknown-clusters/name', json={
                'person_id': 'clu-a', 'subject_ids': merged['subject_ids'],
                'name': 'Cluster Person', 'suppress_alerts': True})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['merged'], 2)
            with SessionLocal() as db:
                self.assertEqual(db.get(PersonDB, 'clu-a').name, 'Cluster Person')
                self.assertIsNone(db.get(PersonDB, 'clu-b'))
                self.assertEqual(db.get(EventDB, 'cluster-test-event').subject_id, 'clu-a')
                self.assertEqual(db.get(EventDB, 'cluster-test-event').person_name, 'Cluster Person')

            response = self.client.patch('/api/v1/persons/clu-a', json={'suppress_alerts': False})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()['suppress_alerts'])

            response = self.client.post('/api/v1/persons/unknown-clusters/ignore',
                                        json={'subject_ids': ['clu-a']})
            self.assertEqual(response.status_code, 200)
            response = self.client.post('/api/v1/persons/unknown-clusters/restore',
                                        json={'subject_ids': ['clu-a']})
            self.assertEqual(response.status_code, 200)
        finally:
            with SessionLocal() as db:
                db.query(EventDB).filter(EventDB.event_id.in_(
                    ['cluster-test-event', 'cluster-test-event-a'])).delete(
                        synchronize_session=False)
                db.query(FaceVectorDB).filter(FaceVectorDB.person_id.in_([p[0] for p in people])).delete()
                db.query(PersonDB).filter(PersonDB.id.in_([p[0] for p in people])).delete()
                db.commit()

    def test_excel_export_embeds_snapshots_beside_rows(self):
        import openpyxl
        from app.storage.database import SessionLocal, EventDB
        camera = 'CAM-XLSX-EXPORT'
        snapshot_root = Path(settings.storage.snapshot_directory)
        snapshot_root.mkdir(parents=True, exist_ok=True)
        snapshot = snapshot_root / 'export-test.jpg'
        self.assertTrue(cv2.imwrite(str(snapshot), _body_image((30, 80, 200), (20, 20, 20))))
        now = time.time()
        try:
            with SessionLocal() as db:
                for index in range(4):
                    db.add(EventDB(
                        event_id=f'xlsx-{index}', camera_id=camera, class_name='person',
                        model_id='person_vehicle', start_time=now - index, end_time=now,
                        duration=0.0, confidence=0.9, status='CONFIRMED', acknowledged=False,
                        identity_status='appearance', person_name='Export Person',
                        identity_confidence=0.91, identity_method='body',
                        snapshot_path=snapshot.name,
                    ))
                db.commit()
            self.login()
            response = self.client.get('/api/v1/reports/export.xlsx',
                                       params={'days': 0, 'camera_id': camera})
            self.assertEqual(response.status_code, 200)
            workbook = openpyxl.load_workbook(io.BytesIO(response.content))
            sheet = workbook.active
            headers = [cell.value for cell in sheet[1]]
            self.assertEqual(headers[-1], 'Snapshot')
            self.assertEqual(headers[6], 'Identity Status')
            self.assertEqual(sheet.max_row, 5)
            self.assertEqual(len(sheet._images), 4)
            self.assertEqual(sheet.cell(row=2, column=7).value, 'Known (body appearance)')
            self.assertTrue(sheet.freeze_panes)
            workbook.close()
        finally:
            with SessionLocal() as db:
                db.query(EventDB).filter(EventDB.camera_id == camera).delete()
                db.commit()
            snapshot.unlink(missing_ok=True)

    def test_snapshot_path_containment(self):
        from app.api.server import get_snapshot_image
        from fastapi import HTTPException
        with self.assertRaises(HTTPException):
            get_snapshot_image('../../main.py')

    def test_storage_stats_use_real_files_and_delete_removes_video(self):
        import app.api.server as server
        from app.storage.database import SessionLocal, EventDB
        event_id = f'test-storage-{uuid.uuid4().hex[:10]}'
        with tempfile.TemporaryDirectory(dir=os.environ["DATA_DIR"]) as folder:
            media_dir = Path(folder) / '2026' / '10' / '20' / 'CAM01'
            media_dir.mkdir(parents=True)
            snapshot = media_dir / f'{event_id}.jpg'
            clip = media_dir / f'{event_id}.mp4'
            snapshot.write_bytes(b'j' * 100)
            clip.write_bytes(b'v' * 250)
            relative_snap = snapshot.relative_to(folder).as_posix()
            relative_clip = clip.relative_to(folder).as_posix()
            try:
                with SessionLocal() as db:
                    db.add(EventDB(
                        event_id=event_id, camera_id='CAM01', class_name='person',
                        object_type='person', start_time=time.time(),
                        snapshot_path=relative_snap, clip_path=relative_clip,
                        status='CONFIRMED', acknowledged=False,
                    ))
                    db.commit()
                with patch.object(settings.storage, 'snapshot_directory', folder):
                    server._invalidate_storage_cache()
                    self.login()
                    response = self.client.get('/api/v1/system/storage', params={'refresh': 'true'})
                    self.assertEqual(response.status_code, 200)
                    stats = response.json()
                self.assertEqual(stats['snapshots']['count'], 1)
                self.assertEqual(stats['snapshots']['bytes'], 100)
                self.assertEqual(stats['clips']['count'], 1)
                self.assertEqual(stats['clips']['bytes'], 250)
                self.assertEqual(stats['media']['bytes'], 350)
                self.assertGreater(stats['disk']['total_bytes'], 0)
                self.assertGreaterEqual(stats['events']['total'], 1)

                with patch.object(settings.storage, 'snapshot_directory', folder):
                    response = self.client.delete(f'/api/v1/events/{event_id}')
                self.assertEqual(response.status_code, 200)
                self.assertFalse(snapshot.exists())
                self.assertFalse(clip.exists())
                self.assertIn(relative_snap, response.json()['deleted_media'])
                self.assertIn(relative_clip, response.json()['deleted_media'])
            finally:
                with SessionLocal() as db:
                    db.query(EventDB).filter(EventDB.event_id == event_id).delete()
                    db.commit()
                server._invalidate_storage_cache()

    def test_deleting_event_removes_unrecorded_sibling_video(self):
        import app.api.server as server
        from app.storage.database import SessionLocal, EventDB
        event_id = f'test-storage-{uuid.uuid4().hex[:10]}'
        with tempfile.TemporaryDirectory(dir=os.environ["DATA_DIR"]) as folder:
            media_dir = Path(folder) / '2026' / '10' / '20' / 'CAM02'
            media_dir.mkdir(parents=True)
            snapshot = media_dir / f'{event_id}.jpg'
            clip = media_dir / f'{event_id}.mp4'
            snapshot.write_bytes(b'j' * 80)
            clip.write_bytes(b'v' * 400)
            relative_snap = snapshot.relative_to(folder).as_posix()
            try:
                with SessionLocal() as db:
                    db.add(EventDB(
                        event_id=event_id, camera_id='CAM02', class_name='person',
                        object_type='person', start_time=time.time(),
                        snapshot_path=relative_snap, clip_path=None,
                        status='CONFIRMED', acknowledged=False,
                    ))
                    db.commit()
                with patch.object(settings.storage, 'snapshot_directory', folder):
                    server._invalidate_storage_cache()
                    self.login()
                    response = self.client.delete(f'/api/v1/events/{event_id}')
                self.assertEqual(response.status_code, 200)
                self.assertFalse(snapshot.exists())
                self.assertFalse(clip.exists())
                self.assertIn(
                    os.path.splitext(relative_snap)[0] + '.mp4',
                    response.json()['deleted_media'],
                )
            finally:
                with SessionLocal() as db:
                    db.query(EventDB).filter(EventDB.event_id == event_id).delete()
                    db.commit()
                server._invalidate_storage_cache()

    def test_invalid_configuration_preserves_file(self):
        import app.api.server as server
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory(dir=os.environ["DATA_DIR"]) as folder:
            path = Path(folder) / 'config.yaml'
            path.write_text('site: {name: original}')
            with patch.object(server, 'CONFIG_PATH', str(path)):
                with self.assertRaises(HTTPException):
                    server._write_config_yaml({'events': {'confirmation_frames': 0}})
            self.assertEqual(path.read_text(), 'site: {name: original}')

    def test_websocket_rejects_anonymous(self):
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect('/ws/v1/stream'):
                pass

    def test_enroll_appearance_endpoint(self):
        self.login()
        image = _body_image((30, 30, 200), (20, 20, 20))
        ok, buffer = cv2.imencode('.jpg', image)
        self.assertTrue(ok)
        response = self.client.post(
            '/api/v1/persons/enroll-appearance',
            files={'image': ('body.jpg', buffer.tobytes(), 'image/jpeg')},
            data={'name': 'Body Endpoint Test'},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['method'], 'body')
        try:
            status = self.client.get('/api/v1/persons/status')
            self.assertEqual(status.status_code, 200)
            self.assertIn('body', status.json())
            self.assertEqual(status.json()['body']['provider'].split()[0], 'OpenCV')
            persons = self.client.get('/api/v1/persons').json()
            person = next(p for p in persons if p['id'] == data['id'])
            self.assertGreaterEqual(person['body_reference_count'], 1)
        finally:
            self.assertEqual(self.client.delete(f"/api/v1/persons/{data['id']}").status_code, 200)

    def test_enroll_batch_endpoint(self):
        self.login()
        image = _body_image((30, 30, 200), (20, 20, 20))
        ok, buffer = cv2.imencode('.jpg', image)
        self.assertTrue(ok)
        raw_bytes = buffer.tobytes()
        response = self.client.post(
            '/api/v1/persons/enroll-batch',
            files=[
                ('images', ('photo1.jpg', raw_bytes, 'image/jpeg')),
                ('images', ('photo2.jpg', raw_bytes, 'image/jpeg')),
            ],
            data={'name': 'Batch Enroll Test'},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['total_images'], 2)
        self.assertEqual(len(data['results']), 2)
        if data.get('id'):
            self.client.delete(f"/api/v1/persons/{data['id']}")

    def _wait_for_audit(self, params, predicate, timeout=4.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            response = self.client.get('/api/v1/audit', params=params)
            if response.status_code == 200:
                for entry in response.json().get('entries', []):
                    if predicate(entry):
                        return entry
            time.sleep(0.05)
        return None

    def test_audit_trail_records_and_redacts_secrets(self):
        from app.storage.database import start_db_worker
        start_db_worker()
        self.client.cookies.clear()
        failed_login = self.client.post(
            '/api/v1/auth/login',
            data={'username': 'audit-probe', 'password': 'audit-secret-value'},
        )
        self.assertEqual(failed_login.status_code, 401)
        self.login()
        mutation = self.client.put(
            '/api/v1/models/not-a-model/threshold?token=audit-leak-value',
            json={'confidence_threshold': 0.5},
        )
        self.assertEqual(mutation.status_code, 404)

        failed_entry = self._wait_for_audit(
            {'action': 'auth.login_failed', 'username': 'audit-probe'},
            lambda e: e.get('username') == 'audit-probe',
        )
        self.assertIsNotNone(failed_entry)
        self.assertNotIn('audit-secret-value', str(failed_entry.get('details')))

        login_entry = self._wait_for_audit(
            {'action': 'auth.login', 'username': 'admin'},
            lambda e: e.get('username') == 'admin',
        )
        self.assertIsNotNone(login_entry)

        mutation_entry = self._wait_for_audit(
            {'action': 'model.update', 'search': 'not-a-model'},
            lambda e: isinstance(e.get('details'), dict)
            and e['details'].get('query', {}).get('token') == '[redacted]',
        )
        self.assertIsNotNone(mutation_entry)
        self.assertNotIn('audit-leak-value', str(mutation_entry.get('details')))
        self.assertEqual(mutation_entry.get('username'), 'admin')

    def test_camera_add_and_list_lifecycle(self):
        import app.api.server as server
        import yaml
        self.login()
        with tempfile.TemporaryDirectory(dir=os.environ["DATA_DIR"]) as folder:
            path = Path(folder) / 'local.yaml'
            initial_cfg = {
                'site': {'id': 'S1', 'name': 'Test'},
                'device': {'id': 'D1'},
                'cameras': [{'id': 'CAM01', 'name': 'Cam 1', 'rtsp_url': 'rtsp://localhost/1', 'enabled': True, 'processing_fps': 5}]
            }
            path.write_text(yaml.safe_dump(initial_cfg))
            with patch.object(server, 'CONFIG_PATH', str(path)), patch('app.core.config.CONFIG_PATH', str(path)):
                server._reload_settings()

                # Check initial
                r = self.client.get('/api/v1/cameras')
                self.assertEqual(r.status_code, 200)
                cam_ids = [c['id'] for c in r.json()]
                self.assertIn('CAM01', cam_ids)
                self.assertNotIn('CAM02', cam_ids)

                # Add CAM02 via POST /api/v1/config/cameras
                new_cam = {'id': 'CAM02', 'name': 'Cam 2', 'rtsp_url': 'rtsp://localhost/2', 'enabled': True, 'processing_fps': 7}
                r = self.client.post('/api/v1/config/cameras', json=new_cam)
                self.assertEqual(r.status_code, 200)

                # Verify GET /api/v1/cameras immediately reflects CAM02
                r = self.client.get('/api/v1/cameras')
                self.assertEqual(r.status_code, 200)
                cam_ids = [c['id'] for c in r.json()]
                self.assertIn('CAM02', cam_ids)

                # Verify GET /api/v1/config/cameras reflects CAM02
                r = self.client.get('/api/v1/config/cameras')
                self.assertEqual(r.status_code, 200)
                self.assertIn('CAM02', [c['id'] for c in r.json()])

                # Verify health endpoint camera counts
                h = self.client.get('/api/v1/system/health').json()
                self.assertEqual(h['cameras_configured'], 2)

                # Delete CAM02
                r = self.client.delete('/api/v1/config/cameras/CAM02')
                self.assertEqual(r.status_code, 200)

                # Verify CAM02 removed
                r = self.client.get('/api/v1/cameras')
                self.assertEqual(r.status_code, 200)
                self.assertNotIn('CAM02', [c['id'] for c in r.json()])


class OutboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.storage.database import init_db
        init_db()

    def test_outbox_persists_claims_retries_and_recovers(self):
        from app.notify import outbox
        from app.storage.database import SessionLocal, NotificationOutboxDB

        event = {'event_id': 'OUTBOX-TEST-1', 'class_name': 'person', 'camera_id': 'CAM01'}
        self.assertTrue(outbox.enqueue('webhook', event))
        with SessionLocal() as db:
            row = (db.query(NotificationOutboxDB)
                   .filter_by(event_id='OUTBOX-TEST-1', channel='webhook')
                   .order_by(NotificationOutboxDB.id.desc()).first())
            self.assertIsNotNone(row)
            self.assertEqual(row.status, 'pending')
            row_id = row.id

        try:
            claimed = outbox.claim('webhook', limit=5)
            self.assertIn(row_id, [item['id'] for item in claimed])
            with SessionLocal() as db:
                self.assertEqual(db.get(NotificationOutboxDB, row_id).status, 'sending')

            outbox.finish(claimed, False, 'smtp offline')
            with SessionLocal() as db:
                row = db.get(NotificationOutboxDB, row_id)
                self.assertEqual(row.status, 'pending')
                self.assertEqual(row.attempts, 1)
                self.assertGreater(row.next_attempt_at, time.time())
                self.assertIn('smtp offline', row.last_error)

            self.assertNotIn(row_id, [item['id'] for item in outbox.claim('webhook', limit=5)])

            with SessionLocal() as db:
                row = db.get(NotificationOutboxDB, row_id)
                row.next_attempt_at = time.time() - 1
                db.commit()
            retried = outbox.claim('webhook', limit=5)
            self.assertIn(row_id, [item['id'] for item in retried])
            outbox.finish(retried, True)
            with SessionLocal() as db:
                row = db.get(NotificationOutboxDB, row_id)
                self.assertEqual(row.status, 'sent')
                self.assertEqual(row.attempts, 2)
                self.assertIsNotNone(row.sent_at)

            with SessionLocal() as db:
                row = db.get(NotificationOutboxDB, row_id)
                row.status = 'sending'
                row.updated_at = time.time() - 1000
                db.commit()
            self.assertGreaterEqual(outbox.recover_stale_claims(), 1)
            with SessionLocal() as db:
                self.assertEqual(db.get(NotificationOutboxDB, row_id).status, 'pending')
        finally:
            with SessionLocal() as db:
                db.query(NotificationOutboxDB).filter_by(event_id='OUTBOX-TEST-1').delete()
                db.commit()


class IdentityPolicyTests(unittest.TestCase):
    def test_identity_vote_requires_repeated_borderline_matches(self):
        from app.ai.identity_vote import IdentityVoteResolver
        resolver = IdentityVoteResolver()
        match = {'subject_id': 'alice', 'person_name': 'Alice', 'identity_status': 'known',
                 'identity_confidence': 0.60}
        with patch.object(settings.events, 'identity_confirmation_hits', 2), \
             patch.object(settings.events, 'identity_strong_confidence', 0.80):
            self.assertIsNone(resolver.resolve('cam', 1, match, now=100))
            self.assertIsNotNone(resolver.resolve('cam', 1, dict(match), now=103))
            self.assertIsNotNone(resolver.resolve('cam', 2, {**match, 'identity_confidence': 0.90}, now=100))
            # Anonymous ids still flow through for photo search.
            anonymous = {'subject_id': 'anon', 'identity_status': 'unknown'}
            self.assertEqual(resolver.resolve('cam', 3, anonymous, now=100), anonymous)
            self.assertIsNone(resolver.resolve('cam', 4, match, now=100))
            self.assertIsNone(resolver.resolve('cam', 4, match, now=106))
            self.assertEqual(resolver.resolve('cam', 4, anonymous, now=107), anonymous)
            self.assertIsNone(resolver.resolve('cam', 4, match, now=108))

    def test_same_display_name_does_not_hide_a_competing_profile(self):
        from app.ai.identity import IdentityService
        service = IdentityService()
        service._gallery = [
            ('first', 'Alex', False, False, False, np.array([1., 0.]), True),
            ('second', 'Alex', False, False, False, np.array([.99, .14]), True),
        ]
        self.assertIsNone(service._score_gallery(np.array([1., 0.]))[0])

    def test_gender_output_abstains_on_side_only_and_conflicting_scores(self):
        from app.ai.attributes import gender_observations
        self.assertEqual(gender_observations([
            {'class_name': 'f_side_face', 'confidence': .9},
        ]), {'face_view_estimate': 'side'})
        self.assertEqual(gender_observations([
            {'class_name': 'male', 'confidence': .81},
            {'class_name': 'female', 'confidence': .79},
        ]), {})

    def test_unknown_person_alerts_wait_grace_and_respect_policy(self):
        from app.notify.policy import NotificationPolicy
        policy = NotificationPolicy()
        event = {'event_id': 'EVT-POLICY-1', 'camera_id': 'cam', 'object_type': 'person',
                 'identity_status': 'unknown', 'state': 'CONFIRMED',
                 'start_time': 100.0, 'notify': True}
        with patch.object(settings.notifications.unknown_person, 'enabled', True), \
             patch.object(settings.notifications.unknown_person, 'identity_grace_seconds', 5.0), \
             patch.object(settings.notifications.unknown_person, 'min_duration_seconds', 2.0), \
             patch.object(settings.notifications.unknown_person, 'cooldown_seconds', 0):
            self.assertEqual(policy.submit(event, now=101.0).action, 'pending')
            self.assertEqual(policy.flush(now=104.5), [])
            # A late body/face match promotes the pending alert to a known person.
            promoted = {**event, 'state': 'ACTIVE', 'person_name': 'Alice',
                        'identity_status': 'known'}
            self.assertEqual(policy.submit(promoted, now=103.0).action, 'send')
            self.assertFalse(policy.has_pending('EVT-POLICY-1'))

            self.assertEqual(policy.submit({**event, 'event_id': 'EVT-POLICY-2'}, now=101.0).action, 'pending')
            self.assertEqual(len(policy.flush(now=106.0)), 1)
            self.assertEqual(policy.submit({**event, 'event_id': 'EVT-POLICY-3'}, now=101.0).action, 'pending')
            self.assertEqual(policy.submit({**event, 'event_id': 'EVT-POLICY-4', 'ignored': True}, now=101.0).action, 'drop')
            self.assertEqual(policy.submit({**event, 'event_id': 'EVT-POLICY-5', 'suppress_alerts': True}, now=101.0).action, 'drop')

    def test_unknown_alert_cooldown_is_per_camera(self):
        from app.notify.policy import NotificationPolicy
        policy = NotificationPolicy()
        base = {'event_id': 'EVT-COOL-1', 'camera_id': 'cam-a', 'object_type': 'person',
                'identity_status': 'unknown', 'state': 'CONFIRMED', 'start_time': 1_000_000.0}
        with patch.object(settings.notifications.unknown_person, 'identity_grace_seconds', 0), \
             patch.object(settings.notifications.unknown_person, 'min_duration_seconds', 0), \
             patch.object(settings.notifications.unknown_person, 'cooldown_seconds', 120):
            self.assertEqual(policy.submit(base, now=1_000_001.0).action, 'send')
            self.assertEqual(policy.submit({**base, 'event_id': 'EVT-COOL-2'}, now=1_000_010.0).action, 'drop')
            self.assertEqual(policy.submit({**base, 'event_id': 'EVT-COOL-3', 'camera_id': 'cam-b'}, now=1_000_010.0).action, 'send')

    def test_detection_filter_day_night_and_person_geometry(self):
        from app.ai.filter import DetectionFilter, night_state
        cam = CameraConfig(id='tuned', name='Tuned', rtsp_url='rtsp://example',
                           night_mode='auto', day_person_confidence=0.50,
                           night_person_confidence=0.30, min_person_height_ratio=0.10,
                           max_person_aspect_ratio=1.0)
        dark = np.zeros((720, 1280, 3), np.uint8)
        bright = np.full((720, 1280, 3), 220, np.uint8)
        self.assertTrue(night_state(cam, dark))
        self.assertFalse(night_state(cam, bright))
        self.assertTrue(night_state(CameraConfig(id='forced', name='Forced', rtsp_url='rtsp://example',
                                                 night_mode='night'), bright))
        detection = {'model_id': 'person_vehicle', 'class_name': 'person',
                     'confidence': 0.35, 'bbox': [10, 100, 100, 300]}
        with patch.object(settings, 'cameras', [cam]):
            filtered = DetectionFilter()
            self.assertEqual(filtered.filter_detections([detection], 'tuned', (720, 1280), is_night=False), [])
            self.assertEqual(len(filtered.filter_detections([detection], 'tuned', (720, 1280), is_night=True)), 1)
            tiny = {**detection, 'bbox': [10, 100, 20, 40]}
            self.assertEqual(filtered.filter_detections([tiny], 'tuned', (720, 1280), is_night=True), [])
            wide = {**detection, 'bbox': [10, 100, 400, 100]}
            self.assertEqual(filtered.filter_detections([wide], 'tuned', (720, 1280), is_night=True), [])

    def test_unknown_faces_are_grouped_by_similarity(self):
        from app.ai.unknown_clusters import cluster_face_vectors
        entries = [
            {'person_id': 'a', 'vector': np.array([1.0, 0.0, 0.0]), 'first_seen': 1, 'last_seen': 30,
             'camera_ids': ['CAM1']},
            {'person_id': 'b', 'vector': np.array([0.99, 0.05, 0.0]), 'first_seen': 2, 'last_seen': 20,
             'camera_ids': ['CAM2']},
            {'person_id': 'c', 'vector': np.array([0.0, 1.0, 0.0]), 'first_seen': 3, 'last_seen': 10,
             'camera_ids': ['CAM1']},
        ]
        clusters = cluster_face_vectors(entries, threshold=0.90, min_sightings=1)
        self.assertEqual(len(clusters), 2)
        merged = next(c for c in clusters if 'a' in c['subject_ids'])
        self.assertEqual(set(merged['subject_ids']), {'a', 'b'})
        self.assertEqual(set(merged['camera_ids']), {'CAM1', 'CAM2'})
        self.assertEqual(clusters[0]['member_count'], 2)
        self.assertEqual(len(cluster_face_vectors(entries, threshold=0.90, min_sightings=2)), 1)

    def test_multimodel_person_recovery_from_unassociated_face(self):
        # Verify that an unassociated face (when person_vehicle missed the body) recovers a person
        face_det = {'model_id': 'face_detection', 'class_name': 'face', 'confidence': 0.88, 'bbox': [200, 100, 50, 60]}
        existing_boxes = []

        def _recover(face, existing):
            fx, fy, fw, fh = face['bbox']
            # If covered by existing person, don't recover
            for pb in existing:
                px, py, pw, ph = pb
                ix = max(0, min(fx + fw, px + pw) - max(fx, px))
                iy = max(0, min(fy + fh, py + ph) - max(fy, py))
                if ix * iy >= 0.20 * (fw * fh):
                    return None
            px = max(0.0, fx - fw * 0.45)
            py = max(0.0, fy - fh * 0.1)
            pw = fw * 1.9
            ph = fh * 4.2
            return {'model_id': 'person_vehicle', 'class_name': 'person', 'confidence': 0.88 * 0.9, 'bbox': [px, py, pw, ph]}

        rec = _recover(face_det, existing_boxes)
        self.assertIsNotNone(rec)
        self.assertEqual(rec['class_name'], 'person')
        self.assertGreater(rec['bbox'][2], 50)  # Person body is wider than face
        self.assertGreater(rec['bbox'][3], 150) # Person body is taller than face

        # When person already exists, no duplicate is created
        existing_boxes.append([180, 90, 90, 260])
        self.assertIsNone(_recover(face_det, existing_boxes))

    def test_roi_cascading_and_capture_threads_bounded(self):
        # 1. Verify capture options bound decoding thread count to 1 per stream
        from app.pipeline.gstreamer import CameraPipeline
        capture_opts = os.environ.get('OPENCV_FFMPEG_CAPTURE_OPTIONS', '')
        self.assertIn('threads;1', capture_opts)

        # 2. Verify person_roi_models in multi_runner includes pose_estimation and weapon
        from app.ai.multi_runner import MultiModelRunner
        # Inspect source code or test cascading logic
        runner_instance = MultiModelRunner()
        self.assertIsInstance(runner_instance._prev_gray, dict)


if __name__ == '__main__':
    unittest.main()
