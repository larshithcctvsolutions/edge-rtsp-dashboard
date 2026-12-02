import json
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ['JWT_SECRET'] = 'test-secret-' * 4
os.environ['ADMIN_PASSWORD'] = 'test-password-12345'
runtime_dir = Path(__file__).resolve().parents[1] / 'runtime'
runtime_dir.mkdir(exist_ok=True)
if 'DATA_DIR' not in os.environ:
    os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir)
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.ai.body_identity import BodyIdentityService
from app.ai.reid import extract_appearance_features
from app.ai.zones import ZoneEvaluator, semantic_direction
from app.api.people import _get_faces_dir
from app.api.server import app
from app.core.config import CameraConfig, TripwireConfig, settings
from app.storage.database import (AppearanceProfileDB, EventDB, FaceVectorDB,
                                  PersonDB, SessionLocal, init_db)


def _body_image(upper_bgr, lower_bgr, size=(240, 120)):
    image = np.zeros((size[0], size[1], 3), np.uint8)
    image[: size[0] // 2] = upper_bgr
    image[size[0] // 2:] = lower_bgr
    return image


def _jpeg(color):
    ok, encoded = cv2.imencode('.jpg', np.full((64, 64, 3), color, np.uint8))
    assert ok
    return encoded.tobytes()


class TripwireDirectionTests(unittest.TestCase):
    def _wire(self, **overrides):
        values = dict(id='tw-door', name='Door', line=[[0.5, 0.1], [0.5, 0.9]],
                      direction='both', in_direction='left_to_right', enabled=True)
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_physical_crossing_maps_to_in_and_out(self):
        crossing = ZoneEvaluator.evaluate_tripwires(
            (0.2, 0.5), (0.8, 0.5), 'person', [self._wire()], (100, 100, 3))
        self.assertIsNotNone(crossing)
        raw = crossing['crossing_direction']
        opposite = 'left_to_right' if raw == 'right_to_left' else 'right_to_left'
        self.assertEqual(crossing['in_direction'], 'left_to_right')

        self.assertEqual(semantic_direction(raw, raw), 'in')
        self.assertEqual(semantic_direction(opposite, raw), 'out')
        self.assertEqual(semantic_direction(raw, opposite), 'out')

        # Flipping the configured entry direction flips the semantic result.
        reversed_wire = self._wire(in_direction=opposite)
        reverse_crossing = ZoneEvaluator.evaluate_tripwires(
            (0.8, 0.5), (0.2, 0.5), 'person', [reversed_wire], (100, 100, 3))
        self.assertIsNotNone(reverse_crossing)
        self.assertEqual(semantic_direction(
            reverse_crossing['crossing_direction'],
            reverse_crossing['in_direction']), 'in')

    def test_both_crossings_are_recorded_and_only_the_alert_arrow_notifies(self):
        baseline = ZoneEvaluator.evaluate_tripwires(
            (0.2, 0.5), (0.8, 0.5), 'person', [self._wire()], (100, 100, 3))
        self.assertIsNotNone(baseline)
        observed = baseline['crossing_direction']
        opposite = 'left_to_right' if observed == 'right_to_left' else 'right_to_left'
        only_opposite = self._wire(direction=opposite, in_direction=opposite)
        only_observed = self._wire(direction=observed, in_direction=opposite)

        # The non-alert crossing is still returned so footfall can count it.
        muted = ZoneEvaluator.evaluate_tripwires(
            (0.2, 0.5), (0.8, 0.5), 'person', [only_opposite], (100, 100, 3))
        self.assertIsNotNone(muted)
        self.assertFalse(muted['alert_allowed'])
        # The non-alert crossing still has a real footfall direction.
        self.assertEqual(muted['in_direction'], opposite)
        self.assertEqual(semantic_direction(muted['crossing_direction'], opposite), 'out')

        allowing = ZoneEvaluator.evaluate_tripwires(
            (0.2, 0.5), (0.8, 0.5), 'person', [only_observed], (100, 100, 3))
        self.assertIsNotNone(allowing)
        self.assertTrue(allowing['alert_allowed'])
        self.assertEqual(allowing['in_direction'], opposite)
        self.assertEqual(semantic_direction(allowing['crossing_direction'], opposite), 'out')

    def test_muted_tripwire_direction_does_not_notify(self):
        from app.notify.policy import NotificationPolicy
        policy = NotificationPolicy()
        with patch.object(settings.notifications.unknown_person, 'enabled', False):
            data = {'event_id': 'evt-muted', 'state': 'CONFIRMED',
                    'object_type': 'person', 'identity_status': 'known',
                    'notify': True, 'tripwire_alert_muted': True,
                    'start_time': time.time() - 10}
            self.assertEqual(policy.submit(data).action, 'drop')
            self.assertEqual(policy.submit(data).reason, 'tripwire_direction')
            data['tripwire_alert_muted'] = False
            self.assertEqual(policy.submit(data).action, 'send')

    def test_tripwire_class_filter_ignores_unselected_classes(self):
        wire = self._wire(alert_classes=['person'])
        line = ((0.2, 0.5), (0.8, 0.5))
        self.assertIsNone(ZoneEvaluator.evaluate_tripwires(
            *line, 'car', [wire], (100, 100, 3)))
        self.assertIsNotNone(ZoneEvaluator.evaluate_tripwires(
            *line, 'person', [wire], (100, 100, 3)))

    def test_tripwire_config_defaults_and_validation(self):
        wire = TripwireConfig()
        self.assertEqual(wire.in_direction, 'left_to_right')
        self.assertEqual(wire.direction, 'both')
        with self.assertRaises(ValueError):
            TripwireConfig(in_direction='diagonal')


class DirectionAwareDedupTests(unittest.TestCase):
    def test_opposite_reid_direction_is_a_new_entry_or_exit(self):
        from app.ai.reid import ReIDDeduplicator
        feat = extract_appearance_features(_body_image((0, 0, 200), (30, 30, 30)))
        dedup = ReIDDeduplicator()
        dedup.register_alert('evt-in', 'cam-a', feat, timestamp=1000.0, direction='in')
        kwargs = dict(cross_cam_cooldown=60.0, same_cam_cooldown=20.0, sim_threshold=0.5)

        same, _, _ = dedup.check_duplicate(
            'cam-a', feat, now=1010.0, direction='in', **kwargs)
        opposite, _, _ = dedup.check_duplicate(
            'cam-a', feat, now=1010.0, direction='out', **kwargs)

        self.assertTrue(same)
        self.assertFalse(opposite)

    def test_opposite_spatial_direction_is_not_a_re_entry(self):
        from app.events import engine
        frame_shape = (720, 1280, 3)
        engine._spatial_record('cam-direction', 'person', (640, 360), 'evt-in',
                               1000.0, frame_shape, 'in')
        try:
            self.assertTrue(engine._spatial_is_duplicate(
                'cam-direction', 'person', (640, 360), 60.0, 1010.0,
                frame_shape, direction='in'))
            self.assertFalse(engine._spatial_is_duplicate(
                'cam-direction', 'person', (640, 360), 60.0, 1010.0,
                frame_shape, direction='out'))
        finally:
            with engine._spatial_lock:
                engine._spatial_cooldown.clear()


class BodyCrossCameraTests(unittest.TestCase):
    def setUp(self):
        init_db()
        self.person_ids = []

    def tearDown(self):
        with SessionLocal() as db:
            db.query(AppearanceProfileDB).filter(
                AppearanceProfileDB.person_id.in_(self.person_ids)).delete(
                synchronize_session=False)
            db.query(PersonDB).filter(PersonDB.id.in_(self.person_ids)).delete(
                synchronize_session=False)
            db.commit()

    def test_cross_camera_match_uses_the_stricter_threshold(self):
        service = BodyIdentityService()
        red = extract_appearance_features(_body_image((0, 0, 200), (30, 30, 30)))
        result = service.enroll(red, 'Cross Camera Test', camera_id='cam-a')
        self.person_ids.append(result['id'])
        service._loaded_at = 0

        with patch('app.ai.body_identity.compute_appearance_similarity', return_value=0.92), \
             patch.object(settings.events, 'body_similarity_threshold', 0.90), \
             patch.object(settings.events, 'body_cross_camera_similarity_threshold', 0.94):
            same_camera = service.identify(red, camera_id='cam-a')
            other_camera = service.identify(red, camera_id='cam-b')

        self.assertIsNotNone(same_camera)
        self.assertEqual(same_camera['subject_id'], result['id'])
        self.assertIsNone(other_camera)


class ReverseSearchTests(unittest.TestCase):
    def setUp(self):
        init_db()
        self.client = TestClient(app)
        response = self.client.post(
            '/api/v1/auth/login',
            data={'username': 'admin', 'password': os.environ['ADMIN_PASSWORD']})
        self.assertEqual(response.status_code, 200)
        self.suffix = uuid.uuid4().hex[:10]
        self.person_ids = []
        self.created_paths = []

    def tearDown(self):
        with SessionLocal() as db:
            db.query(FaceVectorDB).filter(
                FaceVectorDB.person_id.in_(self.person_ids)).delete(
                synchronize_session=False)
            db.query(PersonDB).filter(PersonDB.id.in_(self.person_ids)).delete(
                synchronize_session=False)
            db.commit()
        for path in self.created_paths:
            try:
                Path(path).unlink()
            except OSError:
                pass

    def _person(self, key, vector, name=None):
        person_id = f'test-{self.suffix}-{key}'
        now = time.time()
        with SessionLocal() as db:
            db.add(PersonDB(id=person_id, name=name, created_at=now, last_seen=now))
            db.add(FaceVectorDB(id=uuid.uuid4().hex, person_id=person_id,
                                vector=json.dumps([float(v) for v in vector]),
                                created_at=now, camera_id='cam-a'))
            db.commit()
        self.person_ids.append(person_id)
        return person_id

    def test_reverse_search_returns_anonymous_review_faces(self):
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1.0
        anonymous_id = self._person('anonymous', vector, name=None)

        with patch('app.api.people.identity_service.embedding', return_value=vector):
            response = self.client.post(
                '/api/v1/persons/search',
                files={'image': ('query.jpg', _jpeg(120), 'image/jpeg')},
                data={'threshold': '0.40'})

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload['matched'])
        self.assertEqual(payload['best_match']['person_id'], anonymous_id)
        self.assertTrue(payload['best_match']['is_unknown'])
        self.assertEqual(payload['best_match']['display_name'], 'Unknown visitor')
        self.assertGreaterEqual(payload['unknown_matches'], 1)
        self.assertIn(anonymous_id, [item['person_id'] for item in payload['matches']])

    def test_photo_prefers_the_native_resolution_review_crop(self):
        person_id = self._person('photo', np.ones(512, dtype=np.float32) / np.sqrt(512))
        faces = _get_faces_dir()
        review = faces / 'review'
        aligned = faces / 'aligned'
        review.mkdir(parents=True, exist_ok=True)
        aligned.mkdir(parents=True, exist_ok=True)
        review_file = review / f'{person_id}.jpg'
        aligned_file = aligned / f'{person_id}.jpg'
        review_bytes = _jpeg(200)
        aligned_bytes = _jpeg(20)
        review_file.write_bytes(review_bytes)
        aligned_file.write_bytes(aligned_bytes)
        self.created_paths.extend([review_file, aligned_file])

        response = self.client.get(f'/api/v1/persons/{person_id}/photo')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, review_bytes)


class OccupancyAnalyticsTests(unittest.TestCase):
    def setUp(self):
        init_db()
        self.client = TestClient(app)
        response = self.client.post(
            '/api/v1/auth/login',
            data={'username': 'admin', 'password': os.environ['ADMIN_PASSWORD']})
        self.assertEqual(response.status_code, 200)
        self.suffix = uuid.uuid4().hex[:10]
        self.event_ids = []

    def tearDown(self):
        with SessionLocal() as db:
            db.query(EventDB).filter(EventDB.event_id.in_(self.event_ids)).delete(
                synchronize_session=False)
            db.commit()

    def _event(self, key, direction, camera_id):
        event_id = f'test-{self.suffix}-{key}'
        with SessionLocal() as db:
            db.add(EventDB(event_id=event_id, camera_id=camera_id,
                           object_type='person', class_name='person',
                           start_time=time.time(), direction=direction,
                           status='completed'))
            db.commit()
        self.event_ids.append(event_id)
        return event_id

    def test_muted_tripwire_crossing_does_not_raise_the_unread_badge(self):
        from app.api import server as server_mod
        baseline = self.client.get('/api/v1/events/unacknowledged/count').json()['count']
        now = time.time()
        rows = [
            (f'test-{self.suffix}-muted', '{"tripwire_alert_muted": true}'),
            (f'test-{self.suffix}-alert', '{"tripwire_alert_muted": false}'),
        ]
        with SessionLocal() as db:
            for event_id, attributes in rows:
                db.add(EventDB(event_id=event_id, camera_id='CAM03',
                               object_type='person', class_name='person',
                               start_time=now, direction='in', attributes=attributes,
                               acknowledged=False, status='completed'))
            db.commit()
        self.event_ids.extend(event_id for event_id, _ in rows)
        server_mod._unack_cache['ts'] = 0

        after = self.client.get('/api/v1/events/unacknowledged/count').json()['count']

        self.assertEqual(after, baseline + 1)

    def test_in_out_counts_exclude_intrusions_without_crossings(self):
        camera = CameraConfig(
            id=f'cam-{self.suffix}', name='Tripwire cam',
            rtsp_url='rtsp://example', tripwires=[TripwireConfig(id='tw', name='Door')])
        lobby = CameraConfig(id=f'lobby-{self.suffix}', name='Lobby', rtsp_url='rtsp://example')
        self._event('in', 'in', camera.id)
        self._event('out', 'out', camera.id)
        self._event('legacy', None, camera.id)
        self._event('lobby', None, lobby.id)

        with patch.object(settings, 'cameras', [camera, lobby]):
            response = self.client.get('/api/v1/analytics/occupancy')

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload['tripwire_cameras'], 1)
        by_camera = {row['camera_id']: row for row in payload['by_camera']}
        self.assertEqual(set(by_camera), {camera.id})
        self.assertEqual(by_camera[camera.id]['in'], 1)
        self.assertEqual(by_camera[camera.id]['out'], 1)
        self.assertEqual(by_camera[camera.id]['unclassified'], 0)
        self.assertEqual(by_camera[camera.id]['camera_name'], 'Tripwire cam')
        self.assertEqual(by_camera[camera.id]['current_occupancy'], 0)
        self.assertEqual(sum(h['in'] for h in by_camera[camera.id]['hourly_flow']), 1)
        self.assertEqual(sum(h['out'] for h in by_camera[camera.id]['hourly_flow']), 1)
        self.assertEqual(by_camera[camera.id]['peak_count'], 2)
        self.assertGreaterEqual(payload['today_in'], 1)
        self.assertGreaterEqual(payload['today_out'], 1)
        self.assertEqual(payload['unclassified_events'], 0)


if __name__ == '__main__':
    unittest.main()
