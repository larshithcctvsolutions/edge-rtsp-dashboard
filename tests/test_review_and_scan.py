import json
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
runtime_dir = Path(__file__).resolve().parents[1] / 'runtime'
runtime_dir.mkdir(exist_ok=True)
if 'DATA_DIR' not in os.environ:
    os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir)
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

import cv2
import numpy as np
from fastapi import HTTPException
from sqlalchemy import inspect, text

from app.ai.event_scan import EventFaceScanner
from app.ai.identity import identity_service
from app.ai.person_crop import padded_bbox, padded_person_crop
from app.api.people import (ClusterNameRequest, list_unknown_clusters,
                            name_unknown_cluster)
from app.core.config import settings
from app.storage.database import (AppearanceProfileDB, EventDB, FaceVectorDB,
                                  PersonCooldownDB, PersonDB, SessionLocal,
                                  engine, init_db)


class ReviewAndScanTests(unittest.TestCase):
    def setUp(self):
        init_db()
        self.suffix = uuid.uuid4().hex[:10]
        self.created_people = []
        self.created_events = []
        self.created_paths = []

    def tearDown(self):
        with SessionLocal() as db:
            for chunk in range(0, len(self.created_people), 500):
                ids = self.created_people[chunk:chunk + 500]
                db.query(FaceVectorDB).filter(FaceVectorDB.person_id.in_(ids)).delete(synchronize_session=False)
                db.query(AppearanceProfileDB).filter(AppearanceProfileDB.person_id.in_(ids)).delete(synchronize_session=False)
                db.query(PersonCooldownDB).filter(PersonCooldownDB.subject_id.in_(ids)).delete(synchronize_session=False)
                db.query(PersonDB).filter(PersonDB.id.in_(ids)).delete(synchronize_session=False)
            if self.created_events:
                db.query(EventDB).filter(EventDB.event_id.in_(self.created_events)).delete(synchronize_session=False)
            db.commit()
        for path in self.created_paths:
            try:
                Path(path).unlink()
            except OSError:
                pass

    def _person(self, key, vector, last_seen=None):
        person_id = f'test-{self.suffix}-{key}'
        now = time.time() if last_seen is None else last_seen
        with SessionLocal() as db:
            db.add(PersonDB(id=person_id, name=None, created_at=now, last_seen=now))
            db.add(FaceVectorDB(id=uuid.uuid4().hex, person_id=person_id,
                                vector=json.dumps(list(vector)), created_at=now,
                                camera_id='cam-a'))
            db.commit()
        self.created_people.append(person_id)
        return person_id

    def _event(self, key, subject_id, snapshot_path='clips/test.jpg', start_time=None,
               bbox=None):
        event_id = f'test-{self.suffix}-{key}'
        with SessionLocal() as db:
            db.add(EventDB(event_id=event_id, camera_id='cam-a', object_type='person',
                           class_name='person', subject_id=subject_id,
                           start_time=time.time() if start_time is None else start_time,
                           snapshot_path=snapshot_path,
                           bbox=json.dumps(bbox or [20, 20, 80, 160]),
                           status='completed'))
            db.commit()
        self.created_events.append(event_id)
        return event_id

    def test_padded_bbox_keeps_head_room_and_clamps_to_frame(self):
        bbox = padded_bbox([50, 60, 100, 200], (480, 640, 3))
        x, y, w, h = bbox
        self.assertLess(y, 60)
        self.assertGreaterEqual(y, 0)
        self.assertGreaterEqual(x, 0)
        self.assertLessEqual(x + w, 640)
        self.assertLessEqual(y + h, 480)
        # The head region above the original box must be included.
        self.assertGreaterEqual(60 - y, 60)
        self.assertIsNone(padded_bbox([0, 0, 0, 0], (480, 640, 3)))
        image = np.full((480, 640, 3), 90, np.uint8)
        crop = padded_person_crop(image, [300, 100, 100, 200])
        self.assertIsNotNone(crop)
        self.assertGreaterEqual(crop.shape[0], 200 + int(200 * 0.38) - 1)

    def test_aligned_face_replaces_a_padded_crop_fallback(self):
        from app.ai.identity import IdentityService
        service = IdentityService()
        person_id = f'test-{self.suffix}-thumb'
        crops = service._faces_dir() / 'crops'
        crops.mkdir(parents=True, exist_ok=True)
        fallback = crops / f'{person_id}.jpg'
        cv2.imwrite(str(fallback), np.full((80, 40, 3), 70, np.uint8))

        saved = service._save_aligned_face(person_id, np.full((112, 112, 3), 200, np.uint8))

        self.assertIsNotNone(saved)
        self.assertTrue(Path(saved).is_file())
        self.assertFalse(fallback.exists())
        Path(saved).unlink()

    def test_cluster_payload_includes_each_member_face_body_and_event(self):
        first = self._person('a', [1.0, 0.0])
        second = self._person('b', [0.99, 0.01])
        event_a = self._event('a', first, snapshot_path=f'test-{self.suffix}-a.jpg')
        self._event('b', second, snapshot_path=f'test-{self.suffix}-b.jpg')
        with SessionLocal() as db:
            db.add(AppearanceProfileDB(
                id=uuid.uuid4().hex, person_id=second,
                vector=json.dumps([0.0] * 408), upper_color='red',
                lower_color='blue', aspect_ratio=2.5, created_at=time.time()))
            db.commit()

        response = list_unknown_clusters(threshold=0.45, min_sightings=1, days=7, limit=200)
        cluster = next((entry for entry in response['clusters']
                        if first in entry['subject_ids']), None)
        self.assertIsNotNone(cluster)
        members = {member['person_id']: member for member in cluster['members']}
        self.assertIn(first, members)
        self.assertIn(second, members)
        self.assertEqual(members[first]['event_count'], 1)
        self.assertEqual(members[first]['latest_event_id'], event_a)
        self.assertTrue(members[first]['latest_snapshot_url'].endswith(f'test-{self.suffix}-a.jpg'))
        self.assertEqual(members[second]['body_profile_count'], 1)
        self.assertFalse(cluster['members_truncated'])
        self.assertGreaterEqual(cluster['body_profile_count'], 1)

    def test_cluster_review_survives_a_corrupt_stored_vector(self):
        """One unreadable vector row must not break the whole review page."""
        valid = self._person('ok-vector', [1.0, 0.0])
        broken = self._person('bad-vector', [0.0, 1.0])
        self._event('ok', valid)
        self._event('bad', broken)
        with SessionLocal() as db:
            db.query(FaceVectorDB).filter_by(person_id=broken).update(
                {'vector': 'not-json'}, synchronize_session=False)
            db.commit()

        response = list_unknown_clusters(threshold=0.45, min_sightings=1, days=7, limit=200)
        reviewed = [pid for cluster in response['clusters'] for pid in cluster['subject_ids']]
        self.assertIn(valid, reviewed)
        self.assertNotIn(broken, reviewed)

    def test_naming_selected_subset_leaves_unselected_faces_in_review(self):
        target = self._person('target', [1.0, 0.0])
        merged = self._person('merged', [0.98, 0.02])
        untouched = self._person('untouched', [0.0, 1.0])
        target_event = self._event('te', target)
        merged_event = self._event('me', merged)
        untouched_event = self._event('ue', untouched)
        with SessionLocal() as db:
            db.add(AppearanceProfileDB(
                id=uuid.uuid4().hex, person_id=merged,
                vector=json.dumps([0.0] * 408), upper_color='green',
                lower_color='black', aspect_ratio=2.2, created_at=time.time()))
            db.commit()

        result = name_unknown_cluster(
            ClusterNameRequest(person_id=target, name='Selected Visitor',
                               subject_ids=[target, merged]), None)

        self.assertEqual(result['merged'], 2)
        with SessionLocal() as db:
            self.assertEqual(db.get(PersonDB, target).name, 'Selected Visitor')
            self.assertIsNone(db.get(PersonDB, merged))
            kept = db.get(PersonDB, untouched)
            self.assertIsNotNone(kept)
            self.assertIsNone(kept.name)
            self.assertEqual(db.get(EventDB, target_event).subject_id, target)
            self.assertEqual(db.get(EventDB, merged_event).subject_id, target)
            self.assertEqual(db.get(EventDB, merged_event).person_name, 'Selected Visitor')
            self.assertEqual(db.get(EventDB, untouched_event).subject_id, untouched)
            self.assertIsNone(db.get(EventDB, untouched_event).person_name)
            self.assertEqual(
                db.query(AppearanceProfileDB).filter_by(person_id=target).count(), 1)

    def test_naming_rejects_a_target_outside_the_selection(self):
        target = self._person('target2', [1.0, 0.0])
        other = self._person('other2', [0.9, 0.1])
        with self.assertRaises(HTTPException) as raised:
            name_unknown_cluster(
                ClusterNameRequest(person_id=target, name='Nope',
                                   subject_ids=[other]), None)
        self.assertEqual(raised.exception.status_code, 422)

    def test_event_scan_links_face_from_saved_snapshot(self):
        media_dir = Path(settings.storage.snapshot_directory)
        media_dir.mkdir(parents=True, exist_ok=True)
        filename = f'scan-{self.suffix}.jpg'
        snapshot = media_dir / filename
        cv2.imwrite(str(snapshot), np.full((240, 320, 3), 127, np.uint8))
        self.created_paths.append(snapshot)
        event_id = self._event('scan', None, snapshot_path=filename,
                               start_time=time.time() - 0.5)

        match = {'subject_id': 'known-test', 'person_name': 'Known Test',
                 'identity_status': 'known', 'identity_confidence': 0.91,
                 'identity_method': 'face', 'is_new': False}
        scanner = EventFaceScanner()
        with patch.object(identity_service, 'status', return_value={'available': True}), \
             patch.object(identity_service, 'embedding_with_face_box',
                          return_value=(np.array([1.0, 0.0], np.float32),
                                        np.zeros((112, 112, 3), np.uint8),
                                        [10.0, 10.0, 60.0, 60.0])), \
             patch.object(identity_service, 'match_event_face', return_value=match):
            result = scanner.scan(limit=500, days=7, min_age_seconds=0)

        self.assertGreaterEqual(result['scanned'], 1)
        with SessionLocal() as db:
            event = db.get(EventDB, event_id)
            self.assertIsNotNone(event.identity_scan_at)
            self.assertEqual(event.subject_id, 'known-test')
            self.assertEqual(event.person_name, 'Known Test')
            self.assertEqual(event.identity_status, 'known')

    def test_event_scan_skips_people_too_far_for_a_readable_face(self):
        event_id = self._event('tiny', None, snapshot_path='missing.jpg',
                               start_time=time.time() - 0.5,
                               bbox=[20, 20, 40, 90])
        scanner = EventFaceScanner()
        with patch.object(identity_service, 'status', return_value={'available': True}), \
             patch.object(identity_service, 'embedding_with_face') as embed:
            result = scanner.scan(limit=500, days=7, min_age_seconds=0)

        embed.assert_not_called()
        self.assertGreaterEqual(result['skipped_small'], 1)
        self.assertEqual(result['errors'], 0)
        with SessionLocal() as db:
            self.assertIsNotNone(db.get(EventDB, event_id).identity_scan_at)

    def test_event_scan_retries_an_edge_clipped_head_with_extra_margin(self):
        media_dir = Path(settings.storage.snapshot_directory)
        media_dir.mkdir(parents=True, exist_ok=True)
        filename = f'edge-{self.suffix}.jpg'
        snapshot = media_dir / filename
        cv2.imwrite(str(snapshot), np.full((240, 320, 3), 127, np.uint8))
        self.created_paths.append(snapshot)
        bbox = [20, 20, 80, 160]
        event_id = self._event('edge', None, snapshot_path=filename,
                               start_time=time.time() - 0.5, bbox=bbox)
        match = {'subject_id': 'edge-known', 'person_name': 'Edge Known',
                 'identity_status': 'known', 'identity_confidence': 0.88,
                 'identity_method': 'face', 'is_new': False}
        vector = np.array([1.0, 0.0], np.float32)
        face = np.zeros((112, 112, 3), np.uint8)

        calls = {'count': 0}

        def standard_crop_fails(*_args, **_kwargs):
            calls['count'] += 1
            if calls['count'] == 1:
                raise ValueError('Face is too small to identify reliably')
            return vector, face, [10.0, 10.0, 60.0, 60.0]

        scanner = EventFaceScanner()
        with patch.object(identity_service, 'status', return_value={'available': True}), \
             patch.object(identity_service, 'embedding_with_face_box',
                          side_effect=standard_crop_fails), \
             patch.object(identity_service, 'match_event_face', return_value=match):
            result = scanner.scan(limit=500, days=7, min_age_seconds=0)

        self.assertGreaterEqual(result['retried_wide'], 1)
        self.assertGreaterEqual(result['faces'], 1)
        with SessionLocal() as db:
            event = db.get(EventDB, event_id)
            self.assertIsNotNone(event.identity_scan_at)
            self.assertEqual(event.subject_id, 'edge-known')

    def test_review_excludes_anonymous_ids_without_a_face_or_event(self):
        phantom = self._person('phantom', [0.0, 1.0])
        backed = self._person('backed', [1.0, 0.0])
        self._event('backed-event', backed, snapshot_path=f'backed-{self.suffix}.jpg')

        response = list_unknown_clusters(threshold=0.45, min_sightings=1, days=7,
                                         limit=200)
        subjects = {person_id for cluster in response['clusters']
                    for person_id in cluster['subject_ids']}
        self.assertIn(backed, subjects)
        self.assertNotIn(phantom, subjects)

    def test_face_alignment_uses_native_resolution_pixels(self):
        from app.ai.identity import IdentityService

        class Detector:
            def setInputSize(self, size):
                self.input_size = size

            def detect(self, image):
                face = np.zeros((1, 15), np.float32)
                face[0, :4] = [16, 32, 32, 48]
                face[0, 14] = 0.9
                return None, face

        class Recognizer:
            def alignCrop(self, image, face):
                self.image_shape = image.shape
                self.face = np.array(face, copy=True)
                rng = np.random.default_rng(4)
                return rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)

            def feature(self, aligned):
                return np.ones((1, 512), np.float32)

        service = IdentityService()
        detector, recognizer = Detector(), Recognizer()
        service.detector, service.recognizer = detector, recognizer
        image = np.full((1000, 2000, 3), 120, np.uint8)

        vector, aligned, box = service.embedding_with_face_box(image)

        scale = 640 / 2000
        expected = [16 / scale, 32 / scale, 32 / scale, 48 / scale]
        self.assertEqual(detector.input_size, (640, 320))
        self.assertEqual(recognizer.image_shape, image.shape)
        np.testing.assert_allclose(recognizer.face[:4], expected, rtol=1e-5)
        np.testing.assert_allclose(box, expected, rtol=1e-5)
        self.assertEqual(aligned.shape, (112, 112, 3))
        self.assertEqual(vector.shape, (512,))

    def test_refresh_removes_stale_unlinked_anonymous_ids(self):
        stale = self._person('stale-phantom', [0.0, 1.0],
                             last_seen=time.time() - 25 * 3600)
        fresh = self._person('fresh-phantom', [1.0, 0.0])
        identity_service._loaded_at = 0
        identity_service._pruned_at = 0
        # Fresh-boot monotonic clock is small; 0 is the "never pruned" sentinel
        # and must not be treated as a real timestamp.
        with SessionLocal() as db:
            with patch('app.ai.identity.time.monotonic', return_value=100.0):
                identity_service._refresh(db)
        with SessionLocal() as db:
            self.assertIsNone(db.get(PersonDB, stale))
            self.assertIsNotNone(db.get(PersonDB, fresh))

    def test_migration_five_is_applied_and_repeatable(self):
        init_db()
        init_db()
        columns = {column['name'] for column in inspect(engine).get_columns('events')}
        self.assertIn('identity_scan_at', columns)
        vector_columns = {column['name'] for column in inspect(engine).get_columns('face_vectors')}
        self.assertIn('event_id', vector_columns)
        self.assertIn('photo_path', vector_columns)
        with SessionLocal() as db:
            applied = {row[0] for row in db.execute(
                text('SELECT version FROM schema_migrations')).all()}
        self.assertIn(5, applied)


if __name__ == '__main__':
    unittest.main()
