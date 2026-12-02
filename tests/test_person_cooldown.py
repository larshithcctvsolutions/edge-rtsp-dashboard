import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from collections import deque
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

from app.core.config import settings
from app.events.engine import EventEngine
from app.ai.reid import reid_deduplicator, extract_appearance_features
from app.notify.policy import NotificationPolicy
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.events.incidents import link_person_incident
from app.storage.database import Base, EventDB, IncidentSightingDB


class IncidentGroupingTests(unittest.TestCase):
    def test_incident_links_overlapping_tracks_and_anchors_identity_window(self):
        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            def store(event_id, camera, start, end, count=1, **identity):
                event = EventDB(event_id=event_id, camera_id=camera, start_time=start,
                                end_time=end, object_type="person", status="COMPLETED",
                                person_count=count, **identity)
                db.add(event)
                link_person_incident(db, event)
                db.flush()
                return db.get(IncidentSightingDB, event_id)

            known = dict(subject_id="known-1", identity_status="known", identity_method="face")
            first = store("first", "CAM07", 100, 110, **known)
            companion = store("companion", "CAM07", 108, 115, count=2)
            later = store("later", "CAM08", 999, 999, **known)
            expired = store("expired", "CAM08", 1000, 1000, **known)
            weak = dict(subject_id="anonymous", identity_status="unknown", identity_confidence=0.47)
            weak_first = store("weak-first", "CAM07", 200, 200, **weak)
            weak_second = store("weak-second", "CAM08", 205, 205, **weak)

            self.assertEqual(first.incident_id, "first")
            self.assertEqual(companion.incident_id, "first")
            self.assertEqual(later.incident_id, "first")
            self.assertIsNone(companion.person_key)
            self.assertEqual(expired.incident_id, "expired")
            self.assertNotEqual(weak_first.incident_id, weak_second.incident_id)

            anonymous = dict(subject_id="visitor", identity_status="unknown", identity_method="face")
            follow = store("visitor-follow", "CAM08", 1500, 1500, identity_confidence=0.75, **anonymous)
            seed = store("visitor-seed", "CAM07", 1400, 1400,
                         attributes='{"anonymous_seed_subject":"visitor"}', **anonymous)
            unclear = store("visitor-unclear", "CAM09", 1510, 1510, identity_confidence=0.45, **anonymous)
            outside = store("visitor-next-window", "CAM09", 2300, 2300, identity_confidence=0.75, **anonymous)

            self.assertEqual(follow.incident_id, "visitor-seed")
            self.assertEqual(seed.incident_id, "visitor-seed")
            self.assertEqual(follow.person_window_start, 1400)
            self.assertEqual(unclear.incident_id, "visitor-unclear")
            self.assertEqual(outside.incident_id, "visitor-next-window")

            local = store("local-first", "CAM07", 3000, 3005)
            repeat = store("local-repeat", "CAM07", 3200, 3205,
                           attributes='{"same_camera_continuation":"local-first"}')
            separate = store("local-other-camera", "CAM08", 3200, 3205,
                             attributes='{"same_camera_continuation":"local-first"}')
            expired_local = store("local-expired", "CAM07", 3900, 3905,
                                  attributes='{"same_camera_continuation":"local-first"}')
            self.assertEqual(repeat.incident_id, "local-first")
            suppressed = store("suppressed", "CAM07", 3250, 3255,
                               attributes='{"related_event_id":"local-first"}')
            self.assertEqual(suppressed.incident_id, "local-first")
            self.assertEqual(local.incident_id, "local-first")
            self.assertEqual(repeat.person_key, "camera:local-first")
            self.assertEqual(local.person_key, "camera:local-first")
            self.assertEqual(separate.incident_id, "local-other-camera")
            self.assertEqual(expired_local.incident_id, "local-expired")

    def test_same_camera_continuation_requires_clear_inactive_candidate(self):
        from app.ai import reid

        history = reid.ReIDDeduplicator()
        feat = {"neural_vector": [1]}
        with patch.object(reid, "compute_appearance_similarity", side_effect=lambda current, old: old["score"]):
            for event_id, camera, score in (("first", "CAM07", .95), ("other", "CAM07", .90),
                                            ("cross", "CAM08", .99)):
                passage = {"root": event_id, "start": 100, "verified_subject": None}
                history.register_alert(event_id, camera, {**feat, "score": score},
                                       timestamp=105, passage=passage)
            self.assertIsNone(history.same_camera_continuation("CAM07", feat, 200, 200, set(), None))
            self.assertEqual(history.same_camera_continuation("CAM07", feat, 200, 200, {"other"}, None)["root"], "first")
            self.assertIsNone(history.same_camera_continuation("CAM07", feat, 1000, 1000, {"other"}, None))

    def test_snapshot_identity_resolution_links_existing_sighting(self):
        from app.ai import event_scan

        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        with patch.object(event_scan, "SessionLocal", side_effect=lambda: Session(engine)):
            with Session(engine) as db:
                first = EventDB(event_id="first", camera_id="CAM07", start_time=100,
                                object_type="person", status="COMPLETED")
                repeat = EventDB(event_id="repeat", camera_id="CAM08", start_time=120,
                                 object_type="person", status="COMPLETED")
                db.add_all([first, repeat])
                link_person_incident(db, first)
                link_person_incident(db, repeat)
                db.commit()

            match = dict(subject_id="known-1", person_name="Example", identity_status="known",
                         identity_method="face", identity_confidence=0.8)
            event_scan.EventFaceScanner._apply_match("repeat", match, 125)
            event_scan.EventFaceScanner._apply_match("first", match, 130)
            with Session(engine) as db:
                self.assertEqual(db.get(IncidentSightingDB, "repeat").incident_id, "first")
                self.assertEqual(db.get(IncidentSightingDB, "repeat").person_window_start, 100)


class PersonCooldownTests(unittest.TestCase):
    def setUp(self):
        self.engine = EventEngine()
        settings.events.confirmation_frames = 1
        self.engine.confirmation_frames = 1
        settings.events.person_cooldown_seconds = 900
        settings.events.same_camera_cooldown_seconds = 900
        settings.events.anonymous_cooldown_seconds = 900
        settings.events.cross_camera_deduplication = True
        settings.events.site_wide_person_cooldown = True
        reid_deduplicator.clear()

    def test_solitary_person_on_same_camera_cooldown_15m(self):
        """A single person seen on camera CAM01 must trigger only 1 alert in 15 minutes."""
        cam_id = "CAM01"
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. First sighting: confirms and emits an alert
        obj_1 = {
            1: {
                "class_name": "person", "subject_id": "test-cooldown-person", "identity_status": "known",
                "confidence": 0.9,
                "first_seen": 1000.0,
                "last_seen": 1000.0,
                "disappeared": 0,
                "centroid": (200, 300),
                "bbox": [150, 200, 100, 200],
                "max_displacement": 15.0,
            }
        }
        emitted_1 = self.engine.process_tracked_objects(cam_id, obj_1, dummy_frame)
        confirmed_1 = [e for e in emitted_1 if e.get("state") == "CONFIRMED"]
        self.assertEqual(len(confirmed_1), 1, "First person sighting must emit CONFIRMED alert")

        # Simulate tracker losing track and deregistering
        self.engine.process_tracked_objects(cam_id, {}, dummy_frame)

        # 2. Second sighting: 45 seconds later, person moved to another part of the room
        # Centroid is (600, 300) (400px away), new object ID 2
        obj_2 = {
            2: {
                "class_name": "person", "subject_id": "test-cooldown-person", "identity_status": "known",
                "confidence": 0.9,
                "first_seen": 1045.0,
                "last_seen": 1045.0,
                "disappeared": 0,
                "centroid": (600, 300),
                "bbox": [550, 200, 100, 200],
                "max_displacement": 20.0,
            }
        }
        emitted_2 = self.engine.process_tracked_objects(cam_id, obj_2, dummy_frame)
        confirmed_2 = [e for e in emitted_2 if e.get("state") == "CONFIRMED"]
        self.assertEqual(len(confirmed_2), 1)
        self.assertFalse(confirmed_2[0]["notify"])

        # 3. Third sighting: 2.5 minutes later (150s), new track ID 3
        obj_3 = {
            3: {
                "class_name": "person", "subject_id": "test-cooldown-person", "identity_status": "known",
                "confidence": 0.88,
                "first_seen": 1150.0,
                "last_seen": 1150.0,
                "disappeared": 0,
                "centroid": (400, 350),
                "bbox": [350, 250, 100, 200],
                "max_displacement": 12.0,
            }
        }
        emitted_3 = self.engine.process_tracked_objects(cam_id, obj_3, dummy_frame)
        confirmed_3 = [e for e in emitted_3 if e.get("state") == "CONFIRMED"]
        self.assertEqual(len(confirmed_3), 1)
        self.assertFalse(confirmed_3[0]["notify"])

    def test_reid_same_camera_deduplication(self):
        """ReID deduplicator must suppress repeated person detections on the same camera for same_cam_cooldown."""
        cam_id = "CAM04"
        feat = {
            "vector": np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
            "upper_color": "blue",
            "lower_color": "black",
            "aspect_ratio": 2.0,
            "crop_area": 20000,
        }
        now = time.time()
        reid_deduplicator.register_alert("EVT-101", cam_id, feat, timestamp=now)

        # 1 minute later, check duplicate on the same camera
        is_dup, match_id, reason = reid_deduplicator.check_duplicate(
            camera_id=cam_id,
            feat=feat,
            now=now + 60.0,
            same_cam_cooldown=900.0,
            sim_threshold=0.60
        )
        self.assertTrue(is_dup, "ReID must deduplicate same person on same camera within 900s")
        self.assertEqual(match_id, "EVT-101")

    def test_notification_policy_unknown_person_cooldown(self):
        """Notification policy must drop unknown person alerts within the 15m cooldown window."""
        policy = NotificationPolicy()
        now = time.time()
        data_1 = {
            "event_id": "EVT-NOTIF-1",
            "camera_id": "CAM04",
            "object_type": "person",
            "identity_status": "unknown",
            "state": "CONFIRMED",
            "start_time": now - 5.0,
            "notify": True,
        }
        decision_1 = policy.submit(data_1, now=now)
        self.assertEqual(decision_1.action, "send", "First alert should send")

        # 2 minutes later, second alert on same camera
        data_2 = {
            "event_id": "EVT-NOTIF-2",
            "camera_id": "CAM04",
            "object_type": "person",
            "identity_status": "unknown",
            "state": "CONFIRMED",
            "start_time": now + 120.0,
            "notify": True,
        }
        decision_2 = policy.submit(data_2, now=now + 125.0)
        self.assertEqual(decision_2.action, "drop", "Second alert within 15m must be dropped")
        self.assertIn(decision_2.reason, ("unknown_cooldown", "person_cooldown"))


if __name__ == '__main__':
    unittest.main()
