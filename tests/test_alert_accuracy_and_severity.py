import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ['JWT_SECRET'] = 'test-secret-' * 4
os.environ['ADMIN_PASSWORD'] = 'test-password-12345'
(Path(__file__).resolve().parents[1] / 'runtime').mkdir(exist_ok=True)
os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=Path(__file__).resolve().parents[1] / 'runtime')
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

from fastapi.testclient import TestClient

from app.api.server import app
from app.events.engine import compute_event_severity, EventEngine, EventState
from app.ai.filter import DetectionFilter
from app.events.snooze import AlertSnoozeManager, alert_snooze_manager
from app.notify.policy import NotificationPolicy, Decision
from app.storage.database import SessionLocal, EventDB, AlertSnoozeDB, init_db
from app.ai.tamper import camera_tamper_detector
from app.events.deterrence import edge_deterrence
from app.tracking.tracker import CentroidTracker
from app.ai.baggage import associate_baggage_with_persons, BaggageTransitionTracker
import numpy as np


class TestAlertAccuracyAndSeverity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        cls.client = TestClient(app)

    def login(self):
        resp = self.client.post('/api/v1/auth/login', data={'username': 'admin', 'password': os.environ['ADMIN_PASSWORD']})
        self.assertEqual(resp.status_code, 200)

    def setUp(self):
        self.client.cookies.clear()
        alert_snooze_manager.cancel_snooze()

    def tearDown(self):
        alert_snooze_manager.cancel_snooze()

    def test_compute_event_severity(self):
        # 1. Critical Threats
        self.assertEqual(compute_event_severity({"class_name": "gun"}), "critical")
        self.assertEqual(compute_event_severity({"class_name": "fire"}), "critical")
        self.assertEqual(compute_event_severity({"class_name": "falldown"}), "critical")
        self.assertEqual(compute_event_severity({"class_name": "cameratemper"}), "critical")
        self.assertEqual(compute_event_severity({"class_name": "person", "watchlist": True}), "critical")

        # 2. High Priority Hazards & Violations
        self.assertEqual(compute_event_severity({"class_name": "smoke"}), "high")
        self.assertEqual(compute_event_severity({"class_name": "crowd"}), "high")
        self.assertEqual(compute_event_severity({"object_type": "crowd"}), "high")
        self.assertEqual(compute_event_severity({"class_name": "person", "is_loitering": True}), "high")
        self.assertEqual(compute_event_severity({"class_name": "person", "attributes": {"is_loitering": True}}), "high")

        # 3. Medium Priority Detections
        self.assertEqual(compute_event_severity({"class_name": "person", "object_type": "person", "zone_id": "zone_1"}), "medium")
        self.assertEqual(compute_event_severity({"class_name": "car", "object_type": "vehicle"}), "medium")
        self.assertEqual(compute_event_severity({"class_name": "person", "object_type": "person"}), "medium")

        # 4. Info (Verified Known Person)
        self.assertEqual(compute_event_severity({"class_name": "person", "identity_status": "known", "person_name": "Alice"}), "info")
        self.assertEqual(compute_event_severity({"class_name": "person", "identity_status": "face+body", "person_name": "Bob"}), "info")

        # 5. Low Priority (Animals)
        self.assertEqual(compute_event_severity({"class_name": "dog", "object_type": "animal"}), "low")
        self.assertEqual(compute_event_severity({"class_name": "cat", "object_type": "animal"}), "low")

    def test_false_alarm_detection_filter_guards(self):
        det_filter = DetectionFilter()
        frame_shape = (720, 1280)

        # Normal valid person detection
        valid_det = {
            "model_id": "person_vehicle",
            "class_name": "person",
            "confidence": 0.65,
            "bbox": [200, 150, 80, 220]
        }
        res = det_filter.filter_detections([valid_det], camera_id=None, frame_shape=frame_shape)
        self.assertEqual(len(res), 1)

        # 1. Microscopic noise detection (< 12px or < 200 sq px)
        micro_det = {
            "model_id": "person_vehicle",
            "class_name": "person",
            "confidence": 0.85,
            "bbox": [200, 150, 8, 10]  # area = 80 sq px
        }
        res_micro = det_filter.filter_detections([micro_det], camera_id=None, frame_shape=frame_shape)
        self.assertEqual(len(res_micro), 0, "Microscopic sensor noise should be rejected")

        # 2. Extreme full-screen frame occlusion (> 96% of frame)
        full_det = {
            "model_id": "person_vehicle",
            "class_name": "person",
            "confidence": 0.70,
            "bbox": [0, 0, 1270, 715]
        }
        res_full = det_filter.filter_detections([full_det], camera_id=None, frame_shape=frame_shape)
        self.assertEqual(len(res_full), 0, "Extreme screen-filling blackout/glare should be rejected")

        # 3. Physically impossible human aspect ratio (width > 3x height)
        flat_det = {
            "model_id": "person_vehicle",
            "class_name": "person",
            "confidence": 0.60,
            "bbox": [100, 200, 240, 40]  # 6x wider than tall
        }
        res_flat = det_filter.filter_detections([flat_det], camera_id=None, frame_shape=frame_shape)
        self.assertEqual(len(res_flat), 0, "Horizontal flat artifact labeled person should be rejected")

        # 4. Tiny perimeter border fragment (< 28px tall touching border)
        border_tiny = {
            "model_id": "person_vehicle",
            "class_name": "person",
            "confidence": 0.50,
            "bbox": [1, 50, 15, 20]  # x=1 touching border, height=20
        }
        res_border = det_filter.filter_detections([border_tiny], camera_id=None, frame_shape=frame_shape)
        self.assertEqual(len(res_border), 0, "Tiny border fragment should be rejected")

    def test_alert_snooze_manager(self):
        mgr = AlertSnoozeManager()
        # Clean start
        mgr.cancel_snooze("cam1")
        mgr.cancel_snooze()

        # Check not snoozed initially
        is_snz, _ = mgr.is_snoozed("cam1")
        self.assertFalse(is_snz)

        # Snooze cam1 for 10 minutes
        entry = mgr.snooze("cam1", duration_minutes=10, reason="Cleaning lens", created_by="admin")
        self.assertEqual(entry["camera_id"], "cam1")
        self.assertGreater(entry["remaining_seconds"], 500)

        # Now cam1 is snoozed, but cam2 is not
        is_snz_1, info1 = mgr.is_snoozed("cam1")
        self.assertTrue(is_snz_1)
        self.assertEqual(info1["reason"], "Cleaning lens")

        is_snz_2, _ = mgr.is_snoozed("cam2")
        self.assertFalse(is_snz_2)

        # Global snooze snoozes everything
        mgr.snooze(camera_id=None, duration_minutes=15, reason="Power test", created_by="admin")
        is_snz_2_now, info_glob = mgr.is_snoozed("cam2")
        self.assertTrue(is_snz_2_now)
        self.assertEqual(info_glob["reason"], "Power test")

        # Cancel global snooze
        mgr.cancel_snooze()
        is_snz_2_after, _ = mgr.is_snoozed("cam2")
        self.assertFalse(is_snz_2_after)

        # Cam1 remains snoozed because it has its own camera-level snooze
        is_snz_1_after, _ = mgr.is_snoozed("cam1")
        self.assertTrue(is_snz_1_after)

        # Cancel cam1 snooze
        mgr.cancel_snooze("cam1")
        is_snz_1_final, _ = mgr.is_snoozed("cam1")
        self.assertFalse(is_snz_1_final)

    def test_notification_policy_drops_snoozed_alerts(self):
        policy = NotificationPolicy()
        alert_snooze_manager.cancel_snooze("CAM-TEST")

        event_data = {
            "event_id": "EVT-TEST-SNOOZE",
            "camera_id": "CAM-TEST",
            "state": "CONFIRMED",
            "class_name": "person",
            "object_type": "person",
            "start_time": time.time(),
            "notify": True,
            "watchlist": False,
        }

        # Without snooze, evaluation proceeds
        alert_snooze_manager.snooze("CAM-TEST", duration_minutes=15, reason="Maintenance")
        decision = policy.submit(event_data, camera_name="Front Gate")
        self.assertEqual(decision.action, "drop")
        self.assertIn("snoozed", decision.reason)

        alert_snooze_manager.cancel_snooze("CAM-TEST")

    def test_api_snooze_and_accuracy_endpoints(self):
        self.login()
        # 1. GET /api/v1/alerts/snooze
        res = self.client.get("/api/v1/alerts/snooze")
        self.assertEqual(res.status_code, 200)
        self.assertIn("snoozes", res.json())

        # 2. POST /api/v1/alerts/snooze (requires admin or test mock)
        with patch("app.api.server.get_current_user", return_value="admin"):
            post_res = self.client.post("/api/v1/alerts/snooze", json={
                "camera_id": "cam_gate",
                "duration_minutes": 25,
                "reason": "Gardening"
            })
            self.assertEqual(post_res.status_code, 200)
            data = post_res.json()
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["snooze"]["camera_id"], "cam_gate")
            self.assertEqual(data["snooze"]["reason"], "Gardening")

            # Check GET reflects the new snooze
            get_res = self.client.get("/api/v1/alerts/snooze")
            snoozes = get_res.json().get("snoozes", [])
            self.assertTrue(any(s["camera_id"] == "cam_gate" for s in snoozes))

            # 3. DELETE /api/v1/alerts/snooze/cam_gate
            del_res = self.client.delete("/api/v1/alerts/snooze/cam_gate")
            self.assertEqual(del_res.status_code, 200)
            self.assertTrue(del_res.json()["cancelled"])

        # 4. GET /api/v1/analytics/alert-accuracy
        acc_res = self.client.get("/api/v1/analytics/alert-accuracy?period=7d")
        self.assertEqual(acc_res.status_code, 200)
        acc_data = acc_res.json()
        self.assertIn("total_events", acc_data)
        self.assertIn("severity_distribution", acc_data)
        self.assertIn("accuracy_score_percent", acc_data)

    def test_tamper_detection_diagnostics(self):
        self.login()
        camera_tamper_detector.reset("cam_diag_test")

        # 1. Normal scene (random colored texture)
        normal_frame = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
        diag_normal = camera_tamper_detector.analyze_frame("cam_diag_test", normal_frame, now=100.0)
        self.assertFalse(diag_normal["tampered"])
        self.assertIn(diag_normal["ambient_mode"], ("day", "dusk"))

        # 2. Covered lens (all black / zero luminance variance)
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # First frame starts tamper counter
        d1 = camera_tamper_detector.analyze_frame("cam_diag_test", black_frame, now=102.0)
        self.assertFalse(d1["tampered"])  # Not yet confirmed (persistence < 4s)

        # After persistence_seconds (4.5s later), should confirm
        d2 = camera_tamper_detector.analyze_frame("cam_diag_test", black_frame, now=107.0)
        self.assertTrue(d2["tampered"])
        self.assertEqual(d2["tamper_type"], "lens_covered")

        # Diagnostics API endpoint test
        diag_res = self.client.get("/api/v1/cameras/cam_diag_test/diagnostics")
        self.assertEqual(diag_res.status_code, 200)
        dd = diag_res.json()
        self.assertEqual(dd["camera_id"], "cam_diag_test")
        self.assertIn("ambient_mode", dd)
        self.assertIn("laplacian_var", dd)

    def test_event_resolution_lifecycle(self):
        self.login()
        test_eid = f"EVT-RESOLVE-{int(time.time()*1000)}"
        with SessionLocal() as db:
            db.add(EventDB(
                event_id=test_eid,
                camera_id="camera_1",
                class_name="person",
                object_type="person",
                start_time=time.time(),
                end_time=time.time(),
                confidence=0.92,
                status="unacknowledged",
                resolution_status="unreviewed"
            ))
            db.commit()

        with patch("app.api.server.get_current_user", return_value="lead_operator"):
            # 1. Resolve as true positive
            res = self.client.post(f"/api/v1/events/{test_eid}/resolve", json={
                "resolution_status": "resolved_true_positive",
                "notes": "Confirmed contractor badge present on review"
            })
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["event"]["resolution_status"], "resolved_true_positive")
            self.assertEqual(data["event"]["resolution_notes"], "Confirmed contractor badge present on review")
            self.assertEqual(data["event"]["resolved_by"], "lead_operator")

            # 2. Filter events by resolution status
            filt_res = self.client.get("/api/v1/events?resolution_status=resolved_true_positive")
            self.assertEqual(filt_res.status_code, 200)
            items = filt_res.json()
            self.assertTrue(any(e["event_id"] == test_eid for e in items))

            # 3. Invalid resolution status
            bad_res = self.client.post(f"/api/v1/events/{test_eid}/resolve", json={
                "resolution_status": "invalid_status_xyz"
            })
            self.assertEqual(bad_res.status_code, 400)

    def test_shift_handover_report(self):
        self.login()
        rep_res = self.client.get("/api/v1/reports/shift-handover?hours=8")
        self.assertEqual(rep_res.status_code, 200)
        rep = rep_res.json()
        self.assertIn("shift_window", rep)
        self.assertIn("total_events", rep)
        self.assertIn("severity_breakdown", rep)
        self.assertIn("resolution_summary", rep)
        self.assertIn("accuracy_rate_percent", rep["resolution_summary"])
        self.assertIn("top_active_cameras", rep)

    def test_forensic_search_and_multi_camera_context(self):
        self.login()
        now = time.time()
        eid_anchor = f"EVT-ANCHOR-{int(now*1000)}"
        eid_concurrent = f"EVT-CONCURRENT-{int(now*1000)}"

        with SessionLocal() as db:
            db.add(EventDB(
                event_id=eid_anchor,
                camera_id="camera_1",
                class_name="person",
                object_type="person",
                start_time=now,
                end_time=now + 5.0,
                severity="high",
                is_loitering=True,
                speed_pixels_per_sec=210.5,
                confidence=0.88
            ))
            db.add(EventDB(
                event_id=eid_concurrent,
                camera_id="cam_gate",
                class_name="person",
                object_type="person",
                start_time=now + 2.5,  # 2.5 seconds later on another camera
                end_time=now + 6.0,
                severity="medium",
                confidence=0.85
            ))
            db.commit()

        # 1. Forensic search by loitering and severity
        f_res = self.client.get("/api/v1/events/forensic-search?severity=high&is_loitering=true")
        self.assertEqual(f_res.status_code, 200)
        f_data = f_res.json()
        self.assertIn("total", f_data)
        self.assertTrue(any(e["event_id"] == eid_anchor for e in f_data["events"]))

        # 2. Multi-camera synchronized context
        sync_res = self.client.get(f"/api/v1/events/{eid_anchor}/multi-camera-context?window_seconds=15")
        self.assertEqual(sync_res.status_code, 200)
        sync_data = sync_res.json()
        self.assertEqual(sync_data["anchor_event"]["event_id"], eid_anchor)
        self.assertGreaterEqual(sync_data["total_concurrent"], 1)
        self.assertTrue(any(e["event_id"] == eid_concurrent for e in sync_data["concurrent_events"]))
        # Verify relative offset is approximately +2.5s
        found = next(e for e in sync_data["concurrent_events"] if e["event_id"] == eid_concurrent)
        self.assertAlmostEqual(found["time_offset_seconds"], 2.5, delta=0.5)

    def test_speed_and_deterrence_engine(self):
        # 1. Tracker speed calculation
        tracker = CentroidTracker(max_disappeared=5, max_distance=100.0)
        t0 = 1000.0
        tracker.update([{"bbox": [100, 100, 50, 100], "class_name": "person", "confidence": 0.9}], timestamp=t0)
        # Move 15px across in 0.10 seconds -> 150 px/sec
        t1 = 1000.10
        tracker.update([{"bbox": [115, 100, 50, 100], "class_name": "person", "confidence": 0.9}], timestamp=t1)
        obj = tracker.objects[0]
        self.assertGreaterEqual(obj["speed_pixels_per_sec"], 140.0)

        # 2. Deterrence engine trigger & cooldown
        edge_deterrence.reset("cam_det_test")
        ev_crit = {
            "event_id": "EVT-DET-1",
            "camera_id": "cam_det_test",
            "severity": "critical",
            "class_name": "weapon"
        }
        triggered = edge_deterrence.evaluate_and_trigger(ev_crit, "Test Cam")
        self.assertTrue(triggered, "Critical event should trigger deterrence")

        # Second trigger within cooldown window should be blocked
        ev_crit_2 = {
            "event_id": "EVT-DET-2",
            "camera_id": "cam_det_test",
            "severity": "critical",
            "class_name": "weapon"
        }
        triggered_again = edge_deterrence.evaluate_and_trigger(ev_crit_2, "Test Cam")
        self.assertFalse(triggered_again, "Immediate re-trigger should be blocked by cooldown")

    def test_baggage_association_and_transitions(self):
        # 1. Baggage-Person Spatial Association
        person_box = [100, 100, 80, 200]
        backpack_box = [120, 140, 40, 50]  # inside/overlapping person torso
        suitcase_far = [800, 800, 60, 80]   # far away on ground

        bag_dets = [
            {"class_name": "backpack", "confidence": 0.88, "bbox": backpack_box},
            {"class_name": "suitcase", "confidence": 0.91, "bbox": suitcase_far}
        ]
        tracked_persons = {
            1: {"bbox": person_box, "disappeared": 0}
        }

        person_bags, unassociated = associate_baggage_with_persons(bag_dets, tracked_persons)
        self.assertEqual(len(person_bags[1]), 1)
        self.assertEqual(person_bags[1][0]["class_name"], "backpack")
        self.assertEqual(len(unassociated), 1)
        self.assertEqual(unassociated[0]["class_name"], "suitcase")

        # 2. Intra-Track Baggage Transitions
        tracker = BaggageTransitionTracker(unattended_seconds=2.0)

        # Scenario A: Person enters carrying bag -> exits empty (Bag Dropped / Left Luggage)
        t = 100.0
        # 6 frames carrying backpack to settle initial entry state
        for _ in range(6):
            res_a = tracker.update_track_baggage(
                "cam1", 1, {"subject_id": "person_1"},
                [{"class_name": "backpack", "confidence": 0.88, "bbox": backpack_box}],
                current_time=t
            )
            t += 0.1
        self.assertTrue(res_a["has_bag"])
        self.assertEqual(res_a["bag_type"], "backpack")

        # Next 8 frames with no bag (bag dropped)
        for _ in range(8):
            res_a = tracker.update_track_baggage(
                "cam1", 1, {"subject_id": "person_1"},
                [],
                current_time=t
            )
            t += 0.1

        self.assertEqual(res_a["baggage_transition"], "entered_with_bag_exited_empty")
        self.assertTrue(res_a["is_bag_dropped"])
        self.assertFalse(res_a["is_asset_removal"])

        # Scenario B: Person enters empty -> exits carrying suitcase (Asset Removal / Bag Picked)
        t = 200.0
        # 6 frames empty handed
        for _ in range(6):
            res_b = tracker.update_track_baggage(
                "cam1", 2, {"subject_id": "person_2"},
                [],
                current_time=t
            )
            t += 0.1
        self.assertFalse(res_b["has_bag"])

        # Next 8 frames carrying suitcase
        for _ in range(8):
            res_b = tracker.update_track_baggage(
                "cam1", 2, {"subject_id": "person_2"},
                [{"class_name": "suitcase", "confidence": 0.92, "bbox": [120, 180, 50, 60]}],
                current_time=t
            )
            t += 0.1

        self.assertEqual(res_b["baggage_transition"], "entered_empty_exited_with_bag")
        self.assertTrue(res_b["is_asset_removal"])
        self.assertFalse(res_b["is_bag_dropped"])

        # Scenario C: Stationary Unattended Luggage Detection (> 2.0s)
        unattended_bag = [{"class_name": "suitcase", "confidence": 0.85, "bbox": suitcase_far}]
        alerts_0 = tracker.check_unattended_bags("cam1", unattended_bag, current_time=300.0)
        self.assertEqual(len(alerts_0), 0, "No alert before threshold elapsed")

        alerts_1 = tracker.check_unattended_bags("cam1", unattended_bag, current_time=302.5)
        self.assertEqual(len(alerts_1), 1, "Alert must trigger after unattended threshold")
        self.assertEqual(alerts_1[0]["class_name"], "unattended_bag")
        self.assertEqual(alerts_1[0]["severity"], "critical")
        self.assertEqual(alerts_1[0]["bag_type"], "suitcase")

        # 3. Severity Classification Verification
        self.assertEqual(compute_event_severity({"class_name": "unattended_bag"}), "critical")
        self.assertEqual(compute_event_severity({"is_bag_dropped": True}), "high")
        self.assertEqual(compute_event_severity({"is_asset_removal": True}), "high")
        self.assertEqual(compute_event_severity({"attributes": {"helmet_violation": True}}), "high")
        self.assertEqual(compute_event_severity({"attributes": {"mask_violation": True}}), "high")

    def test_unattended_timer_restarts_after_gap_or_movement(self):
        tracker = BaggageTransitionTracker(unattended_seconds=8.0)

        def observe(timestamp, x):
            bag = {"class_name": "suitcase", "bbox": [x, 100, 40, 50]}
            return tracker.check_unattended_bags("cam1", [bag], timestamp)

        self.assertEqual(observe(0, 0), [])
        self.assertEqual(observe(10, 0), [])
        self.assertEqual(observe(14, 35), [])
        self.assertEqual(observe(18, 70), [])
        self.assertEqual(observe(22, 70), [])
        self.assertEqual(len(observe(26, 70)), 1)
        self.assertEqual(observe(27, 70), [])

    def test_unattended_exclusion_only_filters_bags_in_the_configured_rectangle(self):
        from app.core.config import CameraConfig, settings
        from app.ai.baggage import baggage_tracker

        cam = CameraConfig(id='bag-cam', name='Bag Camera', rtsp_url='rtsp://example',
                           unattended_bag_exclusions=[(.5, .5, .6, .6)])
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = {'person_vehicle': [
            {'class_name': 'backpack', 'bbox': [50, 50, 10, 10], 'confidence': .8},
            {'class_name': 'backpack', 'bbox': [10, 10, 10, 10], 'confidence': .8},
        ]}
        with patch.object(settings, 'cameras', [cam]), patch.object(baggage_tracker, 'check_unattended_bags', return_value=[]) as check:
            EventEngine().process_tracked_objects(cam.id, {}, frame, detections)
        self.assertEqual(check.call_args.args[1], detections['person_vehicle'][1:])

    def test_baggage_and_ppe_api_search(self):
        self.login()
        now = time.time()
        eid_bag = f"EVT-BAG-{int(now*1000)}"
        eid_empty = f"EVT-EMPTY-{int(now*1000)}"

        with SessionLocal() as db:
            db.add(EventDB(
                event_id=eid_bag,
                camera_id="cam_search_test",
                class_name="person",
                object_type="person",
                start_time=now,
                end_time=now + 5.0,
                severity="medium",
                attributes='{"has_bag": true, "bag_type": "backpack", "helmet": true, "mask": false}'
            ))
            db.add(EventDB(
                event_id=eid_empty,
                camera_id="cam_search_test",
                class_name="person",
                object_type="person",
                start_time=now + 1.0,
                end_time=now + 6.0,
                severity="high",
                attributes='{"has_bag": false, "baggage_transition": "entered_with_bag_exited_empty", "helmet": false, "mask": true}'
            ))
            db.commit()

        # 1. Search bag:on
        resp = self.client.get("/api/v1/events?search=bag:on")
        self.assertEqual(resp.status_code, 200)
        eids = [e["event_id"] for e in resp.json()]
        self.assertIn(eid_bag, eids)
        self.assertNotIn(eid_empty, eids)

        # 2. Search bag:off
        resp = self.client.get("/api/v1/events?search=bag:off")
        self.assertEqual(resp.status_code, 200)
        eids = [e["event_id"] for e in resp.json()]
        self.assertIn(eid_empty, eids)
        self.assertNotIn(eid_bag, eids)

        # 3. Search bag_type:backpack
        resp = self.client.get("/api/v1/events?search=bag_type:backpack")
        self.assertEqual(resp.status_code, 200)
        eids = [e["event_id"] for e in resp.json()]
        self.assertIn(eid_bag, eids)

        # 4. Search transition:entered_with_bag
        resp = self.client.get("/api/v1/events?search=transition:entered_with_bag")
        self.assertEqual(resp.status_code, 200)
        eids = [e["event_id"] for e in resp.json()]
        self.assertIn(eid_empty, eids)

        # 5. Search helmet:on / helmet:off
        resp_h_on = self.client.get("/api/v1/events?search=helmet:on")
        self.assertIn(eid_bag, [e["event_id"] for e in resp_h_on.json()])
        resp_h_off = self.client.get("/api/v1/events?search=helmet:off")
        self.assertIn(eid_empty, [e["event_id"] for e in resp_h_off.json()])

        # 6. Search mask:off
        resp_m_off = self.client.get("/api/v1/events?search=mask:off")
        self.assertIn(eid_bag, [e["event_id"] for e in resp_m_off.json()])

        # 7. Search gender:female and clothing_color
        with SessionLocal() as db:
            eid_female = f"EVT-FEMALE-{int(now*1000)}"
            db.add(EventDB(
                event_id=eid_female,
                camera_id="cam_search_test",
                class_name="person",
                object_type="person",
                start_time=now + 2.0,
                end_time=now + 7.0,
                severity="medium",
                attributes='{"gender": "Female", "clothing_color": "blue"}'
            ))
            db.commit()

        resp_g_fem = self.client.get("/api/v1/events?search=gender:female")
        self.assertIn(eid_female, [e["event_id"] for e in resp_g_fem.json()])
        resp_col_blue = self.client.get("/api/v1/events?search=color:blue")
        self.assertIn(eid_female, [e["event_id"] for e in resp_col_blue.json()])

    def test_reid_color_compatibility_and_gender(self):
        from app.ai.reid import compute_appearance_similarity
        # Feature with black jacket
        feat_black = {
            "vector": np.ones(408, dtype=np.float32) / np.sqrt(408.0),
            "upper_color": "black",
            "lower_color": "blue",
            "aspect_ratio": 2.0
        }
        # Feature with dark gray jacket (compatible color under shadow/lighting shift)
        feat_gray = {
            "vector": np.ones(408, dtype=np.float32) / np.sqrt(408.0),
            "upper_color": "gray",
            "lower_color": "blue",
            "aspect_ratio": 2.0
        }
        # Feature with contradictory red jacket
        feat_red = {
            "vector": np.ones(408, dtype=np.float32) / np.sqrt(408.0),
            "upper_color": "red",
            "lower_color": "green",
            "aspect_ratio": 2.0
        }

        sim_compatible = compute_appearance_similarity(feat_black, feat_gray)
        self.assertGreaterEqual(sim_compatible, 0.85, "Compatible colors must not receive destructive penalty")

        sim_conflict = compute_appearance_similarity(feat_black, feat_red)
        self.assertLess(sim_conflict, sim_compatible, "Contradictory colors should score lower")

        # Verify EventEngine extracts gender properly
        engine = EventEngine()
        tracked = {
            10: {
                "class_name": "person",
                "first_seen": 100.0,
                "last_seen": 101.0,
                "disappeared": 0,
                "bbox": [100, 100, 50, 150],
                "confidence": 0.88
            }
        }
        model_results = {
            "gender": [
                {"class_name": "Female", "confidence": 0.82, "bbox": [100, 100, 50, 150]}
            ]
        }
        engine.process_tracked_objects("cam_test", tracked, model_results=model_results)
        evt = engine.active_events["cam_test"][10]
        self.assertEqual(evt["attributes"].get("gender"), "Female")

    def test_pi_capacity_benchmark_endpoint(self):
        self.login()
        resp = self.client.get("/api/v1/system/benchmark-capacity")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("hardware_tier", data)
        self.assertIn("active_models", data)
        self.assertIn("total_available_models", data)
        self.assertIn("capacity_guidelines", data)
        self.assertIn("recommended_cctv_5fps_cameras", data["capacity_guidelines"])
        self.assertGreaterEqual(data["capacity_guidelines"]["recommended_cctv_5fps_cameras"], 1)

    def test_dashboard_charts_honor_requested_empty_date(self):
        self.login()
        response = self.client.get("/api/v1/analytics/summary", params={"date": "2000-01-01"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["selected_date"], "2000-01-01")
        self.assertEqual(data["total_detections"], 0)
        self.assertEqual(data["severity_breakdown"], [])
        self.assertEqual(data["event_type_breakdown"], [])

    def test_vehicle_filter_uses_primary_event_type(self):
        self.login()
        now = time.time()
        seed = f"vehicle-filter-{now}"
        with SessionLocal() as db:
            db.add_all([
                EventDB(event_id=seed + "-person", camera_id="UNIT-VEHICLE",
                        class_name="person", object_type="person", start_time=now,
                        model_results='{"person_vehicle":[{"class_name":"car"}]}'),
                EventDB(event_id=seed + "-truck", camera_id="UNIT-VEHICLE",
                        class_name="truck", object_type="object", start_time=now),
            ])
            db.commit()
        params = {"category": "vehicle", "camera_id": "UNIT-VEHICLE"}
        response = self.client.get("/api/v1/events", params=params)
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row["class_name"] for row in response.json()], ["truck"])
        self.assertEqual(self.client.get("/api/v1/events/count", params=params).json()["total"], 1)
        export = self.client.get("/api/v1/reports/export.csv", params=params)
        self.assertIn(seed + "-truck", export.text)
        self.assertNotIn(seed + "-person", export.text)


    def test_static_fire_extinguisher_and_shoes_suppression(self):
        engine = EventEngine()
        # Fire extinguisher on the floor: zero displacement, no verified face
        fire_extinguisher = {
            "class_name": "person",
            "bbox": [650, 450, 30, 70],
            "first_seen": 100.0,
            "last_seen": 110.0,
            "disappeared": 0,
            "max_displacement": 1.5,
            "confidence": 0.79,
        }
        # Shoes on floor: detected as backpack, zero displacement
        shoes = {
            "class_name": "backpack",
            "bbox": [400, 500, 40, 30],
            "first_seen": 100.0,
            "last_seen": 110.0,
            "disappeared": 0,
            "max_displacement": 0.0,
            "confidence": 0.64,
        }
        # Neither should confirm as an event!
        evts = engine.process_tracked_objects("cam_static_test", {1: fire_extinguisher, 2: shoes})
        self.assertEqual(len(evts), 0, "Completely static objects without face must not generate alert events")

    def test_person_vs_animal_deduplication(self):
        from app.ai.multi_runner import deduplicate_cross_model_detections
        # When both person and dog overlap (e.g. human bending down), person must win
        dets = [
            {"class_name": "dog", "confidence": 0.88, "bbox": [200, 200, 150, 100], "model_id": "animal"},
            {"class_name": "person", "confidence": 0.78, "bbox": [190, 195, 160, 110], "model_id": "person_vehicle"},
        ]
        deduped = deduplicate_cross_model_detections(dets)
        self.assertEqual(len(deduped), 1, "Overlapping person and dog must resolve to 1 entity")
        self.assertEqual(deduped[0]["class_name"], "person", "Human entity must take precedence over animal")

    def test_clear_dog_wins_against_weak_person_box_for_same_object(self):
        from app.ai.multi_runner import deduplicate_cross_model_detections
        dog = {"class_name": "dog", "confidence": .91, "bbox": [100, 100, 130, 100], "model_id": "animal"}
        uncertain = {"class_name": "person", "confidence": .62, "bbox": [105, 104, 125, 96], "model_id": "person_vehicle"}
        nearby = {"class_name": "person", "confidence": .84, "bbox": [220, 100, 50, 200], "model_id": "person_vehicle"}
        out = deduplicate_cross_model_detections([dog, uncertain, nearby])
        self.assertEqual([d["class_name"] for d in out], ["person", "dog"])

    def test_slipper_is_not_an_associated_weapon_and_carried_helmet_is_not_worn(self):
        from app.ai.attributes import helmet_observation, person_weapon_candidate

        person = [1358, 299, 342, 826]
        slipper = {"class_name": "Gun", "confidence": 0.86, "bbox": [1634, 1176, 111, 64]}
        self.assertFalse(person_weapon_candidate(slipper, [person]))
        self.assertTrue(person_weapon_candidate({**slipper, "bbox": [1625, 707, 68, 42]}, [person]))
        helmet = {"class_name": "helmet", "confidence": 0.8, "bbox": [1615, 720, 78, 90]}
        self.assertEqual(helmet_observation(helmet, person)["class_name"], "Helmet (carried)")
        self.assertEqual(helmet_observation({**helmet, "bbox": [1440, 305, 100, 80]}, person)["class_name"], "helmet")

    def test_clearer_event_snapshot_requires_materially_better_framing(self):
        from app.storage.snapshot import substantially_clearer_view

        shape = (1440, 2560, 3)
        partial = [1204, 683, 110, 144]
        self.assertTrue(substantially_clearer_view(partial, [1358, 299, 342, 826], shape))
        self.assertFalse(substantially_clearer_view(partial, [1210, 684, 135, 160], shape))
        self.assertFalse(substantially_clearer_view(partial, [0, 299, 342, 826], shape))


if __name__ == "__main__":
    unittest.main()
