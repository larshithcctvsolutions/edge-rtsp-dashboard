import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ.setdefault("JWT_SECRET", "test-secret-" * 4)
os.environ.setdefault("ADMIN_PASSWORD", "test-password-12345")
_RUNTIME_DIR = Path(__file__).resolve().parents[1] / "runtime"
_RUNTIME_DIR.mkdir(exist_ok=True)
if not os.environ.get("DATA_DIR"):
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="edge-tests-feat-", dir=_RUNTIME_DIR)
os.environ.setdefault("DB_URL", "")
_TMP_CFG_DIR = Path(tempfile.mkdtemp(prefix="edge-cfg-feat-", dir=_RUNTIME_DIR))
_TMP_CFG = _TMP_CFG_DIR / "local.yaml"
if not _TMP_CFG.is_file():
    shutil.copy2(Path(__file__).resolve().parents[1] / "config" / "default_config.yaml", _TMP_CFG)
os.environ.setdefault("CONFIG_PATH", str(_TMP_CFG))

import cv2
import numpy as np
from fastapi.testclient import TestClient

import app.core.config as config_mod
import app.api.server as server_mod
import app.notify.telegram_bot as tg_bot_mod
from app.ai.alpr import extract_plate_roi, match_plate_policy
from app.ai.baggage import BaggageTransitionTracker
from app.ai.filter import DetectionFilter
from app.ai.pose import PoseMotionTracker, classify_pose_actions
from app.ai.scrfd import SCRFDDetector
from app.ai.temporal import HazardConfirmationGate
from app.core.config import CameraConfig, ZoneConfig, settings
from app.events.deterrence import edge_deterrence
from app.events.engine import EventEngine
from app.events.snooze import alert_snooze_manager
from app.notify.policy import NotificationPolicy
from app.storage.database import EventDB, SessionLocal, init_db


class TestAccuracyAndNewFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        cls.client = TestClient(server_mod.app)

    def setUp(self):
        self._orig_mode = getattr(settings, "security_mode", "away")
        settings.security_mode = "away"
        alert_snooze_manager.cancel_snooze()
        self.client.cookies.clear()

    def tearDown(self):
        settings.security_mode = self._orig_mode
        alert_snooze_manager.cancel_snooze()

    def login(self):
        res = self.client.post(
            "/api/v1/auth/login",
            data={"username": "admin", "password": os.environ["ADMIN_PASSWORD"]},
        )
        self.assertEqual(res.status_code, 200)

    def test_scrfd_decode_outputs_face_and_landmarks(self):
        det = SCRFDDetector("dummy.hef", conf_threshold=0.5)
        raw = {}
        # Build synthetic 640x640 SCRFD outputs for strides 8, 16, 32
        for stride in (8, 16, 32):
            fh = 640 // stride
            scores = np.zeros((1, fh, fh, 2), dtype=np.float32)
            boxes = np.zeros((1, fh, fh, 8), dtype=np.float32)
            kpts = np.zeros((1, fh, fh, 20), dtype=np.float32)
            if stride == 16:
                scores[0, 10, 12, 1] = 0.92
                boxes[0, 10, 12, 4:8] = [2.0, 2.5, 2.0, 2.5]  # distances in stride units
                kpts[0, 10, 12, 10:20] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.6, 0.4, 0.6]
            raw[f"cls_{stride}"] = scores
            raw[f"box_{stride}"] = boxes
            raw[f"kpt_{stride}"] = kpts

        out = det.decode_outputs(raw, fw=1280, fh=720, scale=0.5, left=0, top=140, iw=640, ih=640, conf_threshold=0.5)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["class_name"], "face")
        self.assertAlmostEqual(out[0]["confidence"], 0.92, places=2)
        self.assertEqual(len(out[0]["landmarks"]), 5)
        self.assertGreater(out[0]["bbox"][2], 40)

    def test_hazard_confirmation_gate_temporal_and_static_fire_rejection(self):
        gate = HazardConfirmationGate()
        static_frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        cv2.rectangle(static_frame, (100, 80), (160, 140), (0, 140, 255), -1)

        ok1, r1 = gate.should_confirm("cam_hz", "fire", [100, 80, 60, 60], static_frame, now=10.0, min_hits=2, confidence=0.72)
        self.assertFalse(ok1)
        self.assertIn("awaiting_temporal_consensus", r1)

        # Identical static frame on hit 2 must be rejected as warm non-flickering blob
        ok2, r2 = gate.should_confirm("cam_hz", "fire", [100, 80, 60, 60], static_frame, now=10.5, min_hits=2, confidence=0.72)
        self.assertFalse(ok2)
        self.assertIn("static_warm_object", r2)

        # Flickering flame frame on hit 3 confirms
        flicker_frame = static_frame.copy()
        flicker_frame[85:135, 105:155] = (30, 220, 255)
        ok3, _ = gate.should_confirm("cam_hz", "fire", [100, 80, 60, 60], flicker_frame, now=11.0, min_hits=2, confidence=0.72)
        self.assertTrue(ok3)

    def test_scene_profile_indoor_and_exclusion_boxes_filter(self):
        cam = CameraConfig(
            id="cam_indoor",
            name="Lobby",
            rtsp_url="rtsp://example",
            scene_profile="indoor",
            exclusion_boxes=[[0.4, 0.4, 0.6, 0.6]],
        )
        flt = DetectionFilter()
        dets = [
            {"model_id": "person_vehicle", "class_name": "car", "confidence": 0.90, "bbox": [50, 50, 100, 80]},
            {"model_id": "person_vehicle", "class_name": "person", "confidence": 0.90, "bbox": [450, 450, 100, 100]},  # inside exclusion (1000x1000 -> center 0.5,0.5)
            {"model_id": "person_vehicle", "class_name": "person", "confidence": 0.90, "bbox": [50, 50, 100, 180]},
            {"model_id": "fire_smoke", "class_name": "Fire", "confidence": 0.85, "bbox": [480, 480, 40, 40]},
        ]
        with patch.object(settings, "cameras", [cam]), patch("app.ai.filter.night_state", return_value=False):
            kept = flt.filter_detections(dets, camera_id="cam_indoor", frame_shape=(1000, 1000))
        kept_classes = [d["class_name"].lower() for d in kept]
        self.assertNotIn("car", kept_classes)
        self.assertEqual(kept_classes.count("person"), 1)
        self.assertIn("fire", kept_classes)

    def test_pose_actions_and_rapid_drop_tracking(self):
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[:, 2] = 0.9
        kpts[0] = [100, 40, 0.9]   # nose
        kpts[5] = [85, 65, 0.9]    # left shoulder
        kpts[6] = [115, 65, 0.9]   # right shoulder
        kpts[9] = [80, 20, 0.9]    # left wrist above eye
        kpts[10] = [120, 22, 0.9]  # right wrist above eye
        kpts[11] = [90, 130, 0.9]  # left hip
        kpts[12] = [110, 130, 0.9] # right hip
        kpts[13] = [90, 175, 0.9]
        kpts[14] = [110, 175, 0.9]
        kpts[15] = [90, 220, 0.9]
        kpts[16] = [110, 220, 0.9]
        det = {"bbox": [70, 20, 60, 210], "keypoints": kpts, "confidence": 0.9}
        acts = classify_pose_actions(det, frame_shape=(480, 640))
        self.assertIn("hands_raised", acts)

        tracker = PoseMotionTracker()
        tracker.update_and_evaluate("cam1", 0, det, now=1.0)
        # Simulate sudden downward drop in shoulder Y + wider horizontal bbox
        drop_kpts = kpts.copy()
        drop_kpts[5, 1] = 170
        drop_kpts[6, 1] = 170
        drop_det = {"bbox": [40, 160, 180, 70], "keypoints": drop_kpts, "confidence": 0.9}
        res = tracker.update_and_evaluate("cam1", 0, drop_det, now=1.5)
        self.assertTrue(res["rapid_drop"])
        self.assertTrue(res["is_fall"])

    def test_doorstep_parcel_delivery_vs_unattended_bag(self):
        tracker = BaggageTransitionTracker(unattended_seconds=2)
        door_rois = [(0.1, 0.1, 0.3, 0.4)]
        near_door_bag = [{"class_name": "backpack", "confidence": 0.85, "bbox": [180, 200, 40, 50]}]  # center 0.2, 0.225 in 1000x1000
        self.assertEqual(tracker.check_unattended_bags("c1", near_door_bag, 10.0, door_rois=door_rois, frame_shape=(1000, 1000), delivery_mode=True), [])
        evts = tracker.check_unattended_bags("c1", near_door_bag, 13.0, door_rois=door_rois, frame_shape=(1000, 1000), delivery_mode=True)
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0]["class_name"], "parcel_delivered")
        self.assertEqual(evts[0]["severity"], "medium")

    def test_per_camera_and_zone_person_capacity_crowd_alerts(self):
        zone = ZoneConfig(
            id="z_counter",
            name="Checkout Queue",
            points=[(0.0, 0.0), (0.6, 0.0), (0.6, 0.6), (0.0, 0.6)],
            type="inclusion",
            max_persons=2,
        )
        cam = CameraConfig(id="cap_cam", name="Counter", rtsp_url="rtsp://example", max_person_capacity=3, zones=[zone])
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        tracked = {
            1: {"class_name": "person", "bbox": [10, 10, 10, 20], "disappeared": 0, "first_seen": 1.0, "last_seen": 2.0, "confidence": 0.9},
            2: {"class_name": "person", "bbox": [30, 10, 10, 20], "disappeared": 0, "first_seen": 1.0, "last_seen": 2.0, "confidence": 0.9},
            3: {"class_name": "person", "bbox": [80, 80, 10, 20], "disappeared": 0, "first_seen": 1.0, "last_seen": 2.0, "confidence": 0.9},
        }
        eng = EventEngine()
        with patch.object(settings, "cameras", [cam]):
            evts = eng.process_tracked_objects(cam.id, tracked, frame, model_results={})
        crowd_evts = [e for e in evts if e.get("object_type") == "crowd"]
        self.assertEqual(len(crowd_evts), 2)
        self.assertTrue(any(e.get("attributes", {}).get("capacity_limit") == 3 for e in crowd_evts))
        self.assertTrue(any(e.get("attributes", {}).get("zone_capacity_exceeded") for e in crowd_evts))

    def test_alpr_extracts_plate_roi_and_policy(self):
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        # Vehicle region [100, 100, 300, 200] with crisp plate bars near bottom
        cv2.rectangle(frame, (100, 100), (400, 300), (60, 60, 60), -1)
        cv2.rectangle(frame, (205, 240), (295, 266), (245, 245, 245), -1)
        for bx in range(214, 286, 10):
            cv2.rectangle(frame, (bx, 246), (bx + 4, 260), (15, 15, 15), -1)
        roi = extract_plate_roi(frame, [100, 100, 300, 200])
        self.assertIsNotNone(roi)
        self.assertEqual(match_plate_policy("KA-01-AB-1234", blocklist=["KA01AB1234"]), "blocklist")
        self.assertEqual(match_plate_policy("MH12ZZ9999", allowlist=["MH12ZZ9999"]), "allowlist")

    def test_security_mode_home_suppresses_routine_notifications(self):
        policy = NotificationPolicy()
        settings.security_mode = "home"
        d_person = policy.submit({"event_id": "E1", "camera_id": "c1", "class_name": "person", "object_type": "person", "severity": "medium", "state": "CONFIRMED"})
        d_parcel = policy.submit({"event_id": "E2", "camera_id": "c1", "class_name": "parcel_delivered", "object_type": "delivery", "severity": "medium", "state": "CONFIRMED"})
        d_fire = policy.submit({"event_id": "E3", "camera_id": "c1", "class_name": "Fire", "object_type": "fire", "severity": "critical", "state": "CONFIRMED"})
        self.assertEqual(d_person.action, "drop")
        self.assertEqual(d_person.reason, "security_mode_home")
        self.assertEqual(d_parcel.action, "send")
        self.assertEqual(d_fire.action, "send")
        self.assertFalse(edge_deterrence.evaluate_and_trigger({"camera_id": "c1", "class_name": "person", "severity": "high", "is_loitering": True}))

    def test_telegram_commands_auth_and_actions(self):
        with patch.object(settings.notifications.telegram, "chat_id", "999111"):
            r_unauth, _ = tg_bot_mod.handle_telegram_command("/status", "000000")
            self.assertIsNone(r_unauth)

            r_help, _ = tg_bot_mod.handle_telegram_command("/help", "999111")
            self.assertIn("/status", r_help)

            r_mute, _ = tg_bot_mod.handle_telegram_command("/mute 15", "999111")
            self.assertIn("15 minute", r_mute)
            self.assertTrue(alert_snooze_manager.is_snoozed("cam1", "person")[0])

            r_unmute, _ = tg_bot_mod.handle_telegram_command("/unmute", "999111")
            self.assertIn("resumed", r_unmute)
            self.assertFalse(alert_snooze_manager.is_snoozed("cam1", "person")[0])

    def test_api_security_mode_timeline_digest_false_positives_and_tuning(self):
        import yaml

        tmp_dir = Path(tempfile.mkdtemp(prefix="edge-api-cfg-", dir=_RUNTIME_DIR))
        tmp_cfg = tmp_dir / "local.yaml"
        base_cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "default_config.yaml").read_text(encoding="utf-8")) or {}
        base_cfg["cameras"] = [{"id": "cam1", "name": "Front", "rtsp_url": "rtsp://example/1"}]
        tmp_cfg.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

        now = time.time()
        with SessionLocal() as db:
            db.add(EventDB(
                event_id="EVT-FP-1", camera_id="cam1", class_name="person", model_id="person_vehicle",
                object_type="person", start_time=now - 120, end_time=now - 115, severity="medium",
                bbox="[100, 100, 80, 120]", resolution_status="resolved_false_positive",
            ))
            db.add(EventDB(
                event_id="EVT-PARCEL-1", camera_id="cam1", class_name="parcel_delivered", model_id="person_vehicle",
                object_type="delivery", start_time=now - 60, end_time=now - 60, severity="medium",
                attributes='{"parcel_delivered": true, "bag_type": "backpack"}',
            ))
            db.commit()

        orig_cameras = list(config_mod.settings.cameras)
        orig_model_configs = dict(config_mod.settings.model_configs)
        try:
            with patch.object(config_mod, "CONFIG_PATH", tmp_cfg), patch.object(server_mod, "CONFIG_PATH", tmp_cfg):
                self.login()
                res_mode = self.client.put("/api/v1/system/security-mode", json={"security_mode": "night"})
                self.assertEqual(res_mode.status_code, 200)
                self.assertEqual(res_mode.json()["security_mode"], "night")

                tl = self.client.get("/api/v1/analytics/visit-timeline?hours=24")
                self.assertEqual(tl.status_code, 200)
                self.assertTrue(any(item["event_id"] == "EVT-PARCEL-1" and item["category"] == "delivery" for item in tl.json()["items"]))

                dg = self.client.get("/api/v1/reports/daily-digest?hours=24")
                self.assertEqual(dg.status_code, 200)
                self.assertGreaterEqual(dg.json()["deliveries"], 1)
                self.assertGreaterEqual(dg.json()["false_alarms"], 1)

                fp = self.client.get("/api/v1/analytics/false-positives?days=30")
                self.assertEqual(fp.status_code, 200)
                self.assertGreaterEqual(fp.json()["total_false_positives"], 1)
                box = fp.json()["clusters"][0]["suggested_exclusion_box"]
                self.assertIsNotNone(box)

                with patch.object(server_mod, "_hot_reload_engine"):
                    res_tune = self.client.post(
                        "/api/v1/cameras/cam1/tuning/apply",
                        json={"action": "set_scene_profile", "scene_profile": "indoor"},
                    )
                    self.assertEqual(res_tune.status_code, 200)
                    self.assertEqual(res_tune.json()["scene_profile"], "indoor")

                    res_box = self.client.post(
                        "/api/v1/cameras/cam1/tuning/apply",
                        json={"action": "add_exclusion_box", "box": box},
                    )
                    self.assertEqual(res_box.status_code, 200)
                    self.assertEqual(len(res_box.json()["exclusion_boxes"]), 1)

                    res_conf = self.client.post(
                        "/api/v1/cameras/cam1/tuning/apply",
                        json={"action": "raise_confidence", "model_id": "person_vehicle", "delta": 0.05},
                    )
                    self.assertEqual(res_conf.status_code, 200)
                    self.assertGreater(res_conf.json()["confidence_threshold"], 0.25)
        finally:
            config_mod.settings.cameras = orig_cameras
            config_mod.settings.model_configs = orig_model_configs

    def test_trusted_references_rejects_poisoned_outlier_pairs(self):
        from app.ai.identity import normalise_vector, trusted_references

        core1 = normalise_vector([1.0, 0.0, 0.0, 0.0])
        core2 = normalise_vector([0.96, 0.25, 0.0, 0.0])
        core3 = normalise_vector([0.95, -0.25, 0.1, 0.0])
        bad_pair1 = normalise_vector([0.0, 0.0, 1.0, 0.0])
        bad_pair2 = normalise_vector([0.0, 0.0, 0.85, 0.52])
        mask = trusted_references([core1, core2, core3, bad_pair1, bad_pair2])
        self.assertEqual(mask, [True, True, True, False, False])

    def test_score_gallery_blocks_single_outlier_and_low_anon_merges(self):
        from app.ai.identity import IdentityService, normalise_vector

        service = IdentityService()
        service.threshold = 0.55
        service.margin = 0.06
        core1 = normalise_vector([1.0, 0.0, 0.0, 0.0])
        core2 = normalise_vector([0.95, 0.30, 0.0, 0.0])
        outlier = normalise_vector([0.10, 0.0, 0.99, 0.0])
        anon = normalise_vector([0.0, 0.0, 0.0, 1.0])
        service._gallery = [
            ("vivek-id", "vivek", False, False, False, core1, True),
            ("vivek-id", "vivek", False, False, False, core2, True),
            ("vivek-id", "vivek", False, False, False, outlier, True),
            ("anon-id", None, False, False, False, anon, True),
        ]
        # Query matching only the stray outlier at ~0.61 while core scores ~0.06 must NOT match Vivek
        stranger_vec = normalise_vector([0.05, 0.0, 0.61, 0.79])
        best_named, _ = service._score_gallery(stranger_vec)
        self.assertIsNone(best_named)

        # Low-similarity stranger (0.36) must not merge into existing anonymous cluster (requires >= 0.46)
        weak_anon_query = normalise_vector([0.0, 0.93, 0.0, 0.36])
        _, best_anon = service._score_gallery(weak_anon_query)
        self.assertIsNone(best_anon)

        strong_anon_query = normalise_vector([0.0, 0.86, 0.0, 0.51])
        _, best_anon2 = service._score_gallery(strong_anon_query)
        self.assertIsNotNone(best_anon2)

    def test_detect_candidates_rejects_extreme_side_profile_and_dark_crop(self):
        from app.ai.identity import IdentityService

        class FakeDet:
            def setInputSize(self, _size):
                pass

            def detect(self, _img):
                # Extreme side profile: eye_dx=2 on width=60 (eye/w=0.03)
                side = np.zeros((1, 15), np.float32)
                side[0, :4] = [20, 20, 60, 70]
                side[0, 4:8] = [40, 35, 42, 35]
                side[0, 8:14] = [45, 48, 40, 60, 44, 60]
                side[0, 14] = 0.85
                return None, side

        class FakeRec:
            def alignCrop(self, _img, _face):
                return np.random.default_rng(1).integers(0, 255, (112, 112, 3), dtype=np.uint8)

            def feature(self, _aligned):
                return np.ones((1, 512), np.float32)

        service = IdentityService()
        service.detector = FakeDet()
        service.recognizer = FakeRec()
        img = np.full((200, 200, 3), 120, np.uint8)
        self.assertEqual(service._detect_candidates(img), [])


if __name__ == "__main__":
    unittest.main()
