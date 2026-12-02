import json
import os
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../backend")))


class PipelineAccuracyFixesTests(unittest.TestCase):
    def test_tracker_associates_fast_high_res_person_across_zero_iou_gap(self):
        from app.tracking.tracker import CentroidTracker

        tracker = CentroidTracker(max_disappeared=5, max_distance=300.0)
        tracker.update(
            [{"bbox": [2166.0, 1047.0, 388.0, 384.0], "class_name": "person", "confidence": 0.85}],
            timestamp=100.0,
        )
        # Next frame shifts ~360px horizontally at 2560x1440 with zero IoU overlap
        result = tracker.update(
            [{"bbox": [1622.0, 873.0, 802.0, 556.0], "class_name": "person", "confidence": 0.90}],
            timestamp=100.25,
        )
        self.assertEqual(len(result), 1)
        self.assertIn(0, result)
        self.assertEqual(result[0]["disappeared"], 0)

        # Unrelated distant person creates a new track instead of wrongly linking
        result2 = tracker.update(
            [
                {"bbox": [1622.0, 873.0, 802.0, 556.0], "class_name": "person", "confidence": 0.90},
                {"bbox": [100.0, 100.0, 120.0, 260.0], "class_name": "person", "confidence": 0.88},
            ],
            timestamp=100.50,
        )
        self.assertEqual(len(result2), 2)

    def test_event_model_crop_keeps_full_frame_for_person_and_fall(self):
        from app.ai.multi_runner import event_model_crop

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bbox = [1400, 600, 400, 450]
        for mid in ("person_vehicle", "fall_detection", "fire_smoke", "animal"):
            sample, offset = event_model_crop(mid, frame, bbox)
            self.assertIsNone(offset, f"{mid} should inspect the full frame")
            self.assertEqual(sample.shape, frame.shape)

    def test_empty_event_image_does_not_wipe_primary_person_vehicle_detection(self):
        from app.storage.database import merge_event_metadata

        person_det = {"class_name": "person", "confidence": 0.91, "bbox": [100, 100, 200, 400]}
        db = Mock()
        db.get.return_value = SimpleNamespace(
            model_id="person_vehicle",
            identity_status=None,
            subject_id=None,
            attributes="{}",
            model_results=json.dumps({"person_vehicle": [person_det]}),
            model_status=json.dumps({"person_vehicle": {"source": "live", "state": "ok"}}),
        )
        merged = merge_event_metadata(db, "evt-pv", {
            "model_results": {"person_vehicle": []},
            "model_status": {"person_vehicle": {"source": "event_image", "state": "ok", "count": 0}},
        })
        self.assertEqual(merged["model_results"]["person_vehicle"], [person_det])
        self.assertEqual(merged["model_status"]["person_vehicle"]["source"], "live")

    def test_cpu_freshness_window_retains_recent_cpu_results_within_10s(self):
        from app.ai.multi_runner import ModelRunner, MultiModelRunner
        from app.core.config import CameraConfig, settings

        runner = MultiModelRunner()
        pv = ModelRunner("person_vehicle")
        pv.backend = "hailo"
        pv._model = None
        pv.detect = lambda f: []

        mask = ModelRunner("mask")
        mask.backend = "cpu"
        det = {"class_name": "NO-Mask", "confidence": 0.88, "bbox": [10, 10, 40, 40], "model_id": "mask"}
        runner._runners = {"person_vehicle": pv, "mask": mask}
        runner._cpu_results[("cam-fresh", "mask")] = (
            [dict(det)],
            {"state": "ok", "backend": "cpu", "source_time": time.time() - 6.0},
        )
        cam = CameraConfig(id="cam-fresh", name="Cam", rtsp_url="rtsp://example")
        try:
            with patch.object(settings, "cameras", [cam]), patch.object(runner, "_cpu_loop"):
                out = runner.detect(np.zeros((100, 100, 3), dtype=np.uint8), model_ids=["mask"], camera_id="cam-fresh")
            self.assertEqual(len(out), 1)
            self.assertEqual(runner.frame_status["mask"]["state"], "ok")
        finally:
            runner._cpu_stop.set()

    def test_update_camera_person_boxes_populates_empty_cpu_frame(self):
        from app.ai.multi_runner import MultiModelRunner

        runner = MultiModelRunner()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        runner._cpu_frames["CAM02"] = (1000.0, frame, ["helmet"], [], [])
        runner.update_camera_person_boxes("CAM02", [[10, 10, 50, 80]])
        self.assertEqual(runner._cpu_frames["CAM02"][3], [[10, 10, 50, 80]])

    def test_face_detection_cpu_fallback_uses_yunet_variant(self):
        from app.ai.multi_runner import ModelRunner, MultiModelRunner

        runner = MultiModelRunner()
        face_runner = ModelRunner("face_detection")
        face_runner.variant = "hailo_face"
        face_runner.backend = "hailo"
        face_runner.failover_reason = "Hailo timeout"

        yunet_info = {
            "id": "face_detection",
            "model_type": "yunet_face",
            "weight_path": "fake-yunet.onnx",
            "confidence_threshold": 0.5,
        }

        class FakeBackup:
            def __init__(self, model_id, force_cpu=False):
                self.model_id = model_id
                self.force_cpu = force_cpu
                self.variant = "hailo_face"
                self.info = {"weight_path": None}
                self._model = None
                self.backend = "cpu"
                self.frames_processed = 0
                self.samples = []

            def load(self):
                if self.variant == "yunet":
                    self._model = object()
                else:
                    self._model = None

            def detect(self, frame):
                return [{"class_name": "face", "confidence": 0.85, "bbox": [5, 5, 20, 20], "model_id": "face_detection"}]

        with patch("app.ai.multi_runner.ModelRunner", FakeBackup), \
             patch("app.ai.multi_runner.resolve_model_info", return_value=yunet_info):
            dets, status = runner._cpu_fallback(face_runner, np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(status["state"], "ok")
        self.assertEqual(len(dets), 1)
        self.assertEqual(face_runner.cpu_backup.variant, "yunet")

    def test_reid_full_outfit_conflict_penalizes_incompatible_colors(self):
        from app.ai.reid import compute_appearance_similarity

        nv = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
        f1 = {"neural_vector": nv, "upper_color": "white", "lower_color": "blue", "aspect_ratio": 2.0}
        f2 = {"neural_vector": nv, "upper_color": "black", "lower_color": "yellow", "aspect_ratio": 2.0}
        f_same = {"neural_vector": nv, "upper_color": "white", "lower_color": "blue", "aspect_ratio": 2.0}

        sim_conflict = compute_appearance_similarity(f1, f2)
        sim_same = compute_appearance_similarity(f1, f_same)
        self.assertGreaterEqual(sim_same, 0.99)
        self.assertLess(sim_conflict, 0.70)

    def test_analytics_summary_includes_secondary_model_detections(self):
        from app.api.server import get_analytics_summary
        from app.storage.database import EventDB, SessionLocal, init_db

        init_db()
        now = time.time()
        eid = f"EVT-ANALYTICS-{int(now * 1000)}"
        with SessionLocal() as db:
            db.add(EventDB(
                event_id=eid,
                camera_id="CAM-TEST-AN",
                object_type="person",
                class_name="person",
                model_id="person_vehicle",
                start_time=now,
                model_results=json.dumps({
                    "person_vehicle": [{"class_name": "person", "confidence": 0.9}],
                    "face_detection": [{"class_name": "face", "confidence": 0.8}],
                    "gender": [{"class_name": "Female", "confidence": 0.85}],
                    "helmet": [],
                }),
            ))
            db.commit()
        try:
            summary = get_analytics_summary(period="daily", camera_id="CAM-TEST-AN")
            by_id = {m["model_id"]: m["count"] for m in summary["model_breakdown"]}
            self.assertEqual(by_id.get("person_vehicle"), 1)
            self.assertEqual(by_id.get("face_detection"), 1)
            self.assertEqual(by_id.get("gender"), 1)
            self.assertNotIn("helmet", by_id)
        finally:
            with SessionLocal() as db:
                row = db.get(EventDB, eid)
                if row:
                    db.delete(row)
                    db.commit()


    def test_hailo_concurrent_detect_waits_for_inflight_inference(self):
        import threading
        from app.ai.hailo import HailoInferenceEngine

        eng = HailoInferenceEngine("dummy.hef")
        entered = threading.Event()
        release = threading.Event()

        def slow_once(frame, threshold):
            if not entered.is_set():
                entered.set()
                release.wait(1.0)
            return [{"class_name": "person", "confidence": 0.9, "bbox": [1, 2, 10, 20]}]

        results = []
        errors = []
        with patch.object(eng, "_detect", side_effect=slow_once):
            t1 = threading.Thread(target=lambda: results.append(eng.detect(np.zeros((10, 10, 3), dtype=np.uint8))))
            t2 = threading.Thread(target=lambda: results.append(eng.detect(np.zeros((10, 10, 3), dtype=np.uint8))))
            t1.start()
            self.assertTrue(entered.wait(1.0))
            t2.start()
            time.sleep(0.05)
            release.set()
            t1.join(2.0)
            t2.join(2.0)
        eng.stop()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)

    def test_door_state_pending_calibration_reports_captured_states_and_custom_cam_models(self):
        import tempfile
        from pathlib import Path
        from app.ai import door_state
        from app.api.server import _camera_door_states
        from app.core.config import CameraConfig, settings
        from app.events.engine import EventEngine

        with tempfile.TemporaryDirectory() as tmp:
            roi = (0.1, 0.1, 0.9, 0.9)
            closed = np.full((100, 100, 3), 50, dtype=np.uint8)
            closed[:, 25:75] = (40, 90, 180)
            opened = np.full((100, 100, 3), 230, dtype=np.uint8)
            opened[20:80, :45] = (180, 50, 30)
            cam = CameraConfig(
                id="CAM-DOOR-T", name="Door Custom", rtsp_url="rtsp://example",
                door_state_roi=roi, model_ids=["person_vehicle"],
            )
            with patch.object(door_state, "DATA_DIR", Path(tmp)), \
                 patch.object(settings, "cameras", [cam]), \
                 patch.object(settings, "active_models", ["person_vehicle", "door_state"]):
                door_state.save_door_reference(cam.id, roi, "closed", closed)
                states = _camera_door_states()
                self.assertEqual(states[cam.id]["state"], "uncalibrated")
                self.assertEqual(states[cam.id]["captured_states"], ["closed"])

                door_state.save_door_reference(cam.id, roi, "open", opened)
                monitor = EventEngine()
                events = []
                for step, img in enumerate([closed] * 3 + [opened] * 3):
                    with patch("app.events.engine.time.time", return_value=200 + step * 0.5):
                        events.extend(monitor.process_tracked_objects(cam.id, {}, img))
                self.assertEqual([e["class_name"] for e in events], ["door_opened"])


if __name__ == "__main__":
    unittest.main()
