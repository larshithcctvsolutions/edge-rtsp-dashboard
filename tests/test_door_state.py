import sys
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ai import door_state


class DoorStateTests(unittest.TestCase):
    def test_all_openings_have_independent_calibration_files(self):
        paths = {
            door_state.calibration_path("CAM09", kind).name
            for kind in ("door", "door2", "shutter", "shutter2")
        }
        self.assertEqual(paths, {"CAM09.npz", "CAM09.door2.npz", "CAM09.shutter.npz", "CAM09.shutter2.npz"})

    def test_door_transitions_confirm_once_and_rebaseline_after_disconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            folder = tmp_path / "door-state"
            folder.mkdir()
            roi = (0.0, 0.0, 1.0, 1.0)
            closed = np.full((64, 64, 3), (20, 70, 160), dtype=np.uint8)
            opened = np.indices((64, 64)).sum(axis=0) // 8 % 2
            opened = np.repeat((opened * 255).astype(np.uint8)[..., None], 3, axis=2)
            np.savez(
                folder / "CAM08.npz",
                roi=roi,
                closed=[door_state.door_features(closed)],
                open=[door_state.door_features(opened)],
            )
            with patch.object(door_state, "DATA_DIR", tmp_path):
                monitor = door_state.DoorStateMonitor()
                for second, frame in enumerate((closed, closed, closed, opened, opened)):
                    self.assertIsNone(monitor.observe("CAM08", frame, roi, second))
                self.assertEqual(monitor.observe("CAM08", opened, roi, 5)["door_state"], "open")
                self.assertIsNone(monitor.observe("CAM08", opened, roi, 6))
                for second in (10, 11):
                    self.assertIsNone(monitor.observe("CAM08", closed, roi, second))
                self.assertEqual(monitor.observe("CAM08", closed, roi, 12)["door_state"], "closed")
                for second in (50, 51, 52):
                    self.assertIsNone(monitor.observe("CAM08", opened, roi, second))

    def test_two_identical_reference_classes_abstain(self):
        feature = np.zeros(door_state.FEATURE_SHAPE, dtype=np.float32)
        self.assertIsNone(door_state.classify_door(feature, {"open": feature[None], "closed": feature[None]}))

    def test_recalibration_only_replaces_saved_model_when_both_references_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(door_state, "DATA_DIR", Path(tmp)):
                roi = (0.0, 0.0, 1.0, 1.0)
                closed = np.full((64, 64, 3), (20, 70, 160), dtype=np.uint8)
                opened = np.full((64, 64, 3), (160, 70, 20), dtype=np.uint8)
                self.assertFalse(door_state.save_door_reference("CAM08", roi, "closed", closed)["complete"])
                self.assertFalse(door_state.calibration_path("CAM08").exists())
                self.assertTrue(door_state.save_door_reference("CAM08", roi, "open", opened)["complete"])
                model = door_state.calibration_path("CAM08")
                original = model.read_bytes()
                self.assertFalse(door_state.save_door_reference("CAM08", roi, "open", opened)["complete"])
                self.assertEqual(model.read_bytes(), original)

    def test_event_engine_records_both_door_transitions_without_notifications(self):
        from app.core.config import CameraConfig, settings
        from app.events import engine

        with tempfile.TemporaryDirectory() as tmp:
            roi = (0.0, 0.0, 1.0, 1.0)
            camera = CameraConfig(id="CAM08", name="Door", rtsp_url="rtsp://example", door_state_roi=roi)
            with patch.object(door_state, "DATA_DIR", Path(tmp)), \
                 patch.object(settings, "cameras", [camera]), \
                 patch.object(settings, "active_models", ["door_state"]):
                closed = np.full((64, 64, 3), (20, 70, 160), dtype=np.uint8)
                opened = np.full((64, 64, 3), (160, 70, 20), dtype=np.uint8)
                door_state.save_door_reference(camera.id, roi, "closed", closed)
                door_state.save_door_reference(camera.id, roi, "open", opened)
                monitor = engine.EventEngine()
                events = []
                for step, image in enumerate([closed] * 3 + [opened] * 3 + [closed] * 3):
                    with patch.object(engine.time, "time", return_value=100 + step * 0.5):
                        events.extend(monitor.process_tracked_objects(camera.id, {}, image))
                self.assertEqual([event["class_name"] for event in events], ["door_opened", "door_closed"])
                self.assertTrue(all(event["object_type"] == "door" and not event["notify"] for event in events))

    def test_doorway_pass_recovers_second_person_without_duplicating_first(self):
        from app.ai.multi_runner import MultiModelRunner

        runner = MultiModelRunner.__new__(MultiModelRunner)
        runner._mgmt_lock = Lock()
        runner._runners = {"person_vehicle": object()}
        mock_dets = ([
            {"class_name": "person", "bbox": [120, 100, 55, 140]},
            {"class_name": "person", "bbox": [195, 100, 55, 140]},
            {"class_name": "car", "bbox": [240, 100, 55, 140]},
        ], {})
        frame = np.zeros((600, 900, 3), dtype=np.uint8)
        full = [{"class_name": "person", "model_id": "person_vehicle", "bbox": [291, 199, 55, 140]}]
        with patch.object(runner, "_run_timed", return_value=mock_dets):
            recovered = runner.detect_doorway_people(frame, (0.30, 0.20, 0.50, 0.85), full)
        self.assertEqual([d["bbox"] for d in recovered], [[366, 199, 55, 140]])

    def test_alert_email_includes_configured_private_portal(self):
        from app.core.config import settings
        from app.notify.workers import _build_html_body

        url = "https://site-pi.example/"
        with patch.object(settings.notifications.email, "portal_url", url):
            self.assertIn(f"href='{url}'", _build_html_body([{"class_name": "door_opened"}]))
        with patch.object(settings.notifications.email, "portal_url", "https://second-pi.example/"):
            body = _build_html_body([{"class_name": "person"}])
            self.assertIn("href='https://second-pi.example/'", body)
            self.assertNotIn(url, body)
        with patch.object(settings.notifications.email, "portal_url", "javascript:alert(1)"):
            self.assertNotIn("javascript:", _build_html_body([{"class_name": "person"}]))

    def test_shutter_calibration_and_events_are_independent_from_door(self):
        from app.core.config import CameraConfig, settings
        from app.events import engine

        with tempfile.TemporaryDirectory() as tmp:
            roi = (0.0, 0.0, 1.0, 1.0)
            cam = CameraConfig(
                id="CAM07", name="Garage", rtsp_url="rtsp://example",
                shutter_state_roi=roi, shutter_state_notify=True,
            )
            with patch.object(door_state, "DATA_DIR", Path(tmp)), \
                 patch.object(settings, "cameras", [cam]), \
                 patch.object(settings, "active_models", ["door_state"]):
                closed = np.full((64, 64, 3), (20, 70, 160), dtype=np.uint8)
                opened = np.full((64, 64, 3), (160, 70, 20), dtype=np.uint8)
                door_state.save_door_reference(cam.id, roi, "closed", closed, "shutter")
                door_state.save_door_reference(cam.id, roi, "open", opened, "shutter")
                self.assertFalse(door_state.calibration_path(cam.id).exists())
                monitor = engine.EventEngine()
                events = []
                for step, frame in enumerate([closed] * 3 + [opened] * 3 + [closed] * 3):
                    with patch.object(engine.time, "time", return_value=100 + step):
                        events.extend(monitor.process_tracked_objects(cam.id, {}, frame))
                self.assertEqual(
                    [(event["class_name"], event["notify"]) for event in events],
                    [("shutter_opened", True), ("shutter_closed", True)],
                )

    def test_door_toggle_preserves_calibration_and_skips_model_reload(self):
        from app.api import server

        config = {"active_models": ["person_vehicle"], "cameras": [{"id": "CAM08", "door_state_roi": [0, 0, 1, 1]}]}

        def check_no_reload():
            raise AssertionError("Door calibration should not reload the inference runners")

        with patch.object(server, "_door_calibration_cameras", return_value=["CAM08"]), \
             patch.object(server, "_read_config_yaml", return_value=config), \
             patch.object(server, "_write_config_yaml", return_value=None), \
             patch.object(server, "_reload_settings", return_value=None), \
             patch.object(server, "broadcast_event", return_value=None), \
             patch.object(server, "_hot_reload_engine", side_effect=check_no_reload):
            self.assertTrue(server.toggle_model("door_state")["enabled"])
            self.assertFalse(server.toggle_model("door_state")["enabled"])
            self.assertEqual(config["cameras"][0]["door_state_roi"], [0, 0, 1, 1])

    def test_polygon_masks_background_and_requires_matching_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(door_state, "DATA_DIR", Path(tmp)):
                roi = (0.0, 0.0, 1.0, 1.0)
                triangle = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
                closed = np.full((64, 64, 3), (20, 70, 160), dtype=np.uint8)
                opened = np.full_like(closed, (160, 70, 20))
                background_changed = closed.copy()
                background_changed[40:, 40:] = 255
                np.testing.assert_array_equal(
                    door_state.door_features(closed, roi, triangle),
                    door_state.door_features(background_changed, roi, triangle),
                )
                door_state.save_door_reference("CAM08", roi, "closed", closed, polygon=triangle)
                door_state.save_door_reference("CAM08", roi, "open", opened, polygon=triangle)
                monitor = door_state.DoorStateMonitor()
                transition = None
                for step, image in enumerate([background_changed] * 3 + [opened] * 3):
                    transition = monitor.observe("CAM08", image, roi, step, polygon=triangle)
                self.assertEqual(transition["door_state"], "open")
                self.assertIsNone(monitor.observe("CAM08", opened, roi, 6))
                self.assertEqual(monitor.status("CAM08", 6)["state"], "uncalibrated")


if __name__ == "__main__":
    unittest.main()
