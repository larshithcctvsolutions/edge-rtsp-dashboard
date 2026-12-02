import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ.setdefault("JWT_SECRET", "test-secret-" * 4)
os.environ.setdefault("ADMIN_PASSWORD", "test-password-12345")
(Path(__file__).resolve().parents[1] / "runtime").mkdir(exist_ok=True)
if not os.environ.get("DATA_DIR"):
    os.environ["DATA_DIR"] = tempfile.mkdtemp(
        prefix="edge-tests-audit-",
        dir=Path(__file__).resolve().parents[1] / "runtime",
    )
os.environ.setdefault("DB_URL", "")
os.environ.setdefault(
    "CONFIG_PATH",
    str(Path(__file__).resolve().parents[1] / "config/default_config.yaml"),
)

import numpy as np
from fastapi.testclient import TestClient


class AuditFixesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.storage.database import init_db
        from app.api.server import app

        init_db()
        cls.client = TestClient(app)

    def setUp(self):
        self.client.cookies.clear()

    def _login(self):
        res = self.client.post(
            "/api/v1/auth/login",
            data={"username": "admin", "password": os.environ["ADMIN_PASSWORD"]},
        )
        self.assertEqual(res.status_code, 200)

    def test_multi_runner_failover_has_person_classes(self):
        import app.ai.multi_runner as mr

        self.assertIn("person", mr.PERSON_CLASSES)
        runner = mr.MultiModelRunner()
        pv = mr.ModelRunner("person_vehicle", force_cpu=True)
        pv.backend = "cpu"
        pv._engine = object()
        with runner._mgmt_lock:
            runner._runners["person_vehicle"] = pv
            runner._active_ids = ["person_vehicle"]
        with runner._cpu_lock:
            runner._cpu_frames["CAM01"] = (1.0, None, [])

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        failover_dets = [
            {"model_id": "person_vehicle", "class_name": "person", "confidence": 0.9, "bbox": [10, 10, 30, 80]},
            {"model_id": "person_vehicle", "class_name": "car", "confidence": 0.85, "bbox": [60, 40, 50, 40]},
        ]
        with patch.object(
            runner,
            "_run_timed",
            return_value=(failover_dets, {"state": "ok", "backend": "cpu", "failover_reason": "hailo timeout"}),
        ):
            out = runner.detect(frame, model_ids=["person_vehicle"], camera_id="CAM01")
        self.assertEqual(len(out), 2)
        with runner._cpu_lock:
            entry = runner._cpu_frames["CAM01"]
        self.assertEqual(entry[3], [[10, 10, 30, 80]])
        self.assertEqual(entry[4], [[60, 40, 50, 40]])

    def test_unknown_clusters_fallback_logs_without_nameerror(self):
        from app.ai.unknown_clusters import cluster_face_vectors

        entries = [
            {"person_id": "p1", "vector": np.array([1.0, 0.0]), "first_seen": 1, "last_seen": 2, "camera_ids": ["c1"]},
            {"person_id": "p2", "vector": np.array([0.99, 0.05]), "first_seen": 1, "last_seen": 3, "camera_ids": ["c1"]},
        ]
        with patch("app.ai.unknown_clusters._cluster_scipy", side_effect=RuntimeError("scipy boom")):
            clusters = cluster_face_vectors(entries, threshold=0.90, min_sightings=1)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["member_count"], 2)

    def test_event_scan_records_body_candidate_on_attributes_column(self):
        from app.ai.event_scan import EventFaceScanner
        from app.storage.database import SessionLocal, EventDB

        eid = f"EVT-SCAN-ATTR-{int(os.getpid())}"
        with SessionLocal() as db:
            db.query(EventDB).filter(EventDB.event_id == eid).delete()
            db.add(
                EventDB(
                    event_id=eid,
                    camera_id="CAM01",
                    object_id=1,
                    object_type="person",
                    class_name="person",
                    start_time=1000.0,
                    end_time=1001.0,
                    attributes=json.dumps({"existing": True}),
                )
            )
            db.commit()
        try:
            EventFaceScanner._record_body_candidate(
                eid,
                {"person_name": "Alice", "identity_confidence": 0.92},
                scanned_at=1005.0,
            )
            with SessionLocal() as db:
                row = db.get(EventDB, eid)
                attrs = json.loads(row.attributes)
                self.assertEqual(attrs["existing"], True)
                self.assertEqual(attrs["appearance_candidate"], "Alice")
                self.assertAlmostEqual(attrs["appearance_similarity"], 0.92, places=3)
                self.assertEqual(row.identity_scan_at, 1005.0)
        finally:
            with SessionLocal() as db:
                db.query(EventDB).filter(EventDB.event_id == eid).delete()
                db.commit()

    def test_snapshot_save_preserves_previous_date_directory(self):
        from app.storage.snapshot import SnapshotEngine

        with tempfile.TemporaryDirectory(dir=os.environ["DATA_DIR"]) as tmp:
            storage = SnapshotEngine()
            storage.base_dir = tmp
            img = np.zeros((32, 32, 3), dtype=np.uint8)
            rel = storage.save_snapshot(
                "EVT-MIDNIGHT-1",
                "CAM01",
                img,
                previous_path="2026/01/01/CAM01/EVT-MIDNIGHT-1.jpg",
            )
            self.assertEqual(rel, "2026/01/01/CAM01/EVT-MIDNIGHT-1.jpg")
            self.assertTrue((Path(tmp) / rel).is_file())

    def test_hailo_inspect_rejects_outside_and_non_hef_paths(self):
        from app.ai.hailo_examples import inspect_hef_model

        res_abs = inspect_hef_model(str(Path(__file__).resolve()))
        self.assertFalse(res_abs["success"])

        res_trav = inspect_hef_model("../../backend/main.py")
        self.assertFalse(res_trav["success"])

        weights_dir = Path(__file__).resolve().parents[1] / "weights"
        weights_dir.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=weights_dir, suffix=".hef") as tmp_hef, \
             tempfile.NamedTemporaryFile(dir=weights_dir, suffix=".txt") as tmp_txt:
            tmp_hef.write(b"\x00" * 64)
            tmp_hef.flush()
            tmp_txt.write(b"secret")
            tmp_txt.flush()

            res_txt = inspect_hef_model(tmp_txt.name)
            self.assertFalse(res_txt["success"])

            res_ok = inspect_hef_model(Path(tmp_hef.name).name)
            self.assertTrue(res_ok["success"])
            self.assertEqual(res_ok["size_bytes"], 64)

    def test_camera_frame_fallback_escapes_svg_and_sets_strict_csp(self):
        from urllib.parse import quote

        self._login()
        payload = "<svg onload=alert(1)>"
        res = self.client.get(f"/api/v1/cameras/{quote(payload, safe='')}/frame?live_only=false")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("content-type"), "image/svg+xml")
        self.assertEqual(res.headers.get("content-security-policy"), "default-src 'none'")
        self.assertNotIn("<svg onload=", res.text)
        self.assertIn("&lt;svg onload=alert(1)&gt;", res.text)

    def test_trusted_client_ip_only_trusts_xff_over_loopback(self):
        from app.core.audit import trusted_client_ip

        funnel_req = SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            headers={"x-forwarded-for": "1.2.3.4, 198.51.100.77"},
        )
        self.assertEqual(trusted_client_ip(funnel_req), "198.51.100.77")

        spoofed_req = SimpleNamespace(
            client=SimpleNamespace(host="192.168.1.50"),
            headers={"x-forwarded-for": "8.8.8.8"},
        )
        self.assertEqual(trusted_client_ip(spoofed_req), "192.168.1.50")

    def test_config_masks_and_preserves_secrets_on_save(self):
        import app.api.server as server
        from app.core.config import load_config
        import yaml

        self._login()
        with tempfile.TemporaryDirectory(dir=os.environ["DATA_DIR"]) as folder:
            cfg_path = Path(folder) / "local.yaml"
            cfg = {
                "site": {"id": "S1", "name": "Test"},
                "cameras": [
                    {
                        "id": "CAM01",
                        "name": "Front",
                        "rtsp_url": "rtsp://admin:SuperSecret123@192.168.1.20/stream1",
                        "enabled": True,
                        "processing_fps": 5,
                    }
                ],
                "notifications": {
                    "email": {"enabled": False, "password": "smtp-secret-pw"},
                    "telegram": {"enabled": False, "bot_token": "tg-token-999"},
                    "mqtt": {"enabled": False, "password": "mqtt-secret-pw"},
                    "webhook": {"enabled": False, "auth_header": "Bearer hook-secret"},
                },
            }
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with patch.object(server, "CONFIG_PATH", str(cfg_path)), \
                 patch("app.core.config.CONFIG_PATH", str(cfg_path)):
                server._reload_settings()

                cam_resp = self.client.get("/api/v1/cameras").json()
                self.assertNotIn("SuperSecret123", cam_resp[0]["rtsp_url"])
                self.assertIn("****@", cam_resp[0]["rtsp_url"])

                cfg_resp = self.client.get("/api/v1/config").json()
                self.assertNotIn("SuperSecret123", cfg_resp["cameras"][0]["rtsp_url"])
                self.assertEqual(cfg_resp["notifications"]["email"]["password"], "********")
                self.assertEqual(cfg_resp["notifications"]["telegram"]["bot_token"], "********")

                notif_resp = self.client.get("/api/v1/config/notifications").json()
                self.assertEqual(notif_resp["mqtt"]["password"], "********")
                notif_resp["email"]["smtp_port"] = 465
                put_notif = self.client.put("/api/v1/config/notifications", json=notif_resp)
                self.assertEqual(put_notif.status_code, 200)

                cams_cfg = self.client.get("/api/v1/config/cameras").json()
                self.assertIn("****@", cams_cfg[0]["rtsp_url"])
                cams_cfg[0]["name"] = "Front Renamed"
                put_cams = self.client.put("/api/v1/config/cameras", json=cams_cfg)
                self.assertEqual(put_cams.status_code, 200)

                saved = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                self.assertTrue(str(saved["cameras"][0]["rtsp_url"]).startswith("enc:v1:"))
                self.assertNotIn("SuperSecret123", saved["cameras"][0]["rtsp_url"])
                self.assertTrue(str(saved["notifications"]["email"]["password"]).startswith("enc:v1:"))
                self.assertTrue(str(saved["notifications"]["telegram"]["bot_token"]).startswith("enc:v1:"))
                self.assertTrue(str(saved["notifications"]["mqtt"]["password"]).startswith("enc:v1:"))
                self.assertTrue(str(saved["notifications"]["webhook"]["auth_header"]).startswith("enc:v1:"))

                loaded = load_config(str(cfg_path))
                self.assertEqual(
                    loaded.cameras[0].rtsp_url,
                    "rtsp://admin:SuperSecret123@192.168.1.20/stream1",
                )
                self.assertEqual(loaded.notifications.email.password, "smtp-secret-pw")
                self.assertEqual(loaded.notifications.telegram.bot_token, "tg-token-999")
                self.assertEqual(loaded.notifications.mqtt.password, "mqtt-secret-pw")
                self.assertEqual(loaded.notifications.webhook.auth_header, "Bearer hook-secret")

                # Re-restore global default config after patched CONFIG_PATH exits
            server._reload_settings()

    def test_delete_snapshot_invalid_path_returns_400_and_like_escapes(self):
        from app.storage.database import SessionLocal, EventDB, IncidentSightingDB

        self._login()
        bad = self.client.delete("/api/v1/snapshots/a")
        self.assertEqual(bad.status_code, 400)

        eid = f"EVT-LIKE-{os.getpid()}"
        with SessionLocal() as db:
            db.query(EventDB).filter(EventDB.event_id == eid).delete()
            db.add(
                EventDB(
                    event_id=eid,
                    camera_id="CAM_LIKE",
                    object_id=1,
                    object_type="person",
                    class_name="person",
                    person_name="Alice_normal",
                    start_time=2000.0,
                    end_time=2001.0,
                )
            )
            db.commit()
        try:
            # Literal '%' must not match Alice_normal as a SQL wildcard
            res_pct = self.client.get("/api/v1/events/forensic-search?class_name=%25&camera_id=CAM_LIKE")
            self.assertEqual(res_pct.status_code, 200)
            self.assertEqual(res_pct.json()["total"], 0)
        finally:
            with SessionLocal() as db:
                db.query(IncidentSightingDB).filter(IncidentSightingDB.event_id == eid).delete()
                db.query(EventDB).filter(EventDB.event_id == eid).delete()
                db.commit()

    def test_people_decode_rejects_decompression_bomb(self):
        from PIL import Image
        from app.api.people import _decode_bounded_image

        buf = io.BytesIO()
        # Craft a tiny valid PNG whose PIL dimensions stay valid vs spoofed big header
        Image.new("RGB", (4001, 4001)).save(buf, format="PNG")
        with self.assertRaises(ValueError):
            _decode_bounded_image(buf.getvalue())

    def test_health_monitor_hides_disabled_camera_alerts(self):
        from app.health.monitor import HealthMonitor
        from app.core.config import CameraConfig, settings

        hm = HealthMonitor()
        hm._alerts["camera:DIS-CAM"] = {"active": True, "last_sent": 100.0}
        hm._alerts["disk"] = {"active": True, "last_sent": 100.0}
        disabled = CameraConfig(id="DIS-CAM", name="Disabled", rtsp_url="rtsp://example", enabled=False)
        with patch.object(settings, "cameras", [disabled]):
            active = {a["alert"] for a in hm.active_alerts()}
        self.assertNotIn("camera:DIS-CAM", active)
        self.assertIn("disk", active)

    def test_hailo_engine_reuses_single_executor_worker(self):
        import threading
        from app.ai.hailo import HailoInferenceEngine

        eng = HailoInferenceEngine("dummy.hef")
        seen_threads = set()

        def fake_detect(frame, threshold):
            seen_threads.add(threading.get_ident())
            return []

        with patch.object(eng, "_detect", side_effect=fake_detect):
            for _ in range(5):
                eng.detect(np.zeros((10, 10, 3), dtype=np.uint8))
        eng.stop()
        self.assertEqual(len(seen_threads), 1)

    def test_priority_clip_pool_preempts_lower_severity(self):
        import heapq
        import main as main_mod

        pool = main_mod.PriorityClipPool(max_workers=1, max_queued=2)
        pool._workers_started = True  # inspect queue order deterministically without background drains

        self.assertTrue(pool.submit({"event_id": "evt-info-1"}, severity="info"))
        self.assertTrue(pool.submit({"event_id": "evt-low-1"}, severity="low"))
        self.assertEqual(pool.pending_count(), 2)

        # Lower-priority info event must be dropped when queue holds low + critical/info? Here low < info -> evt-info-1 evicted for critical
        self.assertTrue(pool.submit({"event_id": "evt-crit-1"}, severity="critical"))
        self.assertEqual(pool.pending_count(), 2)
        # Another info job must be rejected when higher/equal priority jobs fill the queue
        self.assertFalse(pool.submit({"event_id": "evt-info-2"}, severity="info"))

        ordered = []
        while pool._queue:
            ordered.append(heapq.heappop(pool._queue)[2]["event_id"])
        self.assertEqual(ordered[0], "evt-crit-1")
        self.assertEqual(ordered[1], "evt-low-1")

    def test_pose_hef_selection_matches_hailo_arch(self):
        import main as main_mod

        with tempfile.TemporaryDirectory() as tmp:
            h8_file = Path(tmp) / "yolov8s_pose_h8.hef"
            h8l_file = Path(tmp) / "yolov8s_pose_h8l_pi.hef"
            h8_file.write_bytes(b"h8")
            h8l_file.write_bytes(b"h8l")

            self.assertEqual(main_mod._select_pose_hef("h8l", [tmp]), str(h8l_file))
            self.assertEqual(main_mod._select_pose_hef("h8", [tmp]), str(h8_file))
            self.assertIsNone(main_mod._select_pose_hef("h10", [tmp]))

    def test_sqlite_foreign_keys_and_system_notifications(self):
        import sqlite3
        from sqlalchemy import create_engine, text
        from app.storage.database import (
            SessionLocal, EventDB, DetectionDB, IncidentSightingDB, NotificationHistoryDB,
        )
        from app.storage.migrations import run_migrations, _drop_decoupled_fks_if_sqlite

        with SessionLocal() as db:
            fk = db.execute(text("PRAGMA foreign_keys")).scalar()
            self.assertEqual(fk, 1)

            # Outbox "SYSTEM"/"TEST" notifications have no parent EventDB row and must still insert
            notif = NotificationHistoryDB(
                notification_id="NOTIF-SYS-TEST-1",
                event_id="SYSTEM",
                channel="email",
                status="sent",
                recipient="ops@example.com",
            )
            db.add(notif)
            db.commit()
            db.delete(notif)
            db.commit()

            evt = EventDB(
                event_id="EVT-FK-TEST-1",
                camera_id="CAM-FK",
                class_name="person",
                severity="high",
                confidence=0.9,
                start_time=1000.0,
            )
            db.add(evt)
            db.flush()
            db.add(DetectionDB(
                event_id="EVT-FK-TEST-1",
                camera_id="CAM-FK",
                object_id=1,
                frame_timestamp=1000.0,
                class_name="person",
                confidence=0.9,
                x=0.0,
                y=0.0,
                width=10.0,
                height=10.0,
            ))
            db.add(IncidentSightingDB(
                event_id="EVT-FK-TEST-1",
                incident_id="INC-FK-1",
                incident_start=1000.0,
                person_key="",
                person_window_start=1000.0,
            ))
            db.commit()

        self._login()
        res = self.client.delete("/api/v1/events/EVT-FK-TEST-1")
        self.assertEqual(res.status_code, 200)

        # Verify legacy schema migration strips decoupled FKs while keeping incident_sightings CASCADE FK
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript("""
                CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name VARCHAR, applied_at FLOAT);
                CREATE TABLE events (event_id VARCHAR PRIMARY KEY, camera_id VARCHAR, class_name VARCHAR, severity VARCHAR);
                CREATE TABLE persons (id VARCHAR PRIMARY KEY, name VARCHAR);
                CREATE TABLE detections (id INTEGER PRIMARY KEY AUTOINCREMENT, event_id VARCHAR REFERENCES events(event_id));
                CREATE TABLE face_vectors (id VARCHAR PRIMARY KEY, person_id VARCHAR REFERENCES persons(id), vector TEXT);
                CREATE TABLE appearance_profiles (id VARCHAR PRIMARY KEY, person_id VARCHAR REFERENCES persons(id), vector TEXT);
                CREATE TABLE incident_sightings (event_id VARCHAR PRIMARY KEY REFERENCES events(event_id) ON DELETE CASCADE, incident_id VARCHAR);
                CREATE TABLE notifications (notification_id VARCHAR NOT NULL PRIMARY KEY, event_id VARCHAR REFERENCES events(event_id), channel VARCHAR, status VARCHAR);
                INSERT INTO incident_sightings (event_id, incident_id) VALUES ('ORPHAN-EVT', 'INC-ORPHAN');
                INSERT INTO face_vectors (id, person_id, vector) VALUES ('fv-anon', 'anon-clu-1', '[1.0, 0.0]');
                INSERT INTO notifications (notification_id, event_id, channel, status) VALUES ('n1', 'ORPHAN-EVT', 'email', 'sent');
            """)
            conn.close()

            test_engine = create_engine(f"sqlite:///{db_path}")
            try:
                run_migrations(test_engine)
                _drop_decoupled_fks_if_sqlite(test_engine)
                with test_engine.connect() as c:
                    # Orphan incident sighting cleaned; anonymous face vector preserved; decoupled FKs dropped
                    self.assertEqual(c.execute(text("SELECT COUNT(*) FROM incident_sightings")).scalar(), 0)
                    self.assertEqual(c.execute(text("SELECT COUNT(*) FROM face_vectors")).scalar(), 1)
                    self.assertEqual(len(c.execute(text("PRAGMA foreign_key_list('notifications')")).fetchall()), 0)
                    self.assertEqual(len(c.execute(text("PRAGMA foreign_key_list('face_vectors')")).fetchall()), 0)
                    self.assertEqual(len(c.execute(text("PRAGMA foreign_key_list('appearance_profiles')")).fetchall()), 0)
                    self.assertEqual(len(c.execute(text("PRAGMA foreign_key_list('detections')")).fetchall()), 0)
                    self.assertEqual(len(c.execute(text("PRAGMA foreign_key_list('incident_sightings')")).fetchall()), 1)
            finally:
                test_engine.dispose()

    def test_diagnostics_zip_scrubs_secrets(self):
        import zipfile
        from app.api import server
        from app.core.config import load_config

        self._login()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "local.yaml"
            cfg_path.write_text(
                "cameras:\n"
                "  - id: CAM-DIAG\n"
                "    name: Diag Cam\n"
                "    rtsp_url: rtsp://admin:SuperSecretDiag@192.168.1.99/stream1\n"
                "    enabled: false\n"
                "notifications:\n"
                "  email:\n"
                "    enabled: false\n"
                "    password: diag-smtp-password\n",
                encoding="utf-8",
            )
            with patch.object(server, "CONFIG_PATH", str(cfg_path)), \
                 patch("app.core.config.CONFIG_PATH", str(cfg_path)):
                res = self.client.get("/api/v1/system/diagnostics")
                self.assertEqual(res.status_code, 200)
                self.assertIn("application/zip", res.headers.get("content-type", ""))
                with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
                    names = set(zf.namelist())
                    self.assertTrue({"manifest.json", "health.json", "storage.json", "config_scrubbed.json", "db_counts.json"}.issubset(names))
                    scrubbed = zf.read("config_scrubbed.json").decode("utf-8")
                    self.assertNotIn("SuperSecretDiag", scrubbed)
                    self.assertNotIn("diag-smtp-password", scrubbed)

    def test_media_proxy_auth_validation_and_location_rewrite(self):
        import httpx
        from app.core.config import CameraConfig
        import app.core.config as config_mod

        unauth = self.client.get("/api/v1/media/webrtc/CAM-001/")
        self.assertEqual(unauth.status_code, 401)

        self._login()
        fake_cam = CameraConfig(id="CAM-PROXY", name="Proxy Cam", rtsp_url="rtsp://192.168.1.10/s1", enabled=True)
        disabled_cam = CameraConfig(id="CAM-OFF", name="Disabled", rtsp_url="rtsp://192.168.1.10/s2", enabled=False)

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            async def request(self, method, url, headers=None, content=None):
                if url.endswith("/whep"):
                    return httpx.Response(
                        201,
                        headers={"Location": "/CAM-PROXY/whep/sess-99", "Content-Type": "application/sdp"},
                        content=b"v=0\r\n",
                    )
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/html; charset=utf-8"},
                    content=b"<html><script>console.log(1)</script></html>",
                )

        with patch.object(config_mod.settings, "cameras", [fake_cam, disabled_cam]), \
             patch("app.api.server.httpx.AsyncClient", FakeAsyncClient):
            self.assertEqual(self.client.get("/api/v1/media/rtsp/CAM-PROXY/").status_code, 404)
            self.assertEqual(self.client.get("/api/v1/media/webrtc/CAM-OFF/").status_code, 404)
            self.assertEqual(self.client.get("/api/v1/media/webrtc/CAM-PROXY/%2e%2e/etc/passwd").status_code, 400)

            redir = self.client.get("/api/v1/media/webrtc/CAM-PROXY", follow_redirects=False)
            self.assertEqual(redir.status_code, 307)
            self.assertEqual(redir.headers["location"], "/api/v1/media/webrtc/CAM-PROXY/")

            html_resp = self.client.get("/api/v1/media/webrtc/CAM-PROXY/")
            self.assertEqual(html_resp.status_code, 200)
            self.assertIn("'unsafe-inline'", html_resp.headers.get("content-security-policy", ""))

            whep_resp = self.client.post("/api/v1/media/webrtc/CAM-PROXY/whep", content=b"offer")
            self.assertEqual(whep_resp.status_code, 201)
            self.assertEqual(whep_resp.headers["location"], "/api/v1/media/webrtc/CAM-PROXY/whep/sess-99")

    def test_vectorized_face_search_buckets_and_ranking(self):
        from app.storage.database import SessionLocal, PersonDB, FaceVectorDB
        from app.api.people import _get_face_search_buckets, _face_search_cache

        pid_a, pid_b = "PER-VEC-A", "PER-VEC-B"
        vec_a = [1.0, 0.0, 0.0, 0.0]
        vec_b = [0.0, 1.0, 0.0, 0.0]
        with SessionLocal() as db:
            db.query(FaceVectorDB).filter(FaceVectorDB.person_id.in_([pid_a, pid_b])).delete(synchronize_session=False)
            db.query(PersonDB).filter(PersonDB.id.in_([pid_a, pid_b])).delete(synchronize_session=False)
            db.commit()
            db.add_all([
                PersonDB(id=pid_a, name="Alice Vec", created_at=10.0, last_seen=10.0),
                PersonDB(id=pid_b, name="Bob Vec", created_at=10.0, last_seen=10.0),
                FaceVectorDB(id="FV-A", person_id=pid_a, vector=json.dumps(vec_a), camera_id="CAM-1", event_id="E1", created_at=10.0),
                FaceVectorDB(id="FV-B", person_id=pid_b, vector=json.dumps(vec_b), camera_id="CAM-1", event_id="E2", created_at=10.0),
            ])
            db.commit()
            _face_search_cache["sig"] = None
            try:
                buckets = _get_face_search_buckets(db)
                self.assertIn(4, buckets)
                mat, meta = buckets[4]
                q = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
                q = q / np.linalg.norm(q)
                sims = mat @ q
                best_idx = int(np.argmax(sims))
                self.assertEqual(meta[best_idx][0], pid_a)
            finally:
                db.query(FaceVectorDB).filter(FaceVectorDB.person_id.in_([pid_a, pid_b])).delete(synchronize_session=False)
                db.query(PersonDB).filter(PersonDB.id.in_([pid_a, pid_b])).delete(synchronize_session=False)
                db.commit()
                _face_search_cache["sig"] = None


if __name__ == "__main__":
    unittest.main()
