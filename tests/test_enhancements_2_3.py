import os
import sys
import io
import time
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ['JWT_SECRET'] = 'test-secret-' * 4
os.environ['ADMIN_PASSWORD'] = 'test-password-12345'
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

from app.core.config import ZoneConfig
from app.ai.zones import ZoneEvaluator
from app.storage.cleanup import StorageMaintenanceWorker
from app.api.server import app


class Enhancements2and3Tests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        # Login using OAuth2 form data
        res = self.client.post('/api/v1/auth/login', data={'username': 'admin', 'password': os.environ['ADMIN_PASSWORD']})
        self.assertEqual(res.status_code, 200)
        self.token = res.json().get('access_token')
        self.auth_headers = {'Authorization': f'Bearer {self.token}'}

    def test_zone_loitering_dwell_detection(self):
        # Inclusion zone covering normalized box [0.0, 0.0, 0.6, 0.6]
        zone = ZoneConfig(
            id="zone_loiter",
            name="Restricted Area",
            points=[[0.0, 0.0], [0.6, 0.0], [0.6, 0.6], [0.0, 0.6]],
            type="inclusion",
            loitering_seconds=3,
            enabled=True
        )
        bbox = [100, 100, 100, 100]  # inside 1000x1000 frame
        now = time.time()

        # Frame 1: Object 42 first enters - should NOT trigger alert yet (dwell < 3s)
        allowed, zid, zname = ZoneEvaluator.evaluate_detection_zones(
            bbox, "person", [zone], (1000, 1000), object_id=42, timestamp=now
        )
        self.assertFalse(allowed)

        # Frame 2: Object 42 at now + 1.5s - still below 3s threshold
        allowed, zid, zname = ZoneEvaluator.evaluate_detection_zones(
            bbox, "person", [zone], (1000, 1000), object_id=42, timestamp=now + 1.5
        )
        self.assertFalse(allowed)

        # Frame 3: Object 42 at now + 3.2s - threshold exceeded, triggers alert!
        allowed, zid, zname = ZoneEvaluator.evaluate_detection_zones(
            bbox, "person", [zone], (1000, 1000), object_id=42, timestamp=now + 3.2
        )
        self.assertTrue(allowed)
        self.assertIsNotNone(zname)
        self.assertIn("Loitering", zname)

    def test_thermal_duty_cycle_flag_in_health_and_metrics(self):
        self.client.cookies.clear()
        self.assertEqual(self.client.get('/api/v1/system/health').status_code, 401)
        self.assertEqual(self.client.get('/healthz').status_code, 200)
        res = self.client.get('/api/v1/system/health', headers=self.auth_headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("metrics", data)
        self.assertIn("thermal_throttling", data["metrics"])
        self.assertIsInstance(data["metrics"]["thermal_throttling"], bool)

        res_metrics = self.client.get('/api/v1/system/metrics', headers=self.auth_headers)
        self.assertEqual(res_metrics.status_code, 200)
        metrics_data = res_metrics.json()
        self.assertIn("thermal_throttling", metrics_data)
        self.assertIsInstance(metrics_data["thermal_throttling"], bool)

    def test_storage_cleanup_now_and_auto_purge_api(self):
        worker = StorageMaintenanceWorker()
        res = worker.cleanup_now()
        self.assertEqual(res.get("status"), "ok")
        self.assertIn("deleted_events", res)
        self.assertIn("disk_usage_before", res)

        # Test POST /api/v1/system/storage/auto-purge
        api_res = self.client.post('/api/v1/system/storage/auto-purge', headers=self.auth_headers)
        self.assertEqual(api_res.status_code, 200)
        api_data = api_res.json()
        self.assertEqual(api_data.get("status"), "ok")

    def test_backup_download_and_restore_cycle(self):
        # 1. Download backup archive
        backup_res = self.client.get('/api/v1/system/backup', headers=self.auth_headers)
        self.assertEqual(backup_res.status_code, 200)
        self.assertEqual(backup_res.headers.get("content-type"), "application/gzip")
        backup_bytes = backup_res.content

        # Verify archive contains manifest.json
        buf = io.BytesIO(backup_bytes)
        with tarfile.open(fileobj=buf, mode="r:gz") as tar:
            names = tar.getnames()
            self.assertIn("manifest.json", names)

        # 2. Test restore with the valid backup archive
        files = {
            'archive': ('test_backup.tar.gz', backup_bytes, 'application/gzip')
        }
        restore_res = self.client.post('/api/v1/system/restore', files=files, headers=self.auth_headers)
        self.assertEqual(restore_res.status_code, 200)
        restore_data = restore_res.json()
        self.assertEqual(restore_data.get("status"), "ok")
        self.assertIn("restored_items", restore_data)

    def test_restore_rejects_path_traversal_zip_slip(self):
        # Construct malicious tar.gz with path traversal member
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            fake_content = b"malicious payload"
            ti = tarfile.TarInfo(name="../../evil.txt")
            ti.size = len(fake_content)
            ti.mtime = int(time.time())
            tar.addfile(ti, io.BytesIO(fake_content))

        buf.seek(0)
        files = {
            'archive': ('slip.tar.gz', buf.getvalue(), 'application/gzip')
        }
        res = self.client.post('/api/v1/system/restore', files=files, headers=self.auth_headers)
        self.assertEqual(res.status_code, 400)
        self.assertIn("Malicious archive member", res.json().get("detail", ""))


    def test_sliding_session_extension(self):
        from app.api.auth import _sessions, _sessions_lock
        import jwt
        token_payload = jwt.decode(self.token, options={"verify_signature": False})
        jti = token_payload.get("jti")
        self.assertIsNotNone(jti)
        
        with _sessions_lock:
            old_expiry, user = _sessions[jti]
            _sessions[jti] = (time.time() + 10, user)

        res = self.client.get('/api/v1/auth/verify', headers=self.auth_headers)
        self.assertEqual(res.status_code, 200)

        with _sessions_lock:
            new_expiry, _ = _sessions[jti]
            self.assertGreater(new_expiry, time.time() + 60)

    def test_bulk_storage_purge(self):
        from app.storage.database import SessionLocal, EventDB, DetectionDB
        import uuid
        worker = StorageMaintenanceWorker()
        cutoff = time.time() - 1000
        e_id1 = f"bulk-test-{uuid.uuid4().hex[:8]}"
        e_id2 = f"bulk-test-{uuid.uuid4().hex[:8]}"
        with SessionLocal() as db:
            db.add(EventDB(event_id=e_id1, camera_id="cam1", start_time=cutoff - 500, end_time=cutoff - 490, status="CONFIRMED", class_name="person"))
            db.add(EventDB(event_id=e_id2, camera_id="cam1", start_time=cutoff - 400, end_time=cutoff - 390, status="CONFIRMED", class_name="person"))
            db.add(DetectionDB(event_id=e_id1, class_name="person", confidence=0.9, frame_timestamp=cutoff - 500))
            db.commit()

        with SessionLocal() as db:
            purged = worker._purge_events_before(db, cutoff)
            self.assertGreaterEqual(purged, 2)
            remaining = db.query(EventDB).filter(EventDB.event_id.in_([e_id1, e_id2])).count()
            self.assertEqual(remaining, 0)
            det_remaining = db.query(DetectionDB).filter(DetectionDB.event_id == e_id1).count()
            self.assertEqual(det_remaining, 0)

    def test_orphan_sweep_keeps_clean_snapshot_sibling(self):
        """The clean (_raw) photo shares an event id but has no DB column.

        The dashboard toggles to it from <snapshot>_raw.jpg, so the orphan sweep
        must keep it alive with its annotated snapshot instead of deleting it a
        day later while leaving the event behind.
        """
        import tempfile
        import uuid
        from app.storage.database import SessionLocal, EventDB

        worker = StorageMaintenanceWorker()
        event_id = f"sweep-test-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory() as folder:
            media = Path(folder) / '2026' / '01' / '01' / 'cam1'
            media.mkdir(parents=True)
            snapshot = media / f'{event_id}.jpg'
            clean = media / f'{event_id}_raw.jpg'
            orphan = media / 'unreferenced.jpg'
            for path in (snapshot, clean, orphan):
                path.write_bytes(b'x' * 64)
            old = time.time() - 3 * 86400
            for path in (snapshot, clean, orphan):
                os.utime(path, (old, old))
            try:
                with SessionLocal() as db:
                    db.add(EventDB(event_id=event_id, camera_id='cam1', class_name='person',
                                   start_time=time.time(), status='CONFIRMED',
                                   snapshot_path=snapshot.relative_to(folder).as_posix()))
                    db.commit()
                    worker.snapshot_dir = folder
                    removed = worker._sweep_orphan_media(db)
                self.assertTrue(snapshot.exists())
                self.assertTrue(clean.exists(), 'clean photo must survive the orphan sweep')
                self.assertFalse(orphan.exists())
                self.assertEqual(removed, 1)
            finally:
                with SessionLocal() as db:
                    db.query(EventDB).filter(EventDB.event_id == event_id).delete()
                    db.commit()

    def test_restart_reports_when_not_managed_by_systemd(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('INVOCATION_ID', None)
            os.environ.pop('NOTIFY_SOCKET', None)
            res = self.client.post('/api/v1/system/restart', headers=self.auth_headers)
        self.assertEqual(res.status_code, 409)
        self.assertIn('systemd', res.json()['detail'])

    def test_restart_exits_for_systemd_to_restart_the_unit(self):
        import threading as _threading
        import app.api.server as server_module

        called = _threading.Event()
        with patch.dict(os.environ, {'INVOCATION_ID': 'test-invocation'}), \
             patch.object(server_module, '_exit_for_systemd_restart', called.set):
            res = self.client.post('/api/v1/system/restart', headers=self.auth_headers)
            self.assertEqual(res.status_code, 200, res.text)
            self.assertTrue(called.wait(2))

    def test_purge_data_clears_events_and_pending_notifications(self):
        import uuid
        from app.storage.database import SessionLocal, EventDB, NotificationOutboxDB

        event_id = f'purge-test-{uuid.uuid4().hex[:8]}'
        now = time.time()
        with SessionLocal() as db:
            db.add(EventDB(event_id=event_id, camera_id='cam1', class_name='person',
                           start_time=now, status='CONFIRMED'))
            db.add(NotificationOutboxDB(event_id=event_id, channel='email', payload='{}',
                                        status='pending', next_attempt_at=now,
                                        created_at=now, updated_at=now))
            db.commit()

        res = self.client.post('/api/v1/system/purge-data',
                               json={'password': os.environ['ADMIN_PASSWORD']},
                               headers=self.auth_headers)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertGreaterEqual(res.json()['deleted_events'], 1)
        with SessionLocal() as db:
            self.assertEqual(db.query(EventDB).filter_by(event_id=event_id).count(), 0)
            self.assertEqual(db.query(NotificationOutboxDB).filter_by(event_id=event_id).count(), 0)

    def test_corrupt_database_is_preserved_and_rebuilt(self):
        import sqlite3 as sqlite_module
        import tempfile
        from sqlalchemy import create_engine
        from app.storage import database as database_module

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'corrupt.db')
            raw = sqlite_module.connect(path)
            raw.execute('CREATE TABLE sample (id INTEGER PRIMARY KEY, value TEXT)')
            raw.executemany('INSERT INTO sample (value) VALUES (?)', [('x' * 200,)] * 200)
            raw.commit()
            raw.close()
            with open(path, 'r+b') as handle:
                handle.seek(4096)
                handle.write(b'\xff' * 4096)

            broken = create_engine(f'sqlite:///{path}')
            ok, detail = database_module.sqlite_quick_check(broken)
            self.assertFalse(ok, f'corruption was not detected: {detail}')

            outcome = database_module.recover_sqlite_database(broken, path, detail)
            self.assertIn(outcome, ('salvaged', 'rebuilt'))
            backups = [name for name in os.listdir(folder) if '.corrupt-' in name]
            self.assertEqual(len(backups), 1)
            self.assertGreater(os.path.getsize(os.path.join(folder, backups[0])), 0)

            rebuilt = create_engine(f'sqlite:///{path}')
            self.assertTrue(database_module.sqlite_quick_check(rebuilt)[0])
            rebuilt.dispose()
            broken.dispose()


if __name__ == '__main__':
    unittest.main()
