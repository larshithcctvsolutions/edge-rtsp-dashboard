import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
runtime_dir = Path(__file__).resolve().parents[1] / 'runtime'
runtime_dir.mkdir(exist_ok=True)
if 'DATA_DIR' not in os.environ:
    os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir)
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

from app.storage.cleanup import (StorageMaintenanceWorker, event_media_paths,
                                 prune_empty_directories, prune_runtime_artifacts,
                                 remove_media_file)


class EventMediaPathTests(unittest.TestCase):
    def test_snapshot_expands_to_clean_photo_and_clip(self):
        self.assertEqual(
            event_media_paths('2026/11/11/CAM04/E1.jpg', '2026/11/11/CAM04/E1.mp4'),
            ['2026/11/11/CAM04/E1.jpg',
             '2026/11/11/CAM04/E1_raw.jpg',
             '2026/11/11/CAM04/E1.mp4'])

    def test_clean_photo_path_normalises_to_the_same_set(self):
        paths = event_media_paths('2026/11/11/CAM04/E1_raw.jpg')
        self.assertIn('2026/11/11/CAM04/E1.jpg', paths)
        self.assertIn('2026/11/11/CAM04/E1_raw.jpg', paths)
        self.assertNotIn('2026/11/11/CAM04/E1_raw_raw.jpg', paths)

    def test_missing_snapshot_keeps_known_clip(self):
        self.assertEqual(event_media_paths(None, '2026/11/11/CAM04/E1.mp4'),
                         ['2026/11/11/CAM04/E1.mp4'])


class MediaRemovalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_event_delete_removes_snapshot_clean_photo_and_clip(self):
        camera_dir = self.root / '2026/11/11/CAM04'
        camera_dir.mkdir(parents=True)
        for name in ('E1.jpg', 'E1_raw.jpg', 'E1.mp4'):
            (camera_dir / name).write_bytes(b'x')

        worker = StorageMaintenanceWorker()
        worker.snapshot_dir = str(self.root)
        event = SimpleNamespace(snapshot_path='2026/11/11/CAM04/E1.jpg',
                                clip_path=None)
        removed = sorted(worker.delete_event_media(event))

        self.assertEqual(removed, ['2026/11/11/CAM04/E1.jpg',
                                   '2026/11/11/CAM04/E1.mp4',
                                   '2026/11/11/CAM04/E1_raw.jpg'])
        self.assertEqual(list(camera_dir.iterdir()), [])

    def test_removal_cannot_escape_the_media_root(self):
        outside = self.root.parent / 'outside-test.jpg'
        outside.write_bytes(b'x')
        try:
            self.assertFalse(remove_media_file(self.root / 'sub', '../../outside-test.jpg'))
            self.assertTrue(outside.exists())
        finally:
            outside.unlink(missing_ok=True)

    def test_prune_empty_directories_keeps_root_and_media(self):
        (self.root / '2026/11/11/CAM04').mkdir(parents=True)
        kept = self.root / '2026/11/12/CAM05'
        kept.mkdir(parents=True)
        (kept / 'E2.jpg').write_bytes(b'x')

        removed = prune_empty_directories(self.root)

        # CAM04 and its now-empty 2026/11/11 parent go; 2026/11 stays because
        # the 12 branch still holds media.
        self.assertEqual(removed, 2)
        self.assertTrue(self.root.is_dir())
        self.assertFalse((self.root / '2026/11/11').exists())
        self.assertTrue((self.root / '2026/11/12').is_dir())
        self.assertTrue((kept / 'E2.jpg').exists())

    def test_prune_runtime_artifacts_only_drops_stale_items(self):
        scratch = self.root / 'runtime'
        scratch.mkdir()
        stale_scratch = scratch / 'edge-tests-old'
        fresh_scratch = scratch / 'edge-tests-new'
        stale_scratch.mkdir()
        fresh_scratch.mkdir()
        db_dir = self.root / 'database'
        db_dir.mkdir()
        stale_db = db_dir / 'edge_rtsp.db.malformed'
        fresh_db = db_dir / 'edge_rtsp.db.corrupt-20260101'
        stale_db.write_bytes(b'x')
        fresh_db.write_bytes(b'x')

        now = time.time()
        old = now - 10 * 86400
        os.utime(stale_scratch, (old, old))
        os.utime(stale_db, (old, old))
        fresh = now - 3600
        os.utime(fresh_scratch, (fresh, fresh))
        os.utime(fresh_db, (fresh, fresh))

        removed = prune_runtime_artifacts(scratch, db_dir / 'edge_rtsp.db', now=now)

        self.assertEqual(removed, 2)
        self.assertFalse(stale_scratch.exists())
        self.assertTrue(fresh_scratch.exists())
        self.assertFalse(stale_db.exists())
        self.assertTrue(fresh_db.exists())


if __name__ == '__main__':
    unittest.main()
