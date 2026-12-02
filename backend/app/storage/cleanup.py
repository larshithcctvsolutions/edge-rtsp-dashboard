import os
import shutil
import time
import threading
import psutil
from pathlib import Path
from datetime import datetime, timedelta
from app.core.config import PROJECT_ROOT, settings
from sqlalchemy import text
from app.storage.database import (DB_PATH, SessionLocal, EventDB, DetectionDB,
                                 NotificationHistoryDB, IncidentSightingDB, engine)

# Superseded database copies kept as insurance after an automatic repair, and
# scratch folders left behind by test runs. Both are disposable.
ARTIFACT_RETENTION_DAYS = 7
SCRATCH_RETENTION_HOURS = 24


def event_media_paths(snapshot_path, clip_path=None):
    """Every media file an event owns, as paths relative to the media root.

    An event writes three files: the JPEG snapshot, the clean ``_raw`` sibling
    the gallery toggle loads, and an MP4 clip. Older rows can miss ``clip_path``
    because an async DB update was lost, so the clip name is derived from the
    snapshot too. Deleting only one of them is what left files behind.
    """
    relative = []
    if snapshot_path:
        snapshot_path = str(snapshot_path)
        relative.append(snapshot_path)
        lowered = snapshot_path.lower()
        if lowered.endswith('_raw.jpg'):
            stem = snapshot_path[:-8]
            relative.extend([stem + '.jpg', stem + '.mp4'])
        elif lowered.endswith('.jpg'):
            stem = snapshot_path[:-4]
            relative.extend([stem + '_raw.jpg', stem + '.mp4'])
        if lowered.endswith(('-clear.jpg', '-clear_raw.jpg')):
            original = snapshot_path[:lowered.rfind('-clear')]
            relative.extend([original + '.jpg', original + '_raw.jpg', original + '.mp4'])
    if clip_path:
        relative.append(str(clip_path))
    unique = []
    for path in relative:
        if path and path not in unique:
            unique.append(path)
    return unique


def remove_media_file(root, relative_path):
    """Unlink one media file inside ``root``; never escape the media root."""
    if not relative_path:
        return False
    try:
        root = Path(root).resolve()
        target = (root / str(relative_path)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return False
        target.unlink()
        return True
    except (OSError, ValueError) as exc:
        print(f"[Storage Cleanup] Could not remove {relative_path}: {exc}")
        return False


def prune_empty_directories(root) -> int:
    """Remove date/camera folders left empty after their media was deleted."""
    try:
        root = Path(root).resolve()
    except OSError:
        return 0
    if not root.is_dir():
        return 0
    removed = 0
    for current, _dirnames, _filenames in os.walk(root, topdown=False):
        path = Path(current)
        if path == root:
            continue
        try:
            if not any(path.iterdir()):
                path.rmdir()
                removed += 1
        except OSError:
            continue
    return removed


def prune_runtime_artifacts(runtime_dir=None, db_path=None, now=None) -> int:
    """Delete stale files this appliance created and no longer needs.

    Only app-owned scratch data is touched: abandoned ``edge-tests-*`` folders,
    superseded ``snapshots_purge_*`` directories from previous purge cycles,
    deploy backups, and database copies superseded by a repair (``*.corrupt-*``, ``*.malformed``).
    Live media, configuration and the active database are never removed.
    """
    now = time.time() if now is None else now
    removed = 0
    if runtime_dir:
        runtime_dir = Path(runtime_dir)
        if runtime_dir.is_dir():
            # 1. Clean abandoned purge directories from previous interrupted purges
            for path in runtime_dir.glob('snapshots_purge_*'):
                try:
                    if path.is_dir():
                        shutil.rmtree(path, ignore_errors=True)
                        removed += 1
                except OSError:
                    continue

            # 2. Clean scratch test directories older than retention cutoff
            scratch_cutoff = now - SCRATCH_RETENTION_HOURS * 3600
            for path in runtime_dir.glob('edge-tests-*'):
                try:
                    if path.is_dir() and path.stat().st_mtime < scratch_cutoff:
                        shutil.rmtree(path, ignore_errors=True)
                        removed += 1
                except OSError:
                    continue
    if db_path:
        db_path = Path(db_path)
        if db_path.parent.is_dir():
            cutoff = now - ARTIFACT_RETENTION_DAYS * 86400
            for suffix in ('.corrupt-*', '.malformed', '.malformed-*'):
                for path in db_path.parent.glob(db_path.name + suffix):
                    try:
                        if path.is_file() and path.stat().st_mtime < cutoff:
                            path.unlink()
                            removed += 1
                    except OSError:
                        continue
            # Also clean deploy-backups if present
            deploy_backups = db_path.parent.parent / 'deploy-backups'
            if deploy_backups.is_dir():
                try:
                    shutil.rmtree(deploy_backups, ignore_errors=True)
                    removed += 1
                except OSError:
                    pass
    return removed

class StorageMaintenanceWorker:
    def __init__(self):
        self.running = False
        self.check_interval = 3600 # Check every hour
        self.retention_days = settings.storage.retention_days
        self.max_disk_percent = settings.storage.max_disk_usage_percent
        self.snapshot_dir = settings.storage.snapshot_directory

    def _delete_file(self, filepath):
        try:
            root = Path(self.snapshot_dir).resolve()
            full_path = (root / filepath).resolve()
            if not full_path.is_relative_to(root):
                return False
            if os.path.exists(full_path):
                os.remove(full_path)
                return True
        except Exception as e:
            print(f"[Storage Cleanup] Error deleting {filepath}: {e}")
        return False

    def delete_event_media(self, event) -> list:
        """Delete every file an event owns and return the paths that went away.

        Shared by the retention worker, the events API and the snapshots API so
        all three delete exactly the same set: JPEG, clean ``_raw`` JPEG, clip.
        """
        root = Path(self.snapshot_dir).resolve()
        removed = []
        for relative_path in event_media_paths(getattr(event, "snapshot_path", None),
                                               getattr(event, "clip_path", None)):
            if remove_media_file(root, relative_path):
                removed.append(relative_path)
        return removed

    def _delete_event_media(self, event):
        """Remove JPEG snapshot, clean raw snapshot, and MP4 clip for an event."""
        return bool(self.delete_event_media(event))

    def _prune_artifacts(self) -> dict:
        """Drop empty media folders and the app's own superseded scratch files."""
        empty_dirs = prune_empty_directories(self.snapshot_dir)
        stale = prune_runtime_artifacts(runtime_dir=PROJECT_ROOT / 'runtime',
                                        db_path=DB_PATH)
        if empty_dirs or stale:
            print(f"[Storage Cleanup] Pruned {empty_dirs} empty media folders and "
                  f"{stale} stale artifacts.")
        return {'empty_media_dirs': empty_dirs, 'stale_artifacts': stale}

    def _purge_events_before(self, db, cutoff_time) -> int:
        """Delete events in bounded batches so a large retention backlog does
        not load the whole table into memory on a 4 GB edge device."""
        removed = 0
        while True:
            batch = (
                db.query(EventDB)
                .filter(EventDB.start_time < cutoff_time)
                .order_by(EventDB.start_time.asc())
                .limit(500)
                .all()
            )
            if not batch:
                break
            e_ids = [event.event_id for event in batch]
            for event in batch:
                self._delete_event_media(event)
            db.query(IncidentSightingDB).filter(IncidentSightingDB.event_id.in_(e_ids)).delete(synchronize_session=False)
            db.query(DetectionDB).filter(DetectionDB.event_id.in_(e_ids)).delete(synchronize_session=False)
            db.query(NotificationHistoryDB).filter(NotificationHistoryDB.event_id.in_(e_ids)).delete(synchronize_session=False)
            db.query(EventDB).filter(EventDB.event_id.in_(e_ids)).delete(synchronize_session=False)
            db.commit()
            removed += len(batch)
            if len(batch) < 500:
                break
        return removed

    def _sweep_orphan_media(self, db) -> int:
        """Remove media with no DB row left behind by crashes or failed
        conversions. Files younger than 24 h are kept: they may still be in
        the middle of being written."""
        root = Path(self.snapshot_dir).resolve()
        if not root.is_dir():
            return 0

        referenced = set()

        def _add_reference(value):
            """Remember a DB media path, plus its clean (_raw) snapshot sibling.

            Only snapshot_path and clip_path are columns, but the dashboard's
            clean-photo toggle loads ``<snapshot>_raw.jpg``. Without registering
            that sibling here the orphan sweep deleted it a day after the event.
            """
            if not value:
                return
            normalized = str(value).replace("\\", "/").lstrip("/")
            candidates = [normalized]
            try:
                candidates.append(str((root / normalized).resolve().relative_to(root)).replace("\\", "/"))
            except (ValueError, OSError):
                pass
            for candidate in candidates:
                referenced.add(candidate)
                if candidate.lower().endswith(".jpg"):
                    referenced.add(candidate[:-4] + "_raw.jpg")

        for snap, clip in db.query(EventDB.snapshot_path, EventDB.clip_path).yield_per(2000):
            _add_reference(snap)
            _add_reference(clip)

        # Files older than 300s (5 minutes) with no database record are true orphans
        # (e.g. from deleted events or aborted clip tasks). 300s grace allows
        # in-flight clip writers to finish encoding and commit their DB row.
        cutoff = time.time() - 300
        empty_grace = time.time() - 60
        removed = 0
        for pattern in ("*.mp4", "*.jpg", "*.jpeg", "*.png"):
            for path in root.rglob(pattern):
                try:
                    if not path.is_file():
                        continue
                    stat = path.stat()
                    rel = path.relative_to(root).as_posix()
                    if rel in referenced:
                        continue
                    # A zero-byte clip is a failed/aborted write, not media.
                    # Remove it after a short grace instead of waiting a day.
                    if stat.st_size == 0:
                        if stat.st_mtime <= empty_grace:
                            path.unlink()
                            removed += 1
                        continue
                    if stat.st_mtime > cutoff:
                        continue
                    path.unlink()
                    removed += 1
                except OSError as exc:
                    print(f"[Storage Cleanup] Could not remove orphan {path}: {exc}")
        if removed:
            print(f"[Storage Cleanup] Removed {removed} orphaned media files.")
        return removed

    def perform_cleanup(self):
        try:
            self.retention_days = settings.storage.retention_days
            self.max_disk_percent = settings.storage.max_disk_usage_percent
            self.snapshot_dir = settings.storage.snapshot_directory
            os.makedirs(self.snapshot_dir, exist_ok=True)
            print("[Storage Cleanup] Starting routine maintenance...")
            with SessionLocal() as db:
                # 1. Delete events older than retention_days
                cutoff_time = (datetime.now() - timedelta(days=self.retention_days)).timestamp()
                
                deleted = self._purge_events_before(db, cutoff_time)
                if deleted:
                    print(f"[Storage Cleanup] Removed {deleted} events older than {self.retention_days} days.")
                self._sweep_orphan_media(db)
                self._prune_artifacts()

                # 2. Check disk usage and prune aggressively if needed
                drive = os.path.abspath(self.snapshot_dir)
                disk_usage = psutil.disk_usage(drive)
                if disk_usage.percent > self.max_disk_percent:
                    print(f"[Storage Cleanup] WARNING: Disk usage on {drive} is {disk_usage.percent}%, exceeding max {self.max_disk_percent}%! Aggressive pruning initiated.")
                    
                    target_percent = self.max_disk_percent - 5
                    batch_size = 100
                    # Never delete events newer than 2 hours to avoid dropping live active events
                    recent_protection_cutoff = (datetime.now() - timedelta(hours=2)).timestamp()

                    while psutil.disk_usage(drive).percent > target_percent:
                        oldest_batch = (
                            db.query(EventDB)
                            .filter(EventDB.start_time < recent_protection_cutoff)
                            .order_by(EventDB.start_time.asc())
                            .limit(batch_size)
                            .all()
                        )
                        if not oldest_batch:
                            print("[Storage Cleanup] CRITICAL: Disk full but no more events eligible for deletion (protected recent events)!")
                            break
                            
                        e_ids = [event.event_id for event in oldest_batch]
                        for event in oldest_batch:
                            self._delete_event_media(event)
                        db.query(DetectionDB).filter(DetectionDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.query(NotificationHistoryDB).filter(NotificationHistoryDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.query(EventDB).filter(EventDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.commit()
                        time.sleep(1)
                    
                    print(f"[Storage Cleanup] Aggressive pruning completed. Current usage: {psutil.disk_usage(drive).percent}%")

            if engine.dialect.name == "sqlite":
                try:
                    with SessionLocal() as db:
                        freelist = db.execute(text("PRAGMA freelist_count")).scalar() or 0
                        db.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
                        db.execute(text("PRAGMA optimize"))
                        if freelist > 500:
                            db.execute(text("VACUUM"))
                            print(f"[Storage Cleanup] VACUUM reclaimed {freelist} deleted SQLite pages.")
                except Exception as ve:
                    print(f"[Storage Cleanup] SQLite maintenance note: {ve}")
                    
        except Exception as e:
            print(f"[Storage Cleanup] Critical error during maintenance: {e}")

    def cleanup_now(self) -> dict:
        """Run storage cleanup immediately and return execution summary."""
        try:
            self.snapshot_dir = settings.storage.snapshot_directory
            os.makedirs(self.snapshot_dir, exist_ok=True)
            drive = os.path.abspath(self.snapshot_dir)
            disk_before = psutil.disk_usage(drive).percent
            deleted_events_count = 0
            pruned = {'empty_media_dirs': 0, 'stale_artifacts': 0}
            with SessionLocal() as db:
                cutoff_time = (datetime.now() - timedelta(days=settings.storage.retention_days)).timestamp()
                deleted_events_count += self._purge_events_before(db, cutoff_time)
                self._sweep_orphan_media(db)
                pruned = self._prune_artifacts()

                disk_now = psutil.disk_usage(drive).percent
                if disk_now > settings.storage.max_disk_usage_percent:
                    recent_protection = (datetime.now() - timedelta(hours=2)).timestamp()
                    batch = (
                        db.query(EventDB)
                        .filter(EventDB.start_time < recent_protection)
                        .order_by(EventDB.start_time.asc())
                        .limit(200)
                        .all()
                    )
                    if batch:
                        e_ids = [event.event_id for event in batch]
                        for event in batch:
                            self._delete_event_media(event)
                        db.query(IncidentSightingDB).filter(IncidentSightingDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.query(DetectionDB).filter(DetectionDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.query(NotificationHistoryDB).filter(NotificationHistoryDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.query(EventDB).filter(EventDB.event_id.in_(e_ids)).delete(synchronize_session=False)
                        db.commit()
                        deleted_events_count += len(batch)

            if engine.dialect.name == "sqlite":
                try:
                    with SessionLocal() as db:
                        freelist = db.execute(text("PRAGMA freelist_count")).scalar() or 0
                        db.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
                        db.execute(text("PRAGMA optimize"))
                        if freelist > 500:
                            db.execute(text("VACUUM"))
                            print(f"[Storage Cleanup] VACUUM reclaimed {freelist} deleted SQLite pages.")
                except Exception as ve:
                    print(f"[Storage Cleanup] SQLite maintenance note: {ve}")

            disk_after = psutil.disk_usage(drive).percent
            return {
                "status": "ok",
                "deleted_events": deleted_events_count,
                "empty_media_dirs": pruned['empty_media_dirs'],
                "stale_artifacts": pruned['stale_artifacts'],
                "disk_usage_before": disk_before,
                "disk_usage_after": disk_after,
                "retention_days": settings.storage.retention_days,
                "max_disk_percent": settings.storage.max_disk_usage_percent
            }
        except Exception as exc:
            return {"status": "error", "message": str(exc)}

    def loop(self):
        self.running = True
        # Initial wait before starting first cleanup to not block startup
        time.sleep(60) 
        
        while self.running:
            self.perform_cleanup()
            
            # Sleep in small chunks so we can exit cleanly
            for _ in range(self.check_interval):
                if not self.running:
                    break
                time.sleep(1)

    def start(self):
        t = threading.Thread(target=self.loop, daemon=True, name="StorageCleanup")
        t.start()

    def stop(self):
        self.running = False

storage_cleaner = StorageMaintenanceWorker()
