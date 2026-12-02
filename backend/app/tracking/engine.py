import time
from typing import List, Dict, Any
from app.core.config import settings
from app.tracking.tracker import CentroidTracker


class TrackingEngine:
    def __init__(self):
        # One tracker per camera, populated lazily to support dynamic camera additions
        self.trackers: Dict[str, CentroidTracker] = {}
        for cam in settings.cameras:
            self._init_tracker(cam.id, cam.processing_fps)

    def _init_tracker(self, camera_id: str, fps: int = 5):
        """Initialize (or re-initialize) a tracker for a camera."""
        timeout = settings.tracking.lost_timeout_seconds
        max_disappeared = max(1, fps * timeout)
        self.trackers[camera_id] = CentroidTracker(
            max_disappeared=max_disappeared,
            max_distance=300.0  # Pixel distance for association across high-res frames
        )

    def _ensure_tracker(self, camera_id: str):
        """Create a tracker if one doesn't exist yet (handles dynamic cameras)."""
        if camera_id not in self.trackers:
            # Try to get fps from config; fall back to 5
            fps = 5
            for cam in settings.cameras:
                if cam.id == camera_id:
                    fps = cam.processing_fps
                    break
            self._init_tracker(camera_id, fps)

    def update(self, camera_id: str, detections: List[Dict[str, Any]]) -> Dict[int, Any]:
        if not settings.tracking.enabled:
            return {}

        self._ensure_tracker(camera_id)
        tracker = self.trackers[camera_id]

        timestamp = time.time()
        # NOTE: Do NOT manually deregister here — CentroidTracker.update() already
        # deregisters objects that exceeded max_disappeared. Double-deregistering
        # (here + inside update) causes KeyError on already-removed object IDs.
        tracked_objects = tracker.update(detections, timestamp)
        return tracked_objects
