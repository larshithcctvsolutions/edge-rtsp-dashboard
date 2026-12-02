import time
import uuid
import copy
import threading
from collections import deque, Counter
import cv2
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from app.core.config import settings
from app.tracking.tracker import PERSON_CLASSES, VEHICLE_CLASSES, ANIMAL_CLASSES, box_iou


def distinct_person_boxes(boxes, iou_threshold: float = 0.60):
    """Collapse boxes that describe the same body.

    One person can be tracked more than once: the primary detector's box plus
    an auxiliary model that also emits "Person" for its own context (fire,
    fall and weapon checkpoints all do). Counting raw tracks made two people
    in frame read as four, so overlapping bodies are counted once.
    """
    valid = [box for box in (boxes or []) if box and len(box) == 4]
    kept = []
    for box in sorted(valid, key=lambda b: float(b[2]) * float(b[3]), reverse=True):
        if any(box_iou(box, other) >= iou_threshold for other in kept):
            continue
        kept.append(box)
    return kept


class EventState:
    DETECTED = "DETECTED"
    CONFIRMED = "CONFIRMED"
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"


# ── Spatial re-entry cooldown ──────────────────────────────────────────────────
# A tracker can lose and re-acquire the same physical object (brief occlusion,
# missed detections, stream glitch). Without spatial memory each re-acquisition
# confirms a second alert for a single presence. Remember where an alert was
# raised and suppress a near-identical re-entry inside the cooldown window.
# Key: (camera_id, object_group, grid_x, grid_y)
_spatial_cooldown: Dict[Tuple[str, str, int, int], Tuple[float, str]] = {}
_spatial_lock = threading.Lock()
_SPATIAL_GRID_SIZE = 100


def _object_group(class_name: str, object_type: str = "") -> str:
    name = (class_name or "").lower()
    if object_type == "person" or name in PERSON_CLASSES:
        return "person"
    if name in VEHICLE_CLASSES:
        return "vehicle"
    if name in ANIMAL_CLASSES:
        return "animal"
    return name or "object"


def _grid_cell(centroid, frame_shape=None) -> Tuple[int, int]:
    """Bucket a centroid; the grid scales with frame width so it works at any resolution."""
    cell = _SPATIAL_GRID_SIZE
    if frame_shape and len(frame_shape) >= 2:
        cell = max(64, int(frame_shape[1] / 12))
    return int(centroid[0]) // cell, int(centroid[1]) // cell


def _spatial_is_duplicate(camera_id: str, group: str, centroid, cooldown_seconds: float,
                          current_time: float, frame_shape=None, neighbours: int = 1,
                          direction: Optional[str] = None) -> bool:
    """Return True if an alert of the same object group was raised nearby recently.

    A minimum elapsed time of 0.5s keeps two genuinely distinct objects that
    confirm in the same frame from suppressing each other. A tripwire crossing
    in the opposite direction is a real entry/exit, not a re-entry.
    """
    if cooldown_seconds <= 0 or not centroid:
        return False
    cx, cy = _grid_cell(centroid, frame_shape)
    with _spatial_lock:
        for dx in range(-neighbours, neighbours + 1):
            for dy in range(-neighbours, neighbours + 1):
                entry = _spatial_cooldown.get((camera_id, group, cx + dx, cy + dy))
                if not entry or not (0.5 <= (current_time - entry[0]) < cooldown_seconds):
                    continue
                previous_direction = entry[2] if len(entry) > 2 else None
                if direction and previous_direction and direction != previous_direction:
                    continue
                return True
    return False


def _spatial_record(camera_id: str, group: str, centroid, event_id: str,
                    current_time: float, frame_shape=None,
                    direction: Optional[str] = None):
    """Remember the location of a confirmed alert for re-entry suppression."""
    if not centroid:
        return
    key = (camera_id, group, *_grid_cell(centroid, frame_shape))
    max_age = max(settings.events.person_cooldown_seconds,
                  getattr(settings.events, 'anonymous_cooldown_seconds', 120),
                  getattr(settings.events, 'object_cooldown_seconds', 300))
    with _spatial_lock:
        _spatial_cooldown[key] = (current_time, event_id, direction)
        stale = [k for k, entry in _spatial_cooldown.items() if current_time - entry[0] >= max_age]
        for k in stale:
            del _spatial_cooldown[k]


def _is_verified_identity(data: Dict[str, Any]) -> bool:
    """A confirmed known identity requires face verification or dual face+body verification."""
    return bool(data.get('person_name')) and data.get('identity_status') in ('known', 'face+body')


def compute_event_severity(evt: Dict[str, Any]) -> str:
    """Classify the alert severity / priority level for triage and notifications.

    Levels:
      CRITICAL: Weapon, Fire, FallDown, CameraTemper, Watchlist match
      HIGH: Smoke, Stick, Crowd alert, Loitering violation, After-hours schedule intrusion
      MEDIUM: Unidentified person in active ROI or tripwire crossing, vehicle in ROI
      LOW: Routine person/vehicle in general view, animal/pet
      INFO: Verified known identity, normal exit
    """
    class_name = str(evt.get("class_name", "")).lower()
    obj_type = str(evt.get("object_type", "")).lower()

    # 1. Critical Threats
    if evt.get("watchlist"):
        return "critical"
    critical_threats = ("gun", "fire", "falldown", "cameratemper", "camera_tamper", "weapon", "unattended_bag", "knife", "scissors")
    if class_name in critical_threats or evt.get("event_type") == "camera_tamper":
        return "critical"
    # Check attached model_results (e.g. auxiliary weapon/fire/fall detected on a person track)
    m_results = evt.get("model_results") or {}
    if isinstance(m_results, dict):
        for mid, dets in m_results.items():
            if isinstance(dets, list):
                for d in dets:
                    if isinstance(d, dict) and str(d.get("class_name", "")).lower() in critical_threats:
                        return "critical"

    # 2. High Priority Hazards & Violations
    if class_name in ("smoke", "stick", "crowd", "bag_dropped", "asset_removal") or obj_type == "crowd":
        return "high"
    if evt.get("is_loitering") or (evt.get("attributes") or {}).get("is_loitering"):
        return "high"
    if evt.get("is_bag_dropped") or evt.get("is_asset_removal"):
        return "high"
    if (evt.get("attributes") or {}).get("helmet_violation") or (evt.get("attributes") or {}).get("mask_violation"):
        return "high"
    if evt.get("motion_type") == "running" or (float(evt.get("speed_pixels_per_sec") or 0.0) >= 220.0 and (class_name in PERSON_CLASSES or obj_type == "person")):
        return "high"

    # 3. Medium Priority Detections (Zone intrusions, unidentified persons in ROI, vehicles)
    if evt.get("zone_id") or evt.get("tripwire_crossed"):
        if evt.get("identity_status") not in ("known", "face+body"):
            return "medium"
    if obj_type == "vehicle" or class_name in ("car", "motorcycle", "truck", "bus"):
        return "medium"
    if obj_type == "person" and evt.get("identity_status") not in ("known", "face+body"):
        return "medium"

    # 4. Info (Verified Known identities, normal events)
    if evt.get("identity_status") in ("known", "face+body") or evt.get("person_name"):
        return "info"

    # 5. Low (Animal/pet or general background objects)
    if obj_type == "animal" or class_name in ("cat", "dog", "cow", "horse", "sheep", "bird"):
        return "low"

    return "medium" if obj_type in ("person", "vehicle") else "low"


class EventEngine:
    def __init__(self):
        from app.ai.door_state import DoorStateMonitor
        self.door_state = DoorStateMonitor()
        # Maps camera_id -> { object_id -> event_data }
        # Populated lazily so dynamically-added cameras don't crash with KeyError
        self.active_events: Dict[str, Dict[int, Any]] = {}

        self.confirmation_frames = settings.events.confirmation_frames

        self.crowd_cooldowns: Dict[str, float] = {}
        self._last_person_alert: Dict[str, float] = {}
        self._last_completed_person = {}
        self._recent_person_presences: Dict[str, deque] = {}
        self._tombstone_cache: Dict[str, Dict[int, Dict[str, Any]]] = {}

        # Build zone map
        self.camera_zones: Dict[str, List[np.ndarray]] = {}
        for cam in settings.cameras:
            self._init_camera(cam.id, cam)

    # ── Per-camera lazy init ────────────────────────────────────────
    def _init_camera(self, camera_id: str, cam=None):
        if camera_id not in self.active_events:
            self.active_events[camera_id] = {}
        if camera_id not in self.camera_zones:
            self.camera_zones[camera_id] = []
            if cam and hasattr(cam, 'zones') and cam.zones:
                for z in cam.zones:
                    pts = np.array(z.points, np.int32).reshape((-1, 1, 2))
                    self.camera_zones[camera_id].append(pts)

    def _ensure_camera(self, camera_id: str):
        """Ensure camera data structures exist (handles dynamically added cameras)."""
        if camera_id not in self.active_events:
            # Try to find the camera config for zone setup
            cam = next((c for c in settings.cameras if c.id == camera_id), None)
            self._init_camera(camera_id, cam)

    # ── Zone check ─────────────────────────────────────────────────
    def is_in_zone(self, camera_id: str, bbox: list, class_name: str, frame_shape: tuple = (720, 1280), object_id: Optional[int] = None) -> Tuple[bool, Optional[str], Optional[str]]:
        cam = next((c for c in settings.cameras if c.id == camera_id), None)
        if not cam or not getattr(cam, 'zones', []):
            return True, None, None

        from app.ai.zones import ZoneEvaluator
        return ZoneEvaluator.evaluate_detection_zones(bbox, class_name, cam.zones, frame_shape, object_id=object_id, camera_id=cam.id)

    def _overlaps_active_event(self, camera_id, obj_id, group, bbox, tracked_objects, evt):
        """Return another live event covering the same region, if any."""
        if not bbox or len(bbox) != 4:
            return None
        for other_id, other in self.active_events[camera_id].items():
            if other_id == obj_id:
                continue
            if other.get('state') not in (EventState.ACTIVE, EventState.CONFIRMED):
                continue
            # Objects registered in the same tracker update are distinct entities
            # that happen to overlap (crowd, convoy) — never suppress those.
            evt_start = evt.get('start_time') or evt.get('first_seen')
            other_start = other.get('start_time') or other.get('first_seen')
            if evt_start is not None and other_start is not None and abs(evt_start - other_start) < 0.05:
                continue
            if _object_group(other.get('class_name'), other.get('object_type')) != group:
                continue
            other_bbox = (tracked_objects.get(other_id) or {}).get('bbox') or other.get('latest_bbox') or other.get('bbox')
            if group == "person":
                previous = tracked_objects.get(other_id)
                if not previous or not 0 < previous.get("disappeared", 0) <= 3:
                    continue
                current = tracked_objects.get(obj_id) or {}
                old_subject, new_subject = previous.get("subject_id"), current.get("subject_id")
                if old_subject and new_subject and old_subject != new_subject:
                    continue
                old_motion, new_motion = other.get("direction"), evt.get("direction")
                if old_motion and new_motion and old_motion != new_motion:
                    continue
            threshold = 0.70 if group == "person" else 0.45
            if other_bbox and len(other_bbox) == 4 and box_iou(other_bbox, bbox) >= threshold:
                return other
        return None

    def _refresh_presence(self, camera_id, evt, obj_data, frame, frame_shape):
        """Extend the dedup memory of a still-active presence to its latest sighting."""
        now = time.time()
        centroid = obj_data.get('centroid')
        group = _object_group(evt.get('class_name'), evt.get('object_type'))
        feat = obj_data.get('reid_features')
        if evt.get('object_type') == 'person':
            self._last_person_alert[camera_id] = now
            if feat:
                from app.ai.reid import reid_deduplicator
                reid_deduplicator.register_alert(
                    event_id=evt['event_id'], camera_id=camera_id, feat=feat,
                    subject_id=evt.get('subject_id'), timestamp=now,
                    direction=evt.get('direction'))
            _spatial_record(camera_id, group, centroid, evt['event_id'], now, frame_shape,
                            evt.get('direction'))
        elif not _is_verified_identity(evt):
            _spatial_record(camera_id, group, centroid, evt['event_id'], now, frame_shape,
                            evt.get('direction'))

    # ── Main processing ────────────────────────────────────────────
    def _continue_person_event(self, camera_id, object_id, event, track, tracks, related_id):
        """Reconnect a short same-camera track break without adding a new event."""
        if not related_id:
            return None
        active = self.active_events[camera_id]
        candidates = [(oid, row) for oid, row in active.items()
                      if oid != object_id and row.get("state") == EventState.ACTIVE
                      and (oid not in tracks or tracks[oid].get("disappeared"))]
        recent = self._last_completed_person.get(camera_id)
        if recent:
            candidates.append((None, recent))
        box = track.get("bbox")
        for oid, old in sorted(candidates, key=lambda item: item[1]["end_time"], reverse=True):
            gap = event["start_time"] - old["end_time"]
            if not 0 <= gap <= 2 or old.get("object_type") != "person":
                continue
            if related_id not in (old["event_id"], (old.get("attributes") or {}).get("related_event_id")):
                continue
            if (_is_verified_identity(old) and _is_verified_identity(event)
                    and old.get("subject_id") != event.get("subject_id")):
                continue
            last_box = old.get("_last_observed_bbox") or old.get("bbox")
            if not box or not last_box:
                continue
            # Compare head/shoulder positions so a partly hidden box can grow
            # into a full-height box as the person emerges from behind a rail.
            distance = np.hypot(box[0] + box[2] / 2 - last_box[0] - last_box[2] / 2,
                                box[1] - last_box[1])
            single = max(event.get("person_count", 1), old.get("person_count", 1)) == 1
            if distance > (0.8 if single else 0.5) * max(box[3], last_box[3]):
                continue
            if oid is None:
                self._last_completed_person.pop(camera_id, None)
            else:
                del active[oid]
            old.update(object_id=object_id, state=EventState.ACTIVE, end_time=event["end_time"],
                       duration=event["end_time"] - old["start_time"],
                       _last_observed_bbox=list(box), latest_bbox=list(box))
            active[object_id] = old
            return old
        return None

    def _footfall_events(self, camera, tracks, frame_shape, now):
        from app.ai.zones import ZoneEvaluator, semantic_direction
        height, width = frame_shape
        for wire in getattr(camera, "tripwires", []):
            if not wire.enabled:
                continue
            (x1, y1), (x2, y2) = ZoneEvaluator.to_pixel_line(wire.line, width, height)
            length = float(np.hypot(x2 - x1, y2 - y1))
            if not length:
                continue
            for object_id, track in tracks.items():
                if track.get("disappeared") or track.get("class_name", "").lower() not in PERSON_CLASSES:
                    continue
                bbox = track.get("bbox")
                if not bbox:
                    continue
                x, y = track["centroid"]
                distance = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / length
                if abs(distance) < max(4, height * 0.008):
                    continue
                points = track.setdefault("_footfall_points", {})
                key = (wire.id, x1, y1, x2, y2)
                previous = points.get(key)
                points[key] = ((x, y), now)
                if previous is None or now - previous[1] > 2:
                    continue
                crossing = ZoneEvaluator.evaluate_tripwires(
                    previous[0], (x, y), track["class_name"], [wire], frame_shape)
                if crossing is None:
                    continue
                yield {
                    "event_id": f"EVT-FLOW-{uuid.uuid4().hex[:12]}", "camera_id": camera.id,
                    "object_id": object_id, "object_type": "footfall", "class_name": "tripwire_crossing",
                    "model_id": "tripwire", "start_time": now, "end_time": now,
                    "state": EventState.CONFIRMED, "bbox": bbox, "confidence": track.get("confidence", 0),
                    "direction": semantic_direction(crossing["crossing_direction"], wire.in_direction),
                    "zone_id": wire.id, "zone_name": wire.name, "severity": "low", "person_count": 1,
                    "notify": False, "acknowledged": True, "model_results": {}, "active_model_ids": [],
                }

    def process_tracked_objects(
        self,
        camera_id: str,
        tracked_objects: Dict[int, Any],
        frame: np.ndarray = None,
        model_results: Dict[str, List[Dict]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Process current tracked objects, update their event states,
        and return a list of newly confirmed/completed events.

        Args:
            camera_id: ID of the camera.
            tracked_objects: Output from the tracking engine.
            frame: Current video frame (for snapshots).
            model_results: Per-model detection results for this frame
                           { model_id -> [{"class_name", "confidence", "bbox"}, ...] }
        """
        self._ensure_camera(camera_id)
        self.confirmation_frames = settings.events.confirmation_frames
        cam = next((c for c in settings.cameras if c.id == camera_id), None)
        self.camera_zones[camera_id] = getattr(cam, 'zones', []) if cam else []

        events_to_emit = []
        current_time = time.time()
        frame_shape = frame.shape[:2] if frame is not None else (720, 1280)

        for kind, object_id in (("door", -97), ("shutter", -96), ("door2", -95), ("shutter2", -94)):
            region = getattr(cam, f"{kind}_state_roi", None)
            if region is None or "door_state" not in settings.active_models:
                self.door_state.reset(camera_id, kind)
                continue
            if frame is None:
                continue
            transition = self.door_state.observe(
                camera_id, frame, region, current_time, kind, getattr(cam, f"{kind}_state_polygon", None))
            if transition:
                category = kind.rstrip("2")
                door_class = f"{category}_opened" if transition["door_state"] == "open" else f"{category}_closed"
                similarity = round(1 - transition["template_distance"], 4)
                door_result = {"class_name": door_class, "bbox": transition["bbox"], "confidence": similarity,
                               "confidence_kind": "template_similarity", "model_id": "door_state"}
                events_to_emit.append({
                    "event_id": f"EVT-DOOR-{uuid.uuid4().hex[:12]}", "camera_id": camera_id, "object_id": object_id,
                    "object_type": "door", "class_name": door_class, "model_id": "door_state",
                    "start_time": current_time, "end_time": current_time, "duration": 0.0,
                    "bbox": transition["bbox"], "confidence": similarity, "state": EventState.CONFIRMED,
                    "severity": "low", "notify": getattr(cam, f"{kind}_state_notify"), "person_count": 0,
                    "attributes": {**{key: value for key, value in transition.items() if key != "bbox"},
                                   "region_id": kind},
                    "active_model_ids": ["door_state"], "model_results": {"door_state": [door_result]},
                    "model_status": {"door_state": {"state": "ok", "backend": "cpu", "count": 1,
                                                   "source": "event_image", "source_time": current_time}},
                })

        if frame is not None and cam:
            events_to_emit.extend(self._footfall_events(cam, tracked_objects, frame_shape, current_time))

        person_like = {
            "person", "male", "female", "male_adult", "female_adult", "male_child", "female_child",
            "customer_male", "customer_female", "staff_male", "staff_female", "security",
            "frisking_male", "frisking_female"
        }
        # Face classes excluded from person count to avoid inflating crowd alerts
        person_like_with_faces = person_like | {"m_face", "f_face", "m_side_face", "f_side_face", "side_face"}
        visible_persons = [
            oid for oid, obj in tracked_objects.items()
            if obj.get("disappeared", 0) == 0 and str(obj.get("class_name", "")).lower() in person_like
        ]
        person_boxes = [tracked_objects[oid].get("bbox") for oid in visible_persons
                        if tracked_objects[oid].get("bbox") and len(tracked_objects[oid]["bbox"]) == 4]
        distinct_boxes = distinct_person_boxes(person_boxes)
        current_person_count = max(1, len(distinct_boxes)) if visible_persons else 0

        # Check for Crowd / Capacity Event (camera capacity >= max_person_capacity or > global crowd_alert_threshold)
        global_crowd_threshold = getattr(settings.events, 'crowd_alert_threshold', 6)
        cam_capacity = int(getattr(cam, 'max_person_capacity', 0) or 0) if cam else 0
        crowd_triggered = current_person_count > global_crowd_threshold or (
            cam_capacity > 0 and current_person_count >= cam_capacity
        )
        effective_threshold = cam_capacity if (cam_capacity > 0 and current_person_count >= cam_capacity) else global_crowd_threshold
        if crowd_triggered:
            last_crowd = self.crowd_cooldowns.get(camera_id, 0.0)
            cooldown = getattr(settings.events, 'crowd_alert_cooldown_seconds', 60.0)
            if current_time - last_crowd >= cooldown:
                self.crowd_cooldowns[camera_id] = current_time
                crowd_evt = {
                    "event_id": f"EVT-CROWD-{uuid.uuid4().hex[:12]}",
                    "camera_id": camera_id,
                    "object_id": -99,
                    "object_type": "crowd",
                    "class_name": "crowd",
                    "model_id": "person_vehicle",
                    "start_time": current_time,
                    "end_time": current_time,
                    "state": EventState.CONFIRMED,
                    "frames_seen": 1,
                    "confidence": 0.98,
                    "person_count": current_person_count,
                    "severity": "high",
                    "is_loitering": False,
                    "notify": True,
                    "attributes": {
                        "person_count": current_person_count,
                        "crowd_alert": True,
                        "threshold": effective_threshold,
                        **({"capacity_limit": cam_capacity} if cam_capacity > 0 else {}),
                    },
                    "model_results": {},
                    "active_model_ids": ["person_vehicle"],
                }
                events_to_emit.append(crowd_evt)

        # Per-zone person capacity checks (e.g. max 2 people inside server rack or counter zone)
        if cam and distinct_boxes:
            from app.ai.zones import ZoneEvaluator
            cooldown = getattr(settings.events, 'crowd_alert_cooldown_seconds', 60.0)
            for z in getattr(cam, 'zones', []) or []:
                z_cap = int(getattr(z, 'max_persons', 0) or 0)
                if z_cap <= 0 or not getattr(z, 'enabled', True) or getattr(z, 'type', 'inclusion') != 'inclusion':
                    continue
                z_count = sum(
                    1 for pbox in distinct_boxes
                    if ZoneEvaluator.evaluate_detection_zones(pbox, "person", [z], frame_shape)[0]
                )
                if z_count >= z_cap:
                    z_cd_key = f"{camera_id}:zone:{z.id}"
                    if current_time - self.crowd_cooldowns.get(z_cd_key, 0.0) >= cooldown:
                        self.crowd_cooldowns[z_cd_key] = current_time
                        events_to_emit.append({
                            "event_id": f"EVT-ZCROWD-{uuid.uuid4().hex[:10]}",
                            "camera_id": camera_id,
                            "object_id": -92,
                            "object_type": "crowd",
                            "class_name": "crowd",
                            "model_id": "person_vehicle",
                            "zone_id": z.id,
                            "zone_name": z.name,
                            "start_time": current_time,
                            "end_time": current_time,
                            "state": EventState.CONFIRMED,
                            "frames_seen": 1,
                            "confidence": 0.96,
                            "person_count": z_count,
                            "severity": "high",
                            "is_loitering": False,
                            "notify": True,
                            "attributes": {
                                "person_count": z_count,
                                "crowd_alert": True,
                                "zone_capacity_exceeded": True,
                                "zone_name": z.name,
                                "capacity_limit": z_cap,
                            },
                            "model_results": {},
                            "active_model_ids": ["person_vehicle"],
                        })

        # 1. Update existing or create new events for currently tracked objects
        # Collect baggage detections from model_results
        all_bag_dets = []
        for mid, dets in (model_results or {}).items():
            for d in dets:
                cname = str(d.get("class_name", "")).lower()
                if cname in ("backpack", "handbag", "suitcase", "bag", "carry_bag", "luggage"):
                    all_bag_dets.append(d)

        from app.ai.baggage import associate_baggage_with_persons, baggage_tracker
        person_bags, unassociated_bags = associate_baggage_with_persons(all_bag_dets, tracked_objects)
        if frame is not None and cam and cam.unattended_bag_exclusions:
            height, width = frame.shape[:2]

            def in_bag_exclusion(bag):
                x, y, w, h = bag['bbox'][:4]
                center_x, center_y = (x + w / 2) / width, (y + h / 2) / height
                return any(left <= center_x <= right and top <= center_y <= bottom
                           for left, top, right, bottom in cam.unattended_bag_exclusions)

            unassociated_bags = [bag for bag in unassociated_bags if not in_bag_exclusion(bag)]

        door_rois = [
            getattr(cam, f"{k}_state_roi")
            for k in ("door", "door2", "shutter", "shutter2")
            if cam and getattr(cam, f"{k}_state_roi", None)
        ] if cam else []
        delivery_enabled = bool(getattr(settings.events, 'delivery_detection_enabled', True)) and bool(door_rois)
        if delivery_enabled:
            unattended_evts = baggage_tracker.check_unattended_bags(
                camera_id,
                unassociated_bags,
                current_time,
                door_rois=door_rois,
                frame_shape=frame_shape,
                delivery_mode=True,
            )
        else:
            unattended_evts = baggage_tracker.check_unattended_bags(camera_id, unassociated_bags, current_time)
        for u_evt in unattended_evts:
            is_parcel = u_evt.get("class_name") == "parcel_delivered"
            u_evt["event_id"] = f"EVT-{'PARCEL' if is_parcel else 'UNATTENDED'}-{uuid.uuid4().hex[:10]}"
            u_evt.setdefault("object_id", -91 if is_parcel else -98)
            u_evt["is_loitering"] = False
            u_evt["person_count"] = 0
            u_evt["notify"] = True
            u_evt["attributes"] = {
                **({"parcel_delivered": True} if is_parcel else {"unattended_bag": True}),
                "bag_type": u_evt.get("bag_type"),
                "detail": u_evt.get("detail"),
            }
            u_evt["model_id"] = "person_vehicle"
            u_evt["model_results"] = {"person_vehicle": [{
                "class_name": u_evt["bag_type"], "bbox": u_evt["bbox"],
                "confidence": u_evt["confidence"], "model_id": "person_vehicle",
            }]}
            u_evt["active_model_ids"] = ["person_vehicle"]
            events_to_emit.append(u_evt)

        from app.ai.attributes import assign_results
        assigned = assign_results(model_results, tracked_objects)
        for obj_id, obj_data in tracked_objects.items():
            object_results = assigned[obj_id]
            b_info = baggage_tracker.update_track_baggage(
                camera_id, obj_id, obj_data, person_bags.get(obj_id, []), current_time
            )
            previous = self.active_events[camera_id].get(obj_id)
            if (previous and previous.get('subject_id') and obj_data.get('subject_id')
                    and previous['subject_id'] != obj_data['subject_id']
                    and _is_verified_identity(previous) and _is_verified_identity(obj_data)):
                # Two different *verified* people cannot be one presence. Anonymous
                # subject churn must never split a live track into extra alerts.
                if previous['state'] == EventState.ACTIVE:
                    previous.update(state=EventState.COMPLETED, duration=previous['end_time']-previous['start_time'])
                    events_to_emit.append(copy.deepcopy(previous))
                del self.active_events[camera_id][obj_id]
            if obj_id not in self.active_events[camera_id]:
                # New object detected
                obj_type = "person" if obj_data["class_name"].lower() in person_like_with_faces else "object"
                evt = {
                    "event_id": f"EVT-{uuid.uuid4().hex}",
                    "camera_id": camera_id,
                    "object_id": obj_id,
                    "object_type": obj_type,
                    "class_name": obj_data["class_name"],
                    "model_id": obj_data.get("model_id", "person_vehicle"),
                    # Running aggregate of which models fired across all frames this object was seen
                    "model_results": copy.deepcopy(object_results),
                    "active_model_ids": list(object_results.keys()),
                    "start_time": obj_data["first_seen"],
                    "end_time": obj_data["last_seen"],
                    "state": EventState.DETECTED,
                    "frames_seen": 1,
                    "confidence": obj_data.get("confidence", 0.0),
                    "person_count": current_person_count if obj_type == "person" else 1,
                    "attributes": {
                        "person_count": current_person_count if obj_type == "person" else 1,
                    },
                }
                self.active_events[camera_id][obj_id] = evt
            else:
                # Existing object
                evt = self.active_events[camera_id][obj_id]

                # Increment frames_seen only when the object was actively detected (not disappeared)
                if obj_data["disappeared"] == 0:
                    evt["frames_seen"] += 1
                    evt["end_time"] = current_time
                    evt["class_name"] = obj_data["class_name"]
                    if evt.get("object_type") == "person":
                        evt["person_count"] = max(evt.get("person_count", 1), current_person_count)
                        evt.setdefault("attributes", {})["person_count"] = evt["person_count"]
                    evt["model_id"] = obj_data.get("model_id", evt.get("model_id", "person_vehicle"))

                    # Merge this frame's model results into the event's running model_results
                    if model_results:
                        for mid, dets in object_results.items():
                            if mid not in evt["model_results"]:
                                evt["model_results"][mid] = []
                            # Keep the latest detections for each model (replace per-frame)
                            if dets:
                                evt["model_results"][mid] = dets
                        evt["active_model_ids"] = list(evt["model_results"].keys())

                    # Track best confidence seen across all frames
                    frame_conf = obj_data.get("confidence", 0.0)
                    if frame_conf > evt.get("confidence", 0.0):
                        evt["confidence"] = frame_conf
                if obj_data.get("bbox"):
                    evt["latest_bbox"] = copy.deepcopy(obj_data["bbox"])

            for field in ('subject_id', 'person_name', 'identity_status', 'identity_confidence',
                          'identity_method', 'ignored', 'suppress_alerts', 'watchlist',
                          'attributes', 'bbox', 'model_status', 'speed_pixels_per_sec'):
                if field == 'bbox' and evt['state'] in (EventState.ACTIVE, 'SUPPRESSED'):
                    continue
                if field not in obj_data:
                    continue
                if field in ('subject_id', 'person_name', 'identity_status', 'identity_confidence'):
                    # Never downgrade a verified identity to an anonymous placeholder,
                    # and never churn the anonymous id that anchors the cooldown.
                    if _is_verified_identity(evt) and not _is_verified_identity(obj_data):
                        continue
                    if (evt.get('subject_id') and not _is_verified_identity(obj_data)
                            and evt['subject_id'] != obj_data.get('subject_id')):
                        continue
                if field == 'attributes':
                    evt.setdefault('attributes', {}).update(copy.deepcopy(obj_data[field]))
                else:
                    evt[field] = copy.deepcopy(obj_data[field])

            if not obj_data.get("disappeared") and obj_data.get("bbox"):
                evt["_last_observed_bbox"] = list(obj_data["bbox"])

            attributes = evt.setdefault('attributes', {})
            attributes['watchlist'] = bool(evt.get('watchlist', False))
            speed = float(obj_data.get('speed_pixels_per_sec') or evt.get('speed_pixels_per_sec') or 0.0)
            evt['speed_pixels_per_sec'] = speed
            attributes['speed_pixels_per_sec'] = speed
            if speed >= 200.0 and (evt.get('class_name') in PERSON_CLASSES or evt.get('object_type') == 'person'):
                evt['motion_type'] = 'running'
                attributes['motion_type'] = 'running'
            elif speed > 0 and 'motion_type' not in evt:
                evt['motion_type'] = 'walking'
                attributes['motion_type'] = 'walking'

            # Baggage carrying & transition attributes
            attributes['has_bag'] = b_info.get('has_bag', False)
            if b_info.get('bag_type'):
                attributes['bag_type'] = b_info['bag_type']
                attributes['bag_count'] = b_info['bag_count']
            if b_info.get('baggage_transition'):
                attributes['baggage_transition'] = b_info['baggage_transition']
                attributes['transition_description'] = b_info['transition_description']
                evt['baggage_transition'] = b_info['baggage_transition']
                if b_info.get('is_bag_dropped'):
                    evt['is_bag_dropped'] = True
                if b_info.get('is_asset_removal'):
                    evt['is_asset_removal'] = True

            for mid, detections in object_results.items():
                if mid in ('mask', 'helmet') and detections:
                    best = max(detections, key=lambda d: d.get('confidence', 0))
                    if mid == 'helmet':
                        attributes['helmet_carried'] = any(d['class_name'] == 'Helmet (carried)' for d in detections)
                        if any(d['class_name'].lower() == 'helmet' for d in detections):
                            attributes['helmet'] = True
                    else:
                        attributes[mid] = not best['class_name'].lower().replace('-', ' ').replace('_', ' ').startswith('no ')
                if mid == 'ppe' and detections:
                    for detection in detections:
                        cn = str(detection.get('class_name', '')).lower().replace('-', ' ').replace('_', ' ').strip()
                        is_no = cn.startswith('no ')
                        if 'hardhat' in cn or 'helmet' in cn:
                            attributes['helmet'] = not is_no
                        if 'mask' in cn:
                            attributes['mask'] = not is_no
                        if 'vest' in cn:
                            attributes['safety_vest'] = not is_no
                if mid == 'fire_smoke' and detections:
                    for d in detections:
                        c_fs = str(d.get('class_name', '')).lower()
                        if 'helmet' in c_fs:
                            attributes['helmet'] = True
                        elif c_fs == 'head' and 'helmet' not in attributes:
                            attributes['helmet'] = False
                if mid == 'age_estimation' and detections:
                    age = detections[0].get('estimated_age')
                    if age is not None:
                        attributes['estimated_age'] = age
                        attributes['age_band'] = f'{age//10*10}-{age//10*10+9}'
                if mid in ('gender', 'age_gender_retail') and detections:
                    best = max(detections, key=lambda d: d.get('confidence', 0))
                    cn_g = str(best.get('class_name', '')).lower()
                    if 'female' in cn_g or cn_g in ('f_face', 'f_side_face', 'customer_female', 'staff_female'):
                        attributes['gender'] = 'Female'
                    elif 'male' in cn_g or cn_g in ('m_face', 'm_side_face', 'customer_male', 'staff_male'):
                        attributes['gender'] = 'Male'
                    est_age = best.get('estimated_age')
                    if est_age is not None:
                        attributes['estimated_age'] = est_age
                        attributes['age_band'] = f'{est_age//10*10}-{est_age//10*10+9}'

                if mid in ('fall_detection', 'pose_estimation') and detections:
                    pose_actions = []
                    for d in detections:
                        for act in d.get('actions') or []:
                            if act not in pose_actions:
                                pose_actions.append(act)
                        if str(d.get('class_name', '')).lower() == 'inactivity_alert':
                            attributes['inactivity_alert'] = True
                            attributes['stationary_seconds'] = d.get('stationary_seconds', 0)
                            evt['severity'] = 'high'
                            evt['notify'] = True
                    if pose_actions:
                        attributes['pose_actions'] = pose_actions
                        evt['pose_actions'] = pose_actions

            # Fallback gender from class name if directly provided
            if 'gender' not in attributes:
                raw_cls = str(obj_data.get('class_name', '')).lower()
                if 'female' in raw_cls:
                    attributes['gender'] = 'Female'
                elif 'male' in raw_cls:
                    attributes['gender'] = 'Male'

            cam = next((c for c in settings.cameras if c.id == camera_id), None)
            if cam:
                if attributes.get('helmet') is False:
                    if getattr(cam, 'require_helmet', False) or any('ppe' in getattr(z, 'name', '').lower() or 'safety' in getattr(z, 'name', '').lower() for z in getattr(cam, 'zones', [])):
                        attributes['helmet_violation'] = True
                        evt['helmet_violation'] = True
                if attributes.get('mask') is False:
                    if getattr(cam, 'require_mask', False) or any('mask' in getattr(z, 'name', '').lower() or 'hygiene' in getattr(z, 'name', '').lower() for z in getattr(cam, 'zones', [])):
                        attributes['mask_violation'] = True
                        evt['mask_violation'] = True

            # Multi-frame temporal consensus smoothing for secondary attributes
            attr_hist = evt.setdefault('_attr_history', {})
            for attr_key, attr_val in list(attributes.items()):
                if attr_val is not None and attr_key != 'color_method':
                    hist = attr_hist.setdefault(attr_key, deque(maxlen=7))
                    hist.append(attr_val)
                    if isinstance(attr_val, bool):
                        attributes[attr_key] = sum(1 for v in hist if v) >= (len(hist) / 2.0)
                    elif isinstance(attr_val, str) and attr_key in ('clothing_color', 'gender', 'age_band'):
                        attributes[attr_key] = Counter(hist).most_common(1)[0][0]

            # Check confirmation for new and existing objects
            if obj_data["disappeared"] != 0:
                continue
            if evt["state"] == EventState.DETECTED and evt["frames_seen"] >= self.confirmation_frames:
                # Static background clutter suppression:
                # Require genuine spatial movement for real entities (person/vehicle/animal/baggage).
                # Motionless background artifacts (fire extinguishers, chairs, shoes, pillars)
                # stay completely stationary (max_displacement < 6px) and have no human face.
                if "max_displacement" in obj_data:
                    max_disp = float(obj_data.get("max_displacement") or 0.0)
                    if evt.get("object_type") in ("person", "vehicle", "animal") or evt.get("class_name") in ("person", "car", "motorcycle", "cat", "dog", "backpack", "handbag", "suitcase"):
                        has_verified_face = bool(obj_data.get("_face_verified_id") or obj_data.get("face_box") or obj_data.get("identity_status") in ("known", "face+body"))
                        if max_disp < 6.0 and not has_verified_face:
                            continue

                # Confirm the sighting independently of whether a face is in frame.
                # Snapshot selection can upgrade a clipped view later.
                bbox = obj_data.get("bbox")

                from app.ai.zones import FULL_FRAME_ALERT_CLASSES
                full_frame_alert = evt["class_name"].lower() in FULL_FRAME_ALERT_CLASSES
                in_zone, matched_zone_id, matched_zone_name = True, None, None
                if not full_frame_alert:
                    in_zone, matched_zone_id, matched_zone_name = self.is_in_zone(
                        camera_id, obj_data.get("bbox", [0, 0, 10, 10]),
                        obj_data.get("class_name", ""), frame_shape, object_id=obj_id
                    )
                if not in_zone:
                    continue

                if matched_zone_id:
                    evt["zone_id"] = matched_zone_id
                    evt["zone_name"] = matched_zone_name
                    if matched_zone_name and "loitering" in matched_zone_name.lower():
                        evt["is_loitering"] = True
                        evt.setdefault("attributes", {})["is_loitering"] = True
                        import re
                        m = re.search(r'loitering\s*(\d+)s', matched_zone_name.lower())
                        if m:
                            evt["attributes"]["loitering_duration"] = int(m.group(1))

                duplicate = False
                duplicate_of = None
                duplicate_reason = None
                subject = obj_data.get('subject_id')
                verified_identity = _is_verified_identity(evt)
                group = _object_group(evt.get('class_name'), evt.get('object_type'))
                centroid = obj_data.get('centroid')
                if verified_identity:
                    cooldown_seconds = getattr(settings.events, 'person_cooldown_seconds', 900)
                else:
                    cooldown_seconds = getattr(settings.events, 'anonymous_cooldown_seconds',
                                               getattr(settings.events, 'person_cooldown_seconds', 900))

                # ── 1. Track-fragmentation guard: another live event already covers
                # this exact region (old track coasting through an occlusion, duplicate
                # detections, or a split tracker id).
                overlap = self._overlaps_active_event(camera_id, obj_id, group, bbox, tracked_objects, evt)
                if overlap:
                    duplicate = True
                    duplicate_of = overlap.get('event_id')
                    duplicate_reason = f"Overlaps active {overlap.get('class_name')} event"

                # ── 2. Identity cooldown (all subjects: enrolled names or anonymous face clusters).
                # Guarantees that any identified subject gets at most 1 alert every 15 minutes.
                if not duplicate and subject and evt['object_type'] == 'person':
                    try:
                        from app.storage.database import SessionLocal, PersonCooldownDB, EventDB
                        with SessionLocal() as db:
                            cooldown = db.get(PersonCooldownDB, subject)
                            if cooldown and current_time - cooldown.alerted_at < cooldown_seconds:
                                previous_direction = None
                                if evt.get('direction'):
                                    previous_direction = db.query(EventDB.direction).filter(
                                        EventDB.event_id == cooldown.event_id).scalar()
                                # The opposite tripwire direction is this visit's exit,
                                # so it must not be swallowed by the identity cooldown.
                                if not (evt.get('direction') and previous_direction
                                        and evt['direction'] != previous_direction):
                                    duplicate = True
                                    duplicate_of = cooldown.event_id
                                    duplicate_reason = f"Identity cooldown active ({int(current_time - cooldown.alerted_at)}s ago)"
                    except Exception:
                        pass

                # ── 3. Full-Body Appearance ReID (Cross-Camera & Anonymous Deduplication) ──
                # Works even when faces are distant, blurry, angled away, or unverified.
                feat = obj_data.get("reid_features")
                if not duplicate and evt['object_type'] == 'person':
                    from app.ai.reid import reid_deduplicator, extract_appearance_features
                    if not feat and frame is not None and bbox and len(bbox) == 4:
                        px, py, pw, ph = [int(v) for v in bbox]
                        crop = frame[max(0, py):min(frame.shape[0], py+ph), max(0, px):min(frame.shape[1], px+pw)]
                        if crop.size > 0:
                            feat = extract_appearance_features(crop, bbox=[px, py, pw, ph])
                            if feat:
                                obj_data["reid_features"] = feat

                    cross_cam_enabled = getattr(settings.events, 'cross_camera_deduplication', True)
                    if cross_cam_enabled:
                        is_dup, match_evt_id, reason = reid_deduplicator.check_duplicate(
                            camera_id=camera_id,
                            feat=feat,
                            subject_id=subject,
                            now=current_time,
                            cross_cam_cooldown=getattr(settings.events, 'cross_camera_cooldown_seconds', 60.0),
                            same_cam_cooldown=getattr(settings.events, 'same_camera_cooldown_seconds', cooldown_seconds),
                            sim_threshold=getattr(settings.events, 'reid_similarity_threshold', 0.85),
                            site_wide_mode=getattr(settings.events, 'site_wide_person_cooldown', False),
                            direction=evt.get('direction')
                        )
                        if is_dup:
                            duplicate = True
                            duplicate_of = match_evt_id
                            duplicate_reason = reason

                # ── 4. Rolling Recent Presence Guard on this camera ──
                # Protects against tracker fragmentation, occlusion, and immediate duplicate re-entry
                if not duplicate and evt['object_type'] == 'person':
                    recent_presences = self._recent_person_presences.setdefault(camera_id, deque(maxlen=200))
                    for rec in reversed(recent_presences):
                        elapsed = current_time - rec["timestamp"]
                        if elapsed >= cooldown_seconds:
                            continue

                        # 4a. Identity match
                        if subject and rec.get("subject") and subject == rec["subject"]:
                            duplicate = True
                            duplicate_of = rec["event_id"]
                            duplicate_reason = f"Person cooldown active ({int(elapsed)}s ago, identity match)"
                            break

                        # 4b. ReID appearance match (high threshold to avoid false duplicate matches)
                        if feat and rec.get("feat"):
                            from app.ai.reid import compute_appearance_similarity
                            sim = compute_appearance_similarity(feat, rec["feat"])
                            if sim >= getattr(settings.events, 'reid_similarity_threshold', 0.85):
                                duplicate = True
                                duplicate_of = rec["event_id"]
                                duplicate_reason = f"Person cooldown active ({int(elapsed)}s ago, ReID {int(sim*100)}%)"
                                break

                        # 4c. Occupant continuity guard on this camera:
                        # Only suppress within immediate re-entry window (30s) if clothing colors match
                        if verified_identity and rec.get("verified_identity") and subject and rec.get("subject") and subject != rec["subject"]:
                            continue
                        if 0.5 <= elapsed < min(cooldown_seconds, 30.0):
                            colors_conflict = False
                            colors_match = False
                            if feat and rec.get("feat"):
                                u1, u2 = feat.get("upper_color"), rec["feat"].get("upper_color")
                                l1, l2 = feat.get("lower_color"), rec["feat"].get("lower_color")
                                if (u1 and u2 and u1 != "unknown" and u2 != "unknown" and u1 != u2) and \
                                   (l1 and l2 and l1 != "unknown" and l2 != "unknown" and l1 != l2):
                                    colors_conflict = True
                                if (u1 and u2 and u1 != "unknown" and u1 == u2) and (l1 and l2 and l1 != "unknown" and l1 == l2):
                                    colors_match = True

                            # Suppress only if colors match without conflict within the 30s immediate window
                            if not colors_conflict and colors_match:
                                duplicate = True
                                duplicate_of = rec["event_id"]
                                duplicate_reason = f"Person cooldown active ({int(elapsed)}s ago on {camera_id})"
                                break

                # ── 5. Spatial and Camera Person Cooldown Fallback ──
                if not duplicate:
                    if evt['object_type'] != 'person' and _spatial_is_duplicate(
                            camera_id, group, centroid,
                            getattr(settings.events, 'object_cooldown_seconds', 300),
                            current_time, frame_shape, neighbours=0,
                            direction=evt.get('direction')):
                        duplicate = True
                        duplicate_reason = "Object re-entry nearby"

                if evt["object_type"] == "person":
                    continued = self._continue_person_event(
                        camera_id, obj_id, evt, obj_data, tracked_objects, duplicate_of)
                    if continued:
                        update = copy.deepcopy(continued)
                        from app.storage.snapshot import full_person_view, substantially_clearer_view
                        previous_box = continued.get("_snapshot_bbox") or continued.get("bbox")
                        update["_improve_evidence"] = frame is not None and (
                            full_person_view(bbox, frame_shape) and not full_person_view(previous_box, frame_shape)
                            or substantially_clearer_view(previous_box, bbox, frame_shape)
                        )
                        events_to_emit.append(update)
                        continue

                    if feat and not overlap:
                        from app.ai.reid import reid_deduplicator
                        active_ids = {
                            row["event_id"] for oid, row in self.active_events[camera_id].items()
                            if oid in tracked_objects and not tracked_objects[oid].get("disappeared")
                        }
                        verified_subject = subject if verified_identity else None
                        passage = reid_deduplicator.same_camera_continuation(
                            camera_id, feat, evt["start_time"], current_time, active_ids, verified_subject
                        )
                        if passage:
                            evt.setdefault("attributes", {})["same_camera_continuation"] = passage["root"]
                            duplicate = True
                            duplicate_of = passage["root"]
                            duplicate_reason = "Matching earlier passage on the same camera"
                        else:
                            passage = {"root": evt["event_id"], "start": evt["start_time"],
                                       "verified_subject": verified_subject}
                        reid_deduplicator.register_alert(
                            evt["event_id"], camera_id, feat, subject, current_time,
                            evt.get("direction"), passage=passage
                        )

                if overlap and evt["object_type"] == "person":
                    # A coasting track can briefly overlap a different person.
                    # Recheck when the boxes separate or the old track expires.
                    continue
                if duplicate and evt['object_type'] != 'person':
                    evt['state'] = 'SUPPRESSED'
                    evt['duplicate_of'] = duplicate_of
                    evt['duplicate_reason'] = duplicate_reason
                    print(f"[EventEngine] Suppressed duplicate {evt.get('object_type', 'object')} on {camera_id}: {duplicate_reason} (prev: {duplicate_of})")
                    continue

                # ── 6. Record cooldown markers only after the alert is accepted.
                if evt['object_type'] == 'person' and not duplicate:
                    self._last_person_alert[camera_id] = current_time
                    self._recent_person_presences.setdefault(camera_id, deque(maxlen=200)).append({
                        "event_id": evt['event_id'],
                        "timestamp": current_time,
                        "bbox": bbox,
                        "centroid": centroid,
                        "feat": feat,
                        "subject": subject,
                        "verified_identity": verified_identity,
                    })
                    if subject:
                        try:
                            from app.storage.database import SessionLocal, PersonCooldownDB
                            with SessionLocal() as db:
                                db.merge(PersonCooldownDB(subject_id=subject, event_id=evt['event_id'],
                                                          alerted_at=current_time))
                                db.commit()
                        except Exception:
                            pass
                    if feat:
                        from app.ai.reid import reid_deduplicator
                        reid_deduplicator.register_alert(
                            event_id=evt['event_id'],
                            camera_id=camera_id,
                            feat=feat,
                            subject_id=subject,
                            timestamp=current_time,
                            direction=evt.get('direction')
                        )
                        if feat.get("upper_color"):
                            evt["upper_clothing_color"] = feat.get("upper_color")
                        if feat.get("lower_color"):
                            evt["lower_clothing_color"] = feat.get("lower_color")
                    _spatial_record(camera_id, group, centroid, evt['event_id'],
                                    current_time, frame_shape, evt.get('direction'))
                else:
                    _spatial_record(camera_id, group, centroid, evt['event_id'],
                                    current_time, frame_shape, evt.get('direction'))

                evt['duration'] = evt['end_time'] - evt['start_time']
                evt['severity'] = compute_event_severity(evt)
                evt['is_loitering'] = bool(evt.get('is_loitering', False))
                evt['state'] = EventState.CONFIRMED
                evt['notify'] = not duplicate
                if duplicate:
                    evt.setdefault('attributes', {}).update(
                        related_event_id=duplicate_of, notification_suppression_reason=duplicate_reason,
                    )
                events_to_emit.append(copy.deepcopy(evt))
                evt["state"] = EventState.ACTIVE

            elif evt["state"] == EventState.ACTIVE:
                # Periodically emit active events to update duration in DB, and
                # refresh the presence record so a track-loss re-entry stays suppressed.
                from app.storage.snapshot import full_person_view, subject_sharpness, substantially_clearer_view
                improve_evidence = (
                    evt.get("object_type") == "person" and evt.get("_snapshot_upgrade_until", 0) > current_time
                    and obj_data["disappeared"] == 0
                )
                if improve_evidence:
                    current_box = obj_data.get("bbox")
                    previous_score = evt.get("_snapshot_sharpness", 0.0)
                    current_score = subject_sharpness(frame, current_box)
                    previous_box = evt.get("_snapshot_bbox")
                    previous_full = full_person_view(previous_box, frame_shape)
                    current_full = full_person_view(current_box, frame_shape)
                    sharper = current_score > max(35.0, previous_score * 1.6)
                    clearer = substantially_clearer_view(previous_box, current_box, frame_shape)
                    face_ok = (
                        not evt.get("_snap_has_face")
                        or (
                            current_time - float(obj_data.get("_face_seen_at") or 0.0) <= 0.6
                            and not (current_box and current_box[1] <= 4)
                        )
                    )
                    improve_evidence = face_ok and (
                        (current_full and not previous_full)
                        or (current_full == previous_full and (sharper or (clearer and current_score >= previous_score)))
                    )
                if improve_evidence or evt["frames_seen"] % 15 == 0:
                    evt["duration"] = evt["end_time"] - evt["start_time"]
                    self._refresh_presence(camera_id, evt, obj_data, frame, frame_shape)
                    update = copy.deepcopy(evt)
                    if improve_evidence:
                        update["_improve_evidence"] = True
                    events_to_emit.append(update)

        # 2. Check for completed events (objects that tracker has deregistered)
        completed_ids = []
        for obj_id, evt in self.active_events[camera_id].items():
            if obj_id not in tracked_objects:
                if evt["state"] in [EventState.ACTIVE, EventState.CONFIRMED]:
                    evt["state"] = EventState.COMPLETED
                    evt["duration"] = evt["end_time"] - evt["start_time"]
                    events_to_emit.append(copy.deepcopy(evt))
                    if evt["object_type"] == "person":
                        self._last_completed_person[camera_id] = evt

                completed_ids.append(obj_id)

        # 3. Tombstone cache: keep completed events briefly to prevent
        # re-entry from creating duplicate cards for the same person.
        # An object that just completed can re-enter within 5 minutes as the
        # same person, not a new anonymous visitor.
        for obj_id in completed_ids:
            from app.ai.baggage import baggage_tracker
            baggage_tracker.deregister(camera_id, obj_id)
            _tombstone = self.active_events[camera_id][obj_id]
            self._tombstone_cache.setdefault(camera_id, {})[obj_id] = {
                'event_id': _tombstone['event_id'],
                'subject_id': _tombstone.get('subject_id'),
                'class_name': _tombstone.get('class_name'),
                'completed_at': time.time(),
            }
            del self.active_events[camera_id][obj_id]

        # Purge tombstones older than 5 minutes
        _tombo_age = time.time()
        for c_id, tombstones in list(self._tombstone_cache.items()):
            stale = [oid for oid, entry in tombstones.items()
                     if _tombo_age - entry.get('completed_at', 0) > 300]
            for oid in stale:
                del tombstones[oid]
            if not tombstones:
                del self._tombstone_cache[c_id]

        return events_to_emit

