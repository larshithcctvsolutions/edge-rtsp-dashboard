"""
Baggage & Luggage Carrying, Drop, and Transition Detection Engine.

Tracks luggage items (carry bag, backpack, handbag, suitcase):
1. Associates detected bags with overlapping / carrying person tracks.
2. Tracks intra-track and cross-tripwire transitions:
   - Entered with bag -> exited/returned empty ("bag_dropped" / left luggage).
   - Entered empty -> exited/returned carrying bag ("asset_removal" / shoplifting / bag picked).
3. Stationary unattended luggage detection:
   - Bag left on the ground with no person nearby for > 15 seconds.
"""

import time
import math
from collections import deque
from typing import Dict, Any, List, Tuple, Optional


LUGGAGE_CLASSES = {
    "bag", "backpack", "handbag", "suitcase", "luggage", "carry_bag", "briefcase"
}


def overlap_fraction(box, region):
    if not box or not region or len(box) < 4 or len(region) < 4:
        return 0.0
    x, y, w, h = [float(v) for v in box[:4]]
    rx, ry, rw, rh = [float(v) for v in region[:4]]
    inter_w = max(0.0, min(x + w, rx + rw) - max(x, rx))
    inter_h = max(0.0, min(y + h, ry + rh) - max(y, ry))
    intersection = inter_w * inter_h
    return intersection / max(1.0, min(w * h, rw * rh))


def associate_baggage_with_persons(
    bag_detections: List[Dict[str, Any]],
    tracked_persons: Dict[int, Dict[str, Any]]
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """
    Associate bag/suitcase detections with tracked persons using spatial proximity and overlap.
    Returns:
      person_bags: { obj_id -> list of bag detections }
      unassociated_bags: [ bag_detection, ... ]
    """
    person_bags: Dict[int, List[Dict[str, Any]]] = {oid: [] for oid in tracked_persons}
    unassociated_bags: List[Dict[str, Any]] = []

    for bag in bag_detections:
        bbox = bag.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        bx, by, bw, bh = [float(v) for v in bbox[:4]]
        bcx = bx + bw / 2.0
        bcy = by + bh / 2.0

        best_oid = None
        best_score = -1.0

        for oid, p_obj in tracked_persons.items():
            if p_obj.get("disappeared"):
                continue
            p_cls = str(p_obj.get("class_name", "")).strip().lower()
            if p_cls and p_cls not in ("person", "male", "female", "man", "woman", "child", "staff_male", "staff_female", "customer_male", "customer_female", "security", "unknown"):
                continue
            p_box = p_obj.get("bbox")
            if not p_box or len(p_box) < 4:
                continue
            px, py, pw, ph = [float(v) for v in p_box[:4]]

            # Horizontal span includes hands/shoulders slightly outside person box
            in_horiz = (px - 0.25 * pw) <= bcx <= (px + 1.25 * pw)
            in_vert = (py + 0.08 * ph) <= bcy <= (py + 1.15 * ph)
            overlap = overlap_fraction(bbox, p_box)

            if overlap >= 0.20 or (in_horiz and in_vert):
                # Score combines IoU overlap and distance to person center
                p_center_x = px + pw / 2.0
                p_center_y = py + ph / 2.0
                dist_norm = math.hypot((bcx - p_center_x) / max(1.0, pw), (bcy - p_center_y) / max(1.0, ph))
                score = overlap * 0.70 + max(0.0, 1.0 - dist_norm) * 0.30

                if score > best_score:
                    best_score = score
                    best_oid = oid

        if best_oid is not None and best_score >= 0.25:
            person_bags[best_oid].append(bag)
        else:
            unassociated_bags.append(bag)

    return person_bags, unassociated_bags


class BaggageTransitionTracker:
    """
    Tracks luggage carrying status for tracked objects and evaluates transitions:
    - Entered carrying bag -> exited/returned empty (bag dropped / left behind)
    - Entered empty -> exited/returned carrying bag (asset removal / bag picked up)
    - Unattended stationary bags
    """

    def __init__(self, unattended_seconds: float = 15.0):
        self.unattended_seconds = unattended_seconds
        # Intra-track state: { (camera_id, obj_id) -> state_dict }
        self._track_states: Dict[Tuple[str, int], Dict[str, Any]] = {}
        # Cross-visit / tripwire memory: { subject_key -> {"has_bag", "bag_type", "timestamp", "direction"} }
        self._visit_memory: Dict[str, Dict[str, Any]] = {}
        self._unattended_bags: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def update_track_baggage(
        self,
        camera_id: str,
        obj_id: int,
        obj_data: Dict[str, Any],
        bags: List[Dict[str, Any]],
        current_time: float
    ) -> Dict[str, Any]:
        """
        Update luggage carrying state for an active person track and evaluate transitions.
        """
        key = (camera_id, obj_id)
        has_bag = len(bags) > 0
        primary_bag = max(bags, key=lambda b: float(b.get("confidence", 0.0) or 0.0)) if bags else None
        bag_type = primary_bag["class_name"].lower() if primary_bag else None
        bag_bbox = primary_bag.get("bbox") if primary_bag else None

        state = self._track_states.setdefault(key, {
            "first_seen": current_time,
            "entry_has_bag": None,
            "entry_bag_type": None,
            "bag_history": deque(maxlen=25),
            "transition": None,
            "alerted_transition": None,
        })

        state["bag_history"].append(1 if has_bag else 0)
        frames_seen = len(state["bag_history"])

        # Settle entry bag state during initial frames (first 4-6 sightings)
        if state["entry_has_bag"] is None and frames_seen >= 4:
            initial_ratio = sum(state["bag_history"]) / float(frames_seen)
            state["entry_has_bag"] = initial_ratio >= 0.50
            state["entry_bag_type"] = bag_type if state["entry_has_bag"] else None

        # Determine smoothed current bag carrying status
        current_ratio = sum(state["bag_history"]) / float(max(1, frames_seen))
        smoothed_has_bag = current_ratio >= 0.45

        transition = None
        transition_desc = None

        # Check for state change once the track has sufficient observations (> 12 frames)
        if state["entry_has_bag"] is not None and frames_seen >= 12:
            entry_bag = state["entry_has_bag"]

            # Scenario A: Entered with bag -> now has NO bag (bag dropped / left behind)
            if entry_bag and not smoothed_has_bag and current_ratio <= 0.15:
                transition = "entered_with_bag_exited_empty"
                e_type = state.get("entry_bag_type") or "bag"
                transition_desc = f"Person entered carrying a {e_type} but is now empty-handed (bag dropped or left luggage)"

            # Scenario B: Entered empty -> now HAS bag (bag picked up / asset removal)
            elif not entry_bag and smoothed_has_bag and current_ratio >= 0.70:
                transition = "entered_empty_exited_with_bag"
                c_type = bag_type or "bag"
                transition_desc = f"Person entered empty-handed but is now carrying a {c_type} (bag picked / asset removal)"

        state["transition"] = transition

        # Cross-tripwire / visit memory check
        subject_key = obj_data.get("subject_id")
        direction = obj_data.get("direction")
        cross_transition = None

        if subject_key:
            prev = self._visit_memory.get(subject_key)
            if prev and (current_time - prev["timestamp"] < 1800.0):  # within 30 minutes
                prev_has_bag = prev.get("has_bag", False)
                prev_dir = prev.get("direction")

                # If previous was IN and current is OUT, or reverse tripwire
                if (prev_dir == "in" and direction == "out") or (prev_has_bag != smoothed_has_bag):
                    if prev_has_bag and not smoothed_has_bag:
                        cross_transition = "entered_with_bag_exited_empty"
                        transition_desc = f"Subject entered carrying {prev.get('bag_type','bag')} but is returning empty"
                    elif not prev_has_bag and smoothed_has_bag:
                        cross_transition = "entered_empty_exited_with_bag"
                        transition_desc = f"Subject entered empty but is returning carrying {bag_type or 'bag'}"

            # Update memory on entry or first visit
            if direction == "in" or subject_key not in self._visit_memory:
                self._visit_memory[subject_key] = {
                    "has_bag": smoothed_has_bag,
                    "bag_type": bag_type,
                    "timestamp": current_time,
                    "direction": direction,
                    "camera_id": camera_id
                }

        # Periodic memory cleanup to prevent unbounded dictionary growth
        if len(self._visit_memory) > 300:
            stale = [k for k, v in self._visit_memory.items() if current_time - v.get("timestamp", 0.0) > 3600.0]
            for k in stale:
                self._visit_memory.pop(k, None)

        effective_transition = transition or cross_transition

        return {
            "has_bag": smoothed_has_bag,
            "bag_type": bag_type,
            "bag_count": len(bags),
            "bag_bbox": bag_bbox,
            "baggage_transition": effective_transition,
            "transition_description": transition_desc,
            "is_bag_dropped": effective_transition == "entered_with_bag_exited_empty",
            "is_asset_removal": effective_transition == "entered_empty_exited_with_bag",
        }

    def check_unattended_bags(
        self,
        camera_id: str,
        unassociated_bags: List[Dict[str, Any]],
        current_time: float,
        door_rois: Optional[List[Tuple[float, float, float, float]]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        delivery_mode: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Check for stationary luggage left on the floor without any owner nearby.
        Uses proximity tracking to prevent grid jitter and a grace period for missed frames.
        """
        unattended_alerts = []
        matched_keys = set()

        # Expire old sightings before matching so downtime cannot count as dwell time.
        expired = [key for key, entry in self._unattended_bags.items()
                   if key[0] == camera_id and current_time - entry["last_seen_ts"] > 5.0]
        for key in expired:
            del self._unattended_bags[key]

        for bag in unassociated_bags:
            bbox = bag.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
            cx, cy = bx + bw / 2.0, by + bh / 2.0

            # Measure drift from the initial location so a slowly moving bag
            # cannot accumulate stationary dwell time.
            best_key = None
            best_dist = float('inf')
            for key, entry in self._unattended_bags.items():
                if key[0] != camera_id or key in matched_keys:
                    continue
                ecx, ecy = entry["anchor"]
                dist = math.hypot(cx - ecx, cy - ecy)
                if dist < 60.0 and dist < best_dist:
                    best_key = key
                    best_dist = dist

            if best_key is not None:
                entry = self._unattended_bags[best_key]
                entry["last_seen_ts"] = current_time
                entry["bbox"] = bbox
                entry["confidence"] = max(entry["confidence"], bag.get("confidence", 0.5))
                matched_keys.add(best_key)
            else:
                import uuid
                new_key = (camera_id, uuid.uuid4().hex[:8])
                entry = {
                    "start_ts": current_time,
                    "last_seen_ts": current_time,
                    "anchor": (cx, cy),
                    "bbox": bbox,
                    "bag_type": bag.get("class_name", "bag").lower(),
                    "confidence": bag.get("confidence", 0.5),
                    "alerted": False,
                }
                self._unattended_bags[new_key] = entry
                matched_keys.add(new_key)

            elapsed = current_time - entry["start_ts"]
            if elapsed >= self.unattended_seconds and not entry["alerted"]:
                entry["alerted"] = True
                is_delivery = False
                if delivery_mode and door_rois and frame_shape and len(frame_shape) >= 2:
                    fh, fw = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
                    nx, ny = cx / fw, cy / fh
                    is_delivery = any(
                        (float(roi[0]) - 0.06) <= nx <= (float(roi[2]) + 0.06)
                        and (float(roi[1]) - 0.06) <= ny <= (float(roi[3]) + 0.06)
                        for roi in door_rois if roi and len(roi) >= 4
                    )
                if is_delivery:
                    unattended_alerts.append({
                        "camera_id": camera_id,
                        "class_name": "parcel_delivered",
                        "object_type": "delivery",
                        "bag_type": entry["bag_type"],
                        "bbox": entry["bbox"],
                        "confidence": entry["confidence"],
                        "duration": round(elapsed, 1),
                        "start_time": entry["start_ts"],
                        "end_time": current_time,
                        "severity": "medium",
                        "state": "CONFIRMED",
                        "title": "Parcel / Package Left at Doorstep",
                        "detail": f"Stationary {entry['bag_type']} resting near doorway for {int(elapsed)} seconds",
                    })
                else:
                    unattended_alerts.append({
                        "camera_id": camera_id,
                        "class_name": "unattended_bag",
                        "object_type": "bag",
                        "bag_type": entry["bag_type"],
                        "bbox": entry["bbox"],
                        "confidence": entry["confidence"],
                        "duration": round(elapsed, 1),
                        "start_time": entry["start_ts"],
                        "end_time": current_time,
                        "severity": "critical",
                        "state": "CONFIRMED",
                        "title": f"Unattended {entry['bag_type'].title()} Detected",
                        "detail": f"Stationary {entry['bag_type']} left unattended for {int(elapsed)} seconds without owner",
                    })

        return unattended_alerts

    def deregister(self, camera_id: str, obj_id: int):
        self._track_states.pop((camera_id, obj_id), None)

    def reset(self):
        self._track_states.clear()
        self._visit_memory.clear()
        self._unattended_bags.clear()


baggage_tracker = BaggageTransitionTracker()
