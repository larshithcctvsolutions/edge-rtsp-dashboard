import numpy as np
from collections import OrderedDict, deque
from typing import List, Dict, Any, Tuple, Optional, Set

PERSON_CLASSES = {
    "person", "male", "female", "male_adult", "female_adult", "male_child", "female_child",
    "customer_male", "customer_female", "staff_male", "staff_female", "security",
    "frisking_male", "frisking_female", "m_face", "f_face", "m_side_face", "f_side_face", "side_face"
}
VEHICLE_CLASSES = {"car", "motorcycle", "truck", "bus", "bicycle", "vehicle"}
ANIMAL_CLASSES = {"cat", "dog", "pet", "cow", "horse", "sheep", "elephant", "bear", "zebra", "giraffe", "animal", "snake"}


def are_classes_compatible(c1: str, c2: str) -> bool:
    c1, c2 = c1.lower(), c2.lower()
    if c1 == c2:
        return True
    if c1 in PERSON_CLASSES and c2 in PERSON_CLASSES:
        return True
    if c1 in VEHICLE_CLASSES and c2 in VEHICLE_CLASSES:
        return True
    if c1 in ANIMAL_CLASSES and c2 in ANIMAL_CLASSES:
        return True
    return False


def box_iou(box1: List[float], box2: List[float]) -> float:
    """Compute Intersection over Union (IoU) between two [x, y, w, h] bounding boxes."""
    if not box1 or not box2 or len(box1) < 4 or len(box2) < 4:
        return 0.0
    try:
        x1, y1, w1, h1 = [float(v) for v in box1[:4]]
        x2, y2, w2, h2 = [float(v) for v in box2[:4]]

        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)

        inter_w = max(0.0, xi2 - xi1)
        inter_h = max(0.0, yi2 - yi1)
        inter_area = inter_w * inter_h

        union_area = (w1 * h1) + (w2 * h2) - inter_area
        if union_area <= 0.0:
            return 0.0
        return float(inter_area / union_area)
    except Exception:
        return 0.0


class CentroidTracker:
    """
    ByteTrack-enhanced Multi-Object Tracker.
    
    Combines:
    1. Bounding box IoU matching with Euclidean centroid distance
    2. Velocity prediction and trajectory history (for directional tripwires)
    3. Two-stage detection association (prevents track loss during occlusions)
    """

    def __init__(self, max_disappeared: int = 8, max_distance: float = 85.0):
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, bbox, class_name, timestamp, model_id="unknown", confidence=0.0):
        self.objects[self.next_object_id] = {
            "centroid": centroid,
            "first_centroid": centroid,
            "displacement": 0.0,
            "max_displacement": 0.0,
            "bbox": bbox,
            "class_name": class_name,
            "model_id": model_id,
            "confidence": confidence,
            "disappeared": 0,
            "first_seen": timestamp,
            "last_seen": timestamp,
            "velocity": (0.0, 0.0),
            "last_observed_bbox": list(bbox),
            "speed_pixels_per_sec": 0.0,
            "trajectory": deque([centroid], maxlen=25)
        }
        self.next_object_id += 1

    def deregister(self, object_id):
        if object_id in self.objects:
            del self.objects[object_id]

    def _associate(self, object_ids: List[int], rect_indices: List[int], rects: List[Dict[str, Any]]) -> Tuple[Set[Tuple[int, int]], Set[int], Set[int]]:
        """Match existing tracklets with a candidate subset of detection rects using IoU + Centroid Distance."""
        if not object_ids or not rect_indices:
            return set(), set(object_ids), set(rect_indices)

        # Build cost matrix: lower is better
        cost_matrix = np.full((len(object_ids), len(rect_indices)), np.inf, dtype=np.float32)

        for r_idx, obj_id in enumerate(object_ids):
            obj = self.objects[obj_id]
            # Avoid double-projecting occluded objects whose centroids were already coasted
            if obj.get("disappeared", 0) > 0:
                pred_cx = obj["centroid"][0]
                pred_cy = obj["centroid"][1]
            else:
                pred_cx = obj["centroid"][0] + obj["velocity"][0]
                pred_cy = obj["centroid"][1] + obj["velocity"][1]

            for c_idx, det_idx in enumerate(rect_indices):
                det = rects[det_idx]
                if not are_classes_compatible(obj["class_name"], det["class_name"]):
                    continue

                dx = det["bbox"][0] + det["bbox"][2] / 2.0
                dy = det["bbox"][1] + det["bbox"][3] / 2.0
                dist = np.hypot(pred_cx - dx, pred_cy - dy)

                # A turn can invalidate the velocity prediction. A strong overlap
                # with the last observed box still supports the same short-lived track.
                observed_box = obj.get("last_observed_bbox", obj["bbox"])
                observed_iou = box_iou(observed_box, det["bbox"])
                turning = (obj["class_name"].lower() == "person"
                           and det["class_name"].lower() == "person"
                           and obj.get("disappeared", 0) <= 3
                           and observed_iou >= 0.50)
                effective_max = float(self.max_distance)
                if obj["class_name"].lower() in PERSON_CLASSES and det["class_name"].lower() in PERSON_CLASSES:
                    ow, oh = float(obj["bbox"][2]), float(obj["bbox"][3])
                    dw, dh = float(det["bbox"][2]), float(det["bbox"][3])
                    effective_max = max(effective_max, ow * 1.8, oh * 0.9, dw * 1.8, dh * 0.9)
                if dist > effective_max * 1.5 and not turning:
                    continue

                iou = box_iou(obj["bbox"], det["bbox"])
                if turning:
                    iou = max(iou, observed_iou)
                # Cost is weighted between (1 - IoU) and normalized Euclidean distance
                # Strong IoU dramatically reduces cost even with high motion
                norm_dist = min(1.0, dist / max(1.0, effective_max))
                cost = (1.0 - iou) * 0.60 + norm_dist * 0.40
                cost_matrix[r_idx, c_idx] = cost

        matched_pairs = set()
        unmatched_objs = set(object_ids)
        unmatched_dets = set(rect_indices)

        # Greedy association by minimum cost
        while True:
            min_val = np.min(cost_matrix)
            if min_val >= 0.96 or np.isinf(min_val):
                break
            r, c = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
            obj_id = object_ids[r]
            det_idx = rect_indices[c]

            matched_pairs.add((obj_id, det_idx))
            unmatched_objs.discard(obj_id)
            unmatched_dets.discard(det_idx)

            cost_matrix[r, :] = np.inf
            cost_matrix[:, c] = np.inf

        return matched_pairs, unmatched_objs, unmatched_dets

    def update(self, rects: List[Dict[str, Any]], timestamp: float) -> OrderedDict:
        rects = [r for r in rects if r.get("bbox") and len(r["bbox"]) >= 4]
        if len(rects) == 0:
            for object_id in list(self.objects.keys()):
                self.objects[object_id]["disappeared"] += 1
                vx, vy = self.objects[object_id].get("velocity", (0.0, 0.0))
                decay = max(0.0, 1.0 - (self.objects[object_id]["disappeared"] * 0.15))
                cur_cx, cur_cy = self.objects[object_id]["centroid"]
                new_cx = cur_cx + vx * decay
                new_cy = cur_cy + vy * decay
                self.objects[object_id]["centroid"] = (new_cx, new_cy)
                bx, by, bw, bh = self.objects[object_id]["bbox"]
                self.objects[object_id]["bbox"] = [bx + vx * decay, by + vy * decay, bw, bh]
                if "trajectory" in self.objects[object_id]:
                    self.objects[object_id]["trajectory"].append((new_cx, new_cy))

                if self.objects[object_id]["disappeared"] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = []
        for r in rects:
            try:
                x, y, w, h = [float(v) for v in r["bbox"][:4]]
                input_centroids.append((x + w / 2.0, y + h / 2.0))
            except Exception:
                input_centroids.append((0.0, 0.0))

        if len(self.objects) == 0:
            for i in range(len(rects)):
                conf = rects[i].get("confidence")
                # Filter out low-confidence false-positive noise from initializing tracks
                if conf is None or conf >= 0.35:
                    bbox = rects[i]["bbox"]
                    if any(box_iou(bbox, obj["bbox"]) >= 0.50 for obj in self.objects.values()):
                        continue
                    self.register(input_centroids[i], bbox, rects[i]["class_name"], timestamp,
                                  model_id=rects[i].get("model_id", "unknown"), confidence=rects[i].get("confidence", 0.0))
            return self.objects

        # Two-stage association:
        # Stage 1: High-confidence detections (conf >= 0.35 or not specified)
        high_indices = [i for i, r in enumerate(rects) if r.get("confidence") is None or r.get("confidence", 0.0) >= 0.35]
        low_indices = [i for i, r in enumerate(rects) if r.get("confidence") is not None and r.get("confidence", 0.0) < 0.35]

        object_ids = list(self.objects.keys())
        matches_stage1, unmatched_objs, unmatched_high_dets = self._associate(object_ids, high_indices, rects)

        # Stage 2: Match remaining unmatched objects with low-confidence detections
        matches_stage2, unmatched_objs, _ = self._associate(list(unmatched_objs), low_indices, rects)

        all_matches = matches_stage1.union(matches_stage2)

        # Update matched tracks
        for obj_id, det_idx in all_matches:
            curr_c = input_centroids[det_idx]
            prev_c = self.objects[obj_id]["centroid"]
            vx = curr_c[0] - prev_c[0]
            vy = curr_c[1] - prev_c[1]

            first_c = self.objects[obj_id].get("first_centroid", curr_c)
            disp = float(np.hypot(curr_c[0] - first_c[0], curr_c[1] - first_c[1]))
            last_t = self.objects[obj_id].get("last_seen", timestamp)
            dt = max(0.001, timestamp - last_t)
            inst_speed = float(np.hypot(vx, vy) / dt) if dt > 0.005 else 0.0
            old_speed = float(self.objects[obj_id].get("speed_pixels_per_sec", 0.0))
            smoothed_speed = round(0.6 * inst_speed + 0.4 * old_speed, 1) if old_speed > 0 else round(inst_speed, 1)

            self.objects[obj_id]["centroid"] = curr_c
            self.objects[obj_id]["displacement"] = disp
            self.objects[obj_id]["max_displacement"] = max(self.objects[obj_id].get("max_displacement", 0.0), disp)
            self.objects[obj_id]["speed_pixels_per_sec"] = smoothed_speed
            self.objects[obj_id]["bbox"] = rects[det_idx]["bbox"]
            self.objects[obj_id]["last_observed_bbox"] = list(rects[det_idx]["bbox"])
            self.objects[obj_id]["class_name"] = rects[det_idx]["class_name"]
            self.objects[obj_id]["model_id"] = rects[det_idx].get("model_id", "unknown")
            self.objects[obj_id]["confidence"] = rects[det_idx].get("confidence", 0.0)
            self.objects[obj_id]["disappeared"] = 0
            self.objects[obj_id]["last_seen"] = timestamp
            # Smooth velocity update (moving average)
            old_vx, old_vy = self.objects[obj_id].get("velocity", (0.0, 0.0))
            self.objects[obj_id]["velocity"] = (0.7 * vx + 0.3 * old_vx, 0.7 * vy + 0.3 * old_vy)
            if "trajectory" not in self.objects[obj_id]:
                self.objects[obj_id]["trajectory"] = deque(maxlen=25)
            self.objects[obj_id]["trajectory"].append(curr_c)

        # Handle unmatched objects (disappeared count with damped velocity projection)
        for obj_id in unmatched_objs:
            self.objects[obj_id]["disappeared"] += 1
            # Coast trajectory forward so brief occlusions don't snap/split the track
            vx, vy = self.objects[obj_id].get("velocity", (0.0, 0.0))
            decay = max(0.0, 1.0 - (self.objects[obj_id]["disappeared"] * 0.15))
            cur_cx, cur_cy = self.objects[obj_id]["centroid"]
            new_cx = cur_cx + vx * decay
            new_cy = cur_cy + vy * decay
            self.objects[obj_id]["centroid"] = (new_cx, new_cy)
            bx, by, bw, bh = self.objects[obj_id]["bbox"]
            self.objects[obj_id]["bbox"] = [bx + vx * decay, by + vy * decay, bw, bh]
            if "trajectory" in self.objects[obj_id]:
                self.objects[obj_id]["trajectory"].append((new_cx, new_cy))

            if self.objects[obj_id]["disappeared"] > self.max_disappeared:
                self.deregister(obj_id)

        # Register remaining high-confidence detections as new objects (with overlap suppression)
        for det_idx in unmatched_high_dets:
            bbox = rects[det_idx]["bbox"]
            if any(box_iou(bbox, obj["bbox"]) >= 0.50 for obj in self.objects.values()):
                continue
            self.register(input_centroids[det_idx], bbox, rects[det_idx]["class_name"], timestamp,
                          model_id=rects[det_idx].get("model_id", "unknown"), confidence=rects[det_idx].get("confidence", 0.0))

        return self.objects
