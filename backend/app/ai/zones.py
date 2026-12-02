"""
Zone and Tripwire Evaluation Engine.

Provides geometric evaluation of:
1. Polygon Intrusion (Inclusion) Zones: Objects must be within the zone to trigger alerts.
2. Exclusion (Privacy / Mask) Zones: Suppress alerts for background movement (trees, roads, stairs).
3. Directional Tripwires: Detects line crossing and movement vector direction.
"""

from typing import List, Dict, Any, Tuple, Optional
import threading
import numpy as np
import cv2

FULL_FRAME_ALERT_CLASSES = frozenset({"fire", "smoke"})


def point_in_polygon(point: Tuple[float, float], polygon: np.ndarray) -> bool:
    """Check whether a point (x, y) is inside or on the contour of a polygon."""
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


def line_segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float],
                            p3: Tuple[float, float], p4: Tuple[float, float]) -> Tuple[bool, float]:
    """
    Check if motion segment (p1 -> p2) intersects tripwire segment (p3 -> p4).
    Returns (intersects: bool, cross_product_direction: float).
    cross_product > 0 indicates crossing from one side, < 0 from the other.
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    if abs(denom) < 1e-6:
        return False, 0.0  # Lines are parallel or collinear

    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom
    ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom

    if 0.0 <= ua <= 1.0 and 0.0 <= ub <= 1.0:
        # Determine movement vector crossing direction relative to tripwire vector (p3 -> p4)
        # Vector tripwire: (vx_wire, vy_wire) = (x4 - x3, y4 - y3)
        # Vector motion: (vx_motion, vy_motion) = (x2 - x1, y2 - y1)
        # Cross product in 2D = vx_wire * vy_motion - vy_wire * vx_motion
        cross = (x4 - x3) * (y2 - y1) - (y4 - y3) * (x2 - x1)
        return True, cross

    return False, 0.0


def semantic_direction(crossing_direction: str, in_direction: str = 'left_to_right') -> str:
    """Map the physical crossing to footfall IN/OUT using the configured entry direction."""
    return 'in' if crossing_direction == (in_direction or 'left_to_right') else 'out'


class ZoneEvaluator:
    """Evaluates detections and tracklets against configured camera zones and tripwires."""

    _lock = threading.Lock()

    @staticmethod
    def to_pixel_polygon(points: List[List[float]], width: int, height: int) -> np.ndarray:
        """Convert polygon vertices (normalized or absolute) to integer pixel contours."""
        # Allow slight float epsilon (up to 1.05) from browser canvas rounding
        is_normalized = all(-0.05 <= p[0] <= 1.05 and -0.05 <= p[1] <= 1.05 for p in points)
        pixel_pts = []
        for p in points:
            if is_normalized:
                px = int(round(max(0.0, min(1.0, p[0])) * width))
                py = int(round(max(0.0, min(1.0, p[1])) * height))
            else:
                px = int(round(p[0]))
                py = int(round(p[1]))
            pixel_pts.append([px, py])
        return np.array(pixel_pts, dtype=np.int32).reshape((-1, 1, 2))

    @staticmethod
    def to_pixel_line(line_pts: List[List[float]], width: int, height: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Convert tripwire endpoints to pixel coordinates."""
        is_normalized = all(-0.05 <= p[0] <= 1.05 and -0.05 <= p[1] <= 1.05 for p in line_pts)
        if is_normalized:
            p1 = (max(0.0, min(1.0, line_pts[0][0])) * width, max(0.0, min(1.0, line_pts[0][1])) * height)
            p2 = (max(0.0, min(1.0, line_pts[1][0])) * width, max(0.0, min(1.0, line_pts[1][1])) * height)
        else:
            p1 = (float(line_pts[0][0]), float(line_pts[0][1]))
            p2 = (float(line_pts[1][0]), float(line_pts[1][1]))
        return p1, p2

    # Loitering dwell tracking: (camera_id, zone_id, object_id) -> (first_seen_timestamp, last_seen_timestamp)
    _zone_dwell_times: Dict[Tuple[str, str, int], Tuple[float, float]] = {}

    @classmethod
    def evaluate_detection_zones(cls, bbox: List[float], class_name: str,
                                 zones: list, frame_shape: Tuple[int, int],
                                 object_id: Optional[int] = None,
                                 timestamp: Optional[float] = None,
                                 camera_id: Optional[str] = None) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Evaluate if a detection should trigger an alert according to configured zones.
        Supports exclusion masks and inclusion zones with optional dwell/loitering thresholds.
        
        Returns:
            (allowed: bool, matched_zone_id: Optional[str], matched_zone_name: Optional[str])
        """
        if not zones:
            return True, None, None

        import time
        now = timestamp if timestamp is not None else time.time()

        # Opportunistic garbage collection of stale dwell tracklets (older than 120s)
        with cls._lock:
            if len(cls._zone_dwell_times) > 100:
                cls._zone_dwell_times = {k: v for k, v in cls._zone_dwell_times.items() if (now - v[1]) < 120.0}

        h_frame, w_frame = frame_shape[:2]
        x, y, w, h = bbox
        # Scale normalized bounding box to pixel coordinates if needed
        if max(x, y, w, h) <= 1.0 and (w_frame > 1 or h_frame > 1):
            x *= w_frame
            y *= h_frame
            w *= w_frame
            h *= h_frame

        # Representative contact/anchor points of the entity
        foot_point = (x + w / 2.0, y + h)           # Ground contact / feet
        center_point = (x + w / 2.0, y + h / 2.0)   # Mass centroid
        lower_point = (x + w / 2.0, y + h * 0.8)    # Lower torso
        check_points = [foot_point, lower_point, center_point]

        # Check exclusion zones first: if ANY representative point is in an exclusion zone, suppress!
        for z in zones:
            if not getattr(z, 'enabled', True):
                continue
            z_type = getattr(z, 'type', 'inclusion')
            if z_type == 'exclusion':
                z_classes = getattr(z, 'alert_classes', None)
                if z_classes and class_name.lower() not in [c.lower() for c in z_classes]:
                    continue
                poly = cls.to_pixel_polygon(z.points, w_frame, h_frame)
                if any(point_in_polygon(pt, poly) for pt in check_points):
                    return False, getattr(z, 'id', None), getattr(z, 'name', 'Exclusion')

        # Check inclusion zones (ROIs)
        inclusion_zones = [z for z in zones if getattr(z, 'type', 'inclusion') == 'inclusion' and getattr(z, 'enabled', True)]
        if not inclusion_zones:
            # No inclusion zones defined; detection allowed as long as not in exclusion zone
            return True, None, None

        for z in inclusion_zones:
            z_classes = getattr(z, 'alert_classes', None)
            if z_classes and class_name.lower() not in [c.lower() for c in z_classes]:
                continue
            poly = cls.to_pixel_polygon(z.points, w_frame, h_frame)
            if any(point_in_polygon(pt, poly) for pt in check_points):
                zid = getattr(z, 'id', None) or getattr(z, 'name', 'Inclusion')
                zname = getattr(z, 'name', 'Inclusion')
                loitering_thresh = getattr(z, 'loitering_seconds', 0) or 0
                if loitering_thresh > 0 and object_id is not None:
                    cam_key = str(camera_id or 'default')
                    key = (cam_key, str(zid), int(object_id))
                    with cls._lock:
                        first_seen, last_seen = cls._zone_dwell_times.get(key, (now, now))
                        # Reset dwell if absent from zone for more than 3.0 seconds
                        if (now - last_seen) > 3.0:
                            first_seen = now
                        cls._zone_dwell_times[key] = (first_seen, now)
                    dwell_seconds = now - first_seen
                    if dwell_seconds < loitering_thresh:
                        return False, getattr(z, 'id', None), f"Loitering Pending ({int(dwell_seconds)}s / {loitering_thresh}s)"
                    return True, getattr(z, 'id', None), f"{zname} (Loitering {int(dwell_seconds)}s)"
                return True, getattr(z, 'id', None), zname

        # Has inclusion zones, but detection is outside all of them
        return False, None, None

    @classmethod
    def evaluate_tripwires(cls, p_prev_or_traj: Any, p_curr: Optional[Tuple[float, float]],
                           class_name: str, tripwires: list, frame_shape: Tuple[int, int]) -> Optional[Dict[str, Any]]:
        """
        Evaluate if an object motion vector or trajectory crossed any active tripwires.
        Accepts either:
          1. (p_prev, p_curr): Two consecutive points.
          2. (trajectory_list, None): A deque or list of trajectory points.
        """
        if not tripwires:
            return None

        h_frame, w_frame = frame_shape[:2]

        # Extract list of adjacent motion segments to test
        segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        if p_curr is not None and isinstance(p_prev_or_traj, (tuple, list)):
            p1 = (float(p_prev_or_traj[0]), float(p_prev_or_traj[1]))
            p2 = (float(p_curr[0]), float(p_curr[1]))
            # Normalize if needed
            if max(p1[0], p1[1], p2[0], p2[1]) <= 1.0:
                p1 = (p1[0] * w_frame, p1[1] * h_frame)
                p2 = (p2[0] * w_frame, p2[1] * h_frame)
            segments.append((p1, p2))
        elif hasattr(p_prev_or_traj, '__iter__'):
            pts = list(p_prev_or_traj)
            # Check recent consecutive steps in the trajectory (up to last 6 steps)
            start_idx = max(0, len(pts) - 6)
            for i in range(start_idx, len(pts) - 1):
                p1 = (float(pts[i][0]), float(pts[i][1]))
                p2 = (float(pts[i + 1][0]), float(pts[i + 1][1]))
                if max(p1[0], p1[1], p2[0], p2[1]) <= 1.0:
                    p1 = (p1[0] * w_frame, p1[1] * h_frame)
                    p2 = (p2[0] * w_frame, p2[1] * h_frame)
                segments.append((p1, p2))

        if not segments:
            return None

        for tw in tripwires:
            if not getattr(tw, 'enabled', True):
                continue
            tw_classes = getattr(tw, 'alert_classes', None)
            if tw_classes and class_name.lower() not in [c.lower() for c in tw_classes]:
                continue
            
            p3, p4 = cls.to_pixel_line(tw.line, w_frame, h_frame)
            direction_allowed = getattr(tw, 'direction', 'both')

            # Test each segment; return on first valid crossing
            for p1, p2 in segments:
                crossed, cross_prod = line_segments_intersect(p1, p2, p3, p4)
                if crossed:
                    # In screen coordinates (y-axis points downwards), cross_prod < 0 represents left-to-right motion
                    crossing_dir = "left_to_right" if cross_prod < 0 else "right_to_left"
                    # Both crossings are recorded so footfall can count entries
                    # and exits. The alert direction only controls notifications.
                    return {
                        "tripwire_id": getattr(tw, 'id', 'tw'),
                        "tripwire_name": getattr(tw, 'name', 'Tripwire'),
                        "crossing_direction": crossing_dir,
                        "in_direction": getattr(tw, 'in_direction', 'left_to_right'),
                        "alert_allowed": (direction_allowed == 'both'
                                          or direction_allowed == crossing_dir),
                    }
        return None
