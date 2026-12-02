"""
SCANALITIX EDGE AI - Main Entry Point.

Starts the AI worker loop and FastAPI server.
"""

import os
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
os.environ["OV_TELEMETRY_OPTOUT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|buffer_size;4194304|max_delay;1000000|reorder_queue_size;30|flags;low_delay|threads;1")

import cv2
cv2.setNumThreads(1)
_clahe_enhancer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

import sys
import pathlib
if sys.platform == "win32":
    pathlib.PosixPath = pathlib.WindowsPath

# ── Rotating file logger ──────────────────────────────────────────────────────
# Writes all output to runtime/logs/edge_rtsp.log so production issues on the
# Pi can be diagnosed even after a restart.  Stdout is preserved for systemd.
import heapq
import logging
import threading
from logging.handlers import RotatingFileHandler

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _running_under_tests() -> bool:
    """Keep test traffic out of the production log that operators diagnose."""
    if os.getenv("EDGE_TESTING") == "1" or os.getenv("PYTEST_CURRENT_TEST"):
        return True
    argv = " ".join(sys.argv[:2]).lower()
    return "unittest" in argv or "pytest" in argv


class _LoggingPrinter:
    """File-like proxy that mirrors writes into the logger and the real stream."""
    def __init__(self, logger, orig_stream, level=logging.INFO):
        self._logger = logger
        self._orig = orig_stream
        self._level = level
        self._state = threading.local()
        self.encoding = "utf-8"
        self.errors = "replace"

    def write(self, message):
        text = message if isinstance(message, str) else str(message)
        if not text:
            return 0
        depth = getattr(self._state, "depth", 0)
        if depth:
            # A logging handler failed and tried to report through sys.stderr.
            # Write straight to the real stream so the two never recurse.
            self._write_original(text)
            return len(text)
        self._state.depth = depth + 1
        try:
            if text.strip():
                self._logger.log(self._level, text.rstrip())
        finally:
            self._state.depth = depth
        return len(text)

    def _write_original(self, text):
        if self._orig is None:
            return
        try:
            self._orig.write(text)
        except Exception:
            pass

    def flush(self):
        if hasattr(self._orig, "flush"):
            try:
                self._orig.flush()
            except Exception:
                pass

    def isatty(self):
        return bool(self._orig is not None and hasattr(self._orig, "isatty") and self._orig.isatty())

    def fileno(self):
        if self._orig is not None and hasattr(self._orig, "fileno"):
            return self._orig.fileno()
        raise OSError("Not a TTY")

    def writable(self):
        return True

    def readable(self):
        return False

    def seekable(self):
        return False

    @property
    def closed(self):
        return bool(getattr(self._orig, "closed", False))

    def close(self):
        self.flush()

    def __getattr__(self, name):
        if self._orig is None:
            raise AttributeError(name)
        return getattr(self._orig, name)


def _configure_stream(stream):
    """Make console output tolerant of names/symbols the OS code page cannot encode."""
    if stream is None:
        return None
    try:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    return stream


def _setup_logging() -> str:
    """Install file + console handlers once, even if this module is imported twice."""
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runtime", "logs"))
    os.makedirs(log_dir, exist_ok=True)
    filename = "edge_rtsp_test.log" if _running_under_tests() else "edge_rtsp.log"
    path = os.path.join(log_dir, filename)

    root = logging.getLogger()
    if getattr(root, "_scanalitix_logging_ready", False):
        return path
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)

    try:
        file_handler = RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError as exc:
        root.warning("File logging unavailable (%s); continuing with console output", exc)

    current_stdout = getattr(sys.stdout, "_orig", None) or sys.__stdout__ or sys.stdout
    current_stderr = getattr(sys.stderr, "_orig", None) or sys.__stderr__ or sys.stderr
    current_stdout = _configure_stream(current_stdout)
    current_stderr = _configure_stream(current_stderr)

    if current_stdout is not None:
        stream_handler = logging.StreamHandler(current_stdout)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

    # Dashboard status polling otherwise fills the whole rotation window with
    # access lines and hides the camera/worker diagnostics we need after a crash.
    if not _running_under_tests() and os.getenv("EDGE_LOG_ACCESS", "").lower() not in ("1", "true", "yes"):
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    if not isinstance(sys.stdout, _LoggingPrinter):
        sys.stdout = _LoggingPrinter(logging.getLogger("stdout"), current_stdout or sys.stdout, logging.INFO)
    if not isinstance(sys.stderr, _LoggingPrinter):
        sys.stderr = _LoggingPrinter(logging.getLogger("stderr"), current_stderr or sys.stderr, logging.ERROR)

    root._scanalitix_logging_ready = True
    return path


_log_path = _setup_logging()
_main_log = logging.getLogger("main")
_main_log.info("Logging initialized -> %s", _log_path)

import cv2
import numpy as np
import socket
import time
import copy
import traceback
from app.core.config import settings
from app.core.schedule import monitoring_active
from app.pipeline.manager import CameraManager
from app.ai.factory import create_inference_engine
from app.ai.filter import DetectionFilter, MIN_FIRE_CONFIDENCE, enhance_night_frame, night_state
from app.ai.identity_vote import identity_vote_resolver
from app.ai.person_crop import padded_person_view
from app.tracking.engine import TrackingEngine
from app.events.engine import EventEngine
from app.storage.snapshot import SnapshotEngine, full_person_view, subject_sharpness
from app.storage.database import init_db, start_db_worker, stop_db_worker, db_queue
from app.api.server import app, broadcast_event, register_startup_hook, register_shutdown_hook
from app.notify.policy import notification_policy
from app.notify.workers import start_workers
from app.ai.multi_runner import deduplicate_model_detections

if __name__ == "__main__":
    sys.modules["main"] = sys.modules[__name__]

ai_running = False
_ai_thread = None
_ai_engine = None   # Global reference for hot-reload
_pose_estimator = None  # Optional Hailo pose estimator for fall validation
_camera_manager = None  # Global reference for live frame preview
_SEVERITY_PRIORITY = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


class PriorityClipPool:
    """Bounded priority worker pool so critical alerts are not dropped by info bursts."""

    def __init__(self, max_workers: int = 3, max_queued: int = 8):
        self.max_workers = max(1, int(max_workers))
        self.max_queued = max(1, int(max_queued))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: list = []
        self._seq = 0
        self._workers_started = False
        self._last_drop_log = 0.0

    def _ensure_workers(self):
        if self._workers_started:
            return
        self._workers_started = True
        for idx in range(self.max_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True, name=f"ClipWorker-{idx}")
            t.start()

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def submit(self, job: dict, severity: str = "medium") -> bool:
        rank = _SEVERITY_PRIORITY.get(str(severity or "medium").lower(), 2)
        with self._cond:
            self._ensure_workers()
            if len(self._queue) >= self.max_queued:
                worst_idx = max(range(len(self._queue)), key=lambda i: (self._queue[i][0], self._queue[i][1]))
                if rank < self._queue[worst_idx][0]:
                    evicted = self._queue.pop(worst_idx)
                    heapq.heapify(self._queue)
                    print(f"[AIWorker] Preempted {evicted[2]['event_id']} clip for higher-priority {job['event_id']} ({severity})")
                else:
                    now = time.monotonic()
                    if now - self._last_drop_log > 15.0:
                        self._last_drop_log = now
                        print(f"[AIWorker] Clip queue full ({self.max_queued}); skipping clip for {job['event_id']}")
                    return False
            self._seq += 1
            heapq.heappush(self._queue, (rank, self._seq, job))
            self._cond.notify()
            return True

    def _worker_loop(self):
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                _, _, job = heapq.heappop(self._queue)
            self._run_job(job)

    @staticmethod
    def _run_job(job: dict):
        e_id = job["event_id"]
        c_id = job["camera_id"]
        pipe = job["pipe"]
        fps = job["fps"]
        snap_eng = job["snapshot_engine"]
        event_frame = job.get("event_frame")
        pre_roll = job.get("pre_roll") or []
        try:
            if not pipe or not pipe.running:
                return
            frames = list(pre_roll)
            if event_frame is not None:
                frames.append(event_frame)
            start = time.monotonic()
            last_seq = None
            while time.monotonic() - start < 3.0:
                if pipe and pipe.running:
                    seq, f = pipe.get_frame(after_sequence=last_seq)
                    if f is not None:
                        frames.append(f)
                        last_seq = seq
                else:
                    break
                time.sleep(1.0 / max(2, fps))
            if len(frames) >= 5:
                clip_path = snap_eng.save_clip(e_id, c_id, frames, fps=fps)
                if clip_path:
                    db_queue.put({"action": "update_event", "data": {"event_id": e_id, "clip_path": clip_path}})
                try:
                    from app.api.server import broadcast_event
                    broadcast_event({"action": "update_event", "event_id": e_id, "clip_path": clip_path})
                except Exception:
                    pass
        except Exception as clip_err:
            print(f"[AIWorker] Clip recording failed for {e_id}: {clip_err}")


_CLIP_WORKERS = PriorityClipPool(max_workers=int(os.getenv("MAX_CLIP_WORKERS", "3")))
_watchdog_stop = threading.Event()
_watchdog_thread = None


def _sd_notify(message: str) -> None:
    """Send a systemd notification without pulling in a hard dependency."""
    address = os.getenv("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.connect(address)
            sock.sendall(message.encode())
    except OSError:
        pass


def _watchdog_loop() -> None:
    """Ping systemd only while the AI worker thread is healthy.

    If the inference loop dies while the API process keeps running, heartbeats
    stop and systemd restarts the unit instead of leaving a blind camera.
    """
    try:
        usec = int(os.getenv("WATCHDOG_USEC", "0") or 0)
    except ValueError:
        usec = 0
    interval = max(5.0, usec / 3_000_000) if usec else 15.0
    while not _watchdog_stop.wait(interval):
        if ai_running and _ai_thread is not None and _ai_thread.is_alive():
            _sd_notify("WATCHDOG=1\nSTATUS=AI worker running")

def render_consolidated_snapshot(frame: cv2.Mat, evt: dict, tracked_objects: dict, model_results: dict, cam_name: str) -> cv2.Mat:
    """
    Renders a unified, multi-model annotated snapshot on a single camera frame.
    All models evaluated on this frame (person, face, helmet, mask, PPE, weapon, attributes)
    are consolidated onto this one image.
    """
    if frame is None:
        return frame
    canvas = frame.copy()
    ih, iw = canvas.shape[:2]

    obj_id = evt.get("object_id")
    obj_data = tracked_objects.get(obj_id) if (tracked_objects and obj_id in tracked_objects) else None
    primary_bbox = obj_data.get("bbox") if obj_data else evt.get("bbox")
    cls_name = (evt.get("class_name") or "unknown").lower()
    is_person = cls_name in {"person", "male", "female", "customer_male", "customer_female", "staff_male", "staff_female", "security"}

    # 1. Inspect person-specific violation states
    has_helmet_violation = False
    has_mask_violation = False
    has_ppe_violation = False
    has_weapon = False

    attrs = evt.get("attributes") or {}
    if attrs.get("helmet") is False:
        has_helmet_violation = True
    if attrs.get("mask") is False:
        has_mask_violation = True
    if attrs.get("safety_vest") is False:
        has_ppe_violation = True

    # 2. Draw sub-model detections on this frame (Helmet, Mask, PPE, Face, Weapon)
    raw_sub_results = evt.get("model_results") or model_results or {}
    sub_results = {mid: deduplicate_model_detections(mid, dets) for mid, dets in raw_sub_results.items()}
    drawn_boxes = []
    recorded_detections = []

    def _box_overlap(b1, b2):
        if not b1 or not b2 or len(b1) != 4 or len(b2) != 4:
            return 0.0
        x1, y1, w1, h1 = [float(v) for v in b1]
        x2, y2, w2, h2 = [float(v) for v in b2]
        inter_w = max(0.0, min(x1 + w1, x2 + w2) - max(x1, x2))
        inter_h = max(0.0, min(y1 + h1, y2 + h2) - max(y1, y2))
        inter_area = inter_w * inter_h
        min_area = min(w1 * h1, w2 * h2)
        return inter_area / max(1.0, min_area)

    def _draw_box(bx, color, title, bg_color=None, thickness=2, font_scale=0.45, raw_cls="", conf=0):
        if not bx or len(bx) != 4:
            return
        bx_x, bx_y, bx_w, bx_h = [int(v) for v in bx]
        bx_x = max(0, min(iw - 1, bx_x))
        bx_y = max(0, min(ih - 1, bx_y))
        bx_w = max(1, min(iw - bx_x, bx_w))
        bx_h = max(1, min(ih - bx_y, bx_h))
        cv2.rectangle(canvas, (bx_x, bx_y), (bx_x + bx_w, bx_y + bx_h), color, thickness)
        if title:
            (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            bg = bg_color if bg_color is not None else color
            # If box is too close to top or header, place tag just below bx_y inside the box
            if bx_y < 36 + th + 6:
                tag_y1 = bx_y
                tag_y2 = min(ih - 1, bx_y + th + 6)
                text_y = tag_y2 - 3
            else:
                tag_y1 = max(0, bx_y - th - 6)
                tag_y2 = bx_y
                text_y = tag_y2 - 3
            tag_x2 = min(iw - 1, bx_x + tw + 6)
            # Alpha-blended badge so underlying face/details remain visible instead of an opaque block
            sub_overlay = canvas[tag_y1:tag_y2, bx_x:tag_x2]
            if sub_overlay.shape[0] > 0 and sub_overlay.shape[1] > 0:
                bg_rect = np.full_like(sub_overlay, bg)
                cv2.addWeighted(bg_rect, 0.65, sub_overlay, 0.35, 0, sub_overlay)
            cv2.putText(canvas, title, (bx_x + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        drawn_boxes.append((bx_x, bx_y, bx_w, bx_h))
        hex_color = f"#{color[2]:02x}{color[1]:02x}{color[0]:02x}"
        recorded_detections.append({
            "name": title,
            "class_name": raw_cls or title,
            "confidence": conf,
            "bbox": [bx_x, bx_y, bx_w, bx_h],
            "color": hex_color,
        })

    # ── 1. Draw Primary Event Trigger Entity (Drawn first so it owns primary_bbox) ──
    if primary_bbox and len(primary_bbox) == 4:
        px, py, pw, ph = [int(v) for v in primary_bbox]
        px = max(0, min(iw - 1, px))
        py = max(0, min(ih - 1, py))
        pw = max(1, min(iw - px, pw))
        ph = max(1, min(ih - py, ph))

        # Distinct, consistent category colors (no random flipping between red & green)
        if is_person:
            primary_color = (0, 190, 245)      # Warm Golden Amber
            primary_bg = (0, 130, 190)
        elif cls_name in {"car", "motorcycle", "truck", "bus", "bicycle", "vehicle"}:
            primary_color = (245, 180, 0)      # Electric Cyan
            primary_bg = (190, 130, 0)
        elif cls_name in {"cat", "dog", "cow", "horse", "sheep", "animal", "pet"}:
            primary_color = (60, 230, 120)     # Spring Lime
            primary_bg = (30, 160, 70)
        else:
            primary_color = (0, 200, 245)
            primary_bg = (0, 140, 190)

        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), primary_color, 2)

        prim_conf = int(round((evt.get("confidence") or 0.5) * 100))
        label_parts = []
        if evt.get("person_name"):
            label_parts.append(f"{evt['person_name'].upper()} ({prim_conf}%)")
        else:
            label_parts.append(f"{cls_name.upper()} ({prim_conf}%)")

        if attrs.get("clothing_color"):
            label_parts.append(f"[{attrs['clothing_color'].capitalize()}]")

        main_label = " • ".join(label_parts)
        (tw, th), _ = cv2.getTextSize(main_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        if py < 36 + th + 12:
            tag_y1 = py
            tag_y2 = min(ih - 1, py + th + 12)
            text_y = tag_y2 - 5
        else:
            tag_y1 = max(0, py - th - 12)
            tag_y2 = py
            text_y = tag_y2 - 5
        tag_x2 = min(iw - 1, px + tw + 12)
        cv2.rectangle(canvas, (px, tag_y1), (tag_x2, tag_y2), primary_bg, -1)
        cv2.putText(canvas, main_label, (px + 6, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        drawn_boxes.append((px, py, pw, ph))
        hex_prim = f"#{primary_color[2]:02x}{primary_color[1]:02x}{primary_color[0]:02x}"
        recorded_detections.append({
            "name": main_label,
            "class_name": cls_name,
            "confidence": prim_conf,
            "bbox": [px, py, pw, ph],
            "color": hex_prim,
            "is_primary": True,
        })

    # ── 2. Draw All Other Tracked Objects in Scene (Vehicles, Other People, Animals) ──
    for tid, tobj in (tracked_objects or {}).items():
        if tid == obj_id or tobj.get("disappeared", 0) > 0:
            continue
        t_box = tobj.get("bbox")
        if not t_box or len(t_box) != 4:
            continue
        if any(_box_overlap(t_box, b) > 0.60 for b in drawn_boxes):
            continue
        t_cls = (tobj.get("class_name") or "").lower()
        t_conf = int(round((tobj.get("confidence") or 0.5) * 100))
        t_name = tobj.get("person_name")

        if t_cls in {"person", "male", "female", "customer_male", "customer_female", "staff_male", "staff_female", "security"}:
            label = f"{t_name} ({t_conf}%)" if t_name else f"PERSON #{tid} ({t_conf}%)"
            _draw_box(t_box, (0, 190, 245), label, bg_color=(0, 130, 190), thickness=2, raw_cls="person", conf=t_conf)
        elif t_cls in {"car", "motorcycle", "truck", "bus", "bicycle", "vehicle"}:
            label = f"{t_cls.upper()} #{tid} ({t_conf}%)"
            _draw_box(t_box, (245, 180, 0), label, bg_color=(190, 130, 0), thickness=2, raw_cls=t_cls, conf=t_conf)
        elif t_cls in {"cat", "dog", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "pet"}:
            label = f"{t_cls.upper()} #{tid} ({t_conf}%)"
            _draw_box(t_box, (60, 230, 120), label, bg_color=(30, 160, 70), thickness=2, raw_cls=t_cls, conf=t_conf)
        else:
            label = f"{t_cls.upper()} ({t_conf}%)"
            _draw_box(t_box, (200, 200, 200), label, bg_color=(80, 80, 80), thickness=2, raw_cls=t_cls, conf=t_conf)

    # Collect all active person bounding boxes in the scene for spatial gating
    PERSON_CLASSES = {"person", "male", "female", "customer_male", "customer_female", "staff_male", "staff_female", "security"}
    scene_person_boxes = []
    if is_person and primary_bbox and len(primary_bbox) == 4:
        scene_person_boxes.append([float(v) for v in primary_bbox])
    for tid, tobj in (tracked_objects or {}).items():
        if tobj.get("disappeared", 0) > 0:
            continue
        t_cls = (tobj.get("class_name") or "").lower()
        if t_cls in PERSON_CLASSES and tobj.get("bbox") and len(tobj.get("bbox")) == 4:
            scene_person_boxes.append([float(v) for v in tobj["bbox"]])

    # Display person detections even when a camera rule keeps them out of tracking.
    from app.ai.attributes import person_weapon_candidate
    for det in (model_results or {}).get("person_vehicle", []):
        box = det.get("bbox")
        confidence = det.get("confidence", 0)
        if (det.get("class_name", "").lower() in PERSON_CLASSES and box and len(box) == 4
                and confidence >= 0.50 and not any(_box_overlap(box, other) > 0.60 for other in scene_person_boxes)):
            percent = round(confidence * 100)
            _draw_box(box, (0, 190, 245), f"PERSON ({percent}%)", bg_color=(0, 130, 190), raw_cls="person", conf=percent)
            scene_person_boxes.append(box)

    def _belongs_to_any_person(sub_box):
        """Ensures anatomical sub-model detections (face, helmet, mask, vest) actually belong to a person in the scene."""
        if not sub_box or len(sub_box) != 4 or not scene_person_boxes:
            return False
        bx, by, bw, bh = [float(v) for v in sub_box]
        bcx, bcy = bx + bw / 2.0, by + bh / 2.0
        for px, py, pw, ph in scene_person_boxes:
            x1 = px - pw * 0.15
            x2 = px + pw * 1.15
            y1 = py - ph * 0.15
            y2 = py + ph * 1.15
            if x1 <= bcx <= x2 and y1 <= bcy <= y2:
                return True
            inter_w = max(0.0, min(bx + bw, px + pw) - max(bx, px))
            inter_h = max(0.0, min(by + bh, py + ph) - max(by, py))
            if (inter_w * inter_h) / max(1.0, bw * bh) >= 0.35:
                return True
        return False

    # ── 2. Draw Sub-Model Detections (PPE, Mask, Face, Weapon, Hazards, Animals) ──
    # A) Unified PPE & Safety Gear Detections (Single model, no duplicates)
    # The checkpoint's item boxes are not body-accurate (live events put "No
    # Gloves" above the head and "No Helmet" across the torso), so each item is
    # drawn on the matching body region of the person it belongs to.
    from app.ai.attributes import containing_person_box, ppe_region
    for det in (*sub_results.get("ppe", []), *sub_results.get("helmet", [])):
        box = det.get("bbox")
        person = containing_person_box(box, scene_person_boxes)
        if not person:
            continue
        d_cls = det.get("class_name", "").lower().replace("-", " ").replace("_", " ").strip()
        conf = int(round(det.get("confidence", 0) * 100))
        if d_cls == "helmet (carried)":
            _draw_box(box, (40, 210, 80), f"HELMET CARRIED {conf}%", bg_color=(20, 150, 50),
                      thickness=2, font_scale=0.38, raw_cls="helmet_carried", conf=conf)
        elif "no hardhat" in d_cls or "no helmet" in d_cls:
            if conf >= 70:
                has_helmet_violation = True
                _draw_box(ppe_region(person, "helmet"), (0, 30, 245), f"NO HELMET {conf}%", bg_color=(0, 0, 190), thickness=2, font_scale=0.38, raw_cls="no_helmet", conf=conf)
        elif "hardhat" in d_cls or "helmet" in d_cls:
            _draw_box(ppe_region(person, "helmet"), (40, 210, 80), f"HELMET {conf}%", bg_color=(20, 150, 50), thickness=2, font_scale=0.38, raw_cls="helmet", conf=conf)
        elif "no safety vest" in d_cls:
            if conf >= 70:
                has_ppe_violation = True
                _draw_box(ppe_region(person, "vest"), (0, 30, 245), f"NO VEST {conf}%", bg_color=(0, 0, 190), thickness=2, font_scale=0.38, raw_cls="no_vest", conf=conf)
        elif "safety vest" in d_cls or "vest" in d_cls:
            _draw_box(ppe_region(person, "vest"), (230, 210, 0), f"VEST {conf}%", bg_color=(170, 150, 0), thickness=2, font_scale=0.38, raw_cls="vest", conf=conf)
        elif "no gloves" in d_cls:
            if conf >= 80:
                _draw_box(ppe_region(person, "gloves"), (0, 40, 230), f"NO GLOVES {conf}%", bg_color=(0, 10, 180), thickness=2, font_scale=0.38, raw_cls="no_gloves", conf=conf)
        elif "gloves" in d_cls:
            draw_box = box if (box and len(box) == 4 and box[1] >= person[1] + person[3] * 0.35) else ppe_region(person, "gloves")
            _draw_box(draw_box, (0, 170, 255), f"GLOVES {conf}%", bg_color=(0, 120, 200), thickness=2, font_scale=0.38, raw_cls="gloves", conf=conf)
        elif "no shoes" in d_cls:
            if conf >= 85:
                has_ppe_violation = True
                _draw_box(ppe_region(person, "shoes"), (0, 40, 230), f"NO SHOES {conf}%", bg_color=(0, 10, 180), thickness=2, font_scale=0.38, raw_cls="no_shoes", conf=conf)
        elif "shoes" in d_cls:
            draw_box = box if (box and len(box) == 4 and box[1] >= person[1] + person[3] * 0.70) else ppe_region(person, "shoes")
            _draw_box(draw_box, (100, 200, 230), f"SHOES {conf}%", bg_color=(60, 140, 170), thickness=2, font_scale=0.38, raw_cls="shoes", conf=conf)
        elif "no mask" in d_cls:
            if conf >= 70:
                has_mask_violation = True
                _draw_box(ppe_region(person, "mask"), (0, 80, 245), f"NO MASK {conf}%", bg_color=(0, 50, 190), thickness=2, font_scale=0.38, raw_cls="no_mask", conf=conf)
        elif "mask" in d_cls:
            _draw_box(ppe_region(person, "mask"), (60, 220, 80), f"MASK {conf}%", bg_color=(30, 160, 50), thickness=2, font_scale=0.38, raw_cls="mask", conf=conf)

    # B) Mask detections
    for det in sub_results.get("mask", []):
        box = det.get("bbox")
        person = containing_person_box(box, scene_person_boxes)
        if not person:
            continue
        d_cls = det.get("class_name", "").lower()
        conf = int(round(det.get("confidence", 0) * 100))
        if "no-mask" in d_cls or "no mask" in d_cls or "no_mask" in d_cls:
            has_mask_violation = True
            _draw_box(ppe_region(person, "mask"), (0, 80, 245), f"NO MASK {conf}%", bg_color=(0, 50, 190), raw_cls="no_mask", conf=conf)
        elif "mask" in d_cls:
            _draw_box(ppe_region(person, "mask"), (60, 220, 80), f"MASK {conf}%", bg_color=(30, 160, 50), raw_cls="mask", conf=conf)

    # C) Face detections
    for det in sub_results.get("face_detection", []):
        if str(det.get("class_name", "")).lower() != "face":
            continue
        box = det.get("bbox")
        if not _belongs_to_any_person(box):
            continue
        name = evt.get("person_name") or "FACE"
        conf = int(round(det.get("confidence", 0) * 100))
        title = f"{name} {conf}%" if conf > 0 else name
        _draw_box(box, (255, 140, 60), title, bg_color=(190, 90, 20), raw_cls="face", conf=conf)

    # D) Weapon detections
    for det in sub_results.get("weapon", []):
        if not person_weapon_candidate(det, scene_person_boxes):
            continue
        w_cls = det.get("class_name", "").upper()
        conf = int(round(det.get("confidence", 0) * 100))
        box = det.get("bbox")
        has_weapon = True
        _draw_box(box, (0, 0, 255), f"WEAPON: {w_cls} {conf}%", bg_color=(0, 0, 210), raw_cls=f"weapon_{w_cls.lower()}", conf=conf)

    # E) Animal detections not yet drawn
    for det in sub_results.get("animal", []):
        a_cls = det.get("class_name", "").upper()
        conf = int(round(det.get("confidence", 0) * 100))
        box = det.get("bbox")
        if not any(_box_overlap(box, b) > 0.65 for b in drawn_boxes):
            _draw_box(box, (60, 230, 120), f"ANIMAL: {a_cls} {conf}%", bg_color=(30, 160, 70), raw_cls=a_cls.lower(), conf=conf)

    # F) Fire & Smoke detections
    for det in sub_results.get("fire_smoke", []):
        f_cls = det.get("class_name", "").upper()
        conf = int(round(det.get("confidence", 0) * 100))
        box = det.get("bbox")
        _draw_box(box, (0, 90, 255), f"HAZARD: {f_cls} {conf}%", bg_color=(0, 50, 210), raw_cls=f_cls.lower(), conf=conf)

    # G) Fall Down detections
    for det in sub_results.get("fall_detection", []):
        fd_cls = det.get("class_name", "").upper()
        conf = int(round(det.get("confidence", 0) * 100))
        box = det.get("bbox")
        _draw_box(box, (220, 50, 220), f"FALL: {fd_cls} {conf}%", bg_color=(160, 20, 160), raw_cls=fd_cls.lower(), conf=conf)

    # H) Secondary Person & Vehicle detections not yet covered
    for det in sub_results.get("person_vehicle", []):
        pv_cls = det.get("class_name", "").lower()
        box = det.get("bbox")
        conf = int(round(det.get("confidence", 0) * 100))
        if not any(_box_overlap(box, b) > 0.50 for b in drawn_boxes):
            if pv_cls in {"person", "male", "female"}:
                _draw_box(box, (0, 190, 245), f"PERSON {conf}%", bg_color=(0, 130, 190), raw_cls="person", conf=conf)
            else:
                _draw_box(box, (245, 180, 0), f"{pv_cls.upper()} {conf}%", bg_color=(190, 130, 0), raw_cls=pv_cls, conf=conf)

    # Attach all detected bounding boxes to the event dictionary for API & UI consumers
    evt["all_boxes"] = recorded_detections

    # 4. Draw HUD Header Bar across the top of the snapshot
    header_h = 36
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (iw, header_h), (15, 20, 28), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
    cv2.line(canvas, (0, header_h), (iw, header_h), (40, 60, 90), 1)

    # Left: SCANALITIX EDGE AI • Camera • Time
    from datetime import datetime
    time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    left_hud = f"SCANALITIX EDGE AI  |  {cam_name.upper()}  |  {time_str}"
    cv2.putText(canvas, left_hud, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 240), 1)

    # Right HUD badges (Helmet, Mask, Identity)
    rx = iw - 12
    def _draw_pill(text, bg_col, text_col=(255, 255, 255)):
        nonlocal rx
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        pw = tw + 14
        px1 = rx - pw
        rx = px1 - 8
        cv2.rectangle(canvas, (px1, 6), (px1 + pw, 30), bg_col, -1)
        cv2.putText(canvas, text, (px1 + 7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_col, 1)

    if is_person:
        if has_helmet_violation:
            _draw_pill("HELMET: NO", (0, 0, 180))
        elif attrs.get("helmet") is True:
            _draw_pill("HELMET: OK", (0, 150, 50))
        
        if has_mask_violation:
            _draw_pill("MASK: NO", (0, 100, 200))
        elif attrs.get("mask") is True:
            _draw_pill("MASK: OK", (0, 150, 50))

        if has_ppe_violation:
            _draw_pill("VEST: NO", (0, 60, 190))
        elif attrs.get("safety_vest") is True:
            _draw_pill("VEST: OK", (0, 150, 50))

        if evt.get("person_name"):
            _draw_pill(f"ID: {evt['person_name'].upper()}", (140, 80, 0))

    if has_weapon:
        _draw_pill("WEAPON", (0, 0, 180))

    p_cnt = evt.get("person_count") or attrs.get("person_count")
    if p_cnt and p_cnt > 1:
        if p_cnt > 6 or evt.get("class_name") == "crowd":
            _draw_pill(f"CROWD: {p_cnt} PERS", (0, 0, 200))
        else:
            _draw_pill(f"COUNT: {p_cnt}", (140, 80, 0))
    elif evt.get("class_name") == "crowd":
        _draw_pill("CROWD ALERT", (0, 0, 200))

    return canvas


def _dispatch_notifications(data):
    from app.notify.workers import (email_queue, urgent_email_queue, is_immediate_hazard,
                                    telegram_queue, mqtt_queue, webhook_queue)
    if settings.notifications.email.enabled:
        queue = urgent_email_queue if is_immediate_hazard(data) else email_queue
        queue.put(dict(data))
    if settings.notifications.telegram.enabled:
        telegram_queue.put(dict(data))
    if getattr(settings.notifications, 'mqtt', None) and settings.notifications.mqtt.enabled:
        mqtt_queue.put(dict(data))
    if getattr(settings.notifications, 'webhook', None) and settings.notifications.webhook.enabled:
        webhook_queue.put(dict(data))


def _emit_camera_tamper(cam, diag, snapshot_engine, frame=None):
    kind = diag.get("tamper_type") or "camera_tamper"
    labels = {"lens_covered": "camera_covered", "lens_obscured": "camera_covered"}
    label = labels.get(kind, kind)
    now = time.time()
    event_id = f"tamper_{cam.id}_{kind}_{int(now * 1000)}"
    event = {
        "event_id": event_id, "camera_id": cam.id, "object_id": -1,
        "event_type": "camera_tamper", "object_type": "camera", "class_name": label,
        "model_id": "tamper_detector",
        "model_results": {"tamper": [{"class_name": label}]},
        "active_model_ids": ["tamper_detector"], "start_time": now, "end_time": now,
        "duration": 3.0, "confidence": 0.0, "person_count": 0, "state": "CONFIRMED",
        "severity": "critical", "attributes": dict(diag), "action": "add_event",
    }
    if frame is not None:
        try:
            event["snapshot_path"] = snapshot_engine.save_snapshot(event_id, cam.id, frame, raw_frame=frame)
        except Exception as exc:
            print(f"[AIWorker] Tamper snapshot failed on {cam.id}: {exc}")
    db_queue.put({"action": "add_event", "data": event})
    if notification_policy.submit(event, cam.name).action == "send":
        _dispatch_notifications(event)
    broadcast_event(event)
    from app.events.deterrence import edge_deterrence
    edge_deterrence.evaluate_and_trigger(event, cam.name)


def _select_pose_hef(arch: str, pose_dirs: list | None = None) -> str | None:
    """Choose the best matching pose HEF path for the active Hailo NPU architecture."""
    from app.core.config import PROJECT_ROOT
    pose_map = {
        "h8l": ["yolov8s_pose_h8l_pi.hef", "yolov8s_pose_h8l.hef"],
        "h10": ["yolov8s_pose_h10.hef", "yolov8m_pose_h10.hef"],
        "h8": ["yolov8s_pose_h8.hef"],
    }
    candidates = pose_map.get(arch, ["yolov8s_pose_h8l_pi.hef", "yolov8s_pose_h8.hef"])
    dirs = pose_dirs or ["/usr/share/hailo-models", os.path.join(str(PROJECT_ROOT), "weights", "fall-detection")]
    return next(
        (os.path.join(d, fname) for fname in candidates for d in dirs if os.path.isfile(os.path.join(d, fname))),
        None,
    )


def ai_worker_loop():
    global ai_running, _ai_engine, _camera_manager, _door_state_monitor
    camera_manager = None
    det_filter = DetectionFilter()
    tracking_engine = TrackingEngine()
    event_engine = EventEngine()
    _door_state_monitor = event_engine.door_state
    snapshot_engine = SnapshotEngine()
    _tamper_active_cams = {}
    feed_lost = set()

    try:
        print("SCANALITIX EDGE AI Worker Starting...")
        _ai_engine = create_inference_engine()
        # Optional Hailo pose estimator selected cleanly for the active NPU arch
        global _pose_estimator
        try:
            from app.ai.pose import PoseEstimator
            from app.ai.model_registry import hailo_arch_suffix
            arch = hailo_arch_suffix()
            _pose_hef = _select_pose_hef(arch)
            if _pose_hef:
                _pose_estimator = PoseEstimator(_pose_hef, conf_threshold=0.6)
                _pose_estimator.start()
                if hasattr(_ai_engine, "set_hailo_pose_active"):
                    _ai_engine.set_hailo_pose_active(True)
                print(f"[PoseEstimator] Started ({os.path.basename(_pose_hef)})")
            else:
                _pose_estimator = None
                if hasattr(_ai_engine, "set_hailo_pose_active"):
                    _ai_engine.set_hailo_pose_active(False)
                print(f"[PoseEstimator] Compatible pose HEF not found for arch={arch or 'default'}; using OpenVINO fall model")
        except Exception as _pe:
            _pose_estimator = None
            if hasattr(_ai_engine, "set_hailo_pose_active"):
                _ai_engine.set_hailo_pose_active(False)
            print(f"[PoseEstimator] Failed to start: {_pe}")
        _camera_manager = CameraManager(settings.cameras)
        camera_manager = _camera_manager
        print("Starting camera pipelines...")
        camera_manager.start_all()
    except Exception as init_error:
        # Never leave the API serving with a dead, silent camera pipeline.
        # The watchdog stops pinging, so systemd restarts the whole unit.
        ai_running = False
        print(f"[AIWorker] Fatal initialization error: {init_error}")
        traceback.print_exc()
        if camera_manager:
            try:
                camera_manager.stop_all()
            except Exception:
                pass
        # Clean up pose estimator if it was started before the failure
        if _pose_estimator is not None:
            try:
                _pose_estimator.stop()
            except Exception:
                pass
        if _ai_engine:
            try:
                _ai_engine.stop()
            except Exception:
                pass
        return

    consumed = {}
    pending_person_snapshots = {}
    _prev_ai_thumbs = {}
    try:
        while ai_running:
            try:
                for pending_notification, _camera_name in notification_policy.flush():
                    _dispatch_notifications(pending_notification)
                live_keys = {id(p) for p in list(camera_manager.pipelines.values())}
                consumed = {key: value for key, value in consumed.items() if key in live_keys}
                active_cams = []
                frames = []

                for cam in settings.cameras:
                    pipeline = camera_manager.get_pipeline(cam.id)
                    if not cam.enabled or not pipeline:
                        feed_lost.discard(cam.id)
                        continue
                    from app.ai.tamper import camera_tamper_detector
                    camera_status = pipeline.status()
                    age = camera_status.get("frame_age_seconds")
                    if age is not None and age >= settings.health.camera_offline_seconds:
                        if cam.id not in feed_lost:
                            feed_lost.add(cam.id)
                            camera_tamper_detector.reset(cam.id)
                    else:
                        feed_lost.discard(cam.id)

                    previous_sequence = consumed.get(id(pipeline))
                    sequence, frame = pipeline.get_ai_frame(previous_sequence)
                    if frame is not None and (age is None or age < 3):
                        diag = camera_tamper_detector.analyze_frame(cam.id, frame)
                        kind = diag.get("tamper_type") if diag.get("tampered") else None
                        if kind and _tamper_active_cams.get(cam.id) != kind:
                            _tamper_active_cams[cam.id] = kind
                            _emit_camera_tamper(cam, diag, snapshot_engine, frame)
                        elif not kind:
                            _tamper_active_cams.pop(cam.id, None)

                    if not monitoring_active(cam):
                        if frame is not None:
                            consumed[id(pipeline)] = sequence
                        tracking_engine.trackers.pop(cam.id, None)
                        event_engine.active_events.pop(cam.id, None)
                        event_engine.door_state.reset(cam.id)
                        continue
                    if frame is not None:
                        if previous_sequence is None:
                            event_engine.door_state.reset(cam.id)
                        pipeline.record_ai_submission(sequence, previous_sequence)
                        consumed[id(pipeline)] = sequence
                        active_cams.append(cam)
                        frames.append(frame)
                    elif not pipeline.status()["connected"]:
                        # Only age out tracks if camera has been disconnected for more than 5 seconds
                        # and there are still active tracked objects to age out
                        tracker = tracking_engine.trackers.get(cam.id)
                        if tracker and getattr(tracker, "objects", None):
                            age = float(pipeline.status().get("frame_age_seconds", 0) or 0)
                            if age > 5.0:
                                active_cams.append(cam)
                                frames.append(None)
                pipeline = None  # Clear to prevent scope leakage

                if frames:
                    for idx, cam in enumerate(active_cams):
                        if not monitoring_active(cam):
                            continue
                        frame = frames[idx]
                        cam_pipe = camera_manager.get_pipeline(cam.id)

                        # Determine which models to run for this camera
                        cam_model_ids = (
                            cam.model_ids
                            if cam.model_ids is not None
                            else settings.active_models
                        )

                        # ── Low-light enhancement (CLAHE) for night CCTV frames ──
                        # Improves detection accuracy on dark scenes without
                        # affecting the original frame used for snapshots/colour.
                        detect_frame = frame
                        is_night = night_state(cam, frame)
                        try:
                            if frame is not None and getattr(settings, "low_light_enhance", True):
                                # Ultra-fast 0.01ms brightness sample on strided grid instead of 3ms full-frame BGR2GRAY
                                if is_night or float(frame[::16, ::16].mean()) < 65.0:
                                    detect_frame = enhance_night_frame(frame, _clahe_enhancer)
                        except Exception:
                            detect_frame = frame

                        # ── Run ALL selected models and collect per-model results ──
                        raw_detections = _ai_engine.detect(detect_frame, model_ids=cam_model_ids, camera_id=cam.id) if detect_frame is not None else []
                        if (detect_frame is not None and cam.door_person_focus and cam.door_state_roi
                                and "door_state" in settings.active_models and "person_vehicle" in cam_model_ids
                                and event_engine.door_state.doorway_may_be_open(cam.id, time.time())):
                            raw_detections.extend(_ai_engine.detect_doorway_people(
                                detect_frame, cam.door_state_roi, raw_detections
                            ))

                        # Build a per-model breakdown BEFORE spatial/class filtering
                        # (those filters may suppress classes that are still useful as
                        # metadata), but never advertise a detection below its own
                        # model threshold. The dashboard used to show "MALE 41% /
                        # min 60%" and look inaccurate.
                        model_results: dict = {mid: [] for mid in cam_model_ids}
                        for det in raw_detections:
                            mid = det.get("model_id", "unknown")
                            cls_name = det.get("class_name", "")
                            confidence = float(det.get("confidence", 0.0) or 0.0)
                            if mid == "fire_smoke" and cls_name.lower() == "fire" and confidence < MIN_FIRE_CONFIDENCE:
                                continue
                            threshold = det.get("threshold")
                            if threshold is not None:
                                try:
                                    if confidence < float(threshold):
                                        continue
                                except (TypeError, ValueError):
                                    pass
                            # Ignore auxiliary training classes (person/bag) from weapon checkpoint
                            if mid == "weapon" and cls_name.lower() in ("person", "bag"):
                                continue
                            if mid not in model_results:
                                model_results[mid] = []
                            model_results[mid].append({
                                "class_name": cls_name,
                                "confidence": round(confidence, 4),
                                "bbox": det.get("bbox", []),
                                "threshold": threshold,
                                "confidence_kind": det.get("confidence_kind", "classification"),
                                "estimated_age": det.get("estimated_age"),
                                "keypoints": det.get("keypoints"),
                                "scores": det.get("scores"),
                                "detailed_vehicle_type": det.get("detailed_vehicle_type"),
                            })
                            # If Hailo detects knife or scissors, also link to weapon results
                            if cls_name.lower() in ("knife", "scissors") and "weapon" in model_results:
                                model_results["weapon"].append({
                                    "class_name": cls_name,
                                    "confidence": round(confidence, 4),
                                    "bbox": det.get("bbox", []),
                                    "threshold": 0.5,
                                    "confidence_kind": "hailo_hardware_detection",
                                    "estimated_age": None,
                                })
                            # If Hailo detects animal or domestic pet, link to animal results only if from non-animal model
                            if mid != "animal" and cls_name.lower() in ("cat", "dog", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe") and "animal" in model_results:
                                if not any(r["class_name"].lower() == cls_name.lower() for r in model_results["animal"]):
                                    model_results["animal"].append({
                                        "class_name": cls_name,
                                        "confidence": round(confidence, 4),
                                        "bbox": det.get("bbox", []),
                                        "threshold": 0.4,
                                        "confidence_kind": "hailo_hardware_detection",
                                        "estimated_age": None,
                                    })

                        # Deduplicate each model's results and resolve PPE/Mask complementary conflicts
                        for mid in list(model_results.keys()):
                            model_results[mid] = deduplicate_model_detections(mid, model_results[mid])

                        # Hailo pose inference (~25ms when motion/fall/missing person occurs)
                        _has_fall_candidate = any(
                            str(d.get("class_name", "")).lower() in {"falldown", "fall"}
                            for d in (model_results.get("fall_detection") or [])
                        )
                        _has_pv_person = any(
                            d.get("model_id") == "person_vehicle"
                            and str(d.get("class_name", "")).lower() in ("person", "male", "female")
                            for d in raw_detections
                        )
                        _frame_has_motion = True
                        if detect_frame is not None:
                            try:
                                _thumb = cv2.resize(cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY), (64, 64))
                                _prev_t = _prev_ai_thumbs.get(cam.id)
                                if _prev_t is not None:
                                    _diff = cv2.absdiff(_thumb, _prev_t)
                                    _frame_has_motion = (float(np.count_nonzero(_diff > 18)) / 4096.0) >= 0.005
                                _prev_ai_thumbs[cam.id] = _thumb
                            except Exception:
                                _frame_has_motion = True

                        _pose_persons = None
                        _pose_ran = False
                        if _pose_estimator is not None and detect_frame is not None and (
                            _has_fall_candidate
                            or (_frame_has_motion and ("fall_detection" in cam_model_ids or not _has_pv_person))
                        ):
                            try:
                                _pose_persons = _pose_estimator.detect(detect_frame)
                                _pose_ran = True
                            except Exception:
                                _pose_persons = None
                                _pose_ran = False

                        if _pose_persons:
                            from app.ai.pose import pose_motion_tracker
                            _pose_now = time.time()
                            _pose_shape = detect_frame.shape[:2] if detect_frame is not None else None
                            for _p_idx, _pp in enumerate(_pose_persons):
                                _eval = pose_motion_tracker.update_and_evaluate(
                                    cam.id, _p_idx, _pp, _pose_now, frame_shape=_pose_shape
                                )
                                _pp["rapid_drop"] = _eval["rapid_drop"]
                                _pp["actions"] = _eval["actions"]
                                _pp["stationary_seconds"] = _eval["stationary_seconds"]
                                if _eval["actions"] and getattr(settings.events, "pose_action_alerts_enabled", True):
                                    model_results.setdefault("pose_estimation", []).append({
                                        "model_id": "pose_estimation",
                                        "class_name": "person",
                                        "confidence": round(float(_pp.get("confidence", 0.7) or 0.7), 4),
                                        "bbox": list(_pp["bbox"]),
                                        "actions": list(_eval["actions"]),
                                        "confidence_kind": "hailo_pose",
                                    })
                                _no_motion_limit = int(getattr(cam, "no_motion_alert_seconds", 0) or 0)
                                if _no_motion_limit > 0 and _eval["stationary_seconds"] >= _no_motion_limit:
                                    model_results.setdefault("fall_detection", []).append({
                                        "model_id": "fall_detection",
                                        "class_name": "inactivity_alert",
                                        "confidence": 0.90,
                                        "bbox": list(_pp["bbox"]),
                                        "stationary_seconds": _eval["stationary_seconds"],
                                        "confidence_kind": "hailo_pose",
                                    })

                        if _pose_persons and "fall_detection" in cam_model_ids and not _has_fall_candidate:
                            from app.ai.pose import is_fall as _pose_is_fall
                            for _pp in _pose_persons:
                                if (
                                    float(_pp.get("confidence", 0) or 0) >= 0.65
                                    and _pose_is_fall(_pp)
                                    and (_pp.get("rapid_drop") or float(_pp.get("stationary_seconds", 0.0)) >= 2.0)
                                ):
                                    _fall_det = {
                                        "model_id": "fall_detection",
                                        "class_name": "FallDown",
                                        "confidence": round(float(_pp["confidence"]), 4),
                                        "bbox": list(_pp["bbox"]),
                                        "keypoints": _pp.get("keypoints"),
                                        "actions": _pp.get("actions", []),
                                        "rapid_drop": bool(_pp.get("rapid_drop")),
                                        "confidence_kind": "hailo_pose",
                                    }
                                    model_results.setdefault("fall_detection", []).append(_fall_det)
                                    raw_detections.append(dict(_fall_det))

                        # Accuracy gate: weapon & fall alerts require overlap with a person box
                        _person_boxes = []
                        for _mid in ("person_vehicle", "face_detection", "pose_estimation", "fall_detection"):
                            for _d in model_results.get(_mid, []) or []:
                                _c = str(_d.get("class_name", "")).lower()
                                if (_c in ("person", "male", "female", "persondetected", "falldown", "fall") or _mid == "pose_estimation") and _d.get("bbox"):
                                    _person_boxes.append(_d["bbox"])
                        if _pose_persons:
                            for _pp in _pose_persons:
                                if float(_pp.get("confidence", 0) or 0) >= 0.55 and _pp.get("bbox"):
                                    _person_boxes.append(_pp["bbox"])

                        def _overlaps_person(_b):
                            if not _person_boxes or not _b:
                                return True  # no person detector ran; don't drop
                            try:
                                x, y, w, h = [float(v) for v in _b]
                            except (TypeError, ValueError):
                                return True
                            for _pb in _person_boxes:
                                try:
                                    px, py, pw, ph = [float(v) for v in _pb]
                                except (TypeError, ValueError):
                                    continue
                                ix = max(0.0, min(x + w, px + pw) - max(x, px))
                                iy = max(0.0, min(y + h, py + ph) - max(y, py))
                                inter = ix * iy
                                if inter <= 0:
                                    continue
                                smaller = min(w * h, pw * ph)
                                if smaller > 0 and inter >= 0.25 * smaller:
                                    return True
                                union = w * h + pw * ph - inter
                                if union > 0 and inter / union >= 0.05:
                                    return True
                            return False

                        if "weapon" in model_results:
                            from app.ai.attributes import person_weapon_candidate
                            model_results["weapon"] = [
                                detection for detection in model_results["weapon"]
                                if person_weapon_candidate(detection, _person_boxes)
                            ]

                        # Pose-based fall validation (reuses Hailo pose HEF result when available)
                        if _pose_estimator is not None and frame is not None and _has_fall_candidate and not _pose_ran:
                            try:
                                _pose_persons = _pose_estimator.detect(frame)
                                _pose_ran = True
                            except Exception as _pe:
                                _pose_persons = None
                                _pose_ran = False

                        # PPE accuracy gate: a vest/helmet/gloves detection that
                        # does not sit on a real person, or is low-confidence, is
                        # almost always a false positive (signs, chairs, clutter).
                        # Require overlap with a tracked person box + a stricter
                        # confidence floor before it can drive attributes/alerts.
                        if "ppe" in model_results:
                            _kept = []
                            for _d in model_results["ppe"]:
                                _cls = str(_d.get("class_name", "")).lower()
                                if not _overlaps_person(_d.get("bbox")):
                                    continue
                                if float(_d.get("confidence", 0) or 0) < 0.60:
                                    continue
                                _kept.append(_d)
                            model_results["ppe"] = _kept

                        rejected_falls = set()
                        if "fall_detection" in model_results:
                            _kept = []
                            for _d in model_results["fall_detection"]:
                                _cls = str(_d.get("class_name", "")).lower()
                                if _cls in {"falldown", "fall"}:
                                    if not _overlaps_person(_d.get("bbox")):
                                        rejected_falls.add((tuple(_d.get("bbox", [])), _cls))
                                        continue
                                    if float(_d.get("confidence", 0) or 0) < 0.70:
                                        rejected_falls.add((tuple(_d.get("bbox", [])), _cls))
                                        continue
                                    # If pose data is available, require the pose
                                    # estimator to agree that a nearby person is
                                    # actually falling/lying. This kills the
                                    # normal-posture false positives.
                                    if _pose_ran and _pose_persons:
                                        from app.ai.pose import is_fall as _pose_is_fall
                                        _confirmed = False
                                        for _pp in _pose_persons:
                                            # overlap check between fall box and pose person box
                                            try:
                                                fx, fy, fw2, fh2 = [float(v) for v in _d.get("bbox")]
                                                px, py, pw2, ph2 = [float(v) for v in _pp["bbox"]]
                                            except (TypeError, ValueError):
                                                continue
                                            ix = max(0.0, min(fx + fw2, px + pw2) - max(fx, px))
                                            iy = max(0.0, min(fy + fh2, py + ph2) - max(fy, py))
                                            if ix * iy <= 0:
                                                continue
                                            if _pose_is_fall(_pp):
                                                _confirmed = True
                                                break
                                        if not _confirmed:
                                            rejected_falls.add((tuple(_d.get("bbox", [])), _cls))
                                            continue
                                _kept.append(_d)
                            model_results["fall_detection"] = _kept

                        # Temporal multi-frame confirmation + flicker filtering for critical hazards
                        _hz_frames = max(1, int(getattr(settings.events, "hazard_confirmation_frames", 2) or 1))
                        _hz_window = float(getattr(settings.events, "hazard_window_seconds", 3.0) or 3.0)
                        if _hz_frames > 1:
                            from app.ai.temporal import hazard_confirmation_gate
                            _hz_frame = frame if frame is not None else detect_frame
                            for _hz_mid in ("fire_smoke", "weapon", "fall_detection"):
                                _hz_list = model_results.get(_hz_mid)
                                if not _hz_list:
                                    continue
                                _hz_kept = []
                                for _d in _hz_list:
                                    _cls_h = str(_d.get("class_name", "")).lower()
                                    if _cls_h in {"fire", "smoke", "gun", "knife", "stick", "weapon", "scissors", "falldown", "fall"}:
                                        _ok, _why = hazard_confirmation_gate.should_confirm(
                                            cam.id,
                                            _cls_h,
                                            _d.get("bbox"),
                                            _hz_frame,
                                            min_hits=_hz_frames,
                                            window_seconds=_hz_window,
                                            confidence=float(_d.get("confidence", 0.0) or 0.0),
                                        )
                                        if not _ok:
                                            continue
                                    _hz_kept.append(_d)
                                model_results[_hz_mid] = _hz_kept

                        # Primary autonomous physical entities that can be tracked by CentroidTracker
                        PRIMARY_TRACKABLE_CLASSES = {
                            'person', 'male', 'female', 'customer_male', 'customer_female', 'staff_male', 'staff_female', 'security',
                            'car', 'motorcycle', 'truck', 'bus', 'bicycle',
                            'gun', 'knife', 'stick', 'weapon', 'scissors',
                            'cat', 'dog', 'pet', 'animal',
                            'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
                            'fire', 'smoke', 'falldown', 'cameratemper',
                        }

                        # Filter for tracking + event triggering
                        frame_shape = frame.shape[:2] if frame is not None else (720, 1280)
                        filtered_detections = det_filter.filter_detections(
                            [d for d in raw_detections if d.get("model_id") != "fall_detection"
                             or (tuple(d.get("bbox", [])), d.get("class_name", "").lower()) not in rejected_falls],
                            camera_id=cam.id, frame_shape=frame_shape,
                            is_night=is_night)
                        if hasattr(_ai_engine, 'record_camera_diagnostics'):
                            _ai_engine.record_camera_diagnostics(cam.id, raw_detections, filtered_detections, is_night)

                        # ── Multi-Model Person Recovery & Ensemble ──────────────────
                        # If person_vehicle missed a person (e.g. occlusion behind counter,
                        # seated, unusual posture), recover them from face or pose detections!
                        existing_person_boxes = []
                        for d in filtered_detections:
                            c = str(d.get('class_name', '')).strip().lower()
                            if d.get('model_id') != 'face_detection' and c in ('person', 'male', 'female', 'customer_male', 'customer_female', 'staff_male', 'staff_female', 'security'):
                                bbox = d.get('bbox')
                                if bbox and len(bbox) >= 4:
                                    existing_person_boxes.append(bbox)

                        def _is_covered_by_person(target_box, threshold=0.20):
                            if not existing_person_boxes or not target_box:
                                return False
                            try:
                                tx, ty, tw, th = [float(v) for v in target_box[:4]]
                            except (TypeError, ValueError):
                                return False
                            for pb in existing_person_boxes:
                                try:
                                    px, py, pw, ph = [float(v) for v in pb[:4]]
                                except (TypeError, ValueError):
                                    continue
                                ix = max(0.0, min(tx + tw, px + pw) - max(tx, px))
                                iy = max(0.0, min(ty + th, py + ph) - max(ty, py))
                                inter = ix * iy
                                if inter > 0:
                                    smaller = min(tw * th, pw * ph)
                                    if inter >= threshold * smaller:
                                        return True
                            return False

                        recovered_people = []
                        fh_img, fw_img = frame_shape
                        for d in filtered_detections:
                            c = str(d.get('class_name', '')).strip().lower()
                            m = d.get('model_id', '')
                            bbox = d.get('bbox')
                            if not bbox or len(bbox) < 4:
                                continue

                            # 1. Recover person from face_detection (joint person+face Hailo model or face crop)
                            if c in ('face', 'm_face', 'f_face', 'side_face') or m == 'face_detection':
                                conf_val = float(d.get('confidence', 0) or 0)
                                thresh_val = float(d.get('threshold') or 0.55)
                                if m == 'face_detection' and c == 'person' and conf_val >= max(0.45, thresh_val) and not _is_covered_by_person(bbox):
                                    px, py, pw, ph = [float(v) for v in bbox[:4]]
                                    if pw >= 16 and ph >= 24:
                                        rec_box = [round(px, 1), round(py, 1), round(pw, 1), round(ph, 1)]
                                        recovered_people.append({
                                            'model_id': 'person_vehicle',
                                            'class_name': 'person',
                                            'confidence': round(conf_val * 0.95, 3),
                                            'bbox': rec_box,
                                            'recovered_from': 'face_detection',
                                        })
                                        existing_person_boxes.append(rec_box)
                                elif c in {'face', 'm_face', 'f_face', 'side_face'} and conf_val >= max(0.55, thresh_val) and not _is_covered_by_person(bbox):
                                    fx, fy, fw, fh = [float(v) for v in bbox[:4]]
                                    if fw >= 18 and fh >= 18:
                                        px = max(0.0, fx - fw * 0.45)
                                        py = max(0.0, fy - fh * 0.1)
                                        pw = min(float(fw_img) - px, fw * 1.9)
                                        ph = min(float(fh_img) - py, fh * 4.2)
                                        if pw >= 16 and ph >= 24:
                                            rec_box = [round(px, 1), round(py, 1), round(pw, 1), round(ph, 1)]
                                            recovered_people.append({
                                                'model_id': 'person_vehicle',
                                                'class_name': 'person',
                                                'confidence': round(conf_val * 0.90, 3),
                                                'bbox': rec_box,
                                                'recovered_from': 'face_detection',
                                                'face_bbox': [fx, fy, fw, fh],
                                            })
                                            existing_person_boxes.append(rec_box)

                            # 2. Recover person from pose estimation
                            elif m == 'pose_estimation' and not _is_covered_by_person(bbox):
                                recovered_people.append({
                                    'model_id': 'person_vehicle',
                                    'class_name': 'person',
                                    'confidence': round(float(d.get('confidence', 0.5)), 3),
                                    'bbox': bbox,
                                    'keypoints': d.get('keypoints'),
                                    'recovered_from': 'pose_estimation',
                                })
                                existing_person_boxes.append(bbox)

                            # 3. Recover person from fallen person detection
                            elif m == 'fall_detection' and c in ('falldown', 'fall') and not _is_covered_by_person(bbox):
                                recovered_people.append({
                                    'model_id': 'person_vehicle',
                                    'class_name': 'person',
                                    'confidence': round(float(d.get('confidence', 0.5)), 3),
                                    'bbox': bbox,
                                    'recovered_from': 'fall_detection',
                                })
                                existing_person_boxes.append(bbox)

                        # 4. Recover missed persons from Hailo PoseEstimator keypoints
                        if _pose_persons and 'person_vehicle' in cam_model_ids:
                            for _pp in _pose_persons:
                                _pb = _pp.get('bbox')
                                _pc = float(_pp.get('confidence', 0) or 0)
                                if _pb and len(_pb) >= 4 and _pc >= 0.55 and not _is_covered_by_person(_pb):
                                    recovered_people.append({
                                        'model_id': 'person_vehicle',
                                        'class_name': 'person',
                                        'confidence': round(_pc, 3),
                                        'bbox': list(_pb),
                                        'keypoints': _pp.get('keypoints'),
                                        'recovered_from': 'hailo_pose',
                                    })
                                    existing_person_boxes.append(list(_pb))

                        if recovered_people:
                            filtered_detections.extend(recovered_people)
                            if "person_vehicle" in model_results and not model_results["person_vehicle"]:
                                model_results["person_vehicle"] = [
                                    {
                                        "class_name": rp["class_name"],
                                        "confidence": rp["confidence"],
                                        "bbox": list(rp["bbox"]),
                                        "threshold": None,
                                        "confidence_kind": rp.get("recovered_from", "recovered_person"),
                                        "estimated_age": None,
                                        "keypoints": rp.get("keypoints"),
                                        "scores": None,
                                        "detailed_vehicle_type": None,
                                    }
                                    for rp in recovered_people
                                ]
                            if hasattr(_ai_engine, 'update_camera_person_boxes'):
                                _ai_engine.update_camera_person_boxes(cam.id, existing_person_boxes)

                        trackable_detections = []
                        for d in filtered_detections:
                            cls = d.get('class_name', '').lower()
                            mid = d.get('model_id', '')
                            # Attributes worn by person or secondary model outputs MUST NOT create separate tracks or events
                            if mid in (
                                'mask', 'helmet', 'ppe', 'age_gender_retail', 'emotion_detection', 'color_classifier',
                                'anti_spoof', 'reid', 'pose_estimation', 'shutter_security', 'cleanliness', 'hygiene_compliance',
                                'gender', 'face_detection'
                            ) or cls in (
                                'face', 'm_face', 'f_face', 'side_face', 'blur_face',
                                'helmet', 'no helmet', 'no_helmet', 'safety vest', 'no safety vest', 'no_safety_vest',
                                'gloves', 'no gloves', 'no_gloves', 'shoes', 'no shoes', 'no_shoes',
                                'mask', 'no-mask', 'no mask', 'no_mask',
                                'ladder', 'safety cone',
                                'real', 'fake', 'shutter_close', 'shutter_open', 'shutter_not_clear',
                                'clean', 'notclean', 'dustbin_full', 'litter', 'spill',
                                'hairnetdetected', 'hairnetcomplianceviolation', 'persondetected',
                                'glovesdetected', 'moppingdetected', 'deepcleaningdetected', 'maskdetected',
                                'facemaskcomplianceviolation', 'glovecomplianceviolation', 'wipingdetected',
                                'cockroachdetected', 'spiderdetected', 'fliesdetected', 'rodentdetected',
                                'pestcontrolactivitydetected', 'storageviolation', 'spillagedetected',
                                'reid_feature', 'chest_door_open', 'atm'
                            ):
                                continue
                            # Auxiliary checkpoints emit "Person"/"Bag" boxes for their
                            # own context; tracking those duplicated the real person and
                            # inflated person_count. Only the primary detector tracks people.
                            if mid in ('weapon', 'fire_smoke', 'fall_detection', 'animal', 'atm_security') and cls in (
                                    'person', 'bag', 'head', 'helmet', 'train', 'box', 'paper', 'chair', 'fan', 'dustbin', 'cylinder'):
                                continue
                            if mid == 'vehicle_attributes' and any(td.get('model_id') == 'person_vehicle' for td in trackable_detections):
                                continue
                            if cls in PRIMARY_TRACKABLE_CLASSES or mid in ('person_vehicle', 'weapon', 'animal', 'fire_smoke', 'fall_detection'):
                                trackable_detections.append(d)

                        tracked_objects = tracking_engine.update(cam.id, trackable_detections)
                        # ── Activity heatmap: record person centroids (best-effort) ──
                        try:
                            from app.ai.heatmap import heatmap as _heatmap
                            _fh, _fw = (frame.shape[0], frame.shape[1]) if frame is not None else (1, 1)
                            for _oid, _obj in (tracked_objects or {}).items():
                                if _obj.get('disappeared'):
                                    continue
                                _cls = str(_obj.get('class_name', '')).lower()
                                if _cls not in ('person', 'male', 'female') and 'person' not in _cls:
                                    continue
                                _b = _obj.get('bbox')
                                if not (_b and len(_b) == 4):
                                    continue
                                _cx = (_b[0] + _b[2] / 2.0) / _fw if _fw else 0.5
                                _cy = (_b[1] + _b[3] / 2.0) / _fh if _fh else 0.5
                                _heatmap.add(cam.id, _cx, _cy)
                        except Exception:
                            pass
                        person_classes = {'person', 'male', 'female', 'customer_male', 'customer_female',
                                          'staff_male', 'staff_female', 'security', 'm_face', 'f_face'}
                        if frame is not None:
                            from app.ai.identity import identity_service
                            for obj_id, obj in tracked_objects.items():
                                if obj.get('disappeared'):
                                    continue
                                verified = obj.get('identity_status') in ('known', 'appearance')
                                verified_conf = float(obj.get('identity_confidence') or 0.0)
                                has_front_face = bool(obj.get('_has_front_face'))
                                # Wait until the track settles cleanly: fast 0.5s sampling while
                                # unresolved/voting, and re-verify weak known locks (<0.72) once after 2s.
                                if verified and verified_conf >= 0.72:
                                    interval = 20.0
                                elif verified:
                                    interval = 2.0
                                else:
                                    interval = 0.5
                                if time.time() - obj.get('_face_attempt', 0) < interval:
                                    continue
                                obj['_face_attempt'] = time.time()
                                if obj['class_name'].lower() in person_classes:
                                    # Screen-edge boundary filter:
                                    # Skip face and ReID if person is pressed right against the outer frame border (entering/exiting)
                                    # where only an arm or shoulder slice is visible.
                                    bx = obj.get('bbox')
                                    if bx and len(bx) == 4 and frame is not None:
                                        fh, fw = frame.shape[:2]
                                        if (bx[0] <= 4 or bx[0] + bx[2] >= fw - 4 or bx[1] <= 4 or bx[1] + bx[3] >= fh - 4) and (bx[2] < 32 or bx[3] < 60):
                                            continue

                                    # Keep head-room and side context above the detector
                                    # box, then only accept a face in this person's head
                                    # zone. Without the zone, an adjacent person's face
                                    # inside the padded crop labelled the wrong track.
                                    face_crop, near_box = padded_person_view(frame, obj['bbox'])
                                    if face_crop is not None and face_crop.size:
                                        raw_match = identity_service.identify(
                                            face_crop, cam.id, near_box=near_box,
                                            face_zone='head')
                                        # A face was actually detected. Even when it is
                                        # only an anonymous cluster, face evidence must
                                        # outrank the weaker body descriptor.
                                        if raw_match.get('identity_status') in ('known', 'unknown'):
                                            f_score = float(raw_match.get('face_score', 0.65))
                                            obj['_face_seen_at'] = time.time()
                                            obj['_has_front_face'] = True
                                            obj['_last_face_score'] = f_score
                                            # Cache golden front-face snapshot frame for this track
                                            prev_best_f = (obj.get('_best_face_frame') or {}).get('face_score', 0.0)
                                            if f_score >= prev_best_f or obj.get('_best_face_frame') is None:
                                                obj['_best_face_frame'] = {
                                                    'frame': frame.copy(),
                                                    'model_results': copy.deepcopy(model_results),
                                                    'tracked_objects': {
                                                        tid: {key: copy.deepcopy(track.get(key)) for key in
                                                              ('bbox', 'class_name', 'confidence', 'person_name', 'disappeared')
                                                              if key in track}
                                                        for tid, track in tracked_objects.items()
                                                    },
                                                    'face_score': f_score,
                                                    'timestamp': time.time(),
                                                }
                                        # A borderline match needs consistent hits before it
                                        # can label a track; strong matches pass immediately.
                                        match = identity_vote_resolver.resolve(cam.id, obj_id, raw_match)
                                        # Never downgrade a verified identity with a fresh
                                        # anonymous face attempt; that churn used to split
                                        # one presence into repeated alerts.
                                        if match and match.get('identity_status') == 'known':
                                            matched_person_id = match.get('subject_id')
                                            obj['_face_verified_id'] = matched_person_id
                                            obj['_face_verified_name'] = match.get('person_name')
                                            obj['_face_verified_time'] = time.time()

                                            # Dual-Modal Verification: Check body appearance consistency
                                            feat = obj.get('reid_features')
                                            if feat:
                                                from app.ai.body_identity import body_identity_service
                                                body_hit = body_identity_service.identify(feat, camera_id=cam.id)
                                                if body_hit and body_hit.get('subject_id') == matched_person_id:
                                                    # Both face AND body agree on the same enrolled person; preserve pure face score
                                                    match['identity_method'] = 'face+body'
                                                    f_conf = float(match.get('identity_confidence') or 0.5)
                                                    match['identity_confidence'] = round(f_conf, 4)
                                                    obj['_body_verified_id'] = matched_person_id
                                                elif body_hit and body_hit.get('subject_id') != matched_person_id:
                                                    # Body matches another person's enrolled clothing, but face is biometric
                                                    # Keep face verification (identity_method='face'), do not nullify the face match
                                                    match['identity_method'] = 'face'
                                            if match:
                                                obj.update(match)
                                        elif match and not obj.get('subject_id'):
                                            obj.update(match)
                                            if match.get('is_new') and match.get('identity_status') == 'unknown':
                                                obj.setdefault('attributes', {})['anonymous_seed_subject'] = match['subject_id']
                        for obj in tracked_objects.values():
                            obj['model_status'] = _ai_engine.frame_status
                            if obj['class_name'].lower() in person_classes:
                                from app.ai.attributes import clothing_color
                                color_info = clothing_color(frame, obj['bbox'])
                                if not isinstance(obj.get('attributes'), dict):
                                    obj['attributes'] = {}
                                obj['attributes'].update(color_info)
                                if frame is not None and obj.get('bbox'):
                                    x, y, w, h = [int(v) for v in obj['bbox']]
                                    crop_area = w * h
                                    existing_feat = obj.get('reid_features')
                                    if not existing_feat or (crop_area > existing_feat.get('crop_area', 0) * 1.5):
                                        from app.ai.reid import extract_appearance_features
                                        crop = frame[max(0, y):min(frame.shape[0], y+h), max(0, x):min(frame.shape[1], x+w)]
                                        if crop.size > 0:
                                            new_feat = extract_appearance_features(crop, bbox=[x, y, w, h])
                                            if new_feat:
                                                obj['reid_features'] = new_feat
                        if frame is not None:
                            # Enrolled body/side-profile identity. Cheap descriptor
                            # comparison, so it runs on every processed frame.
                            from app.ai.body_identity import body_identity_resolver
                            for obj_id, obj in tracked_objects.items():
                                if obj.get('disappeared'):
                                    continue
                                if obj['class_name'].lower() not in person_classes:
                                    continue
                                if obj.get('identity_status') in ('known', 'face+body'):
                                    continue
                                now = time.time()
                                feat = obj.get('reid_features')
                                if not feat:
                                    continue
                                if now - obj.get('_body_attempt', 0) < 0.25:
                                    continue
                                obj['_body_attempt'] = now
                                match = body_identity_resolver.match(cam.id, obj_id, feat)
                                if match:
                                    # Strict biometric precedence & identity preservation:
                                    # Body appearance can ONLY maintain an identity if this track was already
                                    # verified by biometric face on this track/session!
                                    if obj.get('_face_verified_id') == match['subject_id']:
                                        # Person was verified by face on this track, now turning around/moving
                                        # Dual mapping confirmed: maintain track continuity with person's name!
                                        match['identity_status'] = 'known'
                                        match['identity_method'] = 'face+body'
                                        obj.update(match)

                        events_to_emit = event_engine.process_tracked_objects(
                            cam.id, tracked_objects, frame, model_results=model_results
                        )

                        # Hold only person events with a clipped first view. Keep a
                        # single candidate per event and finalize when a full view
                        # arrives, the track is lost, or the wait expires.
                        waiting = pending_person_snapshots.setdefault(cam.id, {})
                        ready = []
                        now = time.monotonic()
                        for evt in events_to_emit:
                            event_id = evt["event_id"]
                            if event_id in waiting:
                                if evt["state"] == "COMPLETED":
                                    waiting[event_id]["completed"] = evt
                                elif evt["state"] == "ACTIVE":
                                    waiting[event_id]["event"]["object_id"] = evt["object_id"]
                                    waiting[event_id].pop("completed", None)
                                continue
                            if (evt["state"] == "CONFIRMED" and evt["object_type"] == "person"
                                    and frame is not None and not full_person_view(evt.get("bbox"), frame.shape)
                                    and len(waiting) < 8):
                                initial_box = evt.get("bbox")
                                initial_h = float(initial_box[3]) if initial_box and len(initial_box) >= 4 else 0.0
                                initial_score = (False, initial_h, subject_sharpness(frame, initial_box))
                                initial_tracks = {
                                    oid: {key: copy.deepcopy(track[key]) for key in
                                          ("bbox", "class_name", "confidence", "person_name", "disappeared")
                                          if key in track}
                                    for oid, track in tracked_objects.items()
                                }
                                waiting[event_id] = {
                                    "event": evt,
                                    "deadline": now + 2.0,
                                    "candidate": {
                                        "frame": frame.copy(),
                                        "results": copy.deepcopy(model_results),
                                        "tracks": initial_tracks,
                                        "time": time.time(),
                                        "score": initial_score,
                                    },
                                }
                                initial = {key: value for key, value in evt.items() if not key.startswith("_")}
                                db_queue.put({"action": "add_event", "data": initial})
                                broadcast_event({**initial, "action": "add_event"})
                            else:
                                ready.append((evt, None))

                        for event_id, pending in list(waiting.items()):
                            evt = pending["event"]
                            obj = tracked_objects.get(evt["object_id"])
                            visible = frame is not None and obj and not obj.get("disappeared")
                            full_view = False
                            if visible and obj.get("bbox"):
                                box = obj["bbox"]
                                full_view = full_person_view(box, frame.shape)
                                score = (full_view, box[3], subject_sharpness(frame, box))
                                best = pending["candidate"]
                                if best is None or score > best["score"]:
                                    pending["candidate"] = {
                                        "frame": frame, "results": copy.deepcopy(model_results),
                                        "tracks": {oid: {key: copy.deepcopy(track[key]) for key in
                                                          ("bbox", "class_name", "confidence", "person_name", "disappeared")
                                                          if key in track} for oid, track in tracked_objects.items()},
                                        "time": time.time(), "score": score,
                                    }
                            finished = pending.get("completed")
                            if full_view or finished or now >= pending["deadline"] or not obj:
                                ready.append((evt, pending["candidate"]))
                                if finished:
                                    ready.append((finished, None))
                                del waiting[event_id]

                        if ready:
                            for evt, pending_evidence in ready:

                                # ── Snapshot for confirmed events ─────────────────
                                improving_evidence = evt.get('_improve_evidence', False)
                                if evt['state'] == "CONFIRMED" or improving_evidence:
                                    previous_path = evt.get('snapshot_path')
                                    previous_bbox = evt.get('_snapshot_bbox') or evt.get('bbox')
                                    obj_id = evt['object_id']
                                    cam_name = getattr(cam, 'name', cam.id)
                                    # A failed snapshot (disk full/read-only) must never
                                    # suppress the event row, alert, or notification.
                                    snapshot_frame = None
                                    snapshot_path = ""

                                    # Golden Face Frame Selection:
                                    # If the person faced the camera earlier in their passage before crossing
                                    # a tripwire or turning away, use that clear front-face frame!
                                    snap_src_frame = frame
                                    snap_src_results = model_results
                                    snap_src_tracks = tracked_objects
                                    has_face_in_snap = False
                                    snap_face_score = 0.0

                                    track_data = tracked_objects.get(obj_id) if (tracked_objects and obj_id in tracked_objects) else None
                                    golden_data = track_data.get('_best_face_frame') if track_data and evt['object_type'] != 'footfall' else None
                                    now_t = time.time()

                                    if pending_evidence:
                                        snap_src_frame = pending_evidence["frame"]
                                        snap_src_results = pending_evidence["results"]
                                        snap_src_tracks = pending_evidence["tracks"]
                                    elif not improving_evidence and golden_data and (now_t - golden_data.get('timestamp', 0) < 8.0):
                                        curr_face_present = bool(track_data and track_data.get('_face_seen_at') and (now_t - track_data['_face_seen_at'] < 0.6))
                                        golden_box = (golden_data.get('tracked_objects') or {}).get(obj_id, {}).get('bbox')
                                        current_box = track_data.get('bbox')
                                        golden_full = full_person_view(golden_box, golden_data['frame'].shape)
                                        current_full = full_person_view(current_box, frame_shape)
                                        golden_top_clipped = bool(golden_box and golden_box[1] <= 4)
                                        current_top_clipped = bool(current_box and current_box[1] <= 4)
                                        if (
                                            (golden_full and not current_full)
                                            or (not curr_face_present and not golden_top_clipped)
                                            or (current_top_clipped and not golden_top_clipped)
                                            or (golden_full == current_full and (not curr_face_present or golden_data.get('face_score', 0) >= 0.55))
                                        ):
                                            snap_src_frame = golden_data['frame']
                                            snap_src_results = golden_data.get('model_results') or model_results
                                            snap_src_tracks = golden_data.get('tracked_objects') or tracked_objects
                                            has_face_in_snap = True
                                            snap_face_score = float(golden_data.get('face_score', 0.70))
                                    elif bool(track_data and track_data.get('_face_seen_at') and (now_t - track_data['_face_seen_at'] < 0.6)):
                                        has_face_in_snap = True
                                        snap_face_score = float(track_data.get('_last_face_score', 0.65))
                                    evidence_track = snap_src_tracks.get(obj_id, {})
                                    evt['bbox'] = evidence_track.get('bbox') or evt.get('bbox')
                                    if snap_src_frame is not frame or improving_evidence:
                                        from app.ai.attributes import associated_results
                                        snap_assoc = associated_results(snap_src_results, evt['bbox'])
                                        merged_mr = dict(evt.get('model_results') or {})
                                        for _mid_k, _dets_v in snap_assoc.items():
                                            if _dets_v or _mid_k not in merged_mr:
                                                merged_mr[_mid_k] = _dets_v
                                        evt['model_results'] = merged_mr
                                    elif (
                                        getattr(cam, "substream_url", None)
                                        and cam.substream_url != cam.rtsp_url
                                        and cam_pipe is not None
                                        and hasattr(cam_pipe, "get_evidence_frame")
                                        and snap_src_frame is not None
                                    ):
                                        _hq_frame = cam_pipe.get_evidence_frame()
                                        if _hq_frame is not None and _hq_frame.shape[:2] != snap_src_frame.shape[:2]:
                                            _lh, _lw = snap_src_frame.shape[:2]
                                            _hh, _hw = _hq_frame.shape[:2]
                                            _sx = _hw / max(1, _lw)
                                            _sy = _hh / max(1, _lh)
                                            if abs(_sx - _sy) / max(_sx, _sy, 1e-6) < 0.12:
                                                def _scale_box(_b):
                                                    if not _b or len(_b) < 4:
                                                        return _b
                                                    return [float(_b[0]) * _sx, float(_b[1]) * _sy,
                                                            float(_b[2]) * _sx, float(_b[3]) * _sy]
                                                snap_src_frame = _hq_frame
                                                if evt.get("bbox"):
                                                    evt["bbox"] = _scale_box(evt["bbox"])
                                                snap_src_tracks = {
                                                    _k: {**_v, "bbox": _scale_box(_v.get("bbox"))}
                                                    if isinstance(_v, dict) else _v
                                                    for _k, _v in (snap_src_tracks or {}).items()
                                                }
                                                snap_src_results = {
                                                    _rk: [
                                                        {**_rd, "bbox": _scale_box(_rd.get("bbox"))}
                                                        if isinstance(_rd, dict) else _rd
                                                        for _rd in (_rl or [])
                                                    ]
                                                    for _rk, _rl in (snap_src_results or {}).items()
                                                }

                                    # Lightweight vehicle ALPR ROI + optional local OCR
                                    if (
                                        getattr(settings.events, "alpr_enabled", True)
                                        and str(evt.get("class_name", "")).lower() in {"car", "motorcycle", "truck", "bus"}
                                        and evt.get("bbox")
                                        and snap_src_frame is not None
                                        and "plate_roi_bbox" not in (evt.get("attributes") or {})
                                    ):
                                        try:
                                            from app.ai.alpr import detect_vehicle_plate
                                            _plate = detect_vehicle_plate(snap_src_frame, evt["bbox"])
                                            if _plate:
                                                _attrs = evt.setdefault("attributes", {})
                                                _attrs["plate_roi_bbox"] = _plate["bbox"]
                                                _attrs["plate_roi_score"] = _plate["score"]
                                                if _plate.get("plate_text"):
                                                    _attrs["plate_text"] = _plate["plate_text"]
                                                    if _plate.get("plate_policy"):
                                                        _attrs["plate_policy"] = _plate["plate_policy"]
                                                    if _plate.get("plate_policy") == "blocklist":
                                                        evt["severity"] = "critical"
                                                        evt["watchlist"] = True
                                                        evt["notify"] = True
                                                    elif _plate.get("plate_policy") == "allowlist":
                                                        evt["severity"] = "info"
                                        except Exception:
                                            pass

                                    try:
                                        snapshot_frame = render_consolidated_snapshot(
                                            snap_src_frame, evt, snap_src_tracks, snap_src_results, cam_name
                                        )
                                        # Privacy blur: bystander (non-event) person boxes
                                        _privacy_blur = bool(getattr(cam, 'privacy_blur', False))
                                        _bystanders = []
                                        if _privacy_blur:
                                            _evt_oid = evt.get('object_id')
                                            for _oid, _obj in (snap_src_tracks or {}).items():
                                                if _oid == _evt_oid:
                                                    continue
                                                _cls = str(_obj.get('class_name', '')).lower()
                                                if 'person' not in _cls and _cls not in ('male', 'female'):
                                                    continue
                                                _b = _obj.get('bbox')
                                                if _b and len(_b) == 4:
                                                    _bystanders.append(_b)
                                        snapshot_path = snapshot_engine.save_snapshot(
                                            evt['event_id'] + ('-clear' if improving_evidence else ''),
                                            cam.id, snapshot_frame, raw_frame=snap_src_frame,
                                            bystander_bboxes=_bystanders, privacy_blur=_privacy_blur,
                                            previous_path=previous_path if improving_evidence else None)
                                    except Exception as snap_err:
                                        print(f"[AIWorker] Snapshot failed for {evt['event_id']} on {cam.id}: {snap_err}")
                                    if improving_evidence and not snapshot_path:
                                        evt['bbox'] = previous_bbox
                                        improving_evidence = False
                                        snapshot_path = previous_path
                                    evt['snapshot_path'] = snapshot_path
                                    evt['_snap_has_face'] = has_face_in_snap
                                    evt['_snap_face_score'] = snap_face_score

                                    # ── Record short MP4 clip for confirmed event ────
                                    # Cap concurrent encoders: each holds ~15 full-res
                                    # frames and ffmpeg is expensive on a Pi. Clips also
                                    # pause near disk-full so the DB/snapshots keep working.
                                    from app.health.monitor import clips_paused, health_monitor
                                    if improving_evidence or evt['state'] != 'CONFIRMED' or evt['object_type'] == 'footfall':
                                        pass
                                    elif snapshot_path and clips_paused():
                                        health_monitor.clip_pause_notice()
                                    elif snapshot_path:
                                        pre_roll = cam_pipe.get_recent_frames(count=15) if cam_pipe and hasattr(cam_pipe, 'get_recent_frames') else []
                                        _CLIP_WORKERS.submit({
                                            "event_id": evt["event_id"],
                                            "camera_id": cam.id,
                                            "pre_roll": pre_roll,
                                            "pipe": cam_pipe,
                                            "fps": cam.processing_fps,
                                            "event_frame": frame.copy() if frame is not None else None,
                                            "snapshot_engine": snapshot_engine,
                                        }, severity=evt.get("severity", "medium"))

                                    ae = event_engine.active_events.get(cam.id, {}).get(obj_id)
                                    if ae and ae["event_id"] == evt["event_id"]:
                                        ae['snapshot_path'] = snapshot_path
                                        ae['_evidence_frame_pinned'] = bool(snapshot_path)
                                        ae['_snapshot_bbox'] = list(evt['bbox']) if evt.get('bbox') else None
                                        if snapshot_path and (improving_evidence or evt['state'] == 'CONFIRMED'):
                                            ae['_snapshot_sharpness'] = subject_sharpness(snap_src_frame, evt.get('bbox'))
                                        ae['_snapshot_upgrade_until'] = (
                                            now_t + 6.0 if evt['state'] == 'CONFIRMED' and snapshot_path else 0
                                        )
                                        ae['_snap_has_face'] = has_face_in_snap
                                        ae['_snap_face_score'] = snap_face_score
                                        if obj_id in tracked_objects:
                                            cb = tracked_objects[obj_id]["bbox"]
                                            ae['_snap_y'] = int(cb[1])
                                            ae['_snap_had_name'] = bool(evt.get('person_name'))
                                            base_area = (cb[2] * cb[3]) if len(cb) >= 4 else 100
                                            ae['_snap_score'] = float(base_area) * float(evt.get('confidence', 0.5)) * (2.0 if evt.get('person_name') else 1.0)
                                            ae['_snap_upgrades'] = 0

                                best_confidence = evt.get("confidence", 0.0)
                                action = "add_event" if evt['state'] == "CONFIRMED" else "update_event"

                                # ── Structured event payload (broadcast + DB) ─────
                                data_to_send = {
                                    "event_id": evt['event_id'],
                                    "camera_id": evt['camera_id'],
                                    "object_id": evt['object_id'],
                                    "event_type": "detection",
                                    "object_type": evt['object_type'],
                                    "class_name": evt['class_name'],
                                    # Primary model that classified this object
                                    "model_id": evt.get('model_id', 'unknown'),
                                    # All models that fired on this frame + their detections
                                    "model_results": evt.get("model_results", model_results),
                                    "active_model_ids": evt.get("active_model_ids", list(model_results)),
                                    "start_time": evt['start_time'],
                                    "end_time": evt['end_time'],
                                    "duration": evt.get('duration', 0.0),
                                    "confidence": round(best_confidence, 4),
                                    # Without this the events.person_count column kept its
                                    # default of 1 while the snapshot HUD showed the real
                                    # count, so the dashboard under-reported people.
                                    "person_count": evt.get("person_count", (evt.get("attributes") or {}).get("person_count", 1)),
                                    "state": evt['state'],
                                    "action": action,
                                }
                                for field in ('subject_id', 'person_name', 'identity_status', 'identity_confidence',
                                              'identity_method', 'ignored', 'suppress_alerts', 'notify', 'watchlist',
                                              'attributes', 'bbox', 'model_status', 'direction', 'zone_id',
                                              'tripwire_alert_muted', 'severity', 'is_loitering',
                                              'speed_pixels_per_sec', 'motion_type'):
                                    data_to_send[field] = evt.get(field)
                                if evt.get('_evidence_frame_pinned') and action == 'update_event' and not improving_evidence:
                                    data_to_send.pop('bbox', None)
                                from app.events.snooze import alert_snooze_manager
                                is_snz, snz_info = alert_snooze_manager.is_snoozed(evt['camera_id'])
                                data_to_send['snoozed'] = is_snz
                                if is_snz:
                                    data_to_send['snooze_reason'] = (snz_info or {}).get('reason')
                                if 'snapshot_path' in evt and evt['snapshot_path']:
                                    data_to_send['snapshot_path'] = evt['snapshot_path']

                                if "acknowledged" in evt and action == "add_event":
                                    data_to_send["acknowledged"] = evt["acknowledged"]
                                if pending_evidence:
                                    action = data_to_send["action"] = "update_event"

                                # Persist to DB (excludes non-column fields gracefully)
                                db_queue.put({
                                    "action": action,
                                    "data": data_to_send
                                })

                                if (evt['state'] == 'CONFIRMED' or improving_evidence) and evt.get('model_id') not in {'door_state', 'tripwire'}:
                                    evidence_time = (pending_evidence['time'] if pending_evidence else
                                                     golden_data['timestamp'] if snap_src_frame is not frame else now_t)
                                    _ai_engine.enqueue_event(
                                        evt, snap_src_frame, cam_model_ids, source_time=evidence_time,
                                        on_complete=lambda statuses, path=snapshot_path: snapshot_engine.annotate_model_scores(path, statuses),
                                    )

                                if evt['object_type'] != 'footfall' and (
                                    evt['state'] == 'CONFIRMED' or notification_policy.has_pending(evt['event_id'])
                                    or (evt.get('watchlist') and evt.get('notify'))
                                ):
                                    decision = notification_policy.submit(
                                        data_to_send, getattr(cam, 'name', cam.id))
                                    if decision.action == 'send':
                                        _dispatch_notifications(data_to_send)
                                    from app.events.deterrence import edge_deterrence
                                    edge_deterrence.evaluate_and_trigger(data_to_send, getattr(cam, 'name', cam.id))

                                # Broadcast the FULL structured payload to WebSocket clients
                                if evt['object_type'] != 'footfall':
                                    broadcast_event(data_to_send)

                    time.sleep(0.05)
                else:
                    # No active frames available — yield CPU
                    time.sleep(0.1)

            except Exception as e:
                print(f"[AIWorker] Iteration exception: {e}")
                traceback.print_exc()
                time.sleep(1.0)
    finally:
        if camera_manager:
            try:
                camera_manager.stop_all()
            except Exception as stop_error:
                print(f"[AIWorker] Camera shutdown error: {stop_error}")
        if _ai_engine:
            try:
                _ai_engine.stop()
            except Exception as stop_error:
                print(f"[AIWorker] Engine shutdown error: {stop_error}")
        if _pose_estimator is not None:
            try:
                _pose_estimator.stop()
            except Exception as stop_error:
                print(f"[PoseEstimator] Shutdown error: {stop_error}")


# ── Expose engine for hot-reload from API ─────────────────────────────────────
def get_ai_engine():
    return _ai_engine


def get_camera_manager():
    return _camera_manager


_started = False


def startup_event():
    global _started, _ai_thread, _watchdog_thread, ai_running
    if _started:
        return
    _started = True

    from app.api.auth import validate_auth_config
    validate_auth_config()
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    init_db()
    start_db_worker()
    start_workers()

    from app.pipeline.mediamtx import mediamtx_manager
    mediamtx_manager.start()

    from app.storage.cleanup import storage_cleaner
    storage_cleaner.start()

    from app.notify.scheduler import DailyReportGenerator
    global report_gen
    report_gen = DailyReportGenerator()
    report_gen.start()

    from app.ai.event_scan import event_face_scanner
    event_face_scanner.start()

    ai_running = True
    _ai_thread = threading.Thread(target=ai_worker_loop, daemon=True, name="AIWorker")
    _ai_thread.start()

    _watchdog_stop.clear()
    _watchdog_thread = threading.Thread(target=_watchdog_loop, daemon=True, name="SystemdWatchdog")
    _watchdog_thread.start()

    from app.health.monitor import health_monitor
    health_monitor.start()
    _sd_notify("READY=1\nSTATUS=AI worker starting")


def shutdown_event():
    global ai_running
    _sd_notify("STOPPING=1")
    _watchdog_stop.set()
    ai_running = False
    if _ai_thread:
        _ai_thread.join(timeout=45)

    from app.ai.event_scan import event_face_scanner
    event_face_scanner.stop()

    stop_db_worker(timeout=10)
    if 'report_gen' in globals():
        report_gen.stop()

    from app.storage.cleanup import storage_cleaner
    storage_cleaner.stop()

    from app.health.monitor import health_monitor
    health_monitor.stop()

    from app.pipeline.mediamtx import mediamtx_manager
    mediamtx_manager.stop()


register_startup_hook(startup_event)
register_shutdown_hook(shutdown_event)


if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port, reload=False, log_config=None, timeout_graceful_shutdown=8)
