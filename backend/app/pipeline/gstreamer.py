"""Bounded latest-frame capture; only the capture thread owns VideoCapture."""
import logging
import os
import threading
import time
from collections import deque
import cv2
from app.core.config import CameraConfig, settings

log = logging.getLogger(__name__)
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|buffer_size;4194304|max_delay;1000000|reorder_queue_size;30|flags;low_delay|threads;1'


class CameraPipeline:
    def __init__(self, config: CameraConfig):
        self.config = config
        self.cap = None
        self.running = False
        self.thread = None
        self.latest_frame = None
        self.frame_buffer = deque(maxlen=int(max(15, config.processing_fps * 2)))
        self.frame_lock = threading.Lock()
        self._stop = threading.Event()
        self._sequence = 0
        self._ai_frames_submitted = 0
        self._ai_frames_skipped = 0
        self._capture_samples = deque(maxlen=600)
        self._submission_samples = deque(maxlen=600)
        self._captured_at = 0.0
        self._frame_interval = 1.0 / config.processing_fps
        self._reconnect_count = 0
        self._last_error = None
        self._last_connected_at = None
        self._ever_connected = False

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self._stop.clear()
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True,
                                       name=f'Capture-{self.config.id}')
        self.thread.start()

    def stop(self):
        self.running = False
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=12)
        self._clear_frame()

    def _clear_frame(self):
        with self.frame_lock:
            self.latest_frame = None
            self.frame_buffer.clear()

    def _publish(self, frame):
        with self.frame_lock:
            self.latest_frame = frame
            self._sequence += 1
            self._captured_at = time.monotonic()
            self._capture_samples.append(self._captured_at)
            self._ever_connected = True
            self.frame_buffer.append((self._sequence, self._captured_at, frame.copy()))

    def get_recent_frames(self, count: int = 25):
        with self.frame_lock:
            return [frame.copy() for _, _, frame in list(self.frame_buffer)[-count:]]

    def _capture_loop(self):
        retry = 2
        try:
            while not self._stop.is_set():
                try:
                    capture_url = getattr(self.config, 'substream_url', None) or self.config.rtsp_url
                    self.cap = cv2.VideoCapture(capture_url, cv2.CAP_FFMPEG, [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000,
                    ])
                    if not self.cap.isOpened():
                        raise RuntimeError('stream open failed')
                    with self.frame_lock:
                        self._last_connected_at = time.monotonic()
                        self._ever_connected = True
                        self._last_error = None
                    last_publish = 0.0
                    consecutive_grab_fails = 0
                    while not self._stop.is_set():
                        ok = self.cap.grab()
                        if not ok:
                            consecutive_grab_fails += 1
                            if consecutive_grab_fails >= 35:
                                raise RuntimeError(f'stream grab failed after {consecutive_grab_fails} consecutive attempts')
                            time.sleep(0.04)
                            continue
                        consecutive_grab_fails = 0
                        retry = 2
                        now = time.monotonic()
                        if now - last_publish >= self._frame_interval:
                            ret, frame = self.cap.retrieve()
                            if (ret and frame is not None and frame.size >= 1024
                                    and frame.shape[0] >= 32 and frame.shape[1] >= 32):
                                self._publish(frame)
                                last_publish = now
                            time.sleep(0.002)
                        else:
                            time.sleep(0.005)
                except Exception as exc:
                    log.warning('Camera %s disconnected (%s); retry in %ss', self.config.id, exc, retry)
                    with self.frame_lock:
                        self._reconnect_count += 1
                        self._last_error = str(exc)[:200] or exc.__class__.__name__
                finally:
                    if self.cap is not None:
                        self.cap.release()
                        self.cap = None
                    self._clear_frame()
                self._stop.wait(retry)
                retry = min(15, max(2, retry * 2))
        finally:
            self.running = False

    def get_frame(self, after_sequence=None):
        with self.frame_lock:
            if (self.latest_frame is None or self._sequence == after_sequence or
                    time.monotonic() - self._captured_at > settings.inference.stale_frame_seconds):
                return self._sequence, None
            return self._sequence, self.latest_frame.copy()

    def get_ai_frame(self, after_sequence=None):
        with self.frame_lock:
            candidates = reversed(self.frame_buffer) if after_sequence is None else iter(self.frame_buffer)
            cutoff = time.monotonic() - settings.inference.stale_frame_seconds
            for sequence, captured_at, frame in candidates:
                if captured_at >= cutoff and (after_sequence is None or sequence > after_sequence):
                    return sequence, frame.copy()
            return self._sequence, None

    def get_latest_frame(self):
        return self.get_frame()[1]

    def get_evidence_frame(self, timeout_seconds: float = 1.5):
        """Fetch an on-demand main-stream HQ snapshot when capture runs on substream_url."""
        sub = getattr(self.config, 'substream_url', None)
        main_url = getattr(self.config, 'rtsp_url', None)
        if not sub or not main_url or sub == main_url:
            return self.get_latest_frame()

        now = time.monotonic()
        lock = getattr(self, '_hq_pull_lock', None)
        if lock is None:
            lock = threading.Lock()
            self._hq_pull_lock = lock
        if not lock.acquire(blocking=False):
            return self.get_latest_frame()
        try:
            if now - getattr(self, '_last_hq_pull_at', 0.0) < 2.0:
                return self.get_latest_frame()
            self._last_hq_pull_at = now
            timeout_ms = max(500, int(float(timeout_seconds) * 1000))
            cap = cv2.VideoCapture(main_url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms,
            ])
            try:
                if cap.isOpened():
                    ok, hq_frame = cap.read()
                    if ok and hq_frame is not None and getattr(hq_frame, 'size', 0) > 0:
                        return hq_frame
            finally:
                cap.release()
        except Exception as exc:
            log.debug('HQ evidence pull failed for %s: %s', getattr(self.config, 'id', '?'), exc)
        finally:
            lock.release()
        return self.get_latest_frame()

    def record_ai_submission(self, sequence, previous_sequence):
        with self.frame_lock:
            self._ai_frames_submitted += 1
            self._submission_samples.append(time.monotonic())
            if previous_sequence is not None:
                self._ai_frames_skipped += max(0, sequence - previous_sequence - 1)

    def status(self):
        now = time.monotonic()
        with self.frame_lock:
            age = now - self._captured_at if self._captured_at else None
            connected = bool(self.running and self.latest_frame is not None and
                             age is not None and age <= settings.inference.stale_frame_seconds)
            if not self.running:
                state = 'stopped'
            elif connected:
                state = 'online'
            elif self._ever_connected:
                state = 'offline'
            else:
                state = 'connecting'
            return {
                'connected': connected,
                'state': state,
                'frame_age_seconds': age,
                'last_frame_time': round(time.time() - age, 1) if age is not None else None,
                'frames_captured': self._sequence,
                'capture_fps_10s': sum(now - t <= 10 for t in self._capture_samples) / 10,
                'ai_submission_fps_10s': sum(now - t <= 10 for t in self._submission_samples) / 10,
                'ai_frames_submitted': self._ai_frames_submitted,
                'ai_frames_skipped': self._ai_frames_skipped,
                'reconnects': self._reconnect_count,
                'last_error': self._last_error,
                'last_connected_seconds_ago': (round(now - self._last_connected_at, 1)
                                               if self._last_connected_at else None),
            }
