import os
import tempfile
import cv2
import numpy as np
from datetime import datetime
from app.core.config import settings

def subject_sharpness(frame, bbox):
    if frame is None or bbox is None or len(bbox) != 4:
        return 0.0
    x, y, width, height = map(int, bbox)
    # Inset the crop to reduce the influence of sharp edges behind the subject.
    left, top = max(0, x + width // 5), max(0, y + height // 8)
    right = min(frame.shape[1], x + width - width // 5)
    bottom = min(frame.shape[0], y + height - height // 8)
    if right - left < 16 or bottom - top < 16:
        return 0.0
    crop = cv2.resize(frame[top:bottom, left:right], (64, 96))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def full_person_view(box, frame_shape):
    if not box or len(box) != 4:
        return False
    x, y, width, height = box
    frame_height, frame_width = frame_shape[:2]
    margin = max(2, round(min(frame_height, frame_width) * 0.012))
    return (width > 0 and height > 0 and x > margin and y > margin
            and x + width < frame_width - margin and y + height < frame_height - margin)


def substantially_clearer_view(previous, current, frame_shape):
    if not previous or not current or len(previous) != 4 or len(current) != 4:
        return False
    _, _, old_width, old_height = previous
    x, y, width, height = current
    frame_height, frame_width = frame_shape[:2]
    return (x > 2 and y > 2 and x + width < frame_width - 2 and y + height < frame_height - 2
            and height >= max(old_height * 1.35, frame_height * 0.17)
            and width * height >= old_width * old_height * 1.65)


class SnapshotEngine:
    def __init__(self):
        self.base_dir = settings.storage.snapshot_directory
        os.makedirs(self.base_dir, exist_ok=True)

    def save_snapshot(self, event_id: str, camera_id: str, frame: np.ndarray,
                      raw_frame: np.ndarray = None, keep_bbox=None,
                      bystander_bboxes=None, privacy_blur: bool = False,
                      previous_path: str = None) -> str:
        """
        Save the frame as a snapshot for the given event and camera.
        If raw_frame is provided, also saves {event_id}_raw.jpg for clean face registration and overlay toggling.
        Returns the relative path to the saved snapshot.
        """
        now = datetime.now()
        year = now.strftime("%Y")
        month = now.strftime("%m")
        day = now.strftime("%d")
        
        # Structure: runtime/snapshots/YYYY/MM/DD/CAM01/
        relative_dir = (os.path.dirname(previous_path) if previous_path
                        else os.path.join(year, month, day, camera_id))
        dir_path = os.path.join(self.base_dir, relative_dir)
        os.makedirs(dir_path, exist_ok=True)
        
        filename = f"{event_id}.jpg"
        file_path = os.path.join(dir_path, filename)
        
        # Privacy blur: blur bystander (non-event) persons in stored snapshots.
        if privacy_blur and (bystander_bboxes or keep_bbox is not None):
            def _blur_regions(img, bboxes):
                out = img.copy()
                for bb in (bboxes or []):
                    try:
                        x1, y1, box_width, box_height = [int(v) for v in bb]
                    except Exception:
                        continue
                    h, w = out.shape[:2]
                    x2, y2 = min(w, x1 + box_width), min(h, y1 + box_height)
                    x1, y1 = max(0, x1), max(0, y1)
                    if x2 - x1 < 4 or y2 - y1 < 4:
                        continue
                    roi = out[y1:y2, x1:x2]
                    out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 0)
                return out
            frame = _blur_regions(frame, bystander_bboxes)
            if raw_frame is not None and getattr(raw_frame, 'size', 0) > 0:
                raw_frame = _blur_regions(raw_frame, bystander_bboxes)

        # Save annotated snapshot as JPEG
        if not cv2.imwrite(file_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise OSError("Could not save snapshot")

        # Save pristine clean raw frame if available
        if raw_frame is not None and getattr(raw_frame, 'size', 0) > 0:
            raw_filename = f"{event_id}_raw.jpg"
            raw_file_path = os.path.join(dir_path, raw_filename)
            try:
                if not cv2.imwrite(raw_file_path, raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    raise OSError("Could not save clean snapshot")
            except Exception as e:
                print(f"[SnapshotEngine] Warning: failed to save raw snapshot: {e}")
        
        # Return relative path for database storage (e.g., YYYY/MM/DD/CAM01/EVT-123.jpg)
        relative_path = os.path.join(relative_dir, filename)
        
        # Replace backslashes with forward slashes for cross-platform URL compatibility
        return relative_path.replace("\\", "/")

    def annotate_model_scores(self, snapshot_path: str, statuses: dict) -> None:
        if not snapshot_path or not statuses:
            return
        path = os.path.join(self.base_dir, snapshot_path)
        if not os.path.isfile(path):
            return
        frame = cv2.imread(path)
        if frame is None:
            raise OSError("Could not read snapshot")
        height, width = frame.shape[:2]
        scale = max(0.35, min(0.75, width / 1800))
        row_height = max(18, round(32 * scale))
        rows = min(len(statuses), max(0, (height - 8) // row_height))
        if not rows:
            return
        labels = []
        for model_id, status in list(statuses.items())[:rows]:
            best = status.get("best_detection")
            if best and best.get("confidence_kind") == "face_detection":
                value = best["class_name"]
            elif best:
                value = f"{best['class_name']} {best['confidence']:.1%}"
            else:
                value = "no detection" if status.get("state") == "ok" else status.get("state", "unavailable")
            labels.append(f"{model_id}: {value}")
        panel_width = min(width, 16 + max(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
                                         for label in labels))
        top = height - rows * row_height - 8
        cv2.rectangle(frame, (0, top), (panel_width, height), (24, 24, 24), -1)
        for index, label in enumerate(labels, 1):
            cv2.putText(frame, label, (8, top + index * row_height), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (255, 255, 255), 1, cv2.LINE_AA)
        fd, temp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".jpg")
        os.close(fd)
        try:
            if not cv2.imwrite(temp_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError("Could not write model scores")
            if os.path.isfile(path):
                os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def save_clip(self, event_id: str, camera_id: str, frames: list, fps: float = 5.0) -> str:
        """
        Encode a list of sequential frames into an HTML5 browser-compatible H.264 MP4 video clip.
        Returns the relative path to the saved video clip.
        """
        if not frames:
            return ""

        now = datetime.now()
        year = now.strftime("%Y")
        month = now.strftime("%m")
        day = now.strftime("%d")

        relative_dir = os.path.join(year, month, day, camera_id)
        dir_path = os.path.join(self.base_dir, relative_dir)
        os.makedirs(dir_path, exist_ok=True)

        filename = f"{event_id}.mp4"
        file_path = os.path.join(dir_path, filename)
        temp_path = os.path.join(dir_path, f"raw_{filename}")

        h, w = frames[0].shape[:2]
        # Keep dimensions even for standard video codecs
        if w % 2 != 0: w -= 1
        if h % 2 != 0: h -= 1

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(temp_path, fourcc, max(1.0, float(fps)), (w, h))

        try:
            for f in frames:
                if f.shape[:2] != (h, w):
                    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
                writer.write(f)
        finally:
            writer.release()

        if not os.path.isfile(temp_path) or os.path.getsize(temp_path) < 100:
            try:
                if os.path.isfile(temp_path):
                    os.remove(temp_path)
            except OSError:
                pass
            return ""

        # Convert to browser-compatible H.264 with yuv420p and faststart moov atom
        import shutil
        import subprocess
        ffmpeg_bin = shutil.which("ffmpeg")
        converted = False
        if ffmpeg_bin:
            try:
                cmd = [
                    ffmpeg_bin, "-y", "-threads", "1", "-i", temp_path,
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    file_path
                ]
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=15)
                if os.path.isfile(file_path) and os.path.getsize(file_path) >= 100:
                    converted = True
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass
            except Exception as fe:
                print(f"[Snapshot] ffmpeg conversion notice: {fe}")

        if not converted:
            # Fallback to the directly written temp file
            if os.path.isfile(file_path):
                try:
                    os.remove(file_path)
                except Exception:
                    pass
            shutil.move(temp_path, file_path)

        if not os.path.isfile(file_path) or os.path.getsize(file_path) < 100:
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
            except OSError:
                pass
            return ""

        relative_path = os.path.join(year, month, day, camera_id, filename)
        return relative_path.replace("\\", "/")
