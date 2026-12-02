import threading
from typing import Dict, List, Optional
from app.core.config import CameraConfig
from app.pipeline.gstreamer import CameraPipeline

active_camera_manager: Optional["CameraManager"] = None


def get_active_camera_manager() -> Optional["CameraManager"]:
    return active_camera_manager


class CameraManager:
    def __init__(self, camera_configs: List[CameraConfig]):
        global active_camera_manager
        active_camera_manager = self
        self.lock = threading.Lock()
        self.pipelines: Dict[str, CameraPipeline] = {}
        for config in camera_configs:
            if config.enabled:
                self.pipelines[config.id] = CameraPipeline(config)
                
    def start_all(self):
        with self.lock:
            pipelines = list(self.pipelines.values())
        for pipeline in pipelines:
            pipeline.start()
            
    def stop_all(self):
        with self.lock:
            pipelines = list(self.pipelines.values())
        for pipeline in pipelines:
            pipeline.stop()
            
    def get_pipeline(self, camera_id: str) -> Optional[CameraPipeline]:
        with self.lock:
            return self.pipelines.get(camera_id)

    def reload_cameras(self, camera_configs: List[CameraConfig]):
        """Hot-reload camera pipelines when cameras config changes."""
        new_map = {c.id: c for c in camera_configs if c.enabled}

        to_stop = []
        to_start = []
        with self.lock:
            current_ids = list(self.pipelines.keys())
            for cid in current_ids:
                if cid not in new_map:
                    print(f"[CameraManager] Stopping removed/disabled camera: {cid}")
                    to_stop.append(self.pipelines[cid])
                    del self.pipelines[cid]
                elif (self.pipelines[cid].config.rtsp_url != new_map[cid].rtsp_url or
                      self.pipelines[cid].config.substream_url != new_map[cid].substream_url or
                      self.pipelines[cid].config.processing_fps != new_map[cid].processing_fps):
                    print(f"[CameraManager] Restarting updated camera: {cid}")
                    to_stop.append(self.pipelines[cid])
                    p = CameraPipeline(new_map[cid])
                    self.pipelines[cid] = p
                    to_start.append(p)

            for cid, config in new_map.items():
                if cid in self.pipelines:
                    self.pipelines[cid].config = config

            for cid, config in new_map.items():
                if cid not in self.pipelines:
                    print(f"[CameraManager] Starting new camera: {cid}")
                    p = CameraPipeline(config)
                    self.pipelines[cid] = p
                    to_start.append(p)

        for p in to_stop:
            p.stop()
        for p in to_start:
            p.start()
