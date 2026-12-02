import os
import stat
import platform
import subprocess
import threading
import urllib.request
import zipfile
import tarfile
import yaml
import time
from app.core.config import settings

class MediaMTXManager:
    def __init__(self):
        from app.core.config import DATA_DIR
        self.base_dir = os.path.join(DATA_DIR, "mediamtx")
        self.binary_path = os.path.join(self.base_dir, "mediamtx.exe" if platform.system() == "Windows" else "mediamtx")
        self.config_path = os.path.join(self.base_dir, "mediamtx.yml")
        self.process = None
        self.version = "v1.8.0"

    def _get_download_url(self):
        sys = platform.system().lower()
        arch = platform.machine().lower()
        
        # Map python architectures to MediaMTX release tags
        if sys == "windows":
            return f"https://github.com/bluenviron/mediamtx/releases/download/{self.version}/mediamtx_{self.version}_windows_amd64.zip"
        elif sys == "linux":
            if arch in ["arm64", "aarch64"]:
                return f"https://github.com/bluenviron/mediamtx/releases/download/{self.version}/mediamtx_{self.version}_linux_arm64v8.tar.gz"
            elif arch in ["armv7l"]:
                return f"https://github.com/bluenviron/mediamtx/releases/download/{self.version}/mediamtx_{self.version}_linux_armv7.tar.gz"
            else:
                return f"https://github.com/bluenviron/mediamtx/releases/download/{self.version}/mediamtx_{self.version}_linux_amd64.tar.gz"
        
        raise RuntimeError(f"Unsupported OS/Arch: {sys}/{arch}")

    def download_if_missing(self):
        if not os.path.isfile(self.binary_path):
            raise RuntimeError('Install a verified MediaMTX binary manually before enabling MEDIAMTX_ENABLED')

    def _get_host_ips(self):
        """Collect host IPs (LAN, Tailscale) for WebRTC ICE candidate generation."""
        ips = set()
        try:
            import socket
            hostname = socket.gethostname()
            for info in socket.getaddrinfo(hostname, None):
                ip = info[4][0]
                if ":" not in ip and not ip.startswith("127."):
                    ips.add(ip)
        except Exception:
            pass

        try:
            import subprocess
            out = subprocess.check_output(["ip", "-4", "addr"], text=True, timeout=2)
            import re
            for m in re.finditer(r"inet\s+([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)/\d+", out):
                ip = m.group(1)
                if not ip.startswith("127."):
                    ips.add(ip)
        except Exception:
            pass

        # Fallback appliance IPs if known
        for fallback in ["100.123.199.3", "192.168.1.11"]:
            ips.add(fallback)

        return sorted(list(ips))

    def get_upstream_base_url(self, mode: str) -> str:
        """Return safe loopback upstream URL for the requested MediaMTX gateway."""
        if mode == "hls":
            bind = os.getenv("MEDIAMTX_HLS_BIND", "127.0.0.1:8888")
            default_port = 8888
        elif mode == "webrtc":
            bind = os.getenv("MEDIAMTX_WEBRTC_BIND", "127.0.0.1:8889")
            default_port = 8889
        else:
            raise ValueError(f"Unsupported stream mode: {mode}")
        port = default_port
        if ":" in str(bind):
            try:
                parsed = int(str(bind).rsplit(":", 1)[-1].strip())
                if 1 <= parsed <= 65535:
                    port = parsed
            except ValueError:
                pass
        return f"http://127.0.0.1:{port}"

    def generate_config(self):
        # Bind MediaMTX gateways to loopback by default; browser access flows through
        # authenticated FastAPI proxy routes (/api/v1/media/webrtc & /api/v1/media/hls).
        hls_bind = os.getenv("MEDIAMTX_HLS_BIND", "127.0.0.1:8888")
        webrtc_bind = os.getenv("MEDIAMTX_WEBRTC_BIND", "127.0.0.1:8889")
        allow_origin = os.getenv("MEDIAMTX_ALLOW_ORIGIN", "")
        config = {
            "api": True,
            "apiAddress": "127.0.0.1:9997",
            "rtsp": False,     # Disable RTSP serving (we just proxy)
            "rtmp": False,
            "hls": True,
            "hlsAddress": hls_bind,
            "webrtc": True,
            "webrtcAddress": webrtc_bind,
            "webrtcLocalUDPAddress": ":8189",
            "webrtcIPsFromInterfaces": True,
            "webrtcAdditionalHosts": self._get_host_ips(),
            "paths": {}
        }
        if allow_origin:
            config["hlsAllowOrigin"] = allow_origin
            config["webrtcAllowOrigin"] = allow_origin
        
        # Read latest cameras directly from config file so it's always up to date
        from app.core.config import load_config
        cfg = load_config()
        
        # Add proxy paths for each enabled camera
        for cam in cfg.cameras:
            if cam.enabled and cam.rtsp_url:
                path_entry = {
                    "source": cam.rtsp_url,
                    "sourceProtocol": "tcp",
                    "sourceOnDemand": True # Only connect to camera if someone is watching
                }
                config["paths"][cam.id] = path_entry
                if cam.id.lower() != cam.id:
                    config["paths"][cam.id.lower()] = path_entry
                
        os.makedirs(self.base_dir, exist_ok=True)
        try:
            os.chmod(self.base_dir, 0o700)
        except OSError:
            pass
        # Contains camera RTSP URLs with credentials; restrict to the service user.
        fd = os.open(self.config_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            yaml.dump(config, f)
        try:
            os.chmod(self.config_path, 0o600)
        except OSError:
            pass
        print(f"[MediaMTX] Generated config for {len(config['paths'])} camera paths.")
            
    def start(self):
        env_val = os.getenv("MEDIAMTX_ENABLED")
        if env_val is not None:
            if env_val.lower() not in ("true", "1", "yes"):
                return
        elif not os.path.isfile(self.binary_path):
            # Not explicitly enabled and binary missing; skip silently
            return

        try:
            self.download_if_missing()
            self.generate_config()
            
            # Terminate any orphaned mediamtx instances first
            self.stop()
            
            print("[MediaMTX] Starting WebRTC & HLS Gateway...")
            self.process = subprocess.Popen(
                [self.binary_path, self.config_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=self.base_dir
            )
            print("[MediaMTX] WebRTC Gateway running on :8889, HLS Gateway on :8888")
        except Exception as e:
            print(f"[MediaMTX] Failed to start: {e}")
            
    def stop(self):
        if self.process:
            print("[MediaMTX] Stopping...")
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
            self.process = None

    def restart(self):
        """Regenerate config and restart the MediaMTX process."""
        self.stop()
        time.sleep(0.5)
        self.start()

# Singleton
mediamtx_manager = MediaMTXManager()
