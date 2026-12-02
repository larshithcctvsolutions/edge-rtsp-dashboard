"""Install official MediaMTX binary for WebRTC RTSP gateway support."""
import os
import platform
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "v1.8.0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = PROJECT_ROOT / "data" / "mediamtx"
BINARY_NAME = "mediamtx.exe" if platform.system() == "Windows" else "mediamtx"
TARGET_BINARY = TARGET_DIR / BINARY_NAME


def get_download_url():
    sys_name = platform.system().lower()
    arch = platform.machine().lower()

    if sys_name == "windows":
        return f"https://github.com/bluenviron/mediamtx/releases/download/{VERSION}/mediamtx_{VERSION}_windows_amd64.zip"
    elif sys_name == "linux":
        if arch in ["arm64", "aarch64"]:
            return f"https://github.com/bluenviron/mediamtx/releases/download/{VERSION}/mediamtx_{VERSION}_linux_arm64v8.tar.gz"
        elif arch in ["armv7l", "armv7"]:
            return f"https://github.com/bluenviron/mediamtx/releases/download/{VERSION}/mediamtx_{VERSION}_linux_armv7.tar.gz"
        else:
            return f"https://github.com/bluenviron/mediamtx/releases/download/{VERSION}/mediamtx_{VERSION}_linux_amd64.tar.gz"

    raise RuntimeError(f"Unsupported OS/Architecture: {sys_name}/{arch}")


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET_BINARY.is_file():
        print(f"MediaMTX already installed at: {TARGET_BINARY}")
        return

    url = get_download_url()
    print(f"Downloading MediaMTX {VERSION} for {platform.system()} ({platform.machine()})...")
    archive_path = TARGET_DIR / ("mediamtx_archive.zip" if url.endswith(".zip") else "mediamtx_archive.tar.gz")

    try:
        urllib.request.urlretrieve(url, archive_path)
        print("Extracting binary...")

        if url.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extract(BINARY_NAME, TARGET_DIR)
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                member = tf.getmember(BINARY_NAME)
                tf.extract(member, TARGET_DIR)

        if archive_path.is_file():
            archive_path.unlink()

        # Ensure executable permissions on POSIX
        if os.name != "nt":
            TARGET_BINARY.chmod(TARGET_BINARY.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

        print(f"MediaMTX installed successfully to: {TARGET_BINARY}")
        print("Set MEDIAMTX_ENABLED=true in .env to enable the WebRTC gateway.")
    except Exception as exc:
        print(f"Error installing MediaMTX: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
