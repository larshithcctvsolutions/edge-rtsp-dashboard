#!/usr/bin/env bash
# Run as your normal login user, from any folder.
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"
if [[ "${EUID}" == 0 ]]; then
    echo "Please run this as your normal user, without sudo. It asks for sudo only for system packages."
    exit 1
fi
PROFILE="${1:-}"
if [[ -z "$PROFILE" ]]; then
    echo "Choose your device:"
    echo "  1) Banana Pi M5 - CPU"
    echo "  2) Raspberry Pi 5 - Hailo 13 or 26 TOPS"
    read -r -p "Enter 1 or 2: " CHOICE
    case "$CHOICE" in
        1) PROFILE=banana-m5 ;;
        2) PROFILE=pi5-hailo ;;
        *) echo "Please enter 1 or 2."; exit 1 ;;
    esac
fi
case "$PROFILE" in banana-m5|pi5-hailo) ;; *) echo "Use banana-m5 or pi5-hailo"; exit 1;; esac
command -v python3 >/dev/null || { echo "Install Python 3 from your OS package manager first."; exit 1; }
python3 -c 'import sys,struct; assert (3,10) <= sys.version_info[:2] <= (3,13) and struct.calcsize("P")==8, "Use 64-bit Python 3.10 to 3.13, matching your HailoRT bindings"'
if [[ "$PROFILE" == pi5-hailo ]]; then
    command -v hailortcli >/dev/null || { echo "First install Hailo drivers using the Raspberry Pi section in docs/SETUP.md."; exit 1; }
    hailortcli fw-control identify
fi
command -v apt-get >/dev/null || { echo "This installer supports Debian/Ubuntu-based systems. See docs/SETUP.md."; exit 1; }
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git git-lfs libgl1 libglib2.0-0 sqlite3 ffmpeg
if [[ -d "$APP_DIR/.git" ]] && git lfs ls-files | grep -q .; then
    git lfs pull
    git lfs fsck
fi
python3 -m venv --system-site-packages backend/.venv
PYTHON="$APP_DIR/backend/.venv/bin/python"
"$PYTHON" -m pip install --upgrade pip
REQUIREMENTS="$APP_DIR/requirements.txt"
if [[ "$PROFILE" == pi5-hailo && -f "$APP_DIR/requirements-pi.txt" ]]; then
    REQUIREMENTS="$APP_DIR/requirements-pi.txt"
    echo "[*] Using pinned Raspberry Pi dependencies from requirements-pi.txt"
fi
"$PYTHON" -m pip install -r "$REQUIREMENTS"
if [[ ! -f frontend/dist/index.html ]] || ! compgen -G 'frontend/dist/assets/*.js' >/dev/null; then
    echo "The built dashboard is missing; building it requires Node.js 22 or later."
    command -v npm >/dev/null || { echo "Install Node.js 22, then run this installer again."; exit 1; }
    (cd frontend && npm ci && npm run build)
fi
echo "Fetch optional model assets that are missing from this checkout?"
read -r -p "Enter y to install (recommended on Raspberry Pi 5): " FEATURES
if [[ "$FEATURES" == y || "$FEATURES" == Y ]]; then
    "$PYTHON" scripts/install_face_models.py
    "$PYTHON" scripts/install_ppe_models.py
    "$PYTHON" scripts/install_legacy_models.py
fi
"$PYTHON" scripts/setup_device.py --profile "$PROFILE"
"$PYTHON" scripts/check_device.py
echo "Installation finished. Start with: bash run_linux.sh"
echo "After checking the dashboard, enable automatic startup: bash scripts/install_service.sh"
