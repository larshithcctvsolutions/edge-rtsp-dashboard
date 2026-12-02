#!/usr/bin/env bash
# Install/refresh the hardened systemd unit for unattended edge deployment.
# Usage: SERVICE_USER=pi sudo -E bash scripts/install_service.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_USER="${SERVICE_USER:-${SUDO_USER:-$(id -un)}}"
PORT_TO_USE="${PORT:-8000}"
HOST_TO_USE="${HOST:-0.0.0.0}"
SERVICE_NAME="edge-rtsp-ai.service"
PYTHON="$APP_DIR/backend/.venv/bin/python"
SYSTEMCTL="$(command -v systemctl || echo /usr/bin/systemctl)"

[[ -x "$PYTHON" ]] || { echo "Create backend/.venv first (python -m venv backend/.venv && pip install -r requirements.txt)"; exit 1; }
[[ -f "$APP_DIR/.env" ]] || { echo "Configure .env first (cp .env.example .env and set credentials)"; exit 1; }
[[ "$TARGET_USER" != root ]] || { echo "Set SERVICE_USER to a non-root account"; exit 1; }
[[ "$PORT_TO_USE" =~ ^[0-9]+$ ]] || { echo "PORT must be numeric"; exit 1; }
id "$TARGET_USER" >/dev/null

echo "[*] Installing $SERVICE_NAME for user $TARGET_USER from $APP_DIR"

sudo tee "/etc/systemd/system/$SERVICE_NAME" >/dev/null <<EOF
[Unit]
Description=Scanalitix Edge AI Surveillance
Documentation=file://$APP_DIR/docs/OPERATING.md
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=10

[Service]
Type=notify
NotifyAccess=main
User=$TARGET_USER
WorkingDirectory=$APP_DIR/backend
Environment="PORT=$PORT_TO_USE"
Environment="HOST=$HOST_TO_USE"
Environment="PYTHONUNBUFFERED=1"
Environment="OMP_NUM_THREADS=2"
Environment="OPENBLAS_NUM_THREADS=2"
ExecStart="$PYTHON" "$APP_DIR/backend/main.py"
Restart=always
RestartSec=5
WatchdogSec=180
TimeoutStartSec=180
TimeoutStopSec=90
KillMode=control-group
# Locale-independent file handling and private temp for child tools (ffmpeg).
Environment="LANG=C.UTF-8"
UMask=0077
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ProtectKernelTunables=true
ProtectKernelModules=true
ProtectControlGroups=true
RestrictSUIDSGID=true
LockPersonality=true
LimitNOFILE=65536
SyslogIdentifier=edge-rtsp-ai

[Install]
WantedBy=multi-user.target
EOF

# The dashboard "Restart service" button exits the process and lets systemd
# Restart=always start it again, so no passwordless sudo rule is needed (sudo
# could not elevate under NoNewPrivileges=true anyway). Remove the rule older
# installs created so no unused sudo grant is left behind.
if [[ -f /etc/sudoers.d/edge-rtsp-ai ]]; then
    sudo rm -f /etc/sudoers.d/edge-rtsp-ai
    echo "[+] Removed the obsolete restart-only sudoers rule."
fi

sudo "$SYSTEMCTL" daemon-reload
sudo "$SYSTEMCTL" enable "$SERVICE_NAME"
sudo "$SYSTEMCTL" restart "$SERVICE_NAME"

sleep 3
if sudo "$SYSTEMCTL" is-active --quiet "$SERVICE_NAME"; then
    echo "[+] $SERVICE_NAME is active. Open http://$(hostname -I | awk '{print $1}'):$PORT_TO_USE"
else
    echo "[x] $SERVICE_NAME failed to start. Inspect: journalctl -u $SERVICE_NAME -n 80 --no-pager"
    exit 1
fi
