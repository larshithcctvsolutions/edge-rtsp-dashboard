#!/usr/bin/env bash
# Standalone Raspberry Pi 5 bootstrap. Copy this file to the new Pi before cloning.
set -euo pipefail
umask 077

usage() {
    cat <<'EOF'
Usage: bash onboard_pi5.sh [--help]

Run as the normal sudo-capable user on Raspberry Pi OS Lite 64-bit (Trixie).
Supports the Hailo-8/8L AI HAT+ and AI Kit. Set EDGE_INSTALL_DIR to override
$HOME/edge-rtsp-ai, or PORT to override the dashboard port (default 8000).

If prompted to reboot, run the same script after the Pi comes back online.
Register the printed public deploy key on GitHub and enter a dashboard password
when prompted. Existing clones, keys, passwords and camera settings are reused.
EOF
}

fail() {
    printf 'Onboarding: %s\n' "$*" >&2
    exit 1
}

case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || fail "Too many arguments."
[[ $EUID != 0 ]] || fail "Run as your regular Pi user without sudo. The script requests sudo where needed."
[[ $(uname -m) == aarch64 ]] || fail "Use a 64-bit Raspberry Pi OS image."
board_model=$(tr -d '\000' </proc/device-tree/model 2>/dev/null || true)
[[ $board_model == 'Raspberry Pi 5 '* ]] || fail "This script targets Raspberry Pi 5."

# shellcheck disable=SC1091
. /etc/os-release
[[ ${VERSION_CODENAME:-} == trixie ]] || fail "Use Raspberry Pi OS Lite 64-bit (Trixie)."

repo=git@github.com:larshithcctvsolutions/edge-rtsp-ai.git
install_dir=${EDGE_INSTALL_DIR:-"$HOME/edge-rtsp-ai"}
port=${PORT:-8000}
[[ $install_dir == /* ]] || fail "EDGE_INSTALL_DIR must be an absolute path."
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || fail "PORT must be between 1 and 65535."

state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/scanalitix-onboarding"
install -d -m 700 "$state_dir" "$HOME/.ssh"
boot_id=$(cat /proc/sys/kernel/random/boot_id)
reboot_marker="$state_dir/hailo-reboot"
if [[ -f $reboot_marker && $(cat "$reboot_marker") == "$boot_id" ]]; then
    fail "The Hailo installation needs a reboot. Run sudo reboot, then run this script again."
fi

echo '[1/5] Installing system tools and Hailo runtime'
sudo -v
sudo apt-get update
sudo apt-get install -y ca-certificates curl openssh-client git git-lfs dkms hailo-all
if ! hailortcli fw-control identify; then
    if [[ -f $reboot_marker ]]; then
        fail "Hailo still cannot be detected after reboot. Check the accelerator, ribbon cable and matching kernel/driver, then rerun."
    fi
    printf '%s\n' "$boot_id" >"$reboot_marker"
    fail "Hailo is not ready. Run sudo reboot, then run this script again."
fi
if [[ -f $reboot_marker ]]; then
    rm -- "$reboot_marker"
fi

echo '[2/5] Preparing the private Git checkout and Git LFS'
mkdir -p -- "$(dirname -- "$install_dir")"
if [[ -d "$install_dir/.git" ]]; then
    origin=$(git -C "$install_dir" remote get-url origin || true)
    case "$origin" in
        "$repo"|https://github.com/larshithcctvsolutions/edge-rtsp-ai.git) ;;
        *) fail "The existing checkout has a different Git origin. Choose a new EDGE_INSTALL_DIR." ;;
    esac
    echo "Reusing $install_dir at $(git -C "$install_dir" rev-parse --short HEAD)."
else
    if [[ -e $install_dir ]]; then
        fail "The install path already exists and is not a Git checkout. Choose a new EDGE_INSTALL_DIR."
    fi
    key="$HOME/.ssh/edge_rtsp_ai_deploy"
    if [[ ! -f $key ]]; then
        ssh-keygen -t ed25519 -f "$key" -C "edge-rtsp-ai-$(hostname)"
    fi
    chmod 600 "$key"
    [[ -f "$key.pub" ]] || ssh-keygen -y -f "$key" >"$key.pub"
    printf '\nAdd this public key in GitHub → repository Settings → Deploy keys. Leave write access unchecked.\n'
    cat -- "$key.pub"
    read -r -p 'Press Enter after the deploy key is registered. ' _
    echo 'On the first SSH connection, compare the host fingerprint with GitHub Docs before accepting.'
    echo 'https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints'
    printf -v ssh_command 'ssh -o IdentitiesOnly=yes -o StrictHostKeyChecking=ask -i %q' "$key"
    git lfs install --skip-repo
    GIT_SSH_COMMAND="$ssh_command" git clone "$repo" "$install_dir"
    git -C "$install_dir" config core.sshCommand "$ssh_command"
fi
cd -- "$install_dir"
[[ -f scripts/setup_linux.sh && -f scripts/install_service.sh ]] || fail "The checkout does not contain the installers."
git lfs install --local

echo '[3/5] Installing application dependencies and configuring the dashboard'
bash scripts/setup_linux.sh pi5-hailo
backend/.venv/bin/python -c 'import hailo_platform'

echo '[4/5] Installing and enabling the systemd service'
SERVICE_USER="$(id -un)" PORT="$port" bash scripts/install_service.sh
systemctl is-enabled --quiet edge-rtsp-ai.service || fail "The dashboard service is not enabled at boot."

echo '[5/5] Verifying dashboard readiness'
for ((attempt = 0; attempt < 60; attempt++)); do
    if curl --max-time 3 -fsS -o /dev/null "http://127.0.0.1:$port/readyz"; then
        address=$(hostname -I | awk '{print $1}')
        printf 'Dashboard ready and enabled at boot. Open http://%s:%s\n' "${address:-localhost}" "$port"
        echo 'Sign in with the credentials from setup, then add cameras in Settings.'
        exit 0
    fi
    sleep 2
done
fail "The readiness check timed out. Inspect: journalctl -u edge-rtsp-ai -n 80 --no-pager"
