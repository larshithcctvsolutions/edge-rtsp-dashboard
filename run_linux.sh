#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
PYTHON="$APP_DIR/backend/.venv/bin/python"
[[ -x "$PYTHON" ]] || { echo "First run: bash scripts/setup_linux.sh"; exit 1; }
[[ -f "$APP_DIR/.env" ]] || { echo "Run setup first to choose your login password."; exit 1; }
[[ -f "$APP_DIR/frontend/dist/index.html" ]] || { echo "Dashboard missing. Run setup again."; exit 1; }
echo "Starting Scanalitix Edge AI. Keep this window open. Press Ctrl+C to stop."
export PYTHONPATH="$APP_DIR/backend:${PYTHONPATH:-}"
exec "$PYTHON" "$APP_DIR/backend/main.py"
