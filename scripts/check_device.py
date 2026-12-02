"""Print plain-language installation checks. Never display camera or login secrets."""
import argparse
import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--running', action='store_true', help='Also check the running server on this device')
    args = parser.parse_args()
    failures = []

    def report(label, good, hint=''):
        print(f"{'OK' if good else 'CHECK'}: {label}" + (f' - {hint}' if hint else ''))
        if not good:
            failures.append(label)

    print(f'Device: {platform.system()} / {platform.machine()} / Python {platform.python_version()}')
    for module in ['cv2', 'numpy', 'fastapi', 'sqlalchemy', 'yaml', 'dotenv', 'jwt', 'ultralytics', 'requests']:
        try:
            importlib.import_module(module)
            report(f'{module} installed', True)
        except Exception:
            report(f'{module} installed', False, 'Run bash scripts/setup_linux.sh again')
    if failures:
        return 1
    from app.core.config import settings
    from app.api.auth import validate_auth_config, ADMIN_USERNAME, ADMIN_PASSWORD
    try:
        validate_auth_config()
        report('Dashboard login configured', True)
    except RuntimeError:
        report('Dashboard login configured', False, 'Run scripts/setup_device.py with your board profile')
    dist = ROOT / 'frontend/dist'
    report('Dashboard built', (dist / 'index.html').is_file() and any((dist / 'assets').glob('*.js')),
           'If missing: cd frontend, npm ci, npm run build')
    weight = ROOT / 'yolov8n.pt'
    report('Main CPU model present', weight.is_file() and weight.stat().st_size > 1024)
    cameras = [c for c in settings.cameras if c.enabled]
    print(f'Enabled cameras: {len(cameras)}. Add cameras in Settings if this is zero.')
    print(f'Requested processing: {settings.inference.backend}')
    from app.ai.model_registry import hef_candidates
    if settings.inference.backend in ('auto', 'hailo'):
        try:
            importlib.import_module('hailo_platform')
            sdk = True
        except Exception:
            sdk = False
        hefs = [p for p in hef_candidates() if Path(p).is_file()]
        if settings.inference.backend == 'hailo':
            report('Hailo software visible', sdk, 'Use a system-site-packages venv matching the installed HailoRT')
            report('Hailo model file present', bool(hefs), 'Set HAILO_HEF_PATH in .env if missing')
        else:
            print(f'Hailo software: {"found" if sdk else "not found"}; model file: {"found" if hefs else "not found"}. Auto may use CPU.')
        print('A present SDK/model is not proof of acceleration; use --running after starting.')
    if args.running:
        import requests
        port = int(os.getenv('PORT', '8000'))
        url = f'http://127.0.0.1:{port}'
        try:
            with requests.Session() as session:
                login = session.post(url + '/api/v1/auth/login', data={'username': ADMIN_USERNAME, 'password': ADMIN_PASSWORD}, timeout=10)
                login.raise_for_status()
                token = login.json()['access_token']
                response = session.get(url + '/api/v1/system/health', headers={'Authorization': f'Bearer {token}'}, timeout=15)
                response.raise_for_status()
                health = response.json()
            report('Server health', health.get('status') == 'healthy', health.get('status', 'unknown'))
            for name, model in health.get('models', {}).items():
                report(f'Model {name}: {model.get("backend") or "not loaded"}; frames processed: {model.get("frames_processed", 0)}',
                       not model.get('error') and model.get('backend') is not None)
            for name, camera in health.get('camera_status', {}).items():
                report(f'Camera {name} connected', camera.get('connected', False))
        except Exception:
            report('Server reachable', False, 'Start the service, check PORT and login settings, then try again')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
