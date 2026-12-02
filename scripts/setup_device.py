"""First-time device setup. Existing credentials and camera settings are preserved."""
import argparse
import getpass
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    'banana-m5': {'backend': 'cpu', 'cpu_threads': 2, 'image_size': 320, 'stale_frame_seconds': 5},
    'pi5-hailo': {'backend': 'auto', 'cpu_threads': 4, 'cpu_feature_budget_percent': 80,
                  'image_size': 640, 'stale_frame_seconds': 5},
}
PI5_MODELS = [
    'person_vehicle', 'face_detection', 'animal', 'fire_smoke', 'fall_detection',
    'weapon', 'gender', 'age_estimation', 'door_state', 'helmet', 'mask',
]


def configure(root, profile, password_reader=getpass.getpass, output=print):
    from dotenv import dotenv_values, set_key
    import yaml
    if profile not in PROFILES:
        raise ValueError('Unknown board profile')
    root = Path(root)
    env_file = root / '.env'
    values = dotenv_values(env_file) if env_file.exists() else {}
    updates = {}
    if not values.get('ADMIN_USERNAME'):
        updates['ADMIN_USERNAME'] = 'admin'
    if len(values.get('ADMIN_PASSWORD') or '') < 12:
        output('Choose your dashboard password (at least 12 characters). Typing is hidden.')
        while True:
            password = password_reader('New password: ')
            if len(password) < 12:
                output('Too short. Please use at least 12 characters.')
                continue
            if password != password_reader('Type it again: '):
                output('The passwords did not match. Try again.')
                continue
            updates['ADMIN_PASSWORD'] = password
            break
    if len(values.get('JWT_SECRET') or '') < 32:
        updates['JWT_SECRET'] = secrets.token_urlsafe(48)
    if not env_file.exists():
        with env_file.open('x', encoding='utf-8') as handle:
            handle.write('# Private device settings. Do not share this file.\n')
    if os.name != 'nt':
        env_file.chmod(0o600)
    for key, value in updates.items():
        set_key(str(env_file), key, value, quote_mode='always')
    config_file = root / 'config/local.yaml'
    if config_file.exists():
        output('Existing camera settings kept. Board profile was NOT applied to existing settings.')
        output('For this board, see the recommended Settings values in docs/SETUP.md.')
    else:
        config = yaml.safe_load((root / 'config/default_config.yaml').read_text(encoding='utf-8')) or {}
        config['inference'] = dict(PROFILES[profile])
        if profile == 'pi5-hailo':
            config['active_models'] = list(PI5_MODELS)
        with config_file.open('x', encoding='utf-8') as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        if os.name != 'nt':
            config_file.chmod(0o600)
        output(f'Created {profile} camera settings. Add cameras in the dashboard after starting.')
    output('Setup saved. Your password has not been displayed or written into documentation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=PROFILES)
    args = parser.parse_args()
    try:
        configure(ROOT, args.profile)
    except (EOFError, KeyboardInterrupt):
        print('\nSetup cancelled. Run the setup command again when ready.', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
