"""Install a pinned official YOLOv5 runtime for the registered, trusted legacy checkpoints."""
from pathlib import Path
import subprocess
import sys

REVISION = 'f9578796b8a64889aa9e66dc06914d19f40d338e'

def main():
    folder = Path(__file__).resolve().parents[1] / 'runtime' / 'yolov5'
    if not folder.exists():
        subprocess.run(['git', 'clone', 'https://github.com/ultralytics/yolov5.git', str(folder)], check=True)
    if subprocess.check_output(['git', '-C', str(folder), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Runtime has local changes; inspect before updating')
    subprocess.run(['git', '-C', str(folder), 'checkout', '--detach', REVISION], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(folder / 'requirements.txt')], check=True)
    print('Legacy runtime installed. Restart the service. Only load trusted model checkpoints.')

if __name__ == '__main__':
    main()
