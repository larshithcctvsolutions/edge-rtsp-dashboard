"""Install official OpenCV face models, verifying Git LFS SHA256 before replacing files."""
import hashlib
from pathlib import Path
import requests

REVISION = '47534e27c9851bb1128ccc0102f1145e27f23f98'
FILES = {
    'yunet.onnx': 'models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
    'sface.onnx': 'models/face_recognition_sface/face_recognition_sface_2021dec.onnx',
}

def main():
    folder = Path(__file__).resolve().parents[1] / 'weights' / 'faces'
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        pointer = requests.get(f'https://raw.githubusercontent.com/opencv/opencv_zoo/{REVISION}/{path}', timeout=30)
        pointer.raise_for_status()
        expected = next(line.split('sha256:')[1] for line in pointer.text.splitlines() if line.startswith('oid sha256:'))
        target = folder / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print(name, 'already verified')
            continue
        response = requests.get(f'https://media.githubusercontent.com/media/opencv/opencv_zoo/{REVISION}/{path}', timeout=180)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise RuntimeError(f'Checksum failed: {name}')
        temporary = target.with_suffix('.download')
        temporary.write_bytes(response.content)
        temporary.replace(target)
        print(name, 'installed and verified')
    print('Restart the service to enable face recognition.')

if __name__ == '__main__':
    main()
