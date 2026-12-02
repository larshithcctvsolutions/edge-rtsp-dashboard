"""Install pinned PPE weights for helmet/mask features; never download during inference."""
import hashlib
from pathlib import Path
import requests

URL = 'https://huggingface.co/Hansung-Cho/yolov8-ppe-detection/resolve/ac0027bd38bc619d5ce4f52b4cc01beb87d8b958/best.pt'
SHA256 = '2419700bbe3b8d38f9000655d9cf952a4bc93ef6c143baf8b49a0abde5d0760f'

def main():
    target = Path(__file__).resolve().parents[1] / 'weights' / 'ppe' / 'best.pt'
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256:
        print('PPE weights already verified')
        return
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise RuntimeError('PPE checksum mismatch')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.download')
    temporary.write_bytes(response.content)
    temporary.replace(target)
    print('Helmet and mask model installed. Enable the desired features in Settings.')

if __name__ == '__main__':
    main()
