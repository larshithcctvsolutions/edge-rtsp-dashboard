"""Optional age model installer (~345 MB download), pinned and verified."""
import hashlib
from pathlib import Path
import requests
URL = 'https://huggingface.co/onnx-community/age-gender-prediction-ONNX/resolve/6c138f6454d37dd55e5d4648e23e1ec23844e705/onnx/model.onnx'
SHA256 = '0c35c868ea8ffba6d5fe727c1a6b82d9da600e690342d58ca268270560e28304'

def main():
    target = Path(__file__).resolve().parents[1] / 'weights/age/model.onnx'
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256:
        print('Age model already verified')
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary = target.with_suffix('.download')
    digest = hashlib.sha256()
    with requests.get(URL,stream=True,timeout=120) as response:
        response.raise_for_status()
        with temporary.open('wb') as output:
            for chunk in response.iter_content(1024*1024):
                output.write(chunk);digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise RuntimeError('Age model checksum mismatch')
    temporary.replace(target)
    print('Age model installed. Install onnxruntime, then enable Estimated Age in Settings.')
if __name__ == '__main__':
    main()
