"""Однократная загрузка весов E5. С --bna также загружаем исходную таблицу велосети."""

import hashlib
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data" / "raw" / "e5"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
BASE = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REV}/onnx/"
BNA_URL = "https://cityratings.peopleforbikes.org/data/2026/all-pfb-cr-results-2026.csv"


def fetch(target, url, minimum, sha=None):
    if target.exists() and target.stat().st_size > minimum:
        if not sha or hashlib.sha256(target.read_bytes()).hexdigest() == sha:
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with requests.get(url, timeout=(20, 90), stream=True) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {target.name}")
        with part.open("wb") as stream:
            for chunk in resp.iter_content(1024 * 512):
                stream.write(chunk)
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    if part.stat().st_size < minimum or (sha and sha != digest):
        raise ValueError(f"Unexpected file {target.name}")
    print(target.name, part.stat().st_size, digest, flush=True)
    part.replace(target)


if __name__ == "__main__":
    import sys

    if "--bna" in sys.argv:
        fetch(ROOT / "data/raw/bna.csv", BNA_URL, 50000)
    fetch(
        MODEL / "tokenizer.json",
        BASE + "tokenizer.json",
        1000000,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    )
    fetch(
        MODEL / "model.onnx",
        BASE + "model_qint8_avx512_vnni.onnx",
        100000000,
        "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    )
