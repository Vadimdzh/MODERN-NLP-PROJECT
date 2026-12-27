from pathlib import Path
import sys, json, hashlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lifestyle as ls

if __name__ == "__main__":
    raw = (ls.DATA / "passages.json").read_bytes()
    docs = json.loads(raw)
    vectors = ls.encode(["passage: " + d["text"] for d in docs])
    assert vectors.shape == (len(docs), 384) and np.isfinite(vectors).all()
    np.savez_compressed(
        ls.DATA / "articles_e5.npz",
        vectors=vectors,
        revision=hashlib.sha256(raw).hexdigest(),
    )
    print(vectors.shape)
