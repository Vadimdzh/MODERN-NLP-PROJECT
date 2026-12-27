"""Topic-specific passage retrieval and scoring, without runtime web calls."""

from functools import lru_cache
import hashlib, json, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

D = Path(__file__).parent / "data"
RAW = (D / "passages.json").read_bytes()
DOCS = json.loads(RAW)


def tokens(text):
    return [
        word
        for word in re.findall(r"[a-zа-яё]{3,}", text.lower())
        if word
        not in {
            "the",
            "and",
            "that",
            "with",
            "city",
            "for",
            "from",
            "are",
            "want",
            "like",
            "where",
            "can",
            "near",
            "about",
            "there",
            "have",
            "its",
            "into",
            "this",
            "was",
            "how",
        }
    ]


@lru_cache(maxsize=1)
def vectors():
    with np.load(D / "articles_e5.npz") as data:
        if data["revision"].item() != hashlib.sha256(RAW).hexdigest() or data[
            "vectors"
        ].shape != (len(DOCS), 384):
            raise ValueError("Rebuild articles_e5.npz")
        return data["vectors"]


@lru_cache(maxsize=3)
def group(topic):
    import lifestyle as ls

    ids = np.array([i for i, d in enumerate(DOCS) if d["topic"] == topic])
    words = [tokens(DOCS[i]["text"]) for i in ids]
    terms = [ls.concepts(DOCS[i]["text"]) for i in ids]
    return ids, BM25Okapi(words), terms, vectors()[ids]


def relative(v):
    return (v - v.min()) / max(float(np.ptp(v)), 0.02)


@lru_cache(maxsize=128)
def retrieve(topic, query):
    import lifestyle as ls

    q = ls.encode(["query: " + query])[0]
    ids, bm, terms, matrix = group(topic)
    lex = np.maximum(0, bm.get_scores(tokens(query)))
    lex /= max(lex.max(), 0.01)
    wanted = ls.concepts(query)
    overlap = np.array([len(wanted & t) / max(len(wanted), 1) for t in terms])
    dense = relative(np.einsum("ij,j->i", matrix, q))
    # Let cross-language queries use E5 even when no English keyword matches.
    hybrid = (dense + 0.65 * lex + 0.25 * overlap) / (
        1 + 0.65 * bool(lex.any()) + 0.25 * bool(overlap.any())
    )
    scores = {}
    best = {}
    for method, values in [
        ("bm25", lex),
        ("articles_e5", dense),
        ("articles_hybrid", hybrid),
    ]:
        per = {k: [] for k in ls.CITIES}
        for j in np.argsort(-values):
            d = DOCS[ids[j]]
            k = d["city"]
            if method == "articles_hybrid":
                best.setdefault(k, d)
            if len(per[k]) < 2:
                per[k].append(float(values[j]))
        scores[method] = np.array(
            [0.85 * v[0] + 0.15 * v[-1] if v else 0 for v in per.values()]
        )
    return scores, best


def evidence(k, topic, query):
    try:
        return retrieve(topic, query)[1].get(k)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
