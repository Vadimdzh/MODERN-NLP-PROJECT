"""E5 сравнивает пожелание с описаниями одной темы и одного языка."""

import hashlib
import json
from functools import lru_cache

import numpy as np

from .catalog import CARDS, DATA

TOPICS = ("atmosphere", "social", "nature")
LANGUAGES = ("ru", "en")
CITIES = sorted(CARDS)
MODEL = DATA / "raw/e5"
INDEX = DATA / "lifestyle_e5.npz"


def documents():
    return [
        f"passage: {CARDS[key][topic][lang]} ({CARDS[key][topic]['place']})"
        for key in CITIES
        for topic in TOPICS
        for lang in LANGUAGES
    ]


def revision():
    return hashlib.sha256(json.dumps([CITIES, documents()]).encode()).hexdigest()


class ModelUnavailable(RuntimeError):
    """Показываем инструкцию по установке, не меняя профиль."""


@lru_cache(maxsize=1)
def runtime():
    import onnxruntime as rt
    from tokenizers import Tokenizer

    if not (MODEL / "model.onnx").is_file() or not (MODEL / "tokenizer.json").is_file():
        raise ModelUnavailable("python scripts/fetch_semantic.py")
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json")).compile()
    options = rt.SessionOptions()
    options.intra_op_num_threads = 2
    model = rt.InferenceSession(
        str(MODEL / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, model


def encode(texts):
    """E5 → среднее по токенам без заполнителей → векторы единичной длины."""
    tokenizer, model = runtime()
    batch = [entry.ids[:128] for entry in tokenizer.encode_batch(texts)]
    ids = np.ones((len(batch), max(map(len, batch))), dtype=np.int64)
    for i, tokens in enumerate(batch):
        ids[i, : len(tokens)] = tokens
    mask = (ids != 1).astype(np.int64)  # 1 — токен заполнения E5
    inputs = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
    hidden = model.run(["last_hidden_state"], inputs)[0]
    means = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return (means / np.linalg.norm(means, axis=1, keepdims=True)).astype(np.float32)


@lru_cache(maxsize=1)
def vectors():
    if not INDEX.exists():
        raise ModelUnavailable("python -m scripts.build_index")
    with np.load(INDEX, allow_pickle=False) as data:
        if "revision" not in data or data["revision"].item() != revision():
            raise ModelUnavailable("python -m scripts.build_index")
        return data["vectors"].reshape(len(CITIES), len(TOPICS), len(LANGUAGES), 384)


@lru_cache(maxsize=128)
def match(topic, phrase):
    # Язык фразы сохраняется при переключении интерфейса.
    language = "ru" if any("а" <= c <= "я" for c in phrase.lower()) else "en"
    matrix = vectors()[:, TOPICS.index(topic), LANGUAGES.index(language)]
    similarity = matrix @ encode(["query: " + phrase])[0]
    spread = max(float(np.ptp(similarity)), 1e-8)
    scores = (similarity - similarity.min()) / spread
    return dict(zip(CITIES, scores.tolist()))
