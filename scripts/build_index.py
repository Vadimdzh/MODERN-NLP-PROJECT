"""Обновление индекса после изменения описаний. Запуск из корня проекта."""

import numpy as np

from core.semantic import INDEX, documents, encode, revision


def build_index():
    texts = documents()
    batches = [encode(texts[i : i + 16]) for i in range(0, len(texts), 16)]
    vectors = np.concatenate(batches)
    np.savez_compressed(INDEX, revision=revision(), vectors=vectors)
    print(f"{len(vectors)} vectors saved to {INDEX.name}")


if __name__ == "__main__":
    build_index()
