"""Поиск известных карточек среди 1 431 места. Разметка исходных 50 мест неполная."""

import csv
import json
import re
from pathlib import Path
from statistics import mean

from core.catalog import CARDS
from core.semantic import CITIES, LANGUAGES, match

DIR = Path(__file__).parent


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def evaluate():
    rows = []
    for i, case in enumerate(json.loads((DIR / "semantic.json").read_bytes()), 1):
        topic = case["topic"]
        for lang in LANGUAGES:
            query = case[lang]
            tokens = words(query)
            overlap = {}
            for k in CITIES:
                card = CARDS[k][topic]
                overlap[k] = len(tokens & words(f"{card[lang]} ({card['place']})"))
            for method, scores in [("words", overlap), ("e5", match(topic, query))]:
                # Без общих слов лексический поиск не выдаёт случайных совпадений.
                keys = sorted((k for k in scores if scores[k] > 0), key=lambda k: (-scores[k], k))
                rank = next((i for i, k in enumerate(keys, 1) if k in case["relevant"]), None)
                rows.append(
                    dict(
                        case=i,
                        lang=lang,
                        topic=topic,
                        method=method,
                        hit=int(bool(rank and rank <= 3)),
                        rr=1 / rank if rank else 0,
                        top3=" ".join(keys[:3]),
                    )
                )
    return rows


if __name__ == "__main__":
    rows = evaluate()
    with (DIR / "results/semantic1431.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for method in ("words", "e5"):
        group = [r for r in rows if r["method"] == method]
        print(
            method,
            "hits",
            sum(r["hit"] for r in group),
            "of",
            len(group),
            "MRR",
            round(mean(r["rr"] for r in group), 3),
        )
        print("Misses", [(r["case"], r["lang"]) for r in group if not r["hit"]])
