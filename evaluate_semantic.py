"""Evaluate retrieval only. Each query has a known facet and manually selected reference cards."""

from pathlib import Path
import csv
import json
from statistics import mean
import lifestyle as ls

DIR = Path(__file__).parent / "evaluation"


def evaluate():
    from agent import Session
    from domain import load_catalog

    db = load_catalog()
    if ls.index() is None:
        raise RuntimeError("Run tools/fetch_semantic.py and lifestyle.py before evaluation.")
    rows = []
    for i, case in enumerate(json.loads((DIR / "semantic.json").read_bytes()), 1):
        for lang in ls.LANGS:
            topic = case["topic"]
            query = case[lang]
            hybrid, engine = ls.match(topic, query)
            if engine != "E5":
                raise RuntimeError("E5 missing")
            lexical = {k: len(ls.card_concepts()[k, topic] & ls.concepts(query)) for k in ls.CITIES}
            session = Session()
            session.turn(db, query, lang=lang)
            end_to_end = {}
            if session.status == "search" and topic in (session.current.get("interests") or {}):
                end_to_end = {k: len(db) - j for j, k in enumerate(session.snapshot(db)["ordered_ids"])}
            for method, score in (
                ("lexicon", lexical),
                ("hybrid", hybrid),
                ("local_chat", end_to_end),
            ):
                keys = sorted((k for k in score if score[k] > 0), key=lambda k: (-score[k], k))
                position = next((i for i, k in enumerate(keys, 1) if k in case["relevant"]), None)
                rows.append(
                    dict(
                        case=i,
                        lang=lang,
                        topic=topic,
                        method=method,
                        hit=int(bool(position and position <= 3)),
                        rr=1 / position if position else 0,
                        top3=" ".join(keys[:3]),
                    )
                )
    return rows


if __name__ == "__main__":
    rows = evaluate()
    with (DIR / "semantic_results.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for method in ("lexicon", "hybrid", "local_chat"):
        rr = [r for r in rows if r["method"] == method]
        print(
            method,
            "hits",
            sum(r["hit"] for r in rr),
            "of",
            len(rr),
            "MRR",
            round(mean(r["rr"] for r in rr), 3),
        )
        print("Misses", [(r["case"], r["lang"]) for r in rr if not r["hit"]])
