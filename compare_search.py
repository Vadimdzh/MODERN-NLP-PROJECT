"""Paired retrieval benchmark with given topic. Same candidate pool for all methods."""

import csv, json, math, time
from pathlib import Path
import pandas as pd
import lifestyle as ls
from domain import load_catalog

D = Path(__file__).parent / "evaluation"


def run():
    db = load_catalog()
    cases = json.loads((D / "semantic.json").read_bytes())
    original = len(cases)
    for topic, key, ru, en in csv.reader(
        (D / "extra.tsv").open(encoding="utf8"), delimiter="\t"
    ):
        cases.append(dict(topic=topic, relevant=[key], ru=ru, en=en))
    tuned = len(cases)
    for topic, key, ru, en in csv.reader(
        (D / "holdout.tsv").open(encoding="utf8"), delimiter="\t"
    ):
        cases.append(dict(topic=topic, relevant=[key], ru=ru, en=en))
    results = []
    for i, case in enumerate(cases, 1):
        for lang in ls.LANGS:
            query = case[lang]
            relevant = set(case["relevant"])
            assert relevant <= db.keys()
            for method in ("numeric", "cards", "bm25", "articles_e5", "hybrid"):
                if method == "numeric":
                    ids = sorted(db, key=lambda k: db[k]["label"])
                else:
                    scores, mode = ls.match(case["topic"], query, method)
                    assert mode == "E5"
                    ids = sorted(
                        (k for k in scores if scores[k] > 0),
                        key=lambda k: (-scores[k], k),
                    )
                ranks = [j for j, k in enumerate(ids, 1) if k in relevant]
                hits = [j for j in ranks if j <= 5]

                def dcg(pos):
                    return sum(1 / math.log2(1 + j) for j in pos)

                results.append(
                    dict(
                        case=i,
                        group="original"
                        if i <= original
                        else "extra"
                        if i <= tuned
                        else "holdout",
                        lang=lang,
                        query=query,
                        method=method,
                        precision5=len(hits) / 5,
                        recall5=len(hits) / len(relevant),
                        ndcg5=dcg(hits) / dcg(range(1, min(5, len(relevant)) + 1)),
                        mrr=1 / ranks[0] if ranks else 0,
                        top5=" ".join(ids[:5]),
                    )
                )
    data = pd.DataFrame(results)
    data.to_csv(D / "search150.csv", index=False)
    print(
        data.groupby("method")[["precision5", "recall5", "ndcg5", "mrr"]]
        .mean()
        .round(3)
    )
    print(data.groupby(["method", "group"]).recall5.mean().round(3))


if __name__ == "__main__":
    run()
