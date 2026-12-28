"""Проверка итогового кода на сохранённых ответах DeepSeek. Сеть не используется."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

from core.catalog import load_catalog
from .paired import Meter, cases, run_one, previous
from .report import pairs

ARCHIVE = Path(__file__).parent / "results/retest-logs.zip"


def observations():
    """Берём весь дополнительный срез целиком, независимо от успеха каждого ответа."""
    with ZipFile(ARCHIVE) as archive:
        rows = map(json.loads, archive.read("final/results.jsonl").splitlines())
        latest = {(r["case"], r["lang"]): r for r in rows}
    tasks = cases()
    for before, after in pairs(ARCHIVE):
        key = after["case"], after["lang"]
        case = tasks[key[0]]
        e = case["expected"]
        selected = e.get("interests") or e.get("unverified") or e.get("ask") == "unsupported"
        if bool(selected) != (key in latest):
            raise ValueError(f"Unexpected follow-up set: {key}")
        yield case, before, after, latest.get(key, after)


def replay(row, case, db, meter, old=None, *, working=False):
    """Транспорт возвращает только записанные вызовы инструментов в исходном порядке."""
    if old is None and not working:
        with previous.before_adaptive(db) as stable:
            return replay(row, case, db, meter, stable)
    answers = iter(row["requests"])
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        answer = next(answers, None)
        if not answer or answer["turn"] != meter.tag[-1]:
            raise RuntimeError("New model decision required")
        tools = [
            {"id": f"recorded-{i}", "type": "function", "function": f}
            for i, f in enumerate(answer["tools"])
        ]
        message = dict(role="assistant", content=None, tool_calls=tools)
        return httpx.Response(
            200,
            json=dict(
                id="recorded",
                object="chat.completion",
                created=1,
                model=answer["model"],
                choices=[dict(index=0, finish_reason="tool_calls", message=message)],
            ),
        )

    hooks = {"request": [meter.before], "response": [meter.after]}
    with httpx.Client(transport=httpx.MockTransport(respond), event_hooks=hooks) as http:
        version = "current" if working else "previous"
        result = run_one(old, db, case, row["lang"], version, "offline", http, meter)
        result["version"] = row["version"]
    if result["failure"] in {"api", "limit"} and not working:
        raise ValueError(f"Missing observation for {row['case']}.{row['lang']}")
    inputs = json.dumps(bodies, ensure_ascii=False, sort_keys=True).encode()
    result["request_hash"] = hashlib.sha256(inputs).hexdigest()
    return result


def verify():
    db = load_catalog()
    with ZipFile(ARCHIVE) as archive:
        hashes = json.loads(archive.read("verification/requests.json"))
    with TemporaryDirectory() as tmp, previous.before_adaptive(db) as old:
        meter = Meter(Path(tmp) / "offline.txt", 300)
        for case, before, primary, row in observations():
            result = replay(row, case, db, meter, old)
            key = row["case"] + "." + row["lang"]
            if result["request_hash"] != hashes[key]:
                raise ValueError(f"Different model input: {key}. Recorded answers do not apply.")
            if row is primary and (
                result["steps"] != row["steps"] or result["calls"] != row["calls"]
            ):
                raise ValueError(f"Changed main trace: {row['case']}.{row['lang']}")
            yield dict(
                pair=before["pair"],
                case=row["case"],
                lang=row["lang"],
                query=case[row["lang"]],
                source="primary" if row is primary else "final",
                source_pair=row["pair"],
                before_ok=before["ok"],
                primary_ok=primary["ok"],
                recorded_ok=row["ok"],
                replay_ok=result["ok"],
                replay_failure=result["failure"],
                available=row["calls"],
                used=result["calls"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    records = list(verify())
    for source in ("primary", "final"):
        part = [r for r in records if r["source"] == source]
        print(source, len(part), "dialogs, replay passed", sum(r["replay_ok"] for r in part))
    for r in records:
        if not r["replay_ok"]:
            print(r["case"], r["lang"], r["replay_failure"])
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
