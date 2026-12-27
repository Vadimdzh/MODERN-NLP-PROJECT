"""Opt-in live evaluation. Only fixed prompts. The active dialogue is never passed in."""

import json
from pathlib import Path
import httpx
from benchmark import run_case, OUT, suite
from domain import load_catalog
from agent import DeepSeek, Session

PANEL = [
    ("L1", "ru"),
    ("L2", "ru"),
    ("L3", "en"),
    ("L4", "ru"),
    ("L5", "en"),
    ("L6", "ru"),
    ("L7", "en"),
    ("L8", "ru"),
    ("V7", "en"),
    ("D2", "ru"),
    ("S3", "en"),
    ("D5", "ru"),
    ("C5", "ru"),
    ("E5", "en"),
    ("E3", "en"),
    ("S7", "ru"),
]


def live(key, directory, progress, limit, paired=False):
    versions = [("after", Session, DeepSeek)]
    if paired:
        from runs.baseline import agent as old

        versions.insert(0, ("before", old.Session, old.DeepSeek))
    tasks = {case["id"]: case for case in suite() + json.loads((OUT / "check.json").read_bytes())}
    db = load_catalog()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    count = 0

    def track(request):
        nonlocal count
        if count >= limit or request.url.host != "api.deepseek.com":
            raise TimeoutError
        count += 1
        with (directory / "requests.txt").open("a") as f:
            f.write(f"{count}\n")

    with httpx.Client(follow_redirects=False, event_hooks={"request": [track]}) as client:
        for ident, lang in PANEL:
            for version, session, adapter in versions:
                if count >= limit:
                    return count
                api = adapter(key)
                api.client = api.client.with_options(http_client=client, max_retries=0)
                start = count
                row = run_case(db, tasks[ident], lang, api, session)
                row.update(version=version, requests=count - start)
                with (directory / "results.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                progress(ident, version, count)
                if row["failure"] in ("error:key", "error:rate"):
                    return count
    return count


if __name__ == "__main__":
    import os
    import argparse

    parser = argparse.ArgumentParser(
        description="Paid DeepSeek benchmark. Requires DEEPSEEK_API_KEY."
    )
    parser.add_argument("--paid-limit", required=True, type=int, choices=range(1, 61))
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--paired", action="store_true", help="Include the archived local baseline")
    args = parser.parse_args()
    live(os.environ["DEEPSEEK_API_KEY"], args.output, print, args.paid_limit, args.paired)
