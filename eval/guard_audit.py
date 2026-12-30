"""Show what the guards do to the labelled sets, before any embedding is involved.

Defaults to the dev split. Use --split holdout only for the final report: reading
holdout results while still changing the guards defeats the point of holding it out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semcache.guards import detect_pii, negation_tokens, pair_conflict

DATA = Path(__file__).resolve().parents[1] / "data"


def _load(name: str) -> list[dict]:
    text = (DATA / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    args = parser.parse_args()

    faqs = {f["id"]: f["question"] for f in json.loads((DATA / "faqs.json").read_text("utf-8"))}
    items = _load(f"test_{args.split}.jsonl")
    print(f"== {args.split}: {len(items)} items ==")

    pii = [i["id"] for i in items if detect_pii(i["question"])]
    print(f"\nPII guard fires on {len(pii)} labelled questions (expected 0): {pii}")

    should_hit = [i for i in items if i["expected_faq_id"] != "none"]
    blocked = [
        (i, c)
        for i in should_hit
        if (c := pair_conflict(i["question"], faqs[i["expected_faq_id"]])) is not None
    ]
    print(f"\nShould-hit items the guards would turn into misses: {len(blocked)}/{len(should_hit)}")
    for i, conflict in blocked:
        print(f"  {i['id']} [{conflict}] {i['question']}")

    swaps = [i for i in items if i["type"] == "number_swap"]
    caught = [i for i in swaps if pair_conflict(i["question"], i["warm_with"]["question"])]
    print(f"\nNumber swaps blocked by the numeric guard: {len(caught)}/{len(swaps)}")

    negations = [i for i in items if i["type"] == "negation"]
    print(f"\nNegation probes ({len(negations)}); empty list = only the threshold can stop it:")
    for i in negations:
        print(f"  {i['id']} {list(negation_tokens(i['question']))} {i['question']}")


if __name__ == "__main__":
    main()
