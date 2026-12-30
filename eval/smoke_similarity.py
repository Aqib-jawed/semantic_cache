"""Smoke test: how do the embedders score the labelled items against the seeded cache?

The cache state is the 30 FAQ questions as seed entries, plus the item's own
`warm_with` entry for number-swap probes. Defaults to the dev split; use
--split holdout only for the final report.

This is a preview to show each model's score band, not the formal threshold sweep.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from semcache.embedder import MODEL_SPECS, Embedder, create_embedder
from semcache.guards import normalise, pair_conflict

DATA = Path(__file__).resolve().parents[1] / "data"
WARM_ID = "warm_with"


@dataclass(frozen=True)
class Probe:
    item: dict[str, Any]
    top_id: str
    top_question: str
    similarity: float
    blocked: str | None  # guard conflict against the top candidate, if any

    @property
    def correct(self) -> bool:
        return self.item["expected_faq_id"] == self.top_id


def analyse(
    embedder: Embedder, faqs: dict[str, str], items: list[dict[str, Any]]
) -> tuple[list[Probe], list[float]]:
    """Top-1 candidate per item, plus the single-query embed latency in ms."""
    ids = list(faqs)
    questions = [faqs[i] for i in ids]
    seeds = embedder.encode([normalise(q) for q in questions])
    probes: list[Probe] = []
    latencies: list[float] = []
    for item in items:
        started = time.perf_counter()
        vec = embedder.encode([normalise(item["question"])])[0]
        latencies.append((time.perf_counter() - started) * 1000)
        cand_ids, cand_questions, matrix = ids, questions, seeds
        if "warm_with" in item:
            warm_q = item["warm_with"]["question"]
            warm_vec = embedder.encode([normalise(warm_q)])
            cand_ids = [*ids, WARM_ID]
            cand_questions = [*questions, warm_q]
            matrix = np.vstack([seeds, warm_vec])
        sims = matrix @ vec
        top = int(np.argmax(sims))
        probes.append(
            Probe(
                item=item,
                top_id=cand_ids[top],
                top_question=cand_questions[top],
                similarity=float(sims[top]),
                blocked=pair_conflict(item["question"], cand_questions[top]),
            )
        )
    return probes, latencies


def _short(text: str, width: int = 62) -> str:
    return text if len(text) <= width else text[: width - 1] + "..."


def print_report(name: str, probes: list[Probe], latencies: list[float], load_s: float) -> None:
    p50, p95 = np.percentile(latencies, [50, 95])
    print(f"\n{'=' * 8} {name} {'=' * 8}")
    print(f"load + warm-up {load_s:.1f}s | single-query embed p50 {p50:.1f} ms, p95 {p95:.1f} ms")

    print("\nTop-1 cosine by item type (min / median / max):")
    by_type: dict[str, list[float]] = {}
    for p in probes:
        by_type.setdefault(p.item["type"], []).append(p.similarity)
    for kind, sims in sorted(by_type.items()):
        mid = statistics.median(sims)
        print(f"  {kind:<12} {min(sims):.3f} / {mid:.3f} / {max(sims):.3f}  (n={len(sims)})")

    print("\nHighest-scoring items that must NOT hit (guard verdict in brackets):")
    risky = sorted((p for p in probes if not p.correct), key=lambda p: -p.similarity)
    for p in risky[:8]:
        verdict = p.blocked or "no guard"
        print(f"  {p.similarity:.3f} [{verdict}] {p.item['id']} {_short(p.item['question'])}")

    print("\nWeakest should-hit items (wrong top-1 marked WRONG):")
    should_hit = [p for p in probes if p.item["expected_faq_id"] != "none"]
    for p in sorted(should_hit, key=lambda p: p.similarity)[:8]:
        flag = "" if p.correct else f" WRONG->{p.top_id}"
        print(f"  {p.similarity:.3f} {p.item['id']} {_short(p.item['question'])}{flag}")

    unblocked_false = [p.similarity for p in probes if not p.correct and p.blocked is None]
    floor = max(unblocked_false, default=None)
    lost = [p for p in should_hit if p.correct and p.blocked is not None]
    candidates = [p for p in should_hit if p.correct and p.blocked is None]
    recovered = [p for p in candidates if floor is None or p.similarity > floor]
    print("\nDev preview (not a result; the formal sweep comes next):")
    print(f"  a zero-false-hit threshold must exceed {'n/a' if floor is None else f'{floor:.3f}'}")
    print(f"  should-hit lost to guards: {len(lost)}/{len(should_hit)}")
    print(f"  should-hit still above that floor: {len(recovered)}/{len(should_hit)}")
    for lang in ("en", "hinglish"):
        total = [p for p in should_hit if p.item["language"] == lang]
        kept = [p for p in recovered if p.item["language"] == lang]
        print(f"    {lang:<9} {len(kept)}/{len(total)}")


def _load(name: str) -> list[dict[str, Any]]:
    text = (DATA / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--embedder", nargs="+", choices=sorted(MODEL_SPECS), default=None)
    args = parser.parse_args()

    faq_rows = json.loads((DATA / "faqs.json").read_text(encoding="utf-8"))
    faqs = {f["id"]: f["question"] for f in faq_rows}
    items = _load(f"test_{args.split}.jsonl")
    if args.split == "holdout":
        print("WARNING: holdout is for the final report only; do not tune against this output.")
    for key in args.embedder or sorted(MODEL_SPECS):
        started = time.perf_counter()
        embedder = create_embedder(key)
        load_s = time.perf_counter() - started
        probes, latencies = analyse(embedder, faqs, items)
        print_report(f"{key} ({args.split}, n={len(items)})", probes, latencies, load_s)


if __name__ == "__main__":
    main()
