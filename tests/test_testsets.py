import json
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
TYPES = {
    "paraphrase", "hinglish", "typo_slang", "keyword",
    "unrelated", "near_miss", "negation", "number_swap",
}
SHOULD_NOT_HIT = {"unrelated", "near_miss", "negation", "number_swap"}
EXPECTED_COUNTS = {
    "dev": {
        "paraphrase": 10, "hinglish": 10, "typo_slang": 5, "keyword": 5,
        "unrelated": 5, "near_miss": 6, "negation": 5, "number_swap": 4,
    },
    "holdout": {
        "paraphrase": 10, "hinglish": 10, "typo_slang": 5, "keyword": 5,
        "unrelated": 5, "near_miss": 6, "negation": 4, "number_swap": 5,
    },
}


def load_jsonl(name: str) -> list[dict]:
    text = (DATA / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_splits() -> dict[str, list[dict]]:
    return {
        "dev": load_jsonl("test_dev.jsonl"),
        "holdout": load_jsonl("test_holdout.jsonl"),
    }


def faq_ids() -> set[str]:
    faqs = json.loads((DATA / "faqs.json").read_text(encoding="utf-8"))
    return {f["id"] for f in faqs}


def numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in re.findall(r"\d[\d,]*", text)}


def test_split_sizes_and_type_counts() -> None:
    for name, items in load_splits().items():
        assert len(items) == 50, name
        assert dict(Counter(i["type"] for i in items)) == EXPECTED_COUNTS[name], name


def test_ids_unique_and_questions_not_leaked_across_splits() -> None:
    splits = load_splits()
    all_items = splits["dev"] + splits["holdout"]
    assert len({i["id"] for i in all_items}) == 100
    dev_q = {i["question"].lower().strip() for i in splits["dev"]}
    hold_q = {i["question"].lower().strip() for i in splits["holdout"]}
    assert not dev_q & hold_q


def test_fields_and_enums() -> None:
    valid_ids = faq_ids() | {"none"}
    for items in load_splits().values():
        for i in items:
            assert i["type"] in TYPES, i["id"]
            assert i["language"] in {"en", "hinglish"}, i["id"]
            assert i["expected_faq_id"] in valid_ids, i["id"]
            assert i["question"].strip(), i["id"]


def test_label_matches_type() -> None:
    for items in load_splits().values():
        for i in items:
            is_none = i["expected_faq_id"] == "none"
            assert is_none == (i["type"] in SHOULD_NOT_HIT), i["id"]


def test_warm_with_only_on_number_swap_and_really_swaps_a_number() -> None:
    for items in load_splits().values():
        for i in items:
            if i["type"] != "number_swap":
                assert "warm_with" not in i, i["id"]
                continue
            warm = i["warm_with"]
            assert warm["question"].strip() and warm["answer"].strip(), i["id"]
            assert numbers(warm["question"]) != numbers(i["question"]), i["id"]


def test_every_faq_has_at_least_one_should_hit() -> None:
    splits = load_splits()
    covered = {i["expected_faq_id"] for items in splits.values() for i in items}
    assert faq_ids() <= covered
