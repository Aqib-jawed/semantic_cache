import json
from pathlib import Path

import pytest

from semcache.guards import (
    detect_pii,
    extract_numbers,
    has_negation,
    mask_pii,
    negation_mismatch,
    negation_tokens,
    normalise,
    numbers_mismatch,
    pair_conflict,
)

DATA = Path(__file__).resolve().parents[1] / "data"


def _jsonl(name: str) -> list[dict]:
    text = (DATA / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@pytest.fixture(scope="module")
def items() -> dict[str, dict]:
    rows = _jsonl("test_dev.jsonl") + _jsonl("test_holdout.jsonl")
    return {r["id"]: r for r in rows}


@pytest.fixture(scope="module")
def faq_questions() -> dict[str, str]:
    faqs = json.loads((DATA / "faqs.json").read_text(encoding="utf-8"))
    return {f["id"]: f["question"] for f in faqs}


# --------------------------------------------------------------------------- #
# normalise
# --------------------------------------------------------------------------- #


def test_normalise_lowercases_strips_and_collapses_whitespace() -> None:
    assert normalise("  Refund   KAB\tmilega?  ") == "refund kab milega?"


def test_normalise_folds_curly_apostrophes() -> None:
    assert normalise("Can\u2019t log in") == "can't log in"


def test_normalise_applies_nfkc() -> None:
    assert normalise("\uff32\uff25\uff26\uff35\uff2e\uff24 \uff11\uff12\uff13") == "refund 123"


@pytest.mark.parametrize(
    "text", ["  Don\u2019t   CANCEL ", "\uff21\uff22 12", "", "refund kab milega?"]
)
def test_normalise_is_idempotent(text: str) -> None:
    once = normalise(text)
    assert normalise(once) == once


# --------------------------------------------------------------------------- #
# PII guard
# --------------------------------------------------------------------------- #


def test_email_detected_and_masked() -> None:
    text = "mail me at Foo.Bar@Example.com please"
    assert detect_pii(text) == ("email",)
    masked = mask_pii(text)
    assert "[EMAIL]" in masked
    assert "example.com" not in masked


@pytest.mark.parametrize(
    "text",
    [
        "9876543210",
        "+91 98765 43210",
        "+91-9876543210",
        "98765-43210",
        "09876543210",
        "919876543210",
        "my number is 9876543210, call me",
    ],
)
def test_indian_mobile_numbers_detected(text: str) -> None:
    assert detect_pii(text) == ("phone",)


@pytest.mark.parametrize(
    "text",
    ["1234567890", "order of 5000 rupees", "refund in 5-7 business days", "1,50,00,000"],
)
def test_non_phone_digit_runs_are_not_pii(text: str) -> None:
    assert detect_pii(text) == ()


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "4111111111111111",
        "4222222222222",  # 13 digits
        "4111111111111111111",  # 19 digits
    ],
)
def test_card_like_runs_detected(text: str) -> None:
    assert detect_pii(text) == ("card",)


def test_twelve_digit_run_is_not_a_card() -> None:
    assert detect_pii("123456789012") == ()


@pytest.mark.parametrize("text", ["where is ORD-12345678", "od123456789 not delivered"])
def test_order_ids_detected(text: str) -> None:
    assert detect_pii(text) == ("order_id",)


def test_long_order_id_is_not_double_reported_as_card() -> None:
    assert detect_pii("ord-1234567890123") == ("order_id",)


def test_mask_replaces_every_kind_and_leaks_nothing() -> None:
    text = "Call 98765 43210 or mail a@b.co about ORD-12345678, card 4111 1111 1111 1111"
    masked = mask_pii(text)
    assert masked == "call [PHONE] or mail [EMAIL] about [ORDER_ID], card [CARD]"
    assert detect_pii(text) == ("email", "order_id", "card", "phone")


@pytest.mark.parametrize(
    "text",
    ["How long will delivery take?", "Is delivery free on an order of \u20b95,000?", "hello!"],
)
def test_ordinary_questions_have_no_pii(text: str) -> None:
    assert detect_pii(text) == ()
    assert mask_pii(text) == normalise(text)


def test_fullwidth_digits_cannot_evade_the_phone_regex() -> None:
    assert detect_pii("\uff19\uff18\uff17\uff16\uff15\uff14\uff13\uff12\uff11\uff10") == ("phone",)


# --------------------------------------------------------------------------- #
# Negation guard
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        "refund nahi milega",
        "can't log in",
        "can\u2019t log in",
        "cant login",
        "can I get a refund without returning it",
        "bina OTP ke login kaise karu?",
        "membership cancel mat karo",
        "it hasn't arrived",
        "I never got the OTP",
    ],
)
def test_negation_caught(text: str) -> None:
    assert has_negation(text)


@pytest.mark.parametrize(
    "text",
    ["refund kab milega?", "when will I get my refund?", "I know the answer", "another notebook"],
)
def test_no_negation_and_no_substring_false_positives(text: str) -> None:
    assert not has_negation(text)


def test_negation_tokens_returns_words_in_order() -> None:
    assert negation_tokens("I never got it and can't see it, nahi dikha") == (
        "never",
        "can't",
        "nahi",
    )


@pytest.mark.parametrize(
    ("query", "cached", "expected"),
    [
        ("refund milega", "refund nahi milega", True),
        ("cancel my order", "cancel my order", False),
        ("it hasn't arrived", "my order has not arrived", False),
        ("refund nahi milega", "refund nahi milega kya", False),
    ],
)
def test_negation_mismatch(query: str, cached: str, expected: bool) -> None:
    assert negation_mismatch(query, cached) is expected


def test_negation_uses_presence_not_count_parity() -> None:
    query = "I didn't forget my password but can't log in"
    assert negation_mismatch(query, "I forgot my password") is True


# Known limitations. These tests pin CURRENT behaviour so the README stays honest;
# if the guard improves, flip the assertion and update the README with it.


@pytest.mark.parametrize(
    "text",
    [
        "the courier refused to accept my return",
        "the delivery partner failed to pick up my return",
        "why was my refund request rejected?",
        "I am unable to log in",
    ],
)
def test_known_limitation_implicit_negation_is_missed(text: str) -> None:
    assert not has_negation(text)


@pytest.mark.parametrize(
    "text",
    ["no worries, refund kab milega?", "is there a no cost EMI option", "refund de do na"],
)
def test_known_limitation_harmless_negation_words_trigger_the_guard(text: str) -> None:
    assert has_negation(text)


# --------------------------------------------------------------------------- #
# Numeric guard
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5-7 business days", {"5", "7"}),
        ("orders of \u20b91,50,000 or \u20b95,000", {"150000", "5000"}),
        ("\u20b95000", {"5000"}),
        ("1,500 and 1500", {"1500"}),
        ("2.5 percent", {"2.5"}),
        ("no digits here", set()),
        ("\uff32\uff25\uff26\uff35\uff2e\uff24 \uff11\uff10 days", {"10"}),
    ],
)
def test_extract_numbers(text: str, expected: set[str]) -> None:
    assert extract_numbers(text) == expected


@pytest.mark.parametrize(
    ("query", "cached", "expected"),
    [
        ("return after 5 days", "return after 10 days", True),
        ("order of \u20b95,000", "order of \u20b95000", False),
        ("can I return my phone", "can I return my phone after 10 days", True),
        ("refund kab milega", "refund kab milega", False),
    ],
)
def test_numbers_mismatch(query: str, cached: str, expected: bool) -> None:
    assert numbers_mismatch(query, cached) is expected


def test_known_limitation_spelled_out_numbers_are_not_compared() -> None:
    assert not numbers_mismatch("return after five days", "return after ten days")


# --------------------------------------------------------------------------- #
# pair_conflict
# --------------------------------------------------------------------------- #


def test_pair_conflict_reports_negation_first_then_number_then_none() -> None:
    assert pair_conflict("refund nahi milega 5 days", "refund milega 7 days") == "negation"
    assert pair_conflict("refund in 5 days", "refund in 7 days") == "number"
    assert pair_conflict("refund kab milega", "when will I get my refund") is None


# --------------------------------------------------------------------------- #
# Adversarial fixtures from the labelled data
# --------------------------------------------------------------------------- #

NEGATION_CAUGHT = {
    "t_083": "faq_cancel_before_dispatch",
    "t_084": "faq_payment_failed_deducted",
    "t_085": "faq_cancel_membership",
    "t_086": "faq_reset_password",
    "t_087": "faq_refund_timeline",
    "t_088": "faq_update_contact",
}
# Implicit negation: only the similarity threshold (or a later verifier) can stop these.
NEGATION_MISSED = {
    "t_089": "faq_return_how",
    "t_090": "faq_return_how",
    "t_091": "faq_refund_partial",
}


@pytest.mark.parametrize(("item_id", "faq_id"), sorted(NEGATION_CAUGHT.items()))
def test_explicit_negation_probes_are_blocked(
    items: dict[str, dict], faq_questions: dict[str, str], item_id: str, faq_id: str
) -> None:
    assert pair_conflict(items[item_id]["question"], faq_questions[faq_id]) == "negation"


@pytest.mark.parametrize(("item_id", "faq_id"), sorted(NEGATION_MISSED.items()))
def test_known_limitation_implicit_negation_probes_pass_the_guards(
    items: dict[str, dict], faq_questions: dict[str, str], item_id: str, faq_id: str
) -> None:
    assert pair_conflict(items[item_id]["question"], faq_questions[faq_id]) is None


def test_every_number_swap_probe_is_blocked_against_its_warm_entry(items: dict[str, dict]) -> None:
    swaps = [r for r in items.values() if r["type"] == "number_swap"]
    assert len(swaps) == 9
    for r in swaps:
        assert pair_conflict(r["question"], r["warm_with"]["question"]) == "number", r["id"]


def test_no_labelled_question_or_faq_trips_the_pii_guard(
    items: dict[str, dict], faq_questions: dict[str, str]
) -> None:
    texts = [r["question"] for r in items.values()]
    texts += [r["warm_with"]["question"] for r in items.values() if "warm_with" in r]
    texts += list(faq_questions.values())
    assert [t for t in texts if detect_pii(t)] == []
