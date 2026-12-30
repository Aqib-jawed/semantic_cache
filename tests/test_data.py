import json
from pathlib import Path

FAQ_PATH = Path(__file__).resolve().parents[1] / "data" / "faqs.json"
REQUIRED_KEYS = {"id", "question", "answer", "category", "volatile", "language"}
CATEGORIES = {
    "refunds", "cancellation", "returns", "shipping",
    "tracking", "payments", "account", "offers",
}


def load_faqs() -> list[dict]:
    return json.loads(FAQ_PATH.read_text(encoding="utf-8"))


def test_has_30_faqs() -> None:
    assert len(load_faqs()) == 30


def test_schema() -> None:
    for faq in load_faqs():
        assert set(faq) == REQUIRED_KEYS, faq["id"]
        assert faq["category"] in CATEGORIES, faq["id"]
        assert isinstance(faq["volatile"], bool), faq["id"]
        assert faq["language"] == "en", faq["id"]
        assert faq["question"].strip() and faq["answer"].strip(), faq["id"]


def test_ids_and_questions_are_unique() -> None:
    faqs = load_faqs()
    ids = [f["id"] for f in faqs]
    questions = [f["question"].lower() for f in faqs]
    assert len(set(ids)) == len(ids)
    assert len(set(questions)) == len(questions)
    assert all(i.startswith("faq_") for i in ids)


def test_mix_of_volatile_and_static() -> None:
    volatile = [f for f in load_faqs() if f["volatile"]]
    assert 0 < len(volatile) < 30
