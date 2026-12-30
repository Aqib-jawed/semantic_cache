import threading
import time
import zlib
from typing import Any

import numpy as np
import pytest

from semcache.embedder import (
    MODEL_SPECS,
    ModelSpec,
    SentenceTransformerEmbedder,
    create_embedder,
    l2_normalise,
)

E5_LIKE = ModelSpec("stub-e5", query_prefix="query: ", passage_prefix="passage: ")
PLAIN = ModelSpec("stub-plain")


class StubModel:
    """Deterministic, unnormalised float64 vectors seeded by the text."""

    def __init__(self, dim: int = 8, *, delay: float = 0.0) -> None:
        self.dim = dim
        self.delay = delay
        self.calls: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []
        self.active = 0
        self.max_active = 0

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            self.calls.append(list(sentences))
            self.kwargs.append(kwargs)
            rows = [
                np.random.default_rng(zlib.crc32(s.encode())).normal(size=self.dim) * 3.0
                for s in sentences
            ]
            return np.stack(rows)
        finally:
            self.active -= 1


def make(
    spec: ModelSpec = PLAIN, model: StubModel | None = None
) -> tuple[SentenceTransformerEmbedder, StubModel]:
    stub = model or StubModel()
    return SentenceTransformerEmbedder(spec, model=stub), stub


# --------------------------------------------------------------------------- #
# l2_normalise
# --------------------------------------------------------------------------- #


def test_l2_normalise_gives_unit_float32_rows() -> None:
    out = l2_normalise(np.array([[3.0, 4.0], [1.0, 1.0]], dtype=np.float64))
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert np.allclose(out[0], [0.6, 0.8])


def test_l2_normalise_keeps_zero_rows_zero_without_nan() -> None:
    out = l2_normalise(np.array([[0.0, 0.0], [0.0, 2.0]]))
    assert not np.isnan(out).any()
    assert np.array_equal(out[0], [0.0, 0.0])
    assert np.allclose(out[1], [0.0, 1.0])


# --------------------------------------------------------------------------- #
# SentenceTransformerEmbedder
# --------------------------------------------------------------------------- #


def test_encode_returns_unit_norm_float32_with_expected_shape() -> None:
    emb, _ = make()
    out = emb.encode(["refund kab milega?", "cancel my order", "hello"])
    assert out.shape == (3, 8)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_dim_property_matches_model_output() -> None:
    emb, _ = make(model=StubModel(dim=5))
    assert emb.dim == 5
    assert emb.encode(["x"]).shape == (1, 5)


def test_model_is_warmed_up_once_at_construction_not_per_request() -> None:
    emb, stub = make()
    assert stub.calls == [["warm-up"]]
    emb.encode(["a"])
    emb.encode(["b"])
    assert len(stub.calls) == 3


def test_empty_input_returns_empty_matrix_without_calling_the_model() -> None:
    emb, stub = make()
    out = emb.encode([])
    assert out.shape == (0, 8)
    assert out.dtype == np.float32
    assert len(stub.calls) == 1  # only the warm-up


def test_model_is_asked_for_raw_vectors_so_we_own_the_normalisation() -> None:
    emb, stub = make()
    emb.encode(["a"])
    assert stub.kwargs[-1]["normalize_embeddings"] is False
    assert stub.kwargs[-1]["convert_to_numpy"] is True


def test_e5_style_prefixes_are_applied_per_role() -> None:
    emb, stub = make(E5_LIKE)
    emb.encode(["refund kab milega?"], is_query=True)
    assert stub.calls[-1] == ["query: refund kab milega?"]
    emb.encode(["refund kab milega?"], is_query=False)
    assert stub.calls[-1] == ["passage: refund kab milega?"]


def test_models_without_prefixes_send_text_unchanged() -> None:
    emb, stub = make(PLAIN)
    emb.encode(["a", "b"], is_query=True)
    emb.encode(["a", "b"], is_query=False)
    assert stub.calls[-2:] == [["a", "b"], ["a", "b"]]


def test_same_text_same_vector_and_cosine_one() -> None:
    emb, _ = make()
    a = emb.encode(["refund status"])[0]
    b = emb.encode(["refund status"])[0]
    assert float(a @ b) == pytest.approx(1.0, abs=1e-6)


def test_different_texts_do_not_collapse_to_the_same_vector() -> None:
    emb, _ = make()
    out = emb.encode(["cancel order", "track order"])
    assert float(out[0] @ out[1]) < 0.999


def test_batch_rows_match_single_encodes_in_order() -> None:
    emb, _ = make()
    texts = ["one", "two", "three"]
    batch = emb.encode(texts)
    for i, t in enumerate(texts):
        assert np.allclose(batch[i], emb.encode([t])[0])


def test_concurrent_encodes_never_overlap_inside_the_model() -> None:
    stub = StubModel(delay=0.01)
    emb, _ = make(model=stub)
    threads = [threading.Thread(target=emb.encode, args=([f"q{i}"],)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert stub.max_active == 1


def test_create_embedder_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown embedder"):
        create_embedder("not-a-model")


def test_model_specs_use_the_documented_prefixes() -> None:
    assert MODEL_SPECS["minilm"].query_prefix == ""
    assert MODEL_SPECS["e5-small"].query_prefix == "query: "
    assert MODEL_SPECS["e5-small"].passage_prefix == "passage: "


# --------------------------------------------------------------------------- #
# Real models. Run locally with: pytest -m slow   (downloads weights on first run)
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(MODEL_SPECS))
def test_real_model_ranks_a_paraphrase_above_an_unrelated_question(key: str) -> None:
    pytest.importorskip("sentence_transformers")
    emb = create_embedder(key)
    vecs = emb.encode(
        [
            "When will I get my refund?",
            "How long until my refund arrives?",
            "What is the capital of Australia?",
        ]
    )
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])
