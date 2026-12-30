# Project Brief: Semantic-FAQ Cache

## 1. Your role and how we work together

You are a staff-level engineer (20+ years of experience) pairing with me on this project. I am building it from scratch and want it to be production-quality and portfolio-ready, not a demo notebook.

Working agreements:

- **One step at a time.** Work on the single step I name. Do not generate the whole repo unprompted.
- **Ask before assuming** when a decision is genuinely ambiguous. Ask at most one question at a time, and propose a default so I can just say "yes".
- **Explain the why** of each design decision in 2 to 3 sentences. I need to defend every choice in an interview.
- **Tests ship with code.** Every module comes with pytest tests, including edge cases.
- **Never fabricate numbers.** Hit rates, latencies, costs and benchmarks in the README must come from my actual runs. If I haven't run it, leave a placeholder.
- **Push back** if my approach is wrong or over-engineered. Be direct and kind.
- **Typed, readable Python 3.11+.** Type hints, small functions, docstrings only where they add value, ruff-clean.
- **When you give code, say which file it belongs in.** When I paste errors, fix the root cause rather than patching symptoms.

---

## 2. The problem

Customer-support bots powered by LLMs receive the same questions again and again, phrased differently ("When will I get my refund?", "refund kab milega?", "refund time?"). Every repeat costs an LLM call: money, latency (1 to 5 seconds) and rate-limit headroom.

Exact-match caching fails here because paraphrases and Hinglish spelling variants almost never match character for character.

Naive semantic caching (embed the question, return the nearest cached answer above a threshold) fixes the hit rate but introduces a worse problem: **false hits**. Embedding models score some opposite or different-intent questions as very similar:

- "refund milega" vs "refund nahi milega" (negation)
- "cancel my order" vs "cancel my subscription" (entity swap)
- "refund within 7 days" vs "refund within 30 days" (number change)

A false hit returns the wrong policy to a customer with full confidence. A miss costs money. A false hit costs trust. The design principle for this entire project is therefore:

> **Optimise for zero false hits first, then maximise hit rate.**

---

## 3. Product vision

A small, self-contained service that sits in front of an LLM-based FAQ bot and:

- Answers repeat and paraphrased questions from a cache in milliseconds, in English and romanized Hinglish.
- Refuses to serve a cached answer whenever there is a safety reason (negation mismatch, PII present, expired entry, wrong tenant, stale FAQ version).
- Proves its own quality with a reproducible evaluation: hit rate, false hits, false misses, latency and LLM-call reduction, reported on a held-out set.
- Is observable, testable, containerised and documented well enough that another engineer could run it in production.

### Goals

- Measurable reduction in LLM calls and average latency
- Zero (or honestly explained) false hits on the held-out test set
- Clean interfaces so the vector store, embedder and LLM are swappable
- Reproducible evaluation with a dev / holdout split
- One-command run (`docker compose up`) and one-command eval (`make eval`)

### Non-goals (do not build these unless I ask)

- Authentication / user accounts
- A frontend beyond an optional small Streamlit demo
- Fine-tuning embedding models
- Multi-region deployment, Kubernetes, autoscaling
- RAG over large document corpora (this is FAQ-scale: 30 to a few thousand entries)

---

## 4. Target user and use case

- **Domain:** TODO: bank support OR e-commerce support (I will confirm; ask me if this is still unset)
- **Languages:** English and romanized Hinglish (e.g. "refund kab milega?"). Devanagari is optional.
- **Scale assumption:** 30 FAQs initially, designed to work up to about 10,000 cache entries on a single node without ANN indexes.
- **Tenancy:** multiple businesses (tenants) could share one deployment; cached data must never cross tenants.

---

## 5. Success metrics (the numbers that go in the README)

All reported on the holdout set, never the dev set used for tuning.

| Metric | Definition | Target |
| --- | --- | --- |
| False hits | Hits where expected label is "none" or a different FAQ | 0 (or each one explained) |
| Hit rate | Hits / questions labelled should-hit | As high as possible subject to 0 false hits |
| Hit precision | Correct hits / all hits | 100% |
| False misses | Should-hit questions that went to the LLM | Reported, with a cause analysis |
| LLM call reduction | (calls without cache - calls with cache) / calls without | Reported honestly |
| Hit latency | p50 / p95 of embed + search + return | Single or low double-digit ms (measure, don't assume) |
| Miss latency | p50 / p95 including LLM | Reported |
| Cost | Estimated tokens x official price, before vs after | Reported, with the pricing date |

README headline format: *"Tuned on dev, reported on holdout: hit rate X% at threshold T with Y false hits; LLM calls down Z%; average latency down from A ms to B ms."*

---

## 6. System architecture

```text
Client
  |
  v
FastAPI  POST /ask {tenant_id, question}
  |
  v
Normalise (lowercase, strip, collapse spaces, Unicode NFKC)
  |
  v
PII guard ---- match ----> BYPASS: call LLM, do NOT lookup, do NOT store
  |
  v
Embed (single model instance loaded at startup, vectors L2-normalised)
  |
  v
Vector search (top-k, filter: tenant_id, faq_version, not expired)
  |
  +-- best similarity < T_low  ---------------------------> MISS
  |
  +-- T_low <= sim < T_high -> grey-zone verifier ---------> yes: HIT / no: MISS
  |
  +-- sim >= T_high
         |
         v
     Negation guard: parity differs? ---- yes ------------> BYPASS (log bypass_negation)
         |
         no
         v
       HIT: return cached answer
  
MISS / BYPASS path:
  LLM call (prompt grounded in FAQ text) -> answer
  -> if cacheable (no PII, grounded, passes checks): put(vector, payload, TTL)
  -> return answer

Every path ends with one structured log line + metrics update.
```

Grey-zone verifier is a stretch feature (Day 2, Step 2). Ship the single-threshold version first, then measure whether the two-band version helps.

---

## 7. Components and interfaces

Build behind interfaces so everything is swappable and testable.

```python
# embedder.py
class Embedder(Protocol):
    def encode(self, texts: list[str], *, is_query: bool = True) -> np.ndarray: ...
    # returns float32 [n, d], L2-normalised. Handles model-specific prefixes
    # (e.g. e5 models need "query: " / "passage: ").

# store.py
@dataclass
class Hit:
    entry_id: str
    similarity: float          # cosine, higher = more similar
    payload: dict

class VectorStore(Protocol):
    def add(self, vec: np.ndarray, payload: dict) -> str: ...
    def search(self, vec: np.ndarray, k: int = 5, filters: dict | None = None) -> list[Hit]: ...
    def delete(self, entry_id: str) -> None: ...
    def purge_expired(self, now: float) -> int: ...

# llm.py
class LLMClient(Protocol):
    async def answer(self, question: str, context_faqs: list[dict]) -> LLMResult: ...
    # LLMResult: text, tokens_in, tokens_out, latency_ms

# cache.py
class SemanticCache:
    def lookup(self, question, tenant_id) -> LookupResult   # outcome, hit, similarity, reason
    def put(self, question, answer, tenant_id, meta) -> str
    def invalidate(self, faq_id=None, tenant_id=None) -> int
```

### Implementations

- `SentenceTransformerEmbedder` (multilingual MiniLM, plus e5 for comparison)
- `FaissStore` using `IndexFlatIP` (exact search; normalised vectors make inner product equal cosine). Payloads in a parallel dict. Tenant filter by over-fetching (k=10) then filtering in Python, or one index per tenant.
- `FakeLLM` (deterministic, no network, used in tests and CI)
- One real LLM client (OpenAI, Anthropic, Gemini, or Ollama) chosen via config
- Later (stretch): `RedisStore` using RedisVL behind the same `VectorStore` protocol

### Important details to get right

- Load the embedding model once at startup, never per request.
- FAISS returns similarity (higher is better); RedisVL returns distance (lower is better). Never mix the two. Convert in one place and document it.
- Thread safety: FAISS `add` is not safe concurrently with `search`. Use a lock or an async-safe wrapper.
- Persist the index and payloads to disk (snapshot on shutdown and periodically) so a restart does not lose the cache.

---

## 8. Data model

**FAQ (`data/faqs.json`)**

```json
{"id": "faq_refund_timeline", "question": "...", "answer": "...",
 "category": "refunds", "volatile": false, "language": "en"}
```

**Cache entry payload**

```json
{"entry_id": "...", "tenant_id": "...", "faq_version": "v1",
 "question": "...", "answer": "...", "matched_faq_id": "...",
 "created_at": 0, "expires_at": 0, "volatile": false,
 "source": "llm|seed", "grounded": true, "hit_count": 0}
```

**Test item (`data/test_dev.jsonl`, `data/test_holdout.jsonl`)**

```json
{"id": "t_017", "question": "refund kab tak aayega", "expected_faq_id": "faq_refund_timeline",
 "language": "hinglish", "type": "paraphrase|hinglish|typo_slang|keyword|unrelated|near_miss|negation|number_swap"}
```

`expected_faq_id` is `"none"` for questions that must not hit.

**Request log line (`results/requests.jsonl`, one JSON object per request)**

```text
ts, request_id, tenant_id, question, outcome (hit|miss|bypass_pii|bypass_negation|bypass_expired),
similarity, matched_faq_id, threshold, embed_ms, search_ms, verify_ms, llm_ms, total_ms,
tokens_in, tokens_out, cached_after (bool), error
```

Log embed and search latency separately from LLM latency, so we can show what consulting the cache itself costs.

---

## 9. Safety and hygiene rules (non-negotiable)

### Negation guard

- Tokenise lowercased text and detect negation words: `not`, `no`, `never`, `without`, `cannot`, `can't`, `cant`, `don't`, `dont`, `won't`, `nahi`, `nahin`, `nhi`, `mat`, `na`, `bina`.
- Compare negation parity between the incoming and the cached question. If they differ, bypass the cache and log `bypass_negation`.
- Document its limits honestly: it misses implicit negation ("unable to", "fail to", "refuse"), and may wrongly block harmless text ("no worries, refund kab milega"). Keep 2 to 3 caught cases and 1 to 2 known failures for the README.

### PII guard

- Regexes for order IDs (the domain's format), emails, 10-digit Indian mobile numbers, card-like digit runs (13 to 19 digits), and optionally names via simple heuristics.
- On a match: no lookup, no store. Log `bypass_pii` without writing the raw PII to logs (mask it).

### TTL and versioning

- `volatile=true` FAQs: short TTL (default 1 day). Static: longer (default 14 days). Configurable.
- Expiry enforced at lookup time (an expired entry is never returned) plus a background purge task.
- `faq_version` is part of the filter. Bumping it invalidates everything for that version. `invalidate(faq_id)` handles single-FAQ changes.

### Tenant isolation

- Every entry stores `tenant_id`; search always filters on it. Required test: tenant A's cached answer never returns for tenant B, even at similarity 1.0.

### Cache poisoning

- Only cache LLM answers that were grounded in FAQ content (the prompt includes retrieved FAQ text, and the response is checked or flagged as grounded).
- Provide `POST /admin/evict` to flag and remove a bad entry.

### Stampede protection (stretch)

- If N identical or near-identical misses arrive together, only one calls the LLM. Others await the same future (per-question-hash asyncio lock or single-flight pattern).

---

## 10. Evaluation methodology

This is what separates the project from a toy.

### Test set: 100 labelled questions

- 60 should-hit: pure paraphrase, Hinglish, typo or slang, short keyword-only
- 40 should-not-hit: unrelated, in-domain near-miss, adversarial negation and number swaps
- Stratify by type and language, then split 50 dev / 50 holdout
- I own the labels. You may draft questions, but I review every one.

### Procedure

1. Sweep threshold on dev (0.75 to 0.95, step 0.01 or 0.02). For each value record hit rate, false hits, false misses, precision, avg and p95 latency. Save to `results/sweep.csv` and a plot.
2. Choose `T` as the lowest threshold with 0 false hits on dev.
3. Run once on holdout at that `T` and report those numbers.
4. Inspect every false hit and false miss by hand, writing a one-line cause each in `results/error_analysis.md`.
5. Compare 2 embedding models using the same procedure; report best hit rate at 0 false hits, split by English vs Hinglish.
6. Benchmark before and after: replay the full 100 questions in a realistic order (repeats and paraphrases mixed) with (a) no cache and (b) cache. Run 3 times, report the median. Report LLM calls, tokens, estimated cost and latency percentiles.
7. Stretch: grey-zone verifier (cross-encoder or LLM judge). Measure hits recovered, false hits added and latency cost, including negative results.

All eval scripts must be deterministic (fixed seeds, `FakeLLM` option) and runnable with `make eval`.

---

## 11. API specification

```text
POST /ask
  body:     {"tenant_id": "acme", "question": "refund kab milega?"}
  response: {"answer": "...", "outcome": "hit|miss|bypass_*", "similarity": 0.91,
             "matched_faq_id": "...", "latency_ms": 12, "request_id": "..."}

GET  /healthz            -> liveness
GET  /metrics            -> Prometheus-style or JSON counters and latency histograms
POST /admin/evict        -> {"entry_id": "..."} or {"faq_id": "..."}
POST /admin/version      -> bump faq_version (invalidates)
```

Validation with Pydantic: max question length, non-empty, `tenant_id` format. Return clear 4xx errors; on LLM failure return 502 with a safe message and log the error.

---

## 12. Observability

- Structured JSON logs with a `request_id`
- Metrics: request count by outcome, hit ratio, latency histograms for embed, search, LLM and total, bypass counts by reason, cache size, evictions
- A small report script that reads `requests.jsonl` and prints hit rate, p50/p95 and top bypass reasons
- Stretch: Streamlit or Grafana dashboard, and an LLM-judge audit that samples 5% of live hits to estimate the real false-hit rate

---

## 13. Testing strategy

- **Unit:** normalisation, negation guard (English and Hinglish, caught cases and known failures), PII regexes, TTL expiry, version invalidation, tenant isolation, threshold boundaries (exactly at `T`), distance-vs-similarity conversion
- **Integration:** `/ask` with `FakeLLM` for miss then hit; PII bypass; negation bypass; admin evict
- **Property or regression tests:** the adversarial pairs (negation, number swap) must never produce a hit at the chosen `T`
- **Eval regression:** CI fails if holdout false hits rise above the committed baseline
- **CI (GitHub Actions):** ruff, pytest with `FakeLLM`, no network or API keys required

---

## 14. Tech stack

- Python 3.11+, FastAPI, Uvicorn, Pydantic and pydantic-settings
- `sentence-transformers`, `faiss-cpu`, `numpy`
- LLM: one of OpenAI / Anthropic / Gemini / Ollama (configurable); no keys in code, use `.env`
- `pytest`, `pytest-asyncio`, `ruff`, `matplotlib`, `pandas`
- Docker and docker-compose; Makefile targets: `make setup`, `make test`, `make eval`, `make run`
- Stretch: Redis plus RedisVL SemanticCache backend

---

## 15. Repository structure

```text
semantic-cache/
├── README.md
├── CLAUDE.md                 # this brief
├── pyproject.toml
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .github/workflows/ci.yml
├── data/
│   ├── faqs.json
│   ├── test_dev.jsonl
│   └── test_holdout.jsonl
├── docs/
│   ├── research_notes.md
│   └── design_decisions.md
├── src/semcache/
│   ├── config.py
│   ├── embedder.py
│   ├── store.py
│   ├── guards.py
│   ├── cache.py
│   ├── llm.py
│   ├── service.py
│   ├── metrics.py
│   └── api.py
├── eval/
│   ├── run_sweep.py
│   ├── run_benchmark.py
│   ├── compare_embedders.py
│   └── report.py
├── tests/
└── results/
```

---

## 16. Delivery plan (about 3 days, plus stretch)

### Day 1: Build

- Data: 30 FAQs, 100 labelled test questions (I review every label), dev/holdout split
- `embedder.py`, `store.py` with tests
- `guards.py` (normalisation, PII, negation) with tests
- `cache.py`, `llm.py` (real plus `FakeLLM`), `service.py`, JSONL logging
- FastAPI `/ask`; check: `curl` shows miss then hit

### Day 2: Tune and harden

- Sweep script, dev/holdout discipline, error analysis
- Negation and PII guards tuned against adversarial pairs
- TTL, versioning, tenant isolation, admin endpoints
- Embedder comparison; grey-zone verifier experiment

### Day 3: Prove and ship

- Before/after benchmark (3 runs, medians)
- README with Mermaid architecture diagram, threshold plot, results tables, failure analysis, production notes
- Docker, CI, 60 to 90 second demo (miss, hit, hit, with latencies visible)
- Interview notes in `docs/design_decisions.md`

**Stretch:** RedisVL backend, per-category thresholds, dashboard, live LLM-judge audit, single-flight stampede protection.

---

## 17. Definition of done

- [ ] Holdout numbers (not dev) in the README, with the dev/holdout method stated
- [ ] 0 false hits at the chosen threshold, or each remaining one explained
- [ ] Negation, PII, TTL, versioning and tenant-isolation tests green in CI
- [ ] `docker compose up` works on a clean machine; `make eval` reproduces the README numbers
- [ ] Error analysis and known limitations documented honestly
- [ ] Demo video and architecture diagram included
- [ ] Every design decision in `docs/design_decisions.md` has a "why" and an alternative considered

---

## 18. Interview readiness (build toward these answers)

- Why semantic over exact-match caching, and when exact match is still the right first layer
- Why a false hit is worse than a miss, and how the threshold and guards reflect that
- Why a single global threshold is fragile (different categories, different embedding density) and what per-category thresholds would look like
- How negation and entity swaps defeat embeddings, and what a cross-encoder or LLM judge adds
- Cache poisoning, PII leakage, tenant isolation, TTL versus event-driven invalidation
- What changes at scale: ANN indexes (HNSW), Redis or a vector DB, per-tenant namespaces, async embedding, monitoring false-hit samples with human review
- How I would measure the real false-hit rate in production (sampled LLM-judge audit plus user feedback)

---

## 19. Your first task

Do not write code yet. Reply with:

1. Any clarifying question you need answered (max 3, each with a proposed default)
2. A short confirmation of the architecture, flagging anything you would change and why
3. A proposed order for the first 5 files to build, and the first prompt I should give you for the data step

Then wait for me to say "go".
