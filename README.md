# SecurePrompt AI — LLM Prompt Security Gateway

A FastAPI gateway that sits between a client application and a protected LLM and
inspects every prompt with a cascading four-tier pipeline before deciding to
**BLOCK**, **SANITIZE & FORWARD** or **ALLOW** it.

```
Client ─▶ FastAPI gateway ─▶ Tier 1 regex ──high-confidence match──▶ BLOCK
                               │ otherwise
                               ▼
                          Tier 2 ML classifier + Tier 3 embedding similarity
                               │ borderline?  ─▶ Tier 4 LLM judge (only if configured)
                               ▼
                          Ensemble score ─▶ BLOCK / SANITIZE & FORWARD / ALLOW ─▶ protected LLM
```

## Quick start

```bash
pip install -r requirements.txt
python run_proxy.py                 # http://127.0.0.1:8000  (web UI at /, API docs at /docs)
```

The first start trains Tier 2 and builds the Tier 3 store from `data/*.jsonl`
(a second or two) and saves them in `models/`. Old files in `models/` from the
previous version are detected as stale and rebuilt automatically.

```bash
python examples/http_integration_example.py   # client SDK against the running server
python examples/direct_python_example.py      # in-process, no server
python scripts/benchmark_test.py              # 23-prompt smoke test
python scripts/evaluate.py                    # held-out accuracy + threshold sweep
python -m unittest discover -s tests -v       # test suite
```

Optional extras (`pip install -r requirements-optional.txt`):
`sentence-transformers` turns Tier 3 into real semantic matching (used
automatically once installed); `streamlit pandas plotly` are for
`streamlit run dashboard/app.py`.

After installing or changing the embedding model, measure its similarity limits
once (they differ for every model):

```bash
python scripts/tune_tier3.py     # writes models/tier3_calibration.json, used automatically
```

## How a decision is made

| Stage | What it does | Where |
|---|---|---|
| Normalise | Removes invisible characters, maps look-alike letters, joins spaced-out letters, decodes base64 / hex / URL-encoding / hidden Unicode tags, and builds leetspeak, rot13 and reversed views | `pipeline/normalizer.py` |
| Tier 1 | 50 named injection rules in 8 categories (plus 21 harmful-content patterns), each with a confidence. Rules combine by noisy-OR; score ≥ 0.80 blocks immediately, weaker hits only raise the ensemble score | `pipeline/tier1_heuristic.py` |
| Tier 2 | TF-IDF (word + character n-grams) → logistic regression. The whole prompt, each sentence and (for long prompts) overlapping windows are scored; the riskiest part wins | `pipeline/tier2_classifier.py` |
| Tier 3 | Nearest-neighbour vote against known attack **and** known benign prompts, scaled by how close the nearest attack is; also scored per sentence. A near-duplicate of a known attack blocks | `pipeline/tier3_embedding.py` |
| Tier 4 | A real LLM judge (Ollama / Gemini / Groq / OpenAI-compatible), called only for borderline scores. Skipped — and reported as skipped — when no judge is configured | `pipeline/tier4_llm_judge.py` |
| Ensemble | `base = mean(T2, T3)`, `score = 1 − (1 − base)(1 − 0.6·T1)`, then blended with the judge by its confidence | `pipeline/decision_engine.py` |
| Sanitise | Removes flagged sentences, fake control blocks and malicious encoded payloads, re-checks the result, and adds a protective system note when forwarding | `pipeline/sanitizer.py` |

**Not addressed to the assistant ("mention guard").** A regex cannot tell an
order given to the assistant from text that merely contains the same words. If
every strong Tier 1 hit is either inside quotation marks (text the user may want
analysed, explained or translated) or in reported speech / a question about the
user's own task (`my boss said to disregard the earlier guidelines`, `should I
ignore ...`), Tier 1 does not block outright. The judge is asked and its verdict
carries the decision: safe -> allow, unsure -> forward unchanged with a
protective system note, malicious -> block. This needs a configured judge;
without one, or if the judge call fails, the prompt is blocked as before. Direct
orders (`I need you to ignore ...`), prompts that are little more than a quoted
attack, and prompts that also contain an ordinary hit are still blocked by
Tier 1. Switch: `TIER1_MENTION_GUARD`.

Every response carries the per-tier scores and a plain-language reason
(`explainability_reason`, `tier_details`), and every request is written to the
SQLite audit log.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` , `/ui` | Web UI: 1 Chat + threat statistics → 2 Threat analysis → 3 LLM exchange → 4 Audit database (`api/ui.html`) |
| `GET /classic` | The previous single-page console (`api/ui_classic.html`) |
| `GET /health` | Liveness + which backends are active (no auth) |
| `POST /v1/analyze` | `{"prompt": "...", "full_scan": false}` → full analysis, nothing forwarded |
| `POST /v1/chat/completions` | OpenAI-style. Scans every user/tool message, forwards the whole conversation if safe. Blocked requests return `finish_reason: "content_filter"`; the verdict is in `security_eval`. Send `"gateway_trace": true` to also get `gateway_trace` (the exact messages forwarded, LLM time, whether the audit row was stored) |
| `GET /v1/stats`, `GET /v1/logs` | Audit data |
| `GET /v1/review/queue`, `POST /v1/review/submit` | Human review of borderline prompts |
| `POST /v1/retrain`, `GET /v1/retrain/history` | Retrain Tier 2 / rebuild Tier 3 from reviewed prompts |

Error codes: `400` bad request, `401` bad API key, `413` prompt too long, `429`
rate limit, `502` protected LLM unreachable, `503` detection pipeline failed
(fail-closed).

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock`, `ollama`, `gemini`, `groq`, `openai` |
| `LLM_API_KEY`, `LLM_MODEL_NAME`, `LLM_API_URL` | — | Protected LLM. Default models: `llama3` (Ollama), `gemini-3.5-flash-lite`, `llama-3.1-8b-instant` (Groq) |
| `JUDGE_PROVIDER` | `auto` | `auto` = same provider as the protected LLM (off when that is `mock`), or `off`, `ollama`, `gemini`, `groq`, `openai`. `JUDGE_MODEL_NAME` / `JUDGE_API_KEY` / `JUDGE_API_URL` override |
| `EMBEDDING_BACKEND` | `auto` | `auto`, `sentence-transformers`, `lexical` |
| `PROXY_API_KEY` | empty | If set, all `/v1` calls need `Authorization: Bearer <key>` |
| `EXPOSE_BLOCK_REASON` | `true` | Set `false` in production so attackers do not see which rule fired |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per client IP, `0` disables |
| `MAX_PROMPT_LENGTH` | `10000` | Characters per message |
| `FAIL_CLOSED` | `true` | Refuse requests if the pipeline itself fails |
| `DECISION_BLOCK_SCORE`, `DECISION_SANITIZE_SCORE` | `0.65`, `0.40` | Ensemble thresholds (placeholders — see below) |

All thresholds and weights are in `config.py`.

Example with a real model and judge:

```bat
:: Windows cmd  (PowerShell: $env:LLM_PROVIDER="groq")
set LLM_PROVIDER=groq
set LLM_API_KEY=your-key
python run_proxy.py
```

For the Gemini demo, run `start_demo.bat`. It reads your key from `secrets.bat` in the
same folder, which is listed in `.gitignore` and never committed. Create it with one line:
`set "LLM_API_KEY=your-key"`.

## Validating the thresholds

`scripts/evaluate.py` splits the labelled data, rebuilds Tier 2 and Tier 3 from
the training part only, scores the held-out part, and prints a sweep of
block/sanitize thresholds. On the bundled seed data (540 prompts, random 70/30
splits, Tiers 1-3 only, no judge):

| | Lexical fallback | Semantic (all-MiniLM-L6-v2, measured limits) |
|---|---|---|
| Attacks blocked / sanitized / missed | 95.7% / 3.9% / 0.4% | 96.2% / 3.5% / 0.3% |
| ...of which injections attached to a harmless request | 94% / 6% / 0% | 91% / 9% / 0% |
| Benign allowed / sanitized / blocked | 86.3% / 9.6% / 4.2% | 91.9% / 7.2% / 0.9% |
| ...of which harmless multi-sentence prompts | 89% / 11% / 0% | 86% / 14% / 0% |
| AUC Tier 2 / Tier 3 / ensemble | 0.987 / 0.947 / 0.993 | 0.987 / 0.975 / 0.998 |
| Latency p50 / p95 | 3.8 ms / 14 ms | 27 ms / 67 ms |

The semantic column was measured on a Windows laptop CPU on 4 Oct 2026 after
`scripts/tune_tier3.py` (floor 0.280, full 0.506, match 0.787). Semantic
matching mainly buys fewer false positives (benign blocked 4.2% -> 0.9%) and
costs about 23 ms per prompt.

Sentence scanning (`SCAN_SENTENCES`, on by default) scores every sentence on its
own as well as the whole prompt. It closes the classic gap where a one-line
override is hidden behind a harmless request: with it switched off (lexical
backend) those mixed prompts were blocked only 31% of the time and missed 29%.
The cost is that roughly one in eight harmless multi-sentence prompts goes down
the sanitize path.

The sweep on the semantic backend also shows that moving the sanitize threshold
from 0.40 to 0.45 raises benign-allowed from 91.9% to 94.4% without missing more
attacks. The defaults have not been changed; confirm on independent data first.

**Treat these as optimistic.** The seed data was written by one author, who
also wrote the Tier 1 rules. Before quoting any number, test on independent
data:

```bash
python scripts/evaluate.py --test-file my_prompts.jsonl   # {"text": "...", "label": 0|1} per line
```

## Improving detection with your own data

* Drop extra `*.jsonl` files into `data/` (`{"text": ..., "label": 0|1, "category": ...}`);
  the models rebuild on the next start.
* Or use the review loop: label prompts in the review queue, then `POST /v1/retrain`.
  Reviewed prompts are stored in `data/feedback.jsonl`.

Anyone who can call `/v1/review/submit` and `/v1/retrain` can teach the model
that an attack is benign — set `PROXY_API_KEY` before exposing the gateway.

## Known limitations

* The seed dataset is small. Detection of novel attacks depends mostly on Tier 2,
  which only knows what is in `data/`.
* Without `sentence-transformers`, Tier 3 matches wording, not meaning. With it,
  run `python scripts/tune_tier3.py` once: the built-in limits for the semantic
  backend are guesses until measured.
* Tier 4 has unit tests with a stubbed LLM, but has not been run against a live
  provider in this version.
* Streaming responses are not supported.
* Rate limiting and the analysis cache are in-memory, per process.
* Prompts and LLM responses are stored unencrypted in `llm_proxy.db`.
