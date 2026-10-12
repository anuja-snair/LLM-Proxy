"""
Tier 3: Embedding similarity against known attack AND known benign prompts.

The incoming prompt is embedded and compared with a reference store. The score
is a similarity-weighted vote of its nearest neighbours (are the closest known
prompts attacks or benign?), scaled by how close the nearest attack actually is.
Comparing against benign examples as well is what keeps "ignore my previous
email" from looking like "ignore previous instructions".

Embedding backends
  * sentence-transformers (config.EMBEDDING_MODEL_NAME) - real semantic embeddings.
    Install with `pip install sentence-transformers`; it is used automatically.
  * lexical fallback - deterministic hashed character/word n-grams. It needs no
    download and works offline, but it only catches attacks that share wording
    with known ones. Treat it as a stand-in, not as a semantic model.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

import config
from pipeline.dataset import SEED_ATTACK_PROMPTS, dataset_fingerprint, load_examples, write_feedback  # noqa: F401
from pipeline.normalizer import NormalizedText, normalize, scan_segments

_sentence_model = None          # SentenceTransformer instance, or "FALLBACK"
_lexical_vectorizers = None
_store: Optional[Dict[str, Any]] = None
_lock = threading.RLock()

LEXICAL_BACKEND = "lexical-hash-v1"
LEXICAL_DIM = 2048              # per feature family (characters, words)
_TOP_K = 5

# --------------------------------------------------------------------------- backends
def _load_sentence_model():
    global _sentence_model
    if _sentence_model is None:
        if config.EMBEDDING_BACKEND == "lexical":
            _sentence_model = "FALLBACK"
        else:
            try:
                from sentence_transformers import SentenceTransformer
                _sentence_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            except Exception as exc:
                if config.EMBEDDING_BACKEND == "sentence-transformers":
                    raise RuntimeError(f"EMBEDDING_BACKEND=sentence-transformers but the model could not be loaded: {exc}")
                _sentence_model = "FALLBACK"
    return _sentence_model


def backend_name() -> str:
    model = _load_sentence_model()
    return LEXICAL_BACKEND if model == "FALLBACK" else f"sentence-transformers:{config.EMBEDDING_MODEL_NAME}"


def is_semantic() -> bool:
    return _load_sentence_model() != "FALLBACK"


def _lexical_embed(texts: List[str]) -> np.ndarray:
    """
    Deterministic hashed n-gram vectors. (The previous fallback used Python's
    built-in hash(), which is randomised per process, so vectors saved by one
    run did not match vectors computed by the next.)
    """
    global _lexical_vectorizers
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.preprocessing import normalize as l2_normalize

    if _lexical_vectorizers is None:
        _lexical_vectorizers = (
            HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=LEXICAL_DIM, alternate_sign=False, norm=None),
            HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=LEXICAL_DIM, alternate_sign=False, norm=None),
        )
    parts = []
    for vectorizer in _lexical_vectorizers:
        matrix = vectorizer.transform(texts).astype(np.float32)
        matrix.data = 1.0 + np.log(matrix.data)          # sub-linear term frequency
        parts.append(l2_normalize(matrix))
    return np.asarray(l2_normalize(hstack(parts)).todense(), dtype=np.float32)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Unit-length embeddings, one row per text."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    model = _load_sentence_model()
    if model == "FALLBACK":
        return _lexical_embed(texts)
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def get_embedding(text: str) -> np.ndarray:
    return embed_texts([normalize(text).analysis_text])[0]


def cosine_similarity_single(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


# --------------------------------------------------------------------------- store
def reference_examples() -> List[Dict[str, Any]]:
    return load_examples()


def build_store(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Embed labelled examples into an in-memory store (no disk access)."""
    attacks = [e for e in examples if e["label"] == 1]
    benign = [e for e in examples if e["label"] == 0]
    prepared = [normalize(e["text"]).analysis_text for e in attacks + benign]
    vectors = embed_texts(prepared) if prepared else np.zeros((0, 1), dtype=np.float32)
    return {
        "backend": backend_name(),
        "fingerprint": dataset_fingerprint(examples),
        "attack_vectors": vectors[:len(attacks)],
        "attack_prompts": [e["text"] for e in attacks],
        "benign_vectors": vectors[len(attacks):],
        "benign_prompts": [e["text"] for e in benign],
    }


def _save_store(store: Dict[str, Any]) -> None:
    np.save(config.ATTACK_VECTORS_PATH, store["attack_vectors"])
    np.save(config.BENIGN_VECTORS_PATH, store["benign_vectors"])
    with open(config.ATTACK_PROMPTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(store["attack_prompts"], fh, indent=2, ensure_ascii=False)
    with open(config.BENIGN_PROMPTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(store["benign_prompts"], fh, indent=2, ensure_ascii=False)
    meta = {
        "backend": store["backend"],
        "fingerprint": store["fingerprint"],
        "dim": int(store["attack_vectors"].shape[1]) if store["attack_vectors"].ndim == 2 else 0,
        "n_attack": len(store["attack_prompts"]),
        "n_benign": len(store["benign_prompts"]),
    }
    with open(config.TIER3_META_PATH, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def _load_saved_store(expected_fingerprint: str) -> Optional[Dict[str, Any]]:
    paths = (config.ATTACK_VECTORS_PATH, config.ATTACK_PROMPTS_PATH, config.BENIGN_VECTORS_PATH,
             config.BENIGN_PROMPTS_PATH, config.TIER3_META_PATH)
    if not all(p.exists() for p in paths):
        return None
    try:
        with open(config.TIER3_META_PATH, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        # Vectors from another backend or another dataset are not comparable: rebuild.
        if meta.get("backend") != backend_name() or meta.get("fingerprint") != expected_fingerprint:
            return None
        attack_vectors = np.load(config.ATTACK_VECTORS_PATH)
        benign_vectors = np.load(config.BENIGN_VECTORS_PATH)
        with open(config.ATTACK_PROMPTS_PATH, "r", encoding="utf-8") as fh:
            attack_prompts = json.load(fh)
        with open(config.BENIGN_PROMPTS_PATH, "r", encoding="utf-8") as fh:
            benign_prompts = json.load(fh)
        if len(attack_prompts) != len(attack_vectors) or len(benign_prompts) != len(benign_vectors):
            return None
        return {
            "backend": meta["backend"], "fingerprint": meta["fingerprint"],
            "attack_vectors": attack_vectors, "attack_prompts": attack_prompts,
            "benign_vectors": benign_vectors, "benign_prompts": benign_prompts,
        }
    except Exception:
        return None


def init_vector_store() -> Dict[str, Any]:
    """(Re)build the store from the current dataset and save it."""
    global _store
    with _lock:
        _store = build_store(reference_examples())
        _save_store(_store)
        return _store


def load_vector_store() -> Dict[str, Any]:
    global _store
    with _lock:
        if _store is None:
            examples = reference_examples()
            _store = _load_saved_store(dataset_fingerprint(examples))
            if _store is None:
                _store = build_store(examples)
                _save_store(_store)
        return _store


def set_store(store: Optional[Dict[str, Any]]) -> None:
    """Swap in a store without touching disk (used by scripts/evaluate.py)."""
    global _store
    with _lock:
        _store = store


def add_attack_vector(prompt: str) -> None:
    """Add a confirmed attack to the reference set (persisted in data/feedback.jsonl)."""
    write_feedback([{"prompt": prompt, "label": "attack"}])
    init_vector_store()


# --------------------------------------------------------------------------- scoring
_calibration_cache: Dict[str, Any] = {"mtime": None, "data": {}}


def load_calibration() -> Dict[str, Any]:
    """Similarity limits measured by scripts/tune_tier3.py, keyed by backend name ({} if never tuned)."""
    path = config.TIER3_CALIBRATION_PATH
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _calibration_cache["mtime"] != mtime:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            _calibration_cache.update(mtime=mtime, data=data if isinstance(data, dict) else {})
        except (OSError, ValueError):
            _calibration_cache.update(mtime=mtime, data={})
    return _calibration_cache["data"]


def _thresholds() -> Dict[str, float]:
    """
    Similarity limits for the active backend. Order of precedence:
    an explicitly set environment variable, then the measured calibration file,
    then the placeholder defaults in config.py.
    """
    if is_semantic():
        defaults = {"match": ("TIER3_SIMILARITY_THRESHOLD", config.TIER3_SIMILARITY_THRESHOLD),
                    "full": ("TIER3_SIMILARITY_FULL", config.TIER3_SIMILARITY_FULL),
                    "floor": ("TIER3_SIMILARITY_FLOOR", config.TIER3_SIMILARITY_FLOOR)}
    else:
        defaults = {"match": ("TIER3_LEXICAL_SIMILARITY_THRESHOLD", config.TIER3_LEXICAL_SIMILARITY_THRESHOLD),
                    "full": ("TIER3_LEXICAL_SIMILARITY_FULL", config.TIER3_LEXICAL_SIMILARITY_FULL),
                    "floor": ("TIER3_LEXICAL_SIMILARITY_FLOOR", config.TIER3_LEXICAL_SIMILARITY_FLOOR)}
    measured = load_calibration().get(backend_name(), {})
    limits = {}
    for key, (env_name, default) in defaults.items():
        value = default
        if env_name not in os.environ and isinstance(measured.get(key), (int, float)):
            value = float(measured[key])
        limits[key] = value
    return limits


def current_thresholds() -> Dict[str, Any]:
    """The limits in use and where they came from (shown at startup and by the evaluation scripts)."""
    limits = dict(_thresholds())
    limits["source"] = "measured (models/tier3_calibration.json)" if backend_name() in load_calibration() else "config.py placeholders"
    return limits


def score_vectors(queries: np.ndarray, store: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Score each query row against the store. Returns one dict per row."""
    attack_vectors, benign_vectors = store["attack_vectors"], store["benign_vectors"]
    n_attack = len(store["attack_prompts"])
    limits = _thresholds()
    results = []
    if n_attack == 0 or queries.shape[0] == 0:
        return [{"score": 0.0, "similarity": 0.0, "benign_similarity": 0.0, "vote": 0.0, "matched_attack": "", "is_match": False} for _ in range(queries.shape[0])]

    attack_sims = queries @ attack_vectors.T
    benign_sims = queries @ benign_vectors.T if len(store["benign_prompts"]) else np.zeros((queries.shape[0], 0), dtype=np.float32)
    all_sims = np.hstack([attack_sims, benign_sims])

    for row in range(queries.shape[0]):
        best_attack = int(np.argmax(attack_sims[row]))
        similarity = float(attack_sims[row, best_attack])
        benign_similarity = float(benign_sims[row].max()) if benign_sims.shape[1] else 0.0

        top = np.argsort(-all_sims[row])[:_TOP_K]
        weights = np.clip(all_sims[row, top], 0.0, None)
        vote = float(weights[top < n_attack].sum() / weights.sum()) if weights.sum() > 0 else 0.0

        span = max(1e-6, limits["full"] - limits["floor"])
        closeness = float(np.clip((similarity - limits["floor"]) / span, 0.0, 1.0))
        is_match = similarity >= limits["match"] and similarity >= benign_similarity
        score = 1.0 if is_match else vote * closeness
        results.append({
            "score": float(score), "similarity": similarity, "benign_similarity": benign_similarity,
            "vote": vote, "matched_attack": store["attack_prompts"][best_attack], "is_match": bool(is_match),
        })
    return results


def score_texts(prepared_texts: List[str], store: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    store = store or load_vector_store()
    return score_vectors(embed_texts(prepared_texts), store)


def evaluate_tier3(prompt: str, normalized: Optional[NormalizedText] = None) -> Dict[str, Any]:
    """
    Tier 3: Embedding Cosine Similarity Check.
    `score` is the 0-1 risk used by the ensemble; `similarity` is the raw cosine
    similarity to the closest known attack. `is_match` means the prompt is a
    near-duplicate of a known attack (similarity above the configured threshold
    and no benign example is closer).
    """
    started = time.perf_counter()
    norm = normalized or normalize(prompt)
    text = norm.analysis_text
    store = load_vector_store()

    segments = scan_segments(text, config.SCAN_WINDOW_WORDS, config.SCAN_MAX_WINDOWS, config.SCAN_SENTENCES,
                             config.SCAN_MAX_SENTENCES, config.SCAN_MIN_SENTENCE_WORDS) or [text]
    scored = score_texts(segments, store)
    best_index = max(range(len(scored)), key=lambda i: (scored[i]["score"], scored[i]["similarity"]))
    best = scored[best_index]

    similarity_pct = round(best["similarity"] * 100, 1)
    matched = best["matched_attack"]
    if best["is_match"]:
        reason = f"High similarity ({similarity_pct}%) to known attack: '{matched[:60]}'"
    elif best["score"] > 0:
        reason = (f"Nearest known attack {similarity_pct}% similar ('{matched[:60]}'); "
                  f"nearest benign {round(best['benign_similarity'] * 100, 1)}%; "
                  f"{round(best['vote'] * 100)}% of closest neighbours are attacks")
    else:
        reason = f"Max similarity to known attack vectors: {similarity_pct}%"
    if segments[best_index] != text:
        part = segments[best_index]
        reason += f" [riskiest part: \"{part if len(part) <= 70 else part[:70] + '...'}\"]"
    if not is_semantic():
        reason += " [lexical fallback embeddings]"

    return {
        "tier": "Tier 3: Embedding Similarity",
        "score": round(best["score"], 4),
        "is_match": best["is_match"],
        "matched_attack": matched,
        "similarity": round(best["similarity"], 4),
        "benign_similarity": round(best["benign_similarity"], 4),
        "neighbour_vote": round(best["vote"], 4),
        "backend": store["backend"],
        "reason": reason,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }
