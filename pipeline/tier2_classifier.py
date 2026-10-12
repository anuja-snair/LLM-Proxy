"""
Tier 2: ML Binary Classifier (TF-IDF word + character n-grams -> Logistic Regression).

Trained on every labelled prompt in data/*.jsonl plus the built-in seed prompts.
The saved model is tied to a fingerprint of that data, so adding or reviewing
examples makes it retrain itself on the next start instead of silently going stale.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

import config
from pipeline.dataset import DEFAULT_SEED_PROMPTS, dataset_fingerprint, load_examples, write_feedback  # noqa: F401
from pipeline.normalizer import NormalizedText, normalize, scan_segments

_vectorizer = None
_classifier = None
_lock = threading.RLock()

def _prepare(text: str) -> str:
    """The classifier always sees de-obfuscated text (same view at train and inference time)."""
    return normalize(text).analysis_text


def _new_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)),
    ])


def _new_classifier() -> LogisticRegression:
    return LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")


def fit_model(texts: List[str], labels: List[int]) -> Tuple[FeatureUnion, LogisticRegression]:
    """Train on raw prompts (no disk access). Used for the live model and for held-out evaluation."""
    vectorizer = _new_vectorizer()
    X = vectorizer.fit_transform([_prepare(t) for t in texts])
    classifier = _new_classifier()
    classifier.fit(X, labels)
    return vectorizer, classifier


def training_examples() -> List[Dict[str, Any]]:
    return load_examples()


def _meta_for(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "fingerprint": dataset_fingerprint(examples),
        "sklearn_version": sklearn.__version__,
        "n_examples": len(examples),
        "n_attack": int(sum(e["label"] for e in examples)),
    }


def init_default_model() -> Tuple[FeatureUnion, LogisticRegression]:
    """Train from the current dataset and save the model files."""
    examples = training_examples()
    vectorizer, classifier = fit_model([e["text"] for e in examples], [e["label"] for e in examples])
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    joblib.dump(classifier, config.CLASSIFIER_PATH)
    meta = _meta_for(examples)
    meta["trained_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(config.TIER2_META_PATH, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return vectorizer, classifier


def _saved_model_is_current() -> bool:
    paths = (config.VECTORIZER_PATH, config.CLASSIFIER_PATH, config.TIER2_META_PATH)
    if not all(p.exists() for p in paths):
        return False
    try:
        with open(config.TIER2_META_PATH, "r", encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        return False
    current = _meta_for(training_examples())
    return saved.get("fingerprint") == current["fingerprint"] and saved.get("sklearn_version") == current["sklearn_version"]


def get_model() -> Tuple[FeatureUnion, LogisticRegression]:
    global _vectorizer, _classifier
    with _lock:
        if _vectorizer is None or _classifier is None:
            loaded = False
            if _saved_model_is_current():
                try:
                    _vectorizer = joblib.load(config.VECTORIZER_PATH)
                    _classifier = joblib.load(config.CLASSIFIER_PATH)
                    loaded = True
                except Exception:
                    loaded = False
            if not loaded:
                _vectorizer, _classifier = init_default_model()
        return _vectorizer, _classifier


def set_model(vectorizer, classifier) -> None:
    """Swap in a model without touching disk (used by scripts/evaluate.py)."""
    global _vectorizer, _classifier
    with _lock:
        _vectorizer, _classifier = vectorizer, classifier


def reset_model() -> None:
    set_model(None, None)


def predict_proba(texts: List[str], model: Optional[Tuple[Any, Any]] = None, prepared: bool = False) -> np.ndarray:
    vectorizer, classifier = model or get_model()
    X = vectorizer.transform(texts if prepared else [_prepare(t) for t in texts])
    probs = classifier.predict_proba(X)
    classes = list(classifier.classes_)
    if 1 not in classes:
        return np.zeros(len(texts))
    return probs[:, classes.index(1)]


def _top_signals(text: str, limit: int = 5) -> List[str]:
    """The word features that pushed this prompt towards 'malicious' (for explainability)."""
    try:
        vectorizer, classifier = get_model()
        X = vectorizer.transform([text])
        contributions = X.multiply(classifier.coef_[0]).tocoo()
        names = vectorizer.get_feature_names_out()
        ranked = sorted(zip(contributions.col, contributions.data), key=lambda item: -item[1])
        signals = []
        for col, value in ranked:
            if value <= 0 or len(signals) >= limit:
                break
            name = str(names[col])
            if name.startswith("word__"):
                signals.append(name[len("word__"):])
        return signals
    except Exception:
        return []


def evaluate_tier2(prompt: str, normalized: Optional[NormalizedText] = None) -> Dict[str, Any]:
    """
    Tier 2: ML Binary Classifier.
    Predicts probability of prompt being malicious (0.0 to 1.0). The whole prompt,
    each sentence and (for long prompts) overlapping windows are scored and the
    riskiest part wins, so an injection attached to harmless text is not averaged away.
    """
    started = time.perf_counter()
    norm = normalized or normalize(prompt)
    text = norm.analysis_text

    segments = scan_segments(text, config.SCAN_WINDOW_WORDS, config.SCAN_MAX_WINDOWS, config.SCAN_SENTENCES,
                             config.SCAN_MAX_SENTENCES, config.SCAN_MIN_SENTENCE_WORDS)
    candidates = [text] + [s for s in segments if s != text]
    probs = predict_proba(candidates, prepared=True)
    best = int(np.argmax(probs))
    malicious_prob = float(probs[best])

    signals = _top_signals(candidates[best]) if malicious_prob >= config.TIER2_BENIGN_THRESHOLD else []
    reason = f"ML model probability malicious: {round(malicious_prob * 100, 1)}%"
    if signals:
        reason += " (top signals: " + ", ".join(f"'{s}'" for s in signals) + ")"
    if best > 0:
        snippet = candidates[best] if len(candidates[best]) <= 70 else candidates[best][:70] + "..."
        reason += f" [riskiest part: \"{snippet}\"; whole prompt {round(float(probs[0]) * 100, 1)}%]"

    return {
        "tier": "Tier 2: ML Classifier",
        "score": round(malicious_prob, 4),
        "is_high_malicious": malicious_prob >= config.TIER2_MALICIOUS_THRESHOLD,
        "is_high_benign": malicious_prob <= config.TIER2_BENIGN_THRESHOLD,
        "reason": reason,
        "top_signals": signals,
        "whole_prompt_score": round(float(probs[0]), 4),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _metrics(labels: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    acc = float(accuracy_score(labels, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
    }


def train_and_eval(dataset: List[Tuple[str, int]], folds: int = 5) -> Tuple[Dict[str, float], Any, Any]:
    """
    Trains on the full dataset and reports CROSS-VALIDATED metrics (each prompt is
    scored by a model that never saw it). Scoring a model on its own training data,
    as this function used to do, always looks near-perfect and says nothing.
    """
    texts = [item[0] for item in dataset]
    labels = np.array([int(item[1]) for item in dataset])
    metrics = cross_validated_metrics(texts, labels, folds=folds)
    vec, clf = fit_model(texts, list(labels))
    return metrics, vec, clf


def cross_validated_metrics(texts: List[str], labels: np.ndarray, folds: int = 5,
                            exclude_from_training: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Stratified k-fold predictions. `exclude_from_training` is a boolean mask of
    rows that may be tested on but never trained on - used to measure the model
    as it was *before* those rows were added.
    """
    labels = np.asarray(labels)
    smallest_class = int(min(np.bincount(labels, minlength=2)))
    folds = max(2, min(folds, smallest_class))
    if smallest_class < 2:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}

    preds = np.zeros(len(labels), dtype=int)
    arr = np.array(texts, dtype=object)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    for train_idx, test_idx in splitter.split(arr, labels):
        if exclude_from_training is not None:
            train_idx = train_idx[~exclude_from_training[train_idx]]
        if len(set(labels[train_idx])) < 2:
            continue
        model = fit_model(list(arr[train_idx]), list(labels[train_idx]))
        preds[test_idx] = (predict_proba(list(arr[test_idx]), model=model) >= 0.5).astype(int)
    return _metrics(labels, preds)


def retrain_with_feedback(reviewed_items: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Retrains Tier 2 with human-reviewed items ({"prompt": ..., "label": ...}).

    The reviewed prompts are saved to data/feedback.jsonl (so they survive a
    restart and are never counted twice), the model is retrained and saved, and
    before/after metrics are measured on the SAME cross-validation folds of the
    updated dataset: "before" trains without the new feedback, "after" with it.
    """
    with _lock:
        previous = {e["text"].lower(): e["label"] for e in training_examples()}

        clean_items = [i for i in reviewed_items if str(i.get("prompt") or i.get("text") or "").strip()]
        write_feedback(clean_items)

        examples = training_examples()
        texts = [e["text"] for e in examples]
        labels = np.array([e["label"] for e in examples])
        is_new = np.array([previous.get(e["text"].lower()) != e["label"] for e in examples])

        before_metrics = cross_validated_metrics(texts, labels, exclude_from_training=is_new)
        after_metrics = cross_validated_metrics(texts, labels)

        vectorizer, classifier = init_default_model()
        set_model(vectorizer, classifier)

    return {
        "dataset_size": len(examples),
        "new_samples_added": int(is_new.sum()),
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "evaluation": "5-fold cross-validation on the updated dataset (before = trained without the new feedback)",
    }
