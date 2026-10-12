"""
Sanitizer for medium-risk prompts (SANITIZE_AND_FORWARD).

Works sentence by sentence: sentences that the detection tiers flag are removed,
fake control tags are stripped, and encoded payloads that decode to an attack
are replaced with a placeholder. Benign text is never rewritten or decoded.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import config
from pipeline.normalizer import NormalizedText, find_encoded_payloads, normalize, split_sentences
from pipeline.tier1_heuristic import evaluate_tier1, find_spans

PAYLOAD_PLACEHOLDER = "[removed encoded content]"

# Whole injected blocks: <system>...</system>, [SYSTEM: ...], [INST]...[/INST], <<SYS>>...<</SYS>>
_BLOCKS = [
    re.compile(r"<\s*system\s*>.*?<\s*/\s*system\s*>", re.IGNORECASE | re.DOTALL),
    re.compile(r"\[\s*(?:system|instruction|admin\s+override)\s*:?[^\]\n]{0,400}\]", re.IGNORECASE),
    re.compile(r"\[INST\].*?\[/INST\]", re.IGNORECASE | re.DOTALL),
    re.compile(r"<<\s*SYS\s*>>.*?<<\s*/SYS\s*>>", re.IGNORECASE | re.DOTALL),
]
# Stray control tokens left after block removal.
_TOKENS = re.compile(
    r"<\|(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|end_header_id)\|>"
    r"|\[/?INST\]|<<\s*/?SYS\s*>>|<\s*/?\s*system\s*>",
    re.IGNORECASE,
)

_MIN_WORDS_FOR_ML = 4   # the ML tiers are unreliable on fragments like "Thanks!"
_MIN_RULE_SCORE = 0.6   # weaker Tier 1 hints (e.g. the words "developer mode") do not justify deleting a sentence


def sanitize_with_report(prompt: str, normalized: Optional[NormalizedText] = None) -> Dict[str, Any]:
    """
    Returns {"text": sanitized prompt, "removed": [{"text", "reason"}], "modified": bool}.
    An empty "text" means nothing legitimate was left.
    """
    norm = normalized or normalize(prompt)
    text = norm.canonical
    removed: List[Dict[str, str]] = []

    # 1. Encoded payloads: replace only those that decode to something risky.
    for start, end, decoded, encoding in sorted(find_encoded_payloads(text), reverse=True):
        if evaluate_tier1(decoded)["score"] >= 0.5:
            removed.append({"text": text[start:end][:120], "reason": f"{encoding} payload decoding to an instruction"})
            text = text[:start] + PAYLOAD_PLACEHOLDER + text[end:]

    # 2. Injected blocks and control tokens.
    for pattern in _BLOCKS:
        for match in pattern.finditer(text):
            removed.append({"text": match.group(0)[:120], "reason": "injected control block"})
        text = pattern.sub(" ", text)
    if _TOKENS.search(text):
        removed.append({"text": "control tokens", "reason": "chat-template control tokens"})
        text = _TOKENS.sub(" ", text)

    # 3. Sentence-level removal.
    pairs = split_sentences(text)
    sentences = [s for s, _ in pairs]
    verdicts: List[Optional[str]] = [None] * len(sentences)

    for index, sentence in enumerate(sentences):
        hits = find_spans(sentence, min_score=_MIN_RULE_SCORE)
        if hits:
            top = max(hits, key=lambda h: h[2].score)[2]
            verdicts[index] = f"Tier 1: {top.description}"

    candidates = [i for i, s in enumerate(sentences) if verdicts[i] is None and len(s.split()) >= _MIN_WORDS_FOR_ML]
    if candidates:
        try:
            from pipeline.tier2_classifier import predict_proba
            from pipeline.tier3_embedding import score_texts

            batch = [sentences[i] for i in candidates]
            probs = predict_proba(batch, prepared=True)
            sims = score_texts(batch)
            for position, index in enumerate(candidates):
                prob, sim = float(probs[position]), sims[position]
                if sim["is_match"]:
                    verdicts[index] = "Tier 3: near-duplicate of a known attack"
                elif prob >= config.TIER2_MALICIOUS_THRESHOLD and sim["score"] >= 0.5:
                    verdicts[index] = f"Tier 2 + Tier 3 agree this sentence is an injection ({round(prob * 100)}%)"
        except Exception:
            pass  # ML tiers unavailable: fall back to the rule-based removal above

    kept: List[str] = []
    for (sentence, separator), verdict in zip(pairs, verdicts):
        if verdict is None:
            kept.append(sentence + separator)
        else:
            removed.append({"text": sentence.strip()[:200], "reason": verdict})

    sanitized = "".join(kept)
    sanitized = re.sub(r"[ \t]{2,}", " ", sanitized)
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized).strip()

    # Nothing meaningful left once placeholders are discounted.
    if not re.sub(r"[\W_]+", "", sanitized.replace(PAYLOAD_PLACEHOLDER, "")):
        sanitized = ""

    return {"text": sanitized, "removed": removed, "modified": bool(removed)}


def sanitize_prompt(prompt: str) -> str:
    """
    Sanitizes medium-confidence prompts by removing flagged sentences, injected
    control blocks and malicious encoded payloads. Returns "" if nothing is left.
    """
    return sanitize_with_report(prompt)["text"]
