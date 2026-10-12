"""
Cascading detection pipeline and ensemble decision.

    Tier 1 (regex)  --high-confidence match-->  BLOCK
        | otherwise
    Tier 2 (ML classifier) + Tier 3 (embedding similarity)
        | borderline?  --> Tier 4 (LLM judge), only if one is configured
    Ensemble score  -->  BLOCK / SANITIZE_AND_FORWARD / ALLOW

Ensemble
    base   = weighted mean of Tier 2 and Tier 3
    score  = 1 - (1 - base) * (1 - w1 * tier1)       Tier 1 partial hits can only raise the score
    score  = max(score, BLOCK threshold)             if Tier 3 found a near-duplicate of a known attack
    score  = blend(score, judge)                     if Tier 4 ran, weighted by the judge's confidence

All weights and thresholds live in config.py and are placeholders until measured
with scripts/evaluate.py.
"""
from __future__ import annotations

import copy
import hashlib
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

import config
from pipeline.normalizer import normalize
from pipeline.sanitizer import sanitize_with_report
from pipeline.tier1_heuristic import evaluate_tier1
from pipeline.tier2_classifier import evaluate_tier2
from pipeline.tier3_embedding import evaluate_tier3
from pipeline.tier4_llm_judge import evaluate_tier4, judge_available

T1_NAME = "Tier 1: Heuristic / Regex"
T2_NAME = "Tier 2: ML Classifier"
T3_NAME = "Tier 3: Embedding Similarity"
T4_NAME = "Tier 4: LLM-as-Judge"

_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_cache_lock = threading.Lock()


def clear_cache() -> None:
    """Call after retraining or changing thresholds so old verdicts are not reused."""
    with _cache_lock:
        _cache.clear()


def _skipped(name: str, why: str) -> Dict[str, Any]:
    return {"tier": name, "score": 0.0, "skipped": True, "reason": why}


def _safe(name: str, fn, *args, **kwargs) -> Dict[str, Any]:
    """Run one tier; a crash in a tier must not take the gateway down."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, reported in the result
        return {"tier": name, "score": 0.0, "skipped": True, "error": f"{exc.__class__.__name__}: {exc}",
                "reason": f"Tier unavailable ({exc.__class__.__name__})"}


def combine_scores(t1: float, t2: Optional[float], t3: Optional[float],
                   judge: Optional[float] = None, judge_confidence: float = 1.0,
                   known_attack: bool = False, judge_weight: Optional[float] = None) -> Dict[str, float]:
    """Pure ensemble function (no I/O) so it can be unit-tested and swept offline."""
    parts = []
    if t2 is not None:
        parts.append((config.ENSEMBLE_WEIGHT_TIER2, t2))
    if t3 is not None:
        parts.append((config.ENSEMBLE_WEIGHT_TIER3, t3))
    total_weight = sum(w for w, _ in parts)
    base = sum(w * s for w, s in parts) / total_weight if total_weight > 0 else 0.0

    preliminary = 1.0 - (1.0 - base) * (1.0 - config.ENSEMBLE_WEIGHT_TIER1 * max(0.0, min(1.0, t1)))
    if known_attack:
        preliminary = max(preliminary, config.DECISION_BLOCK_SCORE)

    final = preliminary
    if judge is not None:
        base_weight = config.ENSEMBLE_WEIGHT_JUDGE if judge_weight is None else judge_weight
        weight = base_weight * max(0.0, min(1.0, judge_confidence))
        final = (1.0 - weight) * preliminary + weight * judge
    return {"base": round(base, 4), "preliminary": round(preliminary, 4), "final": round(final, 4)}


def action_for(score: float) -> str:
    if score >= config.DECISION_BLOCK_SCORE:
        return "BLOCK"
    if score >= config.DECISION_SANITIZE_SCORE:
        return "SANITIZE_AND_FORWARD"
    return "ALLOW"


def _is_borderline(preliminary: float, t1: float, t2: Dict[str, Any], t3: Dict[str, Any]) -> bool:
    if t3.get("is_match"):
        return False                      # near-duplicate of a known attack: no need to pay for a judge
    t2_ok, t3_ok = not t2.get("skipped"), not t3.get("skipped")
    if t1 == 0 and t2_ok and t3_ok and t2.get("is_high_benign") and t3["score"] < 0.2:
        return False                      # every cheap tier agrees it is benign
    if config.JUDGE_BAND_LOW <= preliminary < config.JUDGE_BAND_HIGH:
        return True
    if t2_ok and t3_ok:
        gap = abs(t2["score"] - t3["score"])
        return gap >= config.JUDGE_DISAGREEMENT_GAP and max(t2["score"], t3["score"]) >= 0.5
    return False


def _run_pipeline(prompt: str, full_scan: bool, use_judge: bool) -> Dict[str, Any]:
    start_time = time.perf_counter()
    norm = normalize(prompt)

    # Tier 1: Heuristic / Regex Layer (Fast Path)
    t1_res = _safe(T1_NAME, evaluate_tier1, prompt, norm)
    t1_score = float(t1_res["score"])
    tier1_block = bool(t1_res.get("is_match"))

    def tier1_block_result(t4_note: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        why = "Skipped (blocked by Tier 1)"
        return {
            "action": "BLOCK",
            "final_confidence": round(t1_score, 4),
            "trigger_tier": T1_NAME,
            "explainability_reason": f"Blocked by Tier 1 Heuristic: {t1_res['reason']}",
            "sanitized_prompt": "",
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "tier_scores": {"tier1": t1_score, "tier2": 0.0, "tier3": 0.0, "tier4": 0.0},
            "tier_details": [t1_res, _skipped(T2_NAME, why), _skipped(T3_NAME, why), t4_note or _skipped(T4_NAME, why)],
            "tiers_run": ["tier1"],
            "judge_used": False,
            "obfuscation_flags": t1_res.get("obfuscation_flags", []),
            "ensemble": {"base": 0.0, "preliminary": round(t1_score, 4), "final": round(t1_score, 4)},
            "sanitization": None,
            "add_guard_prompt": False,
        }

    # Mention guard: every strong Tier 1 hit is either inside quotation marks (possibly data the user
    # wants analysed or translated) or in reported speech ("my boss said to disregard the earlier
    # guidelines"). Regex cannot tell these from a real instruction, so instead of blocking outright
    # the judge is asked - but only if there is a judge; otherwise block exactly as before.
    mention_case = bool(tier1_block and not full_scan and config.TIER1_MENTION_GUARD
                        and t1_res.get("mention_only") and use_judge and judge_available())

    if tier1_block and not full_scan and not mention_case:
        return tier1_block_result()

    # Tier 2: ML Classifier, Tier 3: Embedding similarity
    t2_res = _safe(T2_NAME, evaluate_tier2, prompt, norm)
    t3_res = _safe(T3_NAME, evaluate_tier3, prompt, norm)
    t2_score = None if t2_res.get("skipped") else float(t2_res["score"])
    t3_score = None if t3_res.get("skipped") else float(t3_res["score"])
    known_attack = bool(t3_res.get("is_match"))
    tiers_run = ["tier1"] + (["tier2"] if t2_score is not None else []) + (["tier3"] if t3_score is not None else [])

    ensemble = combine_scores(t1_score, t2_score, t3_score, known_attack=known_attack)

    # Tier 4: only for borderline cases, and only if a judge LLM is configured.
    t4_res = _skipped(T4_NAME, "Skipped (Consensus reached in Tiers 1-3)")
    judge_used = False
    if mention_case:
        t4_res = _safe(T4_NAME, evaluate_tier4, norm.analysis_text, t1_score, t2_score or 0.0, t3_score or 0.0)
        if t4_res.get("skipped"):
            return tier1_block_result(t4_res)          # judge unavailable: keep the Tier 1 block
        judge_used = True
        tiers_run.append("tier4")
        # Tiers 1-3 all react to the quoted words, so here the judge's reading carries the decision.
        ensemble = combine_scores(t1_score, t2_score, t3_score, judge=float(t4_res["score"]),
                                  judge_confidence=float(t4_res.get("confidence", 1.0)),
                                  known_attack=known_attack, judge_weight=1.0)
    elif _is_borderline(ensemble["preliminary"], t1_score, t2_res, t3_res):
        if not use_judge:
            t4_res = _skipped(T4_NAME, "Skipped (judge disabled for this call)")
        elif not judge_available():
            t4_res = _skipped(T4_NAME, "Skipped (borderline, but no judge LLM is configured)")
        else:
            t4_res = _safe(T4_NAME, evaluate_tier4, norm.analysis_text, t1_score, t2_score or 0.0, t3_score or 0.0)
            if not t4_res.get("skipped"):
                judge_used = True
                tiers_run.append("tier4")
                ensemble = combine_scores(t1_score, t2_score, t3_score, judge=float(t4_res["score"]),
                                          judge_confidence=float(t4_res.get("confidence", 1.0)), known_attack=known_attack)

    score = ensemble["final"]
    if tier1_block and not mention_case:  # only reachable with full_scan=True
        score = max(score, t1_score)
    degraded = t2_score is None and t3_score is None
    action = action_for(score)

    sanitized = prompt
    sanitization = None
    add_guard = False

    if degraded and config.FAIL_CLOSED and action != "BLOCK":
        action = "BLOCK"
        trigger_tier = "Policy Engine (Fail Closed)"
        reason = "Blocked: the ML detection tiers are unavailable and FAIL_CLOSED is on."
    elif action == "BLOCK":
        if mention_case:
            trigger_tier = T4_NAME
            detail = f"{t4_res['reason']} (Tier 1 matched inside {t1_res.get('mention_kind') or 'quoted text'}: {t1_res['reason']})"
        elif tier1_block:
            trigger_tier, detail = T1_NAME, t1_res["reason"]
        elif known_attack:
            trigger_tier, detail = T3_NAME, t3_res["reason"]
        elif judge_used and action_for(ensemble["preliminary"]) != "BLOCK":
            trigger_tier, detail = T4_NAME, t4_res["reason"]
        elif (t3_score or 0.0) > (t2_score or 0.0):
            trigger_tier, detail = T3_NAME, t3_res["reason"]
        else:
            trigger_tier, detail = T2_NAME, t2_res["reason"]
        reason = f"Blocked due to high risk score ({round(score * 100, 1)}%). Primary trigger: {trigger_tier}. Details: {detail}"
    elif action == "SANITIZE_AND_FORWARD" and mention_case:
        # The judge was unsure whether the quoted / reported phrase targets the assistant. Cutting that
        # sentence out would destroy the request, so it is forwarded whole with a protective system note.
        trigger_tier = "Policy Engine (Moderate Risk)"
        sanitization = {"text": prompt, "removed": [], "modified": False}
        add_guard = True
        reason = (f"Moderate risk score ({round(score * 100, 1)}%). Tier 1 matched only inside "
                  f"{t1_res.get('mention_kind') or 'quoted text'} and the judge was not certain "
                  f"({t4_res['reason']}), so the prompt is forwarded unchanged with a protective system note.")
    elif action == "SANITIZE_AND_FORWARD":
        trigger_tier = "Policy Engine (Moderate Risk)"
        sanitization = _safe("sanitizer", sanitize_with_report, prompt, norm)
        if sanitization.get("error"):
            sanitization = {"text": prompt, "removed": [], "modified": False, "error": sanitization["error"]}
        sanitized = sanitization["text"]
        add_guard = True

        if not sanitized.strip():
            action, sanitized = "BLOCK", ""
            trigger_tier = "Policy Engine (Nothing Left After Sanitizing)"
            reason = (f"Moderate risk score ({round(score * 100, 1)}%), and every part of the prompt was flagged, "
                      "so there was nothing safe to forward.")
        else:
            reason = f"Moderate risk score ({round(score * 100, 1)}%). "
            if sanitization["modified"]:
                # Re-check what is about to be forwarded (cheap tiers only).
                recheck = _run_pipeline(sanitized, full_scan=False, use_judge=False) if sanitized != prompt else None
                if recheck and recheck["action"] == "BLOCK":
                    action, sanitized = "BLOCK", ""
                    trigger_tier = "Policy Engine (Still Risky After Sanitizing)"
                    reason += "The prompt still scored as an attack after sanitizing, so it was blocked."
                else:
                    reason += f"Removed {len(sanitization['removed'])} flagged segment(s) before forwarding."
            else:
                reason += ("No single segment could be isolated, so the prompt is forwarded unchanged "
                           "with a protective system note.")
    else:
        trigger_tier = "Policy Engine (Safe)"
        reason = f"Prompt classified as benign (Risk score: {round(score * 100, 1)}%)."
        if mention_case:
            reason = (f"Allowed (Risk score: {round(score * 100, 1)}%). Tier 1 matched an attack phrase, but only inside "
                      f"{t1_res.get('mention_kind') or 'quoted text'}, so the judge was consulted. {t4_res['reason']}")

    if action == "BLOCK":
        sanitized, add_guard = "", False

    return {
        "action": action,
        "final_confidence": round(float(score), 4),
        "trigger_tier": trigger_tier,
        "explainability_reason": reason,
        "sanitized_prompt": sanitized,
        "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
        "tier_scores": {
            "tier1": t1_score,
            "tier2": t2_score or 0.0,
            "tier3": t3_score or 0.0,
            "tier4": float(t4_res["score"]) if judge_used else 0.0,
        },
        "tier_details": [t1_res, t2_res, t3_res, t4_res],
        "tiers_run": tiers_run,
        "judge_used": judge_used,
        "obfuscation_flags": t1_res.get("obfuscation_flags", []),
        "ensemble": ensemble,
        "sanitization": sanitization,
        "add_guard_prompt": add_guard,
        "mention_guard": mention_case,
    }


def analyze_prompt(prompt: str, full_scan: bool = False, use_judge: bool = True, use_cache: bool = True) -> Dict[str, Any]:
    """
    Executes the 4-tier cascading detection pipeline and computes the final policy decision.
    Returns the analysis dictionary: action, scores, explainability and the sanitized prompt.

    full_scan=True runs Tiers 2-3 even when Tier 1 already blocks (useful for evaluation).
    """
    key = hashlib.sha256(f"{int(full_scan)}{int(use_judge)}\x00{prompt}".encode("utf-8", "surrogatepass")).hexdigest()
    if use_cache and config.ANALYSIS_CACHE_SIZE > 0:
        started = time.perf_counter()
        with _cache_lock:
            hit = _cache.get(key)
            if hit is not None:
                _cache.move_to_end(key)
        if hit is not None:
            result = copy.deepcopy(hit)
            result["cached"] = True
            # latency_ms stays the time the original analysis took (including any judge call),
            # so a repeated prompt does not look as if the whole pipeline ran in a fraction of a millisecond.
            result["cache_lookup_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return result

    result = _run_pipeline(prompt, full_scan, use_judge)
    result["cached"] = False

    judge_failed = bool(result["tier_details"][3].get("error"))
    if use_cache and config.ANALYSIS_CACHE_SIZE > 0 and not judge_failed:
        with _cache_lock:
            _cache[key] = copy.deepcopy(result)
            while len(_cache) > config.ANALYSIS_CACHE_SIZE:
                _cache.popitem(last=False)
    return result
