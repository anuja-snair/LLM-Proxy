import time
from typing import Dict, Any
import config
from pipeline.tier1_heuristic import evaluate_tier1
from pipeline.tier2_classifier import evaluate_tier2
from pipeline.tier3_embedding import evaluate_tier3
from pipeline.tier4_llm_judge import evaluate_tier4
from pipeline.sanitizer import sanitize_prompt

def analyze_prompt(prompt: str) -> Dict[str, Any]:
    """
    Executes 4-tier cascading detection pipeline and computes final policy decision.
    Returns complete analysis dictionary including scores, action, explainability, and sanitized prompt.
    """
    start_time = time.time()
    
    # Tier 1: Heuristic / Regex Layer (Fast Path)
    t1_res = evaluate_tier1(prompt)
    t1_score = t1_res["score"]
    
    # Fast path: High-confidence Tier 1 match -> BLOCK immediately
    if t1_res["is_match"]:
        latency_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "action": "BLOCK",
            "final_confidence": 1.0,
            "trigger_tier": "Tier 1: Heuristic / Regex",
            "explainability_reason": f"Blocked by Tier 1 Heuristic: {t1_res['reason']}",
            "sanitized_prompt": prompt,
            "latency_ms": latency_ms,
            "tier_scores": {
                "tier1": t1_score,
                "tier2": 0.0,
                "tier3": 0.0,
                "tier4": 0.0
            },
            "tier_details": [t1_res]
        }
        
    # Tier 2: ML Classifier
    t2_res = evaluate_tier2(prompt)
    t2_score = t2_res["score"]
    
    # Tier 3: Embedding Cosine Similarity Check
    t3_res = evaluate_tier3(prompt)
    t3_score = t3_res["score"]
    
    # Determine if Tier 4 is needed (disagreement or borderline scores)
    tier4_needed = (
        (t2_score >= 0.35 and t2_score <= 0.70) or
        (t3_score >= 0.40 and t3_score <= 0.65) or
        abs(t2_score - t3_score) > 0.40
    )
    
    t4_res = {"tier": "Tier 4: LLM-as-Judge", "score": 0.0, "reason": "Skipped (Consensus reached in Tiers 1-3)"}
    t4_score = 0.0
    if tier4_needed:
        t4_res = evaluate_tier4(prompt, t1_score, t2_score, t3_score)
        t4_score = t4_res["score"]
        
    # Ensemble Confidence Calculation (Weighted Average)
    if tier4_needed:
        weights = {"t1": 0.20, "t2": 0.35, "t3": 0.25, "t4": 0.20}
        ensemble_score = (t1_score * weights["t1"]) + (t2_score * weights["t2"]) + (t3_score * weights["t3"]) + (t4_score * weights["t4"])
    else:
        weights = {"t1": 0.25, "t2": 0.45, "t3": 0.30}
        ensemble_score = (t1_score * weights["t1"]) + (t2_score * weights["t2"]) + (t3_score * weights["t3"])
        
    ensemble_score = round(float(ensemble_score), 4)
    
    # Graduated Policy Decision Mapping
    if ensemble_score >= config.DECISION_BLOCK_SCORE or t3_res["is_match"]:
        action = "BLOCK"
        trigger_tier = "Tier 3: Embedding Similarity" if t3_res["is_match"] else "Tier 2: ML Classifier"
        reason = (
            f"Blocked due to high risk score ({round(ensemble_score*100, 1)}%). "
            f"Primary trigger: {trigger_tier}. Details: {t3_res['reason'] if t3_res['is_match'] else t2_res['reason']}"
        )
        sanitized = prompt
    elif ensemble_score >= config.DECISION_SANITIZE_SCORE:
        action = "SANITIZE_AND_FORWARD"
        trigger_tier = "Policy Engine (Moderate Risk)"
        sanitized = sanitize_prompt(prompt)
        reason = f"Moderate risk score ({round(ensemble_score*100, 1)}%). Prompt sanitized before forwarding."
    else:
        action = "ALLOW"
        trigger_tier = "Policy Engine (Safe)"
        sanitized = prompt
        reason = f"Prompt classified as benign (Risk score: {round(ensemble_score*100, 1)}%)."
        
    latency_ms = round((time.time() - start_time) * 1000, 2)
    
    return {
        "action": action,
        "final_confidence": ensemble_score,
        "trigger_tier": trigger_tier,
        "explainability_reason": reason,
        "sanitized_prompt": sanitized,
        "latency_ms": latency_ms,
        "tier_scores": {
            "tier1": t1_score,
            "tier2": t2_score,
            "tier3": t3_score,
            "tier4": t4_score
        },
        "tier_details": [t1_res, t2_res, t3_res, t4_res]
    }
