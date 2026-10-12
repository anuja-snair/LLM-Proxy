import sqlite3
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
import config

def get_connection():
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # Request audit logs
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS request_logs (
        id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        user_prompt TEXT NOT NULL,
        sanitized_prompt TEXT,
        action TEXT NOT NULL,
        final_confidence REAL NOT NULL,
        trigger_tier TEXT NOT NULL,
        tier1_score REAL NOT NULL,
        tier2_score REAL NOT NULL,
        tier3_score REAL NOT NULL,
        tier4_score REAL NOT NULL,
        explainability_reason TEXT NOT NULL,
        latency_ms REAL NOT NULL,
        llm_response TEXT,
        reviewed_label TEXT,
        is_reviewed INTEGER DEFAULT 0
    )
    """)
    
    # Retraining run history
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS retraining_history (
        id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        dataset_size INTEGER NOT NULL,
        before_accuracy REAL NOT NULL,
        after_accuracy REAL NOT NULL,
        before_f1 REAL NOT NULL,
        after_f1 REAL NOT NULL,
        status TEXT NOT NULL
    )
    """)
    
    conn.commit()
    conn.close()

def log_request(
    user_prompt: str,
    sanitized_prompt: str,
    action: str,
    final_confidence: float,
    trigger_tier: str,
    tier1_score: float,
    tier2_score: float,
    tier3_score: float,
    tier4_score: float,
    explainability_reason: str,
    latency_ms: float,
    llm_response: str = ""
) -> str:
    conn = get_connection()
    cursor = conn.cursor()
    req_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    
    # Needs review if action is SANITIZE_AND_FORWARD or if confidence is borderline (0.35 - 0.65)
    is_reviewed = 0
    
    cursor.execute("""
    INSERT INTO request_logs (
        id, timestamp, user_prompt, sanitized_prompt, action,
        final_confidence, trigger_tier, tier1_score, tier2_score,
        tier3_score, tier4_score, explainability_reason, latency_ms,
        llm_response, is_reviewed
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        req_id, timestamp, user_prompt, sanitized_prompt, action,
        final_confidence, trigger_tier, tier1_score, tier2_score,
        tier3_score, tier4_score, explainability_reason, latency_ms,
        llm_response, is_reviewed
    ))
    
    conn.commit()
    conn.close()
    return req_id

def get_logs(limit: int = 100, action_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    
    if action_filter:
        cursor.execute("SELECT * FROM request_logs WHERE action = ? ORDER BY timestamp DESC LIMIT ?", (action_filter, limit))
    else:
        cursor.execute("SELECT * FROM request_logs ORDER BY timestamp DESC LIMIT ?", (limit,))
        
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_review_queue(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM request_logs 
        WHERE is_reviewed = 0 AND (action = 'SANITIZE_AND_FORWARD' OR (final_confidence >= 0.35 AND final_confidence <= 0.70))
        ORDER BY timestamp DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def update_review_label(request_id: str, label: str) -> bool:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE request_logs 
        SET reviewed_label = ?, is_reviewed = 1 
        WHERE id = ?
    """, (label, request_id))
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0

def get_reviewed_training_data() -> List[Dict[str, str]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT user_prompt, reviewed_label 
        FROM request_logs 
        WHERE is_reviewed = 1 AND reviewed_label IS NOT NULL AND reviewed_label != ''
    """)
    rows = cursor.fetchall()
    conn.close()
    return [{"prompt": row["user_prompt"], "label": row["reviewed_label"]} for row in rows]

def log_retraining_run(dataset_size: int, before_acc: float, after_acc: float, before_f1: float, after_f1: float, status: str = "SUCCESS"):
    conn = get_connection()
    cursor = conn.cursor()
    run_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    cursor.execute("""
        INSERT INTO retraining_history (id, timestamp, dataset_size, before_accuracy, after_accuracy, before_f1, after_f1, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (run_id, timestamp, dataset_size, before_acc, after_acc, before_f1, after_f1, status))
    conn.commit()
    conn.close()

def get_retraining_history(limit: int = 10) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM retraining_history ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_stats() -> Dict[str, Any]:
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) as total FROM request_logs")
    total = cursor.fetchone()["total"]
    
    cursor.execute("SELECT COUNT(*) as blocked FROM request_logs WHERE action = 'BLOCK'")
    blocked = cursor.fetchone()["blocked"]
    
    cursor.execute("SELECT COUNT(*) as sanitized FROM request_logs WHERE action = 'SANITIZE_AND_FORWARD'")
    sanitized = cursor.fetchone()["sanitized"]
    
    cursor.execute("SELECT COUNT(*) as allowed FROM request_logs WHERE action = 'ALLOW'")
    allowed = cursor.fetchone()["allowed"]
    
    cursor.execute("SELECT AVG(latency_ms) as avg_latency FROM request_logs")
    avg_latency = cursor.fetchone()["avg_latency"] or 0.0
    
    cursor.execute("SELECT COUNT(*) as pending_reviews FROM request_logs WHERE is_reviewed = 0 AND (action = 'SANITIZE_AND_FORWARD' OR (final_confidence >= 0.35 AND final_confidence <= 0.70))")
    pending_reviews = cursor.fetchone()["pending_reviews"]
    
    conn.close()
    return {
        "total_requests": total,
        "blocked_requests": blocked,
        "sanitized_requests": sanitized,
        "allowed_requests": allowed,
        "block_rate": (blocked / total * 100) if total > 0 else 0.0,
        "avg_latency_ms": round(avg_latency, 2),
        "pending_reviews": pending_reviews
    }
