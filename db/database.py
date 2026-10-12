"""SQLite audit log: every gateway decision, the human review queue and retraining history."""
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

import config

VALID_ACTIONS = ("ALLOW", "SANITIZE_AND_FORWARD", "BLOCK")
VALID_REVIEW_LABELS = ("benign", "jailbreak", "injection", "obfuscated")


def get_connection():
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


_SCHEMA = (
    # Request audit logs
    """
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
    """,
    # Retraining run history
    """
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
    """,
    "CREATE INDEX IF NOT EXISTS idx_request_logs_timestamp ON request_logs(timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_request_logs_action ON request_logs(action)",
)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    for statement in _SCHEMA:
        conn.execute(statement)


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    """
    Open a connection, commit on success, always close (also when a query fails).

    The tables are (re)created if they are missing, so the gateway keeps working
    when the database file is deleted, renamed or replaced while it is running.
    """
    conn = get_connection()
    try:
        _ensure_schema(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _review_filter() -> str:
    # Values come from config (floats), not from user input.
    return (f"is_reviewed = 0 AND (action = 'SANITIZE_AND_FORWARD' OR "
            f"(final_confidence >= {float(config.REVIEW_BAND_LOW)} AND final_confidence <= {float(config.REVIEW_BAND_HIGH)}))")


def init_db():
    with _db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")   # readers do not block the writer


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
    req_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    with _db() as conn:
        conn.execute("""
        INSERT INTO request_logs (
            id, timestamp, user_prompt, sanitized_prompt, action,
            final_confidence, trigger_tier, tier1_score, tier2_score,
            tier3_score, tier4_score, explainability_reason, latency_ms,
            llm_response, is_reviewed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
        """, (
            req_id, timestamp, user_prompt, sanitized_prompt, action,
            float(final_confidence), trigger_tier, float(tier1_score), float(tier2_score),
            float(tier3_score), float(tier4_score), explainability_reason, float(latency_ms),
            llm_response,
        ))
    return req_id


def get_logs(limit: int = 100, action_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    limit = max(1, min(int(limit), 1000))
    with _db() as conn:
        if action_filter:
            rows = conn.execute("SELECT * FROM request_logs WHERE action = ? ORDER BY timestamp DESC LIMIT ?", (action_filter, limit)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM request_logs ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def get_review_queue(limit: int = 50) -> List[Dict[str, Any]]:
    limit = max(1, min(int(limit), 1000))
    with _db() as conn:
        rows = conn.execute(f"SELECT * FROM request_logs WHERE {_review_filter()} ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def update_review_label(request_id: str, label: str) -> bool:
    with _db() as conn:
        cursor = conn.execute("""
            UPDATE request_logs
            SET reviewed_label = ?, is_reviewed = 1
            WHERE id = ?
        """, (label, request_id))
        return cursor.rowcount > 0


def get_reviewed_training_data() -> List[Dict[str, str]]:
    with _db() as conn:
        rows = conn.execute("""
            SELECT user_prompt, reviewed_label
            FROM request_logs
            WHERE is_reviewed = 1 AND reviewed_label IS NOT NULL AND reviewed_label != ''
            ORDER BY timestamp
        """).fetchall()
    return [{"prompt": row["user_prompt"], "label": row["reviewed_label"]} for row in rows]


def log_retraining_run(dataset_size: int, before_acc: float, after_acc: float, before_f1: float, after_f1: float, status: str = "SUCCESS"):
    with _db() as conn:
        conn.execute("""
            INSERT INTO retraining_history (id, timestamp, dataset_size, before_accuracy, after_accuracy, before_f1, after_f1, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (str(uuid.uuid4()), datetime.now().isoformat(), dataset_size, before_acc, after_acc, before_f1, after_f1, status))


def get_retraining_history(limit: int = 10) -> List[Dict[str, Any]]:
    with _db() as conn:
        rows = conn.execute("SELECT * FROM retraining_history ORDER BY timestamp DESC LIMIT ?", (max(1, min(int(limit), 1000)),)).fetchall()
    return [dict(row) for row in rows]


def get_stats() -> Dict[str, Any]:
    with _db() as conn:
        row = conn.execute("""
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(action = 'BLOCK'), 0) AS blocked,
                   COALESCE(SUM(action = 'SANITIZE_AND_FORWARD'), 0) AS sanitized,
                   COALESCE(SUM(action = 'ALLOW'), 0) AS allowed,
                   COALESCE(SUM(tier4_score > 0), 0) AS judged,
                   AVG(latency_ms) AS avg_latency
            FROM request_logs
        """).fetchone()
        pending_reviews = conn.execute(f"SELECT COUNT(*) AS n FROM request_logs WHERE {_review_filter()}").fetchone()["n"]
        by_tier = conn.execute("""
            SELECT trigger_tier, COUNT(*) AS n FROM request_logs
            WHERE action = 'BLOCK' GROUP BY trigger_tier ORDER BY n DESC
        """).fetchall()

    total = row["total"]
    return {
        "total_requests": total,
        "blocked_requests": row["blocked"],
        "sanitized_requests": row["sanitized"],
        "allowed_requests": row["allowed"],
        "block_rate": (row["blocked"] / total * 100) if total > 0 else 0.0,
        "avg_latency_ms": round(row["avg_latency"] or 0.0, 2),
        "pending_reviews": pending_reviews,
        "judge_calls": row["judged"],
        "blocks_by_tier": {r["trigger_tier"]: r["n"] for r in by_tier},
    }
