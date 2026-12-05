"""
FastAPI gateway. This file is deliberately thin: request parsing, authentication
and rate limiting live here; the security logic lives in services/gateway.py and
the pipeline/ package.
"""
import hmac
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, List, Optional, Union

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict

import config
from db.database import (
    VALID_ACTIONS, VALID_REVIEW_LABELS,
    init_db, get_logs, get_review_queue,
    update_review_label, get_reviewed_training_data,
    log_retraining_run, get_retraining_history, get_stats
)
from pipeline.decision_engine import clear_cache
from pipeline.tier2_classifier import get_model, retrain_with_feedback
from pipeline.tier3_embedding import backend_name, init_vector_store, load_vector_store
from pipeline.tier4_llm_judge import judge_provider
from services.gateway import GatewayError, RateLimiter, analyze, process_chat_completion


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    try:                       # warm the models so the first request is not slow
        get_model()
        load_vector_store()
    except Exception as exc:   # the pipeline reports tier failures per request
        print(f"[startup] model warm-up failed: {exc}")
    yield


app = FastAPI(
    title="SecurePrompt AI",
    description="Middleware-based Prompt Injection Prevention System",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_rate_limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE)


def require_api_key(request: Request) -> None:
    """If PROXY_API_KEY is set, every /v1 call must send it as a Bearer token (or X-API-Key)."""
    if not config.PROXY_API_KEY:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    if not hmac.compare_digest(token.encode("utf-8"), config.PROXY_API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(client):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again in a minute.")


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Optional[Union[str, List[Any]]] = None   # plain text or OpenAI-style content parts


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")           # tolerate other OpenAI fields (top_p, user, ...)
    model: Optional[str] = "default-protected-llm"
    messages: Optional[List[Message]] = None
    prompt: Optional[str] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    gateway_trace: Optional[bool] = False   # also return what was forwarded to the LLM (used by the web UI)


class AnalyzeRequest(BaseModel):
    prompt: str
    full_scan: bool = False     # run Tiers 2-3 even when Tier 1 already blocks


class ReviewSubmitRequest(BaseModel):
    request_id: str
    label: str  # "benign", "jailbreak", "injection", "obfuscated"


_UI_DIR = Path(__file__).resolve().parent


def _read_ui(name: str) -> str:
    """The web UI lives in plain HTML files next to this module (read on each request, so edits show on refresh)."""
    return (_UI_DIR / name).read_text(encoding="utf-8")

@app.get("/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
def get_ui():
    return _read_ui("ui.html")


@app.get("/classic", response_class=HTMLResponse)
def get_classic_ui():
    """The previous single-page console, kept for comparison."""
    return _read_ui("ui_classic.html")


@app.get("/health")
def health():
    """Machine-readable liveness check (the client SDK's is_online() uses this)."""
    return {
        "status": "online",
        "service": "SecurePrompt AI",
        "version": app.version,
        "llm_provider": config.LLM_PROVIDER,
        "tier3_backend": backend_name(),
        "tier4_judge": judge_provider() or "not configured",
        "auth_required": bool(config.PROXY_API_KEY),
    }


@app.get("/v1/stats", dependencies=[Depends(require_api_key)])
def get_gateway_stats():
    stats = get_stats()
    stats["thresholds"] = {
        "block": config.DECISION_BLOCK_SCORE,
        "sanitize": config.DECISION_SANITIZE_SCORE,
        "tier1_block": config.TIER1_HEURISTIC_THRESHOLD,
    }
    return stats


@app.post("/v1/analyze", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def analyze_prompt_endpoint(req: AnalyzeRequest):
    try:
        return analyze(req.prompt, full_scan=req.full_scan)
    except GatewayError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def chat_completions(req: ChatCompletionRequest):
    if req.stream:
        raise HTTPException(status_code=400, detail="Streaming is not supported by the gateway yet; send stream=false.")
    if req.messages:
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
    elif req.prompt:
        messages = [{"role": "user", "content": req.prompt}]
    else:
        raise HTTPException(status_code=400, detail="Either 'messages' or 'prompt' field must be provided.")

    try:
        return process_chat_completion(
            messages,
            model=req.model or "default-protected-llm",
            options={"temperature": req.temperature, "max_tokens": req.max_tokens},
            trace=bool(req.gateway_trace),
        )
    except GatewayError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@app.get("/v1/logs", dependencies=[Depends(require_api_key)])
def get_request_logs(limit: int = 100, action: Optional[str] = None):
    if action is not None and action not in VALID_ACTIONS:
        raise HTTPException(status_code=400, detail=f"action must be one of {', '.join(VALID_ACTIONS)}")
    return get_logs(limit=limit, action_filter=action)


@app.get("/v1/review/queue", dependencies=[Depends(require_api_key)])
def get_pending_review_queue(limit: int = 50):
    return get_review_queue(limit=limit)


@app.post("/v1/review/submit", dependencies=[Depends(require_api_key)])
def submit_review_label(req: ReviewSubmitRequest):
    label = req.label.strip().lower()
    if label not in VALID_REVIEW_LABELS:
        raise HTTPException(status_code=400, detail=f"label must be one of {', '.join(VALID_REVIEW_LABELS)}")
    success = update_review_label(req.request_id, label)
    if not success:
        raise HTTPException(status_code=404, detail="Request ID not found in database.")
    return {"status": "success", "message": f"Label '{label}' recorded for request {req.request_id}"}


@app.post("/v1/retrain", dependencies=[Depends(require_api_key)])
def trigger_retraining():
    reviewed_items = get_reviewed_training_data()
    if not reviewed_items:
        return {"status": "notice", "message": "No human-reviewed prompts available for retraining."}

    retrain_res = retrain_with_feedback(reviewed_items)   # Tier 2
    init_vector_store()                                   # Tier 3 reference set picks up the new labels
    clear_cache()                                         # old verdicts must not be reused

    # Log retraining metrics to database
    log_retraining_run(
        dataset_size=retrain_res["dataset_size"],
        before_acc=retrain_res["before_metrics"]["accuracy"],
        after_acc=retrain_res["after_metrics"]["accuracy"],
        before_f1=retrain_res["before_metrics"]["f1_score"],
        after_f1=retrain_res["after_metrics"]["f1_score"]
    )

    return {
        "status": "success",
        "results": retrain_res
    }


@app.get("/v1/retrain/history", dependencies=[Depends(require_api_key)])
def get_retraining_history_endpoint(limit: int = 10):
    return get_retraining_history(limit=limit)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
