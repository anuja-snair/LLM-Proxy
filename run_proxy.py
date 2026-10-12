import sys
import io
import os
import uvicorn
from pathlib import Path

# Fix Windows console UTF-8 output encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

# Add project base directory to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import config
from db.database import init_db
from pipeline.tier2_classifier import get_model
from pipeline.tier3_embedding import backend_name, current_thresholds, load_vector_store
from pipeline.tier4_llm_judge import judge_provider


def main():
    print("=" * 65)
    print("🛡️ SECUREPROMPT AI - PROMPT INJECTION PREVENTION SYSTEM")
    print("=" * 65)

    print("\n[1/3] Initializing SQLite Audit Database...")
    init_db()

    print("[2/3] Loading Tier 2 ML Classifier & Tier 3 Vector Store...")
    get_model()
    store = load_vector_store()
    print(f"      • Tier 3 embeddings    : {backend_name()} "
          f"({len(store['attack_prompts'])} attack / {len(store['benign_prompts'])} benign references)")
    limits = current_thresholds()
    print(f"        similarity limits: floor {limits['floor']:.3f} / full {limits['full']:.3f} / match {limits['match']:.3f}"
          f" - {limits['source']}")
    if not backend_name().startswith("sentence-transformers"):
        print("        (lexical fallback - run `pip install sentence-transformers` for semantic matching)")
    elif limits["source"].startswith("config.py"):
        print("        (these limits are untested guesses - run `python scripts/tune_tier3.py` to measure them)")
    print(f"      • Tier 4 judge         : {judge_provider() or 'not configured (borderline prompts use Tiers 1-3 only)'}")
    print(f"      • Protected LLM        : {config.LLM_PROVIDER}")
    if not config.PROXY_API_KEY:
        print("      • API key              : none (set PROXY_API_KEY before exposing this beyond localhost)")

    host = os.getenv("PROXY_HOST", "127.0.0.1")
    port = int(os.getenv("PROXY_PORT", "8000"))
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host

    print(f"[3/3] Launching FastAPI Gateway Service on http://{shown_host}:{port}")
    print(f"      • Web UI               : http://{shown_host}:{port}/")
    print(f"      • OpenAPI Specs & Docs : http://{shown_host}:{port}/docs")
    print(f"      • Analyze Endpoint     : http://{shown_host}:{port}/v1/analyze")
    print(f"      • OpenAI Chat Endpoint : http://{shown_host}:{port}/v1/chat/completions")

    print("=" * 65 + "\n")

    uvicorn.run("api.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
