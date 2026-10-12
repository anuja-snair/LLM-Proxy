"""
Test environment: imported first by every test module. Points the project at
throw-away copies of the model, data and database folders so running the tests
never touches your real models/, data/ or llm_proxy.db.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "LLMPROXY_TEST_DIR" not in os.environ:
    tmp = Path(tempfile.mkdtemp(prefix="llmproxy_test_"))
    shutil.copytree(ROOT / "data", tmp / "data")
    feedback = tmp / "data" / "feedback.jsonl"
    if feedback.exists():
        feedback.unlink()
    os.environ.update({
        "LLMPROXY_TEST_DIR": str(tmp),
        "PROXY_MODEL_DIR": str(tmp / "models"),
        "PROXY_DATA_DIR": str(tmp / "data"),
        "PROXY_DB_PATH": str(tmp / "test.db"),
        "EMBEDDING_BACKEND": "lexical",     # deterministic and offline
        "LLM_PROVIDER": "mock",
        "JUDGE_PROVIDER": "off",
        "PROXY_API_KEY": "",
        "RATE_LIMIT_PER_MINUTE": "0",
        "EXPOSE_BLOCK_REASON": "true",
        "LLM_FALLBACK_TO_MOCK": "false",
    })
