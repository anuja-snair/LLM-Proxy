import sys
import io
import os
import uvicorn
from pathlib import Path

# Fix Windows console UTF-8 output encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add project base directory to sys.path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from db.database import init_db
from pipeline.tier2_classifier import get_model
from pipeline.tier3_embedding import load_vector_store

def main():
    print("=" * 65)
    print("🛡️ SECUREPROMPT AI - PROMPT INJECTION PREVENTION SYSTEM")
    print("=" * 65)
    
    print("\n[1/3] Initializing SQLite Audit Database...")
    init_db()
    
    print("[2/3] Loading Tier 2 ML Classifier & Tier 3 Vector Store...")
    get_model()
    load_vector_store()
    
    host = os.getenv("PROXY_HOST", "127.0.0.1")
    port = int(os.getenv("PROXY_PORT", "8000"))
    
    print(f"[3/3] Launching FastAPI Gateway Service on http://127.0.0.1:{port}")
    print(f"      • OpenAPI Specs & Docs : http://127.0.0.1:{port}/docs")
    print(f"      • Analyze Endpoint     : http://127.0.0.1:{port}/v1/analyze")
    print(f"      • OpenAI Chat Endpoint : http://127.0.0.1:{port}/v1/chat/completions")

    print("=" * 65 + "\n")
    
    uvicorn.run("api.main:app", host=host, port=port, reload=False)

if __name__ == "__main__":
    main()
