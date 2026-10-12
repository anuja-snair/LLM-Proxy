import os
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent

# Database Config
DB_PATH = os.getenv("PROXY_DB_PATH", str(BASE_DIR / "llm_proxy.db"))

# Machine Learning & Vector Storage Config
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
CLASSIFIER_PATH = MODEL_DIR / "tier2_classifier.joblib"
VECTORIZER_PATH = MODEL_DIR / "tier2_vectorizer.joblib"
ATTACK_VECTORS_PATH = MODEL_DIR / "attack_embeddings.npy"
ATTACK_PROMPTS_PATH = MODEL_DIR / "attack_prompts.json"

# Embedding Model
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Tier Confidence Thresholds
TIER1_HEURISTIC_THRESHOLD = 0.80      # Score >= 0.8 -> Block immediately
TIER2_MALICIOUS_THRESHOLD = 0.75      # Score >= 0.75 -> High confidence malicious
TIER2_BENIGN_THRESHOLD = 0.25         # Score <= 0.25 -> High confidence benign
TIER3_SIMILARITY_THRESHOLD = 0.68     # Cosine similarity >= 0.68 -> Block

# Decision Engine Policy Thresholds
DECISION_BLOCK_SCORE = 0.65           # Ensemble score >= 0.65 -> BLOCK
DECISION_SANITIZE_SCORE = 0.40        # Ensemble score >= 0.40 -> SANITIZE_AND_FORWARD

# Protected LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")  # "mock", "ollama", "gemini", "groq"
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3")
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:11434/api/generate")

# Rate Limiting & Gateway Settings
MAX_PROMPT_LENGTH = 10000
