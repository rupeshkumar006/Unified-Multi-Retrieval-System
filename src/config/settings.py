import os
import sys
from pathlib import Path

# Disable tqdm / transformers progress bars to prevent Windows [Errno 22] Invalid argument on sys.stderr.flush()
os.environ["TQDM_DISABLE"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# Protect sys.stdout.flush() and sys.stderr.flush() against Windows closed/redirected handle [Errno 22]
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "flush"):
        _orig_flush = _stream.flush
        def _make_safe_flush(orig_f):
            def safe_flush():
                try:
                    orig_f()
                except Exception:
                    pass
            return safe_flush
        _stream.flush = _make_safe_flush(_orig_flush)

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Data & Models Directories
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATABASE_DIR = DATA_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "metadata.db"
INDEX_PATH = DATA_DIR / "indices" / "faiss.index"

MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
for directory in [DATA_DIR, UPLOAD_DIR, DATABASE_DIR, MODELS_DIR, LOGS_DIR, INDEX_PATH.parent, MODELS_DIR / "easyocr"]:
    directory.mkdir(parents=True, exist_ok=True)

# Configuration Parameters
DEFAULT_CHUNK_SIZE = 500  # Default character limit per chunk
DEFAULT_CHUNK_OVERLAP = 100  # Overlap between consecutive chunks
MAX_CHUNK_LENGTH = 1000  # Absolute maximum limit for a single chunk

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
WHISPER_MODEL_NAME = "base"

# OCR Settings
OCR_USE_GPU = False  # EasyOCR CPU execution by default
OCR_EASYOCR_MODEL_DIR = MODELS_DIR / "easyocr"

SUPPORTED_LANGUAGES = {
    "en": "English",
    "ta": "Tamil"
}

# Configurable Upload limits in MB
MAX_PDF_SIZE_MB = 100
MAX_DOCX_SIZE_MB = 50
MAX_IMAGE_SIZE_MB = 20
MAX_AUDIO_SIZE_MB = 200

# Upload Limits (in bytes)
UPLOAD_LIMITS = {
    "pdf": MAX_PDF_SIZE_MB * 1024 * 1024,
    "docx": MAX_DOCX_SIZE_MB * 1024 * 1024,
    "image": MAX_IMAGE_SIZE_MB * 1024 * 1024,
    "audio": MAX_AUDIO_SIZE_MB * 1024 * 1024
}

# Logging settings
LOG_FILE_PATH = LOGS_DIR / "app.log"

# Retrieval Configs
MAX_QUERY_LENGTH = 500
DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.70

# Configurable Hybrid Ranking Weights
RETRIEVAL_WEIGHTS = {
    "embedding": 0.55,
    "keyword": 0.20,
    "entity": 0.15,
    "document": 0.10
}

# LLM Configs
LLM_MODEL_NAME = "qwen2.5:3b"
PROMPT_VERSION = "1.0"

# Ollama Runtime Settings
LLM_RUNTIME_MODE = "cpu"  # "auto", "gpu", "cpu"
LLM_RUNTIME_PROFILE = "BALANCED"  # "LOW_MEMORY", "BALANCED", "QUALITY"
AUTO_CPU_FALLBACK = True

OLLAMA_PROFILES = {
    "LOW_MEMORY": {
        "num_ctx": 1024,
        "num_predict": 200
    },
    "BALANCED": {
        "num_ctx": 4096,
        "num_predict": 300
    },
    "QUALITY": {
        "num_ctx": 8192,
        "num_predict": 500
    }
}

OLLAMA_OPTIONS = {
    "temperature": 0.0,
    "num_predict": OLLAMA_PROFILES[LLM_RUNTIME_PROFILE]["num_predict"],
    "num_ctx": OLLAMA_PROFILES[LLM_RUNTIME_PROFILE]["num_ctx"],
    "num_gpu": -1,
    "seed": 42
}

# Derived dynamic context character budget limit (approx. 4 characters per token)
MAX_CONTEXT_CHARACTERS = OLLAMA_OPTIONS["num_ctx"] * 4


# Phase II: EvidenceGuard verification (not yet connected to the answer flow;
# integration into llm_manager.py is planned for the 2nd review)
EVIDENCEGUARD_MODEL_PATH = BASE_DIR / "evidenceguard" / "models" / "evidenceguard"
VERIFICATION_ALPHA = 0.05          # risk level: 0.01 strict, 0.05 normal, 0.10 relaxed
VERIFICATION_TOP_K_EVIDENCE = 3    # evidence sentences per claim
USE_LEGACY_VALIDATOR = True        # keep the Phase I ResponseValidator until integration
