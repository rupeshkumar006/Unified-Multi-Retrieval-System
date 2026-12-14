"""Shared paths, labels and hyperparameters for EvidenceGuard training scripts."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
EG_DIR = REPO_ROOT / "evidenceguard"

DATASETS_DIR = EG_DIR / "datasets"          # generated CSVs (git-ignored)
RAW_DIR = DATASETS_DIR / "raw"              # prepared FEVER + perturbed data
SPLITS_DIR = DATASETS_DIR / "splits"        # train / val / calibration / test
LABELS_DIR = DATASETS_DIR / "labels"        # hand-labelled files from labelling_app.py
MODELS_DIR = EG_DIR / "models"              # trained weights (git-ignored)
MODEL_OUTPUT_DIR = MODELS_DIR / "evidenceguard"
RESULTS_DIR = EG_DIR / "results"            # metrics, tables and charts for the review

FEVER_DIR = RAW_DIR / "fever"
PERTURBED_CSV = RAW_DIR / "perturbed_own.csv"

TEMPERATURE_FILE = "temperature.json"       # saved inside MODEL_OUTPUT_DIR
RISK_CONFIG_FILE = "risk_config.json"       # saved inside MODEL_OUTPUT_DIR

# ---------------------------------------------------------------------------
# Labels (shared with src/verification)
# ---------------------------------------------------------------------------
SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NEI = "NOT_ENOUGH_EVIDENCE"
LABELS = [SUPPORTED, CONTRADICTED, NEI]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
# FEVER in NLI format (Nie et al., 2019). In this copy "premise" holds the CLAIM
# and "hypothesis" holds the EVIDENCE, and its "test" split has no labels, so the
# labelled "dev" split is divided into calibration and test sets.
FEVER_HF_DATASET = "pietrolesci/nli_fever"
FEVER_LABEL_MAP = {
    "SUPPORTS": SUPPORTED,
    "REFUTES": CONTRADICTED,
    "NOT ENOUGH INFO": NEI,
}

# ---------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------
# Same multilingual MiniLM family used for Phase I embeddings, so Tamil can be
# added later with more data only.
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Ready-made NLI model used as a baseline and as a stand-in before training.
BASELINE_NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"

MAX_LENGTH = 256
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 2
LEARNING_RATE = 3e-5
NUM_EPOCHS = 3
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
SEED = 42

# ---------------------------------------------------------------------------
# Risk control
# ---------------------------------------------------------------------------
ALPHAS = [0.01, 0.05, 0.10]
DEFAULT_ALPHA = 0.05


def ensure_dirs() -> None:
    for d in (DATASETS_DIR, RAW_DIR, SPLITS_DIR, LABELS_DIR, MODELS_DIR, RESULTS_DIR, FEVER_DIR):
        d.mkdir(parents=True, exist_ok=True)
