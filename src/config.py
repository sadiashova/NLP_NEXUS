"""
config.py – Central configuration for the NLP Nexus experiment.
Research: Spelling-Robust & Multi-task Hate Speech Detection in Code-Mixed Bangla
Team: NLP Nexus | NLP Lab (4288)
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR  = os.path.join(BASE_DIR, "checkpoints")

# ─── Dataset ──────────────────────────────────────────────────────────────────
# Primary: BanglaMultiHate  (HuggingFace: AridHasan/BanglaMultiHate)
# Fallback: BanTH            (HuggingFace: aplycaebous/BanTH)
PRIMARY_DATASET   = "AridHasan/BanglaMultiHate"
FALLBACK_DATASET  = "aplycaebous/BanTH"

LABEL_COLUMNS = {
    "BanglaMultiHate": {
        "hate_type": "label",          # adjust to actual column names after loading
        "severity":  "severity",
        "target":    "target",
    },
    "BanTH": {
        "hate_binary": "label",
        "target":      "category",
    }
}

# ─── Splits ───────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ─── Transformer ──────────────────────────────────────────────────────────────
BANGLABERT_MODEL  = "csebuetnlp/banglabert"
XLM_ROBERTA_MODEL = "xlm-roberta-base"
MAX_SEQ_LEN       = 128
BATCH_SIZE        = 16
LEARNING_RATE     = 2e-5
NUM_EPOCHS        = 3
WARMUP_RATIO      = 0.1
WEIGHT_DECAY      = 0.01
FP16              = True          # set False if no CUDA fp16

# ─── Classical ML ─────────────────────────────────────────────────────────────
TFIDF_WORD_NGRAM = (1, 2)
TFIDF_CHAR_NGRAM = (2, 4)
TFIDF_MAX_FEAT   = 50_000

# ─── BiLSTM ───────────────────────────────────────────────────────────────────
BILSTM_EMBED_DIM  = 128
BILSTM_HIDDEN_DIM = 256
BILSTM_DROPOUT    = 0.3
BILSTM_EPOCHS     = 10
BILSTM_LR         = 1e-3

# ─── Noise Injection (robustness test) ────────────────────────────────────────
NOISE_RATES = [0.10, 0.20]        # 10 % and 20 % character noise

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEEDS = [42, 123, 7]              # 3 seeds for classical / BiLSTM; 1 for Transformers
TRANSFORMER_SEEDS = [42]
