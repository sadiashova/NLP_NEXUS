
# NLP Nexus – Bangla Hate Speech Detection

> **NLP Lab (4288) | Team: NLP Nexus**
> Sadia Zaman (1018) · Afifa Jahan (1003)

## Research

**Title:** Spelling-Robust Hate Speech Detection in Code-Mixed Bangla: Comparing Classical ML and Transformer Models  
**Extended Plan:** Multi-task Hate Speech Detection in Code-mixed Bangla (Hate Type + Severity + Target)

---

## Project Structure

```
NLP_NEXUS/
├── src/
│   ├── config.py              # All hyperparameters and paths
│   ├── preprocessing.py       # Unicode norm, emoji→text, Banglish cleanup, noise injection
│   ├── data_loader.py         # Load BanglaMultiHate / BanTH, unify labels, split
│   ├── classical_ml.py        # TF-IDF + LR/SVM (multi-seed)
│   ├── bilstm_model.py        # BiLSTM from scratch
│   ├── transformer_model.py   # BanglaBERT single-task + multi-task heads
│   ├── ablation.py            # Normalization, noise robustness, MT vs ST
│   ├── evaluation.py          # Metrics, confusion matrix, error analysis
│   └── run_experiments.py     # Master orchestration script
├── notebooks/
│   └── bangla_hate_speech_kaggle.py  # 🔑 Self-contained Kaggle notebook
├── data/                      # Saved train/val/test splits (auto-generated)
├── results/                   # CSVs, plots, JSON results (auto-generated)
├── checkpoints/               # Model checkpoints (auto-generated)
└── requirements.txt
```

---

## Datasets

| Dataset | Size | Labels | Source |
|---|---|---|---|
| **BanglaMultiHate** (primary) | ~50,700 | hate_type, severity, target | HuggingFace: `AridHasan/BanglaMultiHate` |
| **BanTH** (fallback) | 37,350 | hate/non-hate + 7 target groups | HuggingFace: `aplycaebous/BanTH` |

---

## Models

| Level | Model | Role |
|---|---|---|
| Baseline | TF-IDF + LR/SVM (word & char n-grams) | Lower bound |
| Deep Learning | BiLSTM (trained from scratch) | Mid-level |
| Transformer | BanglaBERT (single-task) | Main baseline |
| Transformer | BanglaBERT (multi-task: hate_type + severity + target) | Main system (RQ1) |

---

## Research Questions

- **RQ1:** Does multi-task learning beat single-task on the available labels?
- **RQ2:** Among Classical ML, BiLSTM, and BanglaBERT, which works best?
- **RQ3:** Where does the best model fail? (implicit, sarcastic, emoji-heavy, transliterated)

---

## Running on Kaggle (Recommended)

1. Go to [kaggle.com/code](https://kaggle.com/code) → **+ New Notebook**
2. Click **File → Import Notebook** → upload `notebooks/bangla_hate_speech_kaggle.py`
3. **Settings → Accelerator → GPU T4 x2**
4. **Settings → Internet → On**
5. **Run All**

> The notebook is fully self-contained. It installs dependencies, downloads data from HuggingFace, trains all models, and saves all results to `/kaggle/working/results/`.

---

## Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (needs GPU for transformers)
cd NLP_NEXUS
python src/run_experiments.py

# Debug mode (tiny subset, fast)
python src/run_experiments.py --debug

# Skip transformer (CPU only)
python src/run_experiments.py --skip-transformer

# Use local data file
python src/run_experiments.py --local-data data/my_dataset.csv
```

---

## Ablations

| Experiment | What it tests |
|---|---|
| With vs. Without normalization | Does Banglish spelling normalization help? |
| Noise 0% / 10% / 20% | Robustness to synthetic spelling noise |
| Multi-task vs. Single-task | RQ1: Does MTL beat single-task BanglaBERT? |
| Cross-dataset | Generalization: train on A, test on B |

---

## Evaluation Metrics

- **Primary:** Macro-F1 (handles class imbalance)
- **Secondary:** Accuracy, Precision, Recall
- **Per-class F1 + Confusion Matrix**
- **Stability:** Mean ± Std over 3 seeds (classical/BiLSTM), 1 seed (transformers)

---

## Ethical Notes

- Public data only; no new annotation or user identification.
- Offensive content quoted in reports only when analytically necessary.
- Class imbalance handled with class weights throughout.
