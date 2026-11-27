# Experimental Results & Analysis
**Project:** Spelling-Robust & Multi-task Hate Speech Detection in Code-Mixed Bangla  
**Course:** NLP Lab (4288) | **Team:** NLP Nexus — Sadia Zaman (1018), Afifa Jahan (1003)

---

## 1. Datasets & Experimental Setup

Two public Bangla hate speech benchmarks were evaluated under identical preprocessing, class-weighted training, and evaluation metrics (Accuracy, Macro-Precision, Macro-Recall, and Macro-F1):

| Dataset | Script | Total Samples | Train / Val / Test | Hate % (Train) | Labels Used |
|---|---|---|---|---|---|
| **BanglaMultiHate** (`AridHasan/BanglaMultiHate`) | Bangla Script | 50,746 | 35,522 / 7,612 / 7,612 | 43.6% | Binary (`hate_binary`), Type (6), Severity (3), Target (5) |
| **BanTH** (`aplycaebous/BanTH`) | Romanized Banglish | 37,350 | 29,879 / 3,736 / 3,735 | 28.4% | Binary (`hate_binary`), 7 Target Categories |

All classical models were trained with balanced class weights (`class_weight="balanced"`) across 3 random seeds (`42, 123, 7`) and averaged.

---

## 2. In-Domain Classification Results

### 2.1 BanglaMultiHate (Bangla Script, Binary Hate Detection, Test N = 7,612)

| Model Family | Model | Features / Setup | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|---|---|
| **Transformer** | **BanglaBERT (Single-Task)** | `csebuetnlp/banglabert`, fp16, 3 epochs | **0.8043** | **0.8014** | **0.8052** | **0.8025** |
| **Classical ML** | **LR_char** | TF-IDF Char (2–4), 3 seeds | 0.7715 | 0.7679 | 0.7700 | 0.7687 |
| **Classical ML** | **SVM_char** | TF-IDF Char (2–4), 3 seeds | 0.7535 | 0.7495 | 0.7504 | 0.7499 |
| **Deep Learning** | **BiLSTM** | Trained from scratch, 3 seeds | 0.7468 ± 0.0027 | 0.7446 ± 0.0007 | 0.7383 ± 0.0068 | 0.7397 ± 0.0055 |
| **Classical ML** | **LR_word** | TF-IDF Word (1–2), 3 seeds | 0.6751 | 0.6717 | 0.6738 | 0.6721 |
| **Classical ML** | **SVM_word** | TF-IDF Word (1–2), 3 seeds | 0.6571 | 0.6524 | 0.6535 | 0.6528 |

> **RQ2 Answer (Classical ML vs. BiLSTM vs. BanglaBERT):**  
> Pre-trained **BanglaBERT** (`0.8025` Macro-F1) is the clear winner, outperforming the best Classical ML model (`LR_char`, `0.7687`) by **+3.38 Macro-F1 points** and `BiLSTM` (`0.7397`) by **+6.28 Macro-F1 points**. Notably, character-level TF-IDF (`LR_char`, `SVM_char`) outperforms a randomly initialized BiLSTM trained from scratch, highlighting the importance of subword/pre-trained representations for morphologically rich Bangla text.

### 2.2 Multi-Task vs. Single-Task BanglaBERT on BanglaMultiHate (RQ1)

To answer **RQ1** (*Does multi-task learning beat single-task models on the available labels?*), we compared three separate Single-Task BanglaBERT models against one shared **Multi-Task BanglaBERT** model predicting `hate_type` (6 classes), `severity` (3 classes), and `target` (5 classes) simultaneously:

| Task | Classes | Single-Task Acc | Single-Task Macro-F1 | Multi-Task Acc | Multi-Task Macro-F1 | Δ (MT − ST F1) |
|---|---|---|---|---|---|---|
| **hate_type** | 6 | **0.6992** | **0.5675** | 0.6888 | 0.5518 | `-0.0157` |
| **severity** | 3 | 0.7085 | 0.6298 | **0.7099** | **0.6398** | **`+0.0100`** |
| **target** | 5 | 0.6741 | 0.5791 | **0.6825** | **0.5855** | **`+0.0064`** |

> **RQ1 Analysis:**  
> - **Multi-Task Learning improves performance on 2 out of 3 tasks:** `severity` gains **+1.00 Macro-F1** (`0.6298` → `0.6398`) and `target` gains **+0.64 Macro-F1** (`0.5791` → `0.5855`), while also improving accuracy on both (`0.7099` and `0.6825`). Sharing representations helps the model learn correlated signals between *who is targeted* and *how severe the hate is*.  
> - **Slight trade-off on fine-grained `hate_type` (`-0.0157`):** With 6 imbalanced classes (including rare classes such as *Sexism* with 122 train samples and *Religious Hate* with 676 train samples), gradient competition from the other two heads slightly reduces minority-class recall on `hate_type`.  
> - **Efficiency win:** One shared Multi-Task BanglaBERT replaces three separate models (1/3rd the memory and inference cost) while matching or outperforming single-task models on `severity` and `target`.

### 2.2 BanTH (Romanized Banglish, Test N = 3,735)

| Model | Features | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|---|
| **LR_char** | TF-IDF Char (2–4) | 0.7925 | **0.7488** | **0.7736** | **0.7580** |
| **SVM_char** | TF-IDF Char (2–4) | **0.7946** | 0.7495 | 0.7680 | 0.7571 |
| **LR_word** | TF-IDF Word (1–2) | 0.7842 | 0.7371 | 0.7525 | 0.7436 |
| **SVM_word** | TF-IDF Word (1–2) | 0.7762 | 0.7255 | 0.7293 | 0.7273 |

### Key Findings (In-Domain)
1. **Character n-grams consistently outperform word n-grams:** On `BanglaMultiHate`, `LR_char` outperforms `LR_word` by **+9.66 Macro-F1 points** (`0.7687` vs. `0.6721`). On `BanTH`, `LR_char` outperforms `LR_word` by **+1.44 Macro-F1 points** (`0.7580` vs. `0.7436`).
2. **Linguistic explanation:** Bangla is morphologically rich with frequent inflectional suffixes and prefixes, while Romanized Banglish exhibits high orthographic variation (e.g., *kharap / khrap / kharab*). Word-level TF-IDF treats inflected or misspelled variants as separate out-of-vocabulary tokens, whereas character n-grams (`char_wb` 2–4) capture shared subword stems and offensive morphemes.
3. **Logistic Regression vs. LinearSVC:** Logistic Regression slightly outperforms LinearSVC across both word and character representations on both datasets.

---

## 3. Ablation 1: Effect of Rule-Based Banglish Normalization

| Dataset | Model | With Norm (Macro-F1) | Without Norm (Macro-F1) | Δ (With − Without) |
|---|---|---|---|---|
| **BanglaMultiHate** | LR_word | 0.6721 | 0.6721 | `0.0000` |
| **BanTH** | LR_word | 0.7436 | 0.7464 | `-0.0028` |
| **BanTH** | LR_char | 0.7580 | 0.7590 | `-0.0010` |
| **BanTH** | SVM_word | 0.7273 | 0.7295 | `-0.0022` |
| **BanTH** | SVM_char | 0.7571 | 0.7553 | `+0.0018` |

### Analysis
- On **BanglaMultiHate**, normalization has **zero effect (`Δ = 0.0000`)** because the corpus consists of standard Bangla-script comments rather than Romanized Banglish.
- On **BanTH** (which is Romanized Banglish), a small rule-based dictionary (~20 canonical mappings) produces negligible differences (`-0.0028` to `+0.0018`). In word-level models, collapsing surface variants slightly reduces Macro-F1 (`-0.0028`), suggesting that distinct spelling variants in social media comments can carry subtle pragmatic or stylistic signals, and a small static lexicon cannot cover the long tail of creative Banglish spellings.

---

## 4. Ablation 2: Robustness to Synthetic Spelling Noise

To evaluate resilience against adversarial obfuscation and typos (e.g., `a→@`, `i→1`, character deletion), synthetic noise was injected into the test sets at **10%** and **20%** character perturbation rates.

| Dataset | Model | 0% Noise (Clean) | 10% Noise | 20% Noise | Total Drop (0% → 20%) |
|---|---|---|---|---|---|
| **BanglaMultiHate** | LR_word | 0.6721 | 0.6482 | 0.6406 | `-0.0315` |
| **BanTH** | LR_word | 0.7436 | 0.7015 | 0.6625 | `-0.0811` |
| **BanTH** | LR_char | **0.7580** | **0.7396** | **0.7222** | **`-0.0358`** |

### Analysis
- On `BanTH`, **word-level TF-IDF (`LR_word`) suffers an 8.11-point Macro-F1 drop** at 20% character noise, whereas **character-level TF-IDF (`LR_char`) drops by only 3.58 points**—making character n-grams **more than 2× more robust** to spelling obfuscation.
- This confirms that subword/character representations provide strong built-in defense against adversarial letter substitution and deletion.

---

## 5. Cross-Dataset Generalization (`BanglaMultiHate` ↔ `BanTH`)

To test real-world generalization across datasets and scripts, models trained on one dataset were evaluated zero-shot on the other using `LR_char`:

| Train Dataset | Test Dataset | Accuracy | Macro-F1 |
|---|---|---|---|
| **BanglaMultiHate (Bangla)** | **BanTH (Banglish Text)** | 0.7157 | **0.4171** |
| **BanglaMultiHate (Bangla)** | **BanTH (Bangla Script col)** | 0.6819 | **0.6547** |
| **BanTH (Banglish)** | **BanglaMultiHate (Bangla)** | 0.5637 | **0.3605** |

### Analysis
1. **Severe cross-script collapse:** Training on Bangla script (`BanglaMultiHate`) and testing on Romanized Banglish (`BanTH`) causes Macro-F1 to drop from `0.7687` (in-domain) to **`0.4171`**, while training on Banglish and testing on Bangla script drops to **`0.3605`**. Because the character vocabularies (Unicode Bengali vs. Latin ASCII) do not overlap, models fall back toward majority-class predictions.
2. **Isolating Script Mismatch vs. Domain Shift:** When the exact same `BanTH` test comments are evaluated using their **Bangla-script (`bangla`) column**, the `BanglaMultiHate`-trained model immediately recovers **+23.76 Macro-F1 points** (`0.4171` → `0.6547`). The remaining gap between in-domain (`0.7687`) and cross-dataset same-script (`0.6547`) reflects domain and annotation-guideline differences between the two corpora.

---

## 6. Error Analysis

On `BanTH` (`LR_char`, Test N = 3,735; 775 misclassified comments):
- **Transliterated / Code-mixed:** `427` errors (**55.1%** of all errors) — mixed Latin + non-Latin tokens and informal Banglish phrasing remain the primary source of mistakes.
- **Emoji-heavy (`≥2` emojis):** `81` errors (**10.5%** of all errors) — sarcasm or hostility expressed via emojis alongside neutral text.
- **Sarcastic markers:** `6` errors (**0.8%** of all errors).

*(Note: On `BanglaMultiHate`, heuristic keyword/emoji error counters returned 0% because the dataset is exclusively in Bangla script and emojis were pre-converted to text tokens prior to error logging; qualitative inspection can be performed directly on `results/error_analysis_LR_char.csv`.)*

---

## 7. Generated Figures & Artifacts

- **BanglaMultiHate:**
  - Results table: `results/results_table.csv`
  - Confusion matrices: `results/figures/{LR_char,SVM_char,LR_word,SVM_word}_cm.png`
  - Noise robustness plot: `results/figures/robustness.png`
- **BanTH & Cross-Dataset:**
  - Results & ablations: `results/banth/banth_results_table.csv`, `results/banth/banth_norm_ablation.csv`, `results/banth/banth_cross_dataset.csv`
  - Confusion matrices: `results/banth/figures/{LR_char,SVM_char,LR_word,SVM_word}_cm.png`
  - Noise robustness plot (`LR_word` vs `LR_char`): `results/banth/figures/banth_robustness.png`

---

## 8. Completion Status

All planned experiments across both **CPU (Classical ML, Normalization Ablation, Noise Robustness, Cross-Dataset Generalization)** and **GPU (BiLSTM, BanglaBERT Single-Task, BanglaBERT Multi-Task)** have been executed and verified. The Colab GPU outputs (`results.zip`) contain all deep-learning confusion matrices (`bilstm_cm.png`, `banglabert_st_*.png`, `banglabert_mt_*.png`) and CSV/JSON summaries.
