"""
run_banth_experiments.py – Experiments on BanTH (37,350 Romanized Banglish comments):
  1. In-domain Classical ML (LR/SVM × word/char × 3 seeds)
  2. Normalization Ablation (With vs Without Banglish spelling normalization)
  3. Noise Robustness (0%, 10%, 20% character noise)
  4. Cross-dataset Generalization (BanglaMultiHate <-> BanTH)
  5. Error Analysis
"""

import os, sys, time, json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from datasets import load_dataset
from config import RESULTS_DIR, DATA_DIR, SEEDS
from preprocessing import preprocess_dataframe
from classical_ml import train_and_evaluate_classical, build_tfidf_pipeline
from evaluation import (
    compute_metrics, build_results_table, plot_confusion_matrix,
    plot_robustness, error_analysis
)
from ablation import ablation_robustness, cross_dataset_eval

BANTH_RESULTS_DIR = os.path.join(RESULTS_DIR, "banth")
BANTH_FIG_DIR     = os.path.join(BANTH_RESULTS_DIR, "figures")


def main():
    t0 = time.time()
    os.makedirs(BANTH_RESULTS_DIR, exist_ok=True)
    os.makedirs(BANTH_FIG_DIR, exist_ok=True)

    # ── 1. Load BanTH (cached offline) ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: Loading BanTH (Transliterated Banglish)")
    print("=" * 60)
    ds = load_dataset("aplycaebous/BanTH")
    train_raw = ds["train"].to_pandas().rename(columns={"Text": "text", "Label": "hate_binary"})
    val_raw   = ds["validation"].to_pandas().rename(columns={"Text": "text", "Label": "hate_binary"})
    test_raw  = ds["test"].to_pandas().rename(columns={"Text": "text", "Label": "hate_binary"})

    for name, d in [("train", train_raw), ("val", val_raw), ("test", test_raw)]:
        d.dropna(subset=["text", "hate_binary"], inplace=True)
        d["hate_binary"] = d["hate_binary"].astype(int)
        d.reset_index(drop=True, inplace=True)
        print(f"  {name:5s}: {len(d):,} rows | hate={int(d['hate_binary'].sum()):,} ({100*d['hate_binary'].mean():.1f}%)")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Preprocessing (with Banglish normalization)")
    print("=" * 60)
    train_df = preprocess_dataframe(train_raw, text_col="text", normalize_spelling=True)
    val_df   = preprocess_dataframe(val_raw,   text_col="text", normalize_spelling=True)
    test_df  = preprocess_dataframe(test_raw,  text_col="text", normalize_spelling=True)

    # ── 3. In-domain Classical ML ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Classical ML on BanTH (3 seeds)")
    print("=" * 60)
    all_results = train_and_evaluate_classical(
        train_df, val_df, test_df,
        text_col="text", label_col="hate_binary", seeds=SEEDS
    )

    for model_name, res in all_results.items():
        plot_confusion_matrix(
            res["true_labels"], res["test_predictions"],
            label_names=["Non-Hate", "Hate"],
            title=f"BanTH {model_name} – Test CM",
            save_path=os.path.join(BANTH_FIG_DIR, f"{model_name}_cm.png")
        )

    # ── 4. Normalization Ablation on BanTH ────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Normalization Ablation on BanTH (With vs. Without)")
    print("=" * 60)
    train_no_norm = preprocess_dataframe(train_raw, text_col="text", normalize_spelling=False)
    val_no_norm   = preprocess_dataframe(val_raw,   text_col="text", normalize_spelling=False)
    test_no_norm  = preprocess_dataframe(test_raw,  text_col="text", normalize_spelling=False)

    no_norm_res = train_and_evaluate_classical(
        train_no_norm, val_no_norm, test_no_norm,
        text_col="text", label_col="hate_binary", seeds=[42]
    )

    norm_rows = []
    for m in ["LR_word", "LR_char", "SVM_word", "SVM_char"]:
        f1_with    = all_results[m]["test"]["macro_f1"]
        f1_without = no_norm_res[m]["test"]["macro_f1"]
        norm_rows.append({
            "Model": m,
            "With_Norm_F1": f1_with,
            "Without_Norm_F1": f1_without,
            "Delta": round(f1_with - f1_without, 4),
        })
    norm_df = pd.DataFrame(norm_rows)
    print("\nNormalization Ablation (BanTH):")
    print(norm_df.to_string(index=False))
    norm_df.to_csv(os.path.join(BANTH_RESULTS_DIR, "banth_norm_ablation.csv"), index=False)

    # ── 5. Noise Robustness Ablation (LR_word & LR_char) ──────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: Noise Robustness Ablation on BanTH")
    print("=" * 60)
    lr_word_pipe = build_tfidf_pipeline("lr", "word", seed=42)
    lr_word_pipe.fit(train_df["text"].tolist(), train_df["hate_binary"].tolist())

    lr_char_pipe = build_tfidf_pipeline("lr", "char", seed=42)
    lr_char_pipe.fit(train_df["text"].tolist(), train_df["hate_binary"].tolist())

    noise_word = ablation_robustness(
        train_df, val_df, test_df, text_col="text", label_col="hate_binary",
        predict_fn=lambda d: lr_word_pipe.predict(d["text"].tolist()).tolist()
    )
    noise_char = ablation_robustness(
        train_df, val_df, test_df, text_col="text", label_col="hate_binary",
        predict_fn=lambda d: lr_char_pipe.predict(d["text"].tolist()).tolist()
    )

    plot_data = {
        k: {"LR_word": noise_word[k]["macro_f1"], "LR_char": noise_char[k]["macro_f1"]}
        for k in noise_word
    }
    plot_robustness(
        plot_data, model_names=["LR_word", "LR_char"],
        save_path=os.path.join(BANTH_FIG_DIR, "banth_robustness.png")
    )

    # ── 6. Cross-Dataset Generalization (BanglaMultiHate <-> BanTH) ───────────
    print("\n" + "=" * 60)
    print("STEP 6: Cross-Dataset Generalization")
    print("=" * 60)
    bmh_train_path = os.path.join(DATA_DIR, "train.csv")
    bmh_test_path  = os.path.join(DATA_DIR, "test.csv")
    cross_rows = []

    if os.path.exists(bmh_train_path) and os.path.exists(bmh_test_path):
        bmh_train = preprocess_dataframe(pd.read_csv(bmh_train_path), text_col="text", normalize_spelling=True)
        bmh_test  = preprocess_dataframe(pd.read_csv(bmh_test_path),  text_col="text", normalize_spelling=True)

        # Direction A: Train on BanglaMultiHate (Bangla script) -> Test on BanTH (Banglish)
        bmh_char_pipe = build_tfidf_pipeline("lr", "char", seed=42)
        bmh_char_pipe.fit(bmh_train["text"].tolist(), bmh_train["hate_binary"].tolist())
        res_a_banglish = cross_dataset_eval(
            lambda d: bmh_char_pipe.predict(d["text"].tolist()).tolist(),
            test_df, text_col="text", label_col="hate_binary"
        )
        cross_rows.append({
            "Train_Dataset": "BanglaMultiHate (Bangla)",
            "Test_Dataset":  "BanTH (Banglish Text)",
            "Model":         "LR_char",
            "Accuracy":      res_a_banglish["accuracy"],
            "Macro_F1":      res_a_banglish["macro_f1"],
        })

        # Direction A2: Train on BanglaMultiHate (Bangla script) -> Test on BanTH (bangla column)
        if "bangla" in test_raw.columns:
            banth_bn_test = test_raw.copy()
            banth_bn_test["text"] = banth_bn_test["bangla"].fillna("").astype(str)
            banth_bn_test = preprocess_dataframe(banth_bn_test, text_col="text", normalize_spelling=False)
            res_a_bangla = cross_dataset_eval(
                lambda d: bmh_char_pipe.predict(d["text"].tolist()).tolist(),
                banth_bn_test, text_col="text", label_col="hate_binary"
            )
            cross_rows.append({
                "Train_Dataset": "BanglaMultiHate (Bangla)",
                "Test_Dataset":  "BanTH (Bangla Script col)",
                "Model":         "LR_char",
                "Accuracy":      res_a_bangla["accuracy"],
                "Macro_F1":      res_a_bangla["macro_f1"],
            })

        # Direction B: Train on BanTH (Banglish) -> Test on BanglaMultiHate (Bangla script)
        res_b = cross_dataset_eval(
            lambda d: lr_char_pipe.predict(d["text"].tolist()).tolist(),
            bmh_test, text_col="text", label_col="hate_binary"
        )
        cross_rows.append({
            "Train_Dataset": "BanTH (Banglish)",
            "Test_Dataset":  "BanglaMultiHate (Bangla)",
            "Model":         "LR_char",
            "Accuracy":      res_b["accuracy"],
            "Macro_F1":      res_b["macro_f1"],
        })

        cross_df = pd.DataFrame(cross_rows)
        print("\nCross-Dataset Generalization Summary:")
        print(cross_df.to_string(index=False))
        cross_df.to_csv(os.path.join(BANTH_RESULTS_DIR, "banth_cross_dataset.csv"), index=False)

    # ── 7. Final Table & Error Analysis ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 7: BanTH Results Table & Error Analysis")
    print("=" * 60)
    table = build_results_table(all_results, split="test")
    print("\n" + table.to_string(index=False))
    table.to_csv(os.path.join(BANTH_RESULTS_DIR, "banth_results_table.csv"), index=False)

    best_model = table.iloc[0]["Model"]
    best_res   = all_results[best_model]
    error_analysis(
        test_raw,  # use raw test text so emojis/Banglish are preserved for inspection!
        y_true=best_res["true_labels"],
        y_pred=best_res["test_predictions"],
        text_col="text",
        save_path=os.path.join(BANTH_RESULTS_DIR, f"banth_error_analysis_{best_model}.csv"),
    )

    elapsed = time.time() - t0
    print(f"\n[banth] ✓ All BanTH experiments done in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
