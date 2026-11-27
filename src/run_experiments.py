"""
run_experiments.py – Master orchestration script.
Runs all experiments end-to-end: data loading, preprocessing,
classical ML, BiLSTM, single-task BanglaBERT, multi-task BanglaBERT,
ablations, and result reporting.

Usage (from NLP_NEXUS/ root):
    python src/run_experiments.py [--local-data path/to/data.csv] [--debug]
"""

import os, sys, argparse, json, time
import pandas as pd
import numpy as np

# Add src/ to path so relative imports work
sys.path.insert(0, os.path.dirname(__file__))

from config import RESULTS_DIR, CHECKPOINT_DIR, SEEDS, TRANSFORMER_SEEDS
from data_loader import load_dataset, make_splits, save_splits
from preprocessing import preprocess_dataframe
from evaluation import (
    build_results_table, plot_confusion_matrix,
    error_analysis, save_results, plot_robustness
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--local-data", default=None,
                   help="Path to local CSV/JSON dataset file")
    p.add_argument("--use-splits", action="store_true",
                   help="Load pre-saved splits from data/ instead of re-processing")
    p.add_argument("--debug", action="store_true",
                   help="Run with tiny subset for fast testing")
    p.add_argument("--skip-transformer", action="store_true",
                   help="Skip transformer training (use if no GPU)")
    p.add_argument("--model", default="banglabert",
                   choices=["banglabert", "xlm-roberta"],
                   help="Transformer backbone")
    return p.parse_args()


def main():
    args  = parse_args()
    t0    = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    all_results   = {}  # all model results
    all_results_v = {}  # val-split results

    # ── 1. Data Loading ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Data Loading")
    print("="*60)

    if args.use_splits:
        from data_loader import load_splits
        train_raw, val_raw, test_raw = load_splits()
        dataset_name = "saved_splits"
    else:
        df, dataset_name = load_dataset(local_path=args.local_data)
        if args.debug:
            df = df.sample(min(500, len(df)), random_state=42).reset_index(drop=True)
            print(f"[main] DEBUG mode: using {len(df)} samples")

        train_raw, val_raw, test_raw = make_splits(df)
        save_splits(train_raw, val_raw, test_raw)

    print(f"\nDataset: {dataset_name}")
    print(f"Train: {len(train_raw):,} | Val: {len(val_raw):,} | Test: {len(test_raw):,}")

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Preprocessing")
    print("="*60)

    train_df = preprocess_dataframe(train_raw, normalize_spelling=True)
    val_df   = preprocess_dataframe(val_raw,   normalize_spelling=True)
    test_df  = preprocess_dataframe(test_raw,  normalize_spelling=True)

    # Keep raw (without normalization) for ablation
    train_raw_no_norm = preprocess_dataframe(train_raw, normalize_spelling=False)
    val_raw_no_norm   = preprocess_dataframe(val_raw,   normalize_spelling=False)
    test_raw_no_norm  = preprocess_dataframe(test_raw,  normalize_spelling=False)

    # Determine label columns
    label_col = "hate_binary"
    task_label_cols = {}
    for col in ["hate_type_enc", "severity_enc", "target_enc"]:
        if col in train_df.columns:
            task = col.replace("_enc", "")
            task_label_cols[task] = col

    print(f"Binary label col: {label_col}")
    print(f"Multi-task cols:  {task_label_cols}")
    print(f"Class distribution (train):\n{train_df[label_col].value_counts()}")

    # ── 3. Classical ML ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Classical ML (TF-IDF + LR/SVM)")
    print("="*60)

    from classical_ml import train_and_evaluate_classical
    classical_results = train_and_evaluate_classical(
        train_df, val_df, test_df,
        text_col="text", label_col=label_col, seeds=SEEDS
    )
    all_results.update(classical_results)

    # Save confusion matrices
    for model_name, res in classical_results.items():
        plot_confusion_matrix(
            res["true_labels"], res["test_predictions"],
            title=f"{model_name} – Test Confusion Matrix",
            save_path=os.path.join(RESULTS_DIR, "figures", f"{model_name}_cm.png")
        )

    # ── 4. BiLSTM ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: BiLSTM")
    print("="*60)

    try:
        from bilstm_model import train_bilstm
        bilstm_result = train_bilstm(
            train_df, val_df, test_df,
            text_col="text", label_col=label_col, seeds=SEEDS
        )
        all_results["BiLSTM"] = bilstm_result
        plot_confusion_matrix(
            bilstm_result["true_labels"], bilstm_result["test_predictions"],
            title="BiLSTM – Test Confusion Matrix",
            save_path=os.path.join(RESULTS_DIR, "figures", "BiLSTM_cm.png")
        )
    except Exception as e:
        print(f"[main] BiLSTM failed: {e}")

    # ── 5. BanglaBERT Single-task ─────────────────────────────────────────────
    if not args.skip_transformer:
        from config import BANGLABERT_MODEL, XLM_ROBERTA_MODEL
        model_name = BANGLABERT_MODEL if args.model == "banglabert" else XLM_ROBERTA_MODEL
        backbone   = args.model

        print("\n" + "="*60)
        print(f"STEP 5: Single-task BanglaBERT ({backbone})")
        print("="*60)

        from transformer_model import fine_tune_single_task
        st_result = fine_tune_single_task(
            train_df, val_df, test_df,
            text_col="text", label_col=label_col,
            model_name=model_name,
            task_name=label_col,
            seeds=TRANSFORMER_SEEDS,
            save_dir=os.path.join(CHECKPOINT_DIR, "single_task"),
        )
        all_results[f"BanglaBERT_SingleTask_{label_col}"] = st_result
        plot_confusion_matrix(
            st_result["true_labels"], st_result["test_predictions"],
            title=f"BanglaBERT Single-task – Test CM",
            save_path=os.path.join(RESULTS_DIR, "figures", "banglabert_st_cm.png")
        )

        # Single-task per additional task
        st_per_task = {}
        for task, col in task_label_cols.items():
            if col in train_df.columns:
                print(f"\n[main] Single-task: {task}")
                r = fine_tune_single_task(
                    train_df, val_df, test_df,
                    text_col="text", label_col=col,
                    model_name=model_name, task_name=task,
                    seeds=TRANSFORMER_SEEDS,
                    save_dir=os.path.join(CHECKPOINT_DIR, "single_task"),
                )
                all_results[f"BanglaBERT_ST_{task}"] = r
                st_per_task[task] = r

        # ── 6. BanglaBERT Multi-task ──────────────────────────────────────────
        if task_label_cols:
            print("\n" + "="*60)
            print("STEP 6: Multi-task BanglaBERT")
            print("="*60)

            from transformer_model import fine_tune_multi_task
            mt_results = fine_tune_multi_task(
                train_df, val_df, test_df,
                text_col="text",
                task_label_cols=task_label_cols,
                model_name=model_name,
                seeds=TRANSFORMER_SEEDS,
                save_dir=os.path.join(CHECKPOINT_DIR, "multi_task"),
            )
            for task, res in mt_results.items():
                all_results[f"BanglaBERT_MT_{task}"] = res

            # ── RQ1: Multi-task vs Single-task ablation
            print("\n" + "="*60)
            print("STEP 6a: Ablation – Multi-task vs Single-task (RQ1)")
            print("="*60)
            from ablation import ablation_multitask_vs_singletask
            ablation_multitask_vs_singletask(st_per_task, mt_results,
                                              tasks=list(task_label_cols.keys()))

    # ── 7. Normalization Ablation ─────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 7: Ablation – With vs. Without Normalization")
    print("="*60)

    def _lr_train(train_d, val_d, test_d, text_col, label_col, **kw):
        from classical_ml import train_and_evaluate_classical
        r = train_and_evaluate_classical(train_d, val_d, test_d,
                                         text_col=text_col, label_col=label_col,
                                         seeds=[42])
        return r.get("LR_word", {})

    from ablation import ablation_normalization
    norm_ablation = ablation_normalization(
        train_raw, val_raw, test_raw,
        text_col="text", label_col=label_col,
        train_fn=_lr_train,
    )
    for label, res in norm_ablation.items():
        if isinstance(res, dict):
            all_results[f"LR_word_{label}"] = res

    # ── 8. Robustness Ablation ────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 8: Ablation – Robustness to Spelling Noise")
    print("="*60)

    # Use the best classical model for quick robustness test
    from classical_ml import build_tfidf_pipeline
    lr_pipe = build_tfidf_pipeline("lr", "word", seed=42)
    lr_pipe.fit(train_df["text"].tolist(), train_df[label_col].tolist())

    def _lr_predict(df):
        return lr_pipe.predict(df["text"].tolist()).tolist()

    from ablation import ablation_robustness
    noise_results = ablation_robustness(
        train_df, val_df, test_df,
        text_col="text", label_col=label_col,
        predict_fn=_lr_predict,
    )

    plot_robustness(
        {k: {"LR_word": v.get("macro_f1", 0)} for k, v in noise_results.items()},
        model_names=["LR_word"],
        save_path=os.path.join(RESULTS_DIR, "figures", "robustness.png")
    )

    # ── 9. Final Summary ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 9: Final Results")
    print("="*60)

    table = build_results_table(all_results, split="test")
    print("\n" + table.to_string(index=False))

    # Save
    table.to_csv(os.path.join(RESULTS_DIR, "results_table.csv"), index=False)
    save_results(all_results)

    # Error analysis on best model
    best_model_name = table.iloc[0]["Model"]
    best_res = all_results[best_model_name]
    if best_res.get("test_predictions") is not None and best_res.get("true_labels") is not None:
        print(f"\n[main] Error analysis on best model: {best_model_name}")
        error_analysis(
            test_df,
            y_true=best_res["true_labels"],
            y_pred=best_res["test_predictions"],
            text_col="text",
            save_path=os.path.join(RESULTS_DIR, f"error_analysis_{best_model_name}.csv"),
        )

    elapsed = time.time() - t0
    print(f"\n[main] ✓ All experiments done in {elapsed/60:.1f} min.")
    print(f"[main] Results in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
