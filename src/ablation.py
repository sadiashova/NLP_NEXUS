"""
ablation.py – Ablation experiments:
  1. With vs. without Banglish spelling normalization.
  2. Robustness test: inject synthetic spelling noise (10%, 20%).
  3. Cross-dataset generalization (train on dataset A, test on dataset B).
"""

import os
import pandas as pd
import numpy as np
from preprocessing import preprocess_dataframe, inject_character_noise
from evaluation import compute_metrics, plot_robustness
from config import NOISE_RATES, RESULTS_DIR


# ─── Ablation 1: With vs. Without Normalization ───────────────────────────────
def ablation_normalization(
    raw_train_df: pd.DataFrame,
    raw_val_df: pd.DataFrame,
    raw_test_df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "hate_binary",
    train_fn=None,       # callable: (train_df, val_df, test_df, ...) → result
    **train_kwargs,
) -> dict:
    """
    Train the same model twice: with and without Banglish normalization.
    Returns {"with_norm": result, "without_norm": result}.
    """
    print("\n[ablation] ── Normalization Ablation ──")
    results = {}

    for use_norm in [True, False]:
        label = "with_norm" if use_norm else "without_norm"
        print(f"\n[ablation] {label} …")

        train_p = preprocess_dataframe(raw_train_df, text_col, normalize_spelling=use_norm)
        val_p   = preprocess_dataframe(raw_val_df,   text_col, normalize_spelling=use_norm)
        test_p  = preprocess_dataframe(raw_test_df,  text_col, normalize_spelling=use_norm)

        result = train_fn(train_p, val_p, test_p,
                          text_col=text_col, label_col=label_col, **train_kwargs)
        results[label] = result

    # Compare
    print("\n[ablation] Normalization comparison (Test Macro-F1):")
    for label, res in results.items():
        f1 = res.get("test", {}).get("macro_f1", "N/A")
        print(f"  {label:20s}: {f1}")

    return results


# ─── Ablation 2: Robustness to Noise ─────────────────────────────────────────
def ablation_robustness(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "hate_binary",
    predict_fn=None,   # callable that returns predictions given a test DataFrame
    noise_rates: list = None,
    seed: int = 42,
) -> dict:
    """
    Evaluate a *pre-trained* model on test sets with increasing noise.
    predict_fn(test_df) → list of integer predictions
    """
    if noise_rates is None:
        noise_rates = NOISE_RATES

    print("\n[ablation] ── Robustness Ablation ──")
    results = {}

    # Clean baseline
    preds_clean = predict_fn(test_df)
    results["0%"] = compute_metrics(test_df[label_col].tolist(), preds_clean)
    print(f"  noise=0%   macro_f1={results['0%']['macro_f1']:.4f}")

    for rate in noise_rates:
        pct = f"{int(rate*100)}%"
        noisy_df = test_df.copy()
        noisy_df[text_col] = noisy_df[text_col].apply(
            lambda t: inject_character_noise(t, noise_rate=rate, seed=seed)
        )
        preds_noisy = predict_fn(noisy_df)
        results[pct] = compute_metrics(test_df[label_col].tolist(), preds_noisy)
        print(f"  noise={pct:4s}  macro_f1={results[pct]['macro_f1']:.4f}")

    return results


# ─── Ablation 3: Cross-Dataset Generalization ─────────────────────────────────
def cross_dataset_eval(
    model_predict_fn,          # callable(test_df) → preds
    cross_test_df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "hate_binary",
) -> dict:
    """
    Evaluate a model trained on dataset A, tested on dataset B (cross-dataset).
    """
    print("\n[ablation] ── Cross-dataset Generalization ──")
    preds  = model_predict_fn(cross_test_df)
    y_true = cross_test_df[label_col].tolist()
    result = compute_metrics(y_true, preds)
    print(f"  Cross-dataset macro_f1={result['macro_f1']:.4f}  "
          f"accuracy={result['accuracy']:.4f}")
    return result


# ─── Multi-task vs. Single-task Ablation ─────────────────────────────────────
def ablation_multitask_vs_singletask(
    singletask_results: dict,  # {task_name: result}
    multitask_results: dict,   # {task_name: result}
    tasks: list = None,
) -> pd.DataFrame:
    """
    Compare multi-task vs. single-task BanglaBERT per task.
    """
    if tasks is None:
        tasks = list(singletask_results.keys())

    print("\n[ablation] ── Multi-task vs Single-task (RQ1) ──")
    rows = []
    for task in tasks:
        st = singletask_results.get(task, {}).get("test", {})
        mt = multitask_results.get(task, {}).get("test", {})
        rows.append({
            "Task":           task,
            "SingleTask-F1":  st.get("macro_f1", np.nan),
            "MultiTask-F1":   mt.get("macro_f1", np.nan),
            "Delta":          round(mt.get("macro_f1", 0) - st.get("macro_f1", 0), 4),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    # Save
    out = os.path.join(RESULTS_DIR, "ablation_multitask_vs_singletask.csv")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[ablation] Saved: {out}")
    return df
