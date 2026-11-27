"""
evaluation.py – Unified metrics, confusion matrix, error analysis, and result reporting.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for servers/Kaggle

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from config import RESULTS_DIR


# ─── Core metrics ─────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, average="macro") -> dict:
    """Return accuracy, precision, recall, macro-F1, and per-class F1."""
    y_true = list(y_true)
    y_pred = list(y_pred)
    labels = sorted(set(y_true) | set(y_pred))

    return {
        "accuracy":   round(accuracy_score(y_true, y_pred), 4),
        "precision":  round(precision_score(y_true, y_pred, average=average,
                                            zero_division=0, labels=labels), 4),
        "recall":     round(recall_score(y_true, y_pred, average=average,
                                         zero_division=0, labels=labels), 4),
        "macro_f1":   round(f1_score(y_true, y_pred, average="macro",
                                     zero_division=0, labels=labels), 4),
        "per_class_f1": f1_score(y_true, y_pred, average=None,
                                 zero_division=0, labels=labels).tolist(),
        "labels": labels,
    }


# ─── Confusion matrix plot ────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, label_names=None,
                          title="Confusion Matrix", save_path=None):
    cm    = confusion_matrix(y_true, y_pred)
    n_cls = cm.shape[0]
    if label_names is None:
        label_names = [str(i) for i in range(n_cls)]

    fig, ax = plt.subplots(figsize=(max(5, n_cls * 1.2), max(4, n_cls * 1.1)))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im)

    ax.set(
        xticks=np.arange(n_cls), yticks=np.arange(n_cls),
        xticklabels=label_names, yticklabels=label_names,
        title=title, ylabel="True label", xlabel="Predicted label"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    thresh = cm.max() / 2
    for i in range(n_cls):
        for j in range(n_cls):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[eval] Saved confusion matrix: {save_path}")
    plt.close(fig)
    return fig


# ─── Results table ────────────────────────────────────────────────────────────
def build_results_table(all_results: dict, split: str = "test") -> pd.DataFrame:
    """
    all_results: {model_name: {split: metrics_dict, ...}}
    Returns a tidy DataFrame suitable for paper tables.
    """
    rows = []
    for model_name, res in all_results.items():
        m = res.get(split, {})
        rows.append({
            "Model":      model_name,
            "Accuracy":   m.get("accuracy", np.nan),
            "Precision":  m.get("precision", np.nan),
            "Recall":     m.get("recall", np.nan),
            "Macro-F1":   m.get("macro_f1", np.nan),
            "F1-std":     m.get("macro_f1_std", np.nan),
        })
    df = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)
    return df


# ─── Error analysis ───────────────────────────────────────────────────────────
ERROR_CATEGORIES = {
    "implicit":      lambda t: any(w in t.lower() for w in ["maybe", "probably", "seem", "kind of"]),
    "sarcastic":     lambda t: any(w in t.lower() for w in ["lol", "wow", "oh great", "sure", "right"]),
    "emoji_heavy":   lambda t: sum(1 for c in t if ord(c) > 127000) >= 2,
    "transliterated": lambda t: bool(__import__("re").search(r"[a-zA-Z]{3,}", t) and
                                      not __import__("re").match(r"^[a-zA-Z\s]+$", t)),
}


def error_analysis(test_df: pd.DataFrame,
                   y_true, y_pred,
                   text_col: str = "text",
                   save_path: str = None) -> pd.DataFrame:
    """
    Analyze misclassified examples by error category.
    Returns DataFrame with error type breakdown.
    """
    df = test_df.copy().reset_index(drop=True)
    df["y_true"] = list(y_true)
    df["y_pred"] = list(y_pred)
    df["correct"]= df["y_true"] == df["y_pred"]
    errors       = df[~df["correct"]].copy()

    for cat, fn in ERROR_CATEGORIES.items():
        errors[cat] = errors[text_col].apply(fn)

    summary = {}
    for cat in ERROR_CATEGORIES:
        n = errors[cat].sum()
        summary[cat] = {"count": int(n), "pct_of_errors": round(100 * n / max(len(errors), 1), 1)}

    summary_df = pd.DataFrame(summary).T.reset_index()
    summary_df.columns = ["Error Category", "Count", "% of Errors"]
    print("\n[eval] Error Analysis:")
    print(summary_df.to_string(index=False))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        errors.to_csv(save_path, index=False)
        summary_df.to_csv(save_path.replace(".csv", "_summary.csv"), index=False)
        print(f"[eval] Saved error analysis: {save_path}")

    return summary_df, errors


# ─── Robustness results plot ──────────────────────────────────────────────────
def plot_robustness(results_by_noise: dict, model_names: list,
                    save_path: str = None):
    """
    results_by_noise: {"0%": {model: f1}, "10%": {model: f1}, "20%": {model: f1}}
    """
    noise_levels = list(results_by_noise.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in model_names:
        f1s = [results_by_noise[n].get(model, np.nan) for n in noise_levels]
        ax.plot(noise_levels, f1s, marker="o", label=model)
    ax.set_title("Model Robustness to Spelling Noise")
    ax.set_xlabel("Character Noise Rate")
    ax.set_ylabel("Macro-F1")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[eval] Saved robustness plot: {save_path}")
    plt.close(fig)


# ─── Save / load results ──────────────────────────────────────────────────────
def save_results(all_results: dict, filename: str = "all_results.json"):
    path = os.path.join(RESULTS_DIR, filename)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # Strip non-serializable items (predictions lists → keep)
    serializable = {}
    for model, res in all_results.items():
        serializable[model] = {
            split: {k: v for k, v in metrics.items()
                    if isinstance(v, (int, float, str, list))}
            for split, metrics in res.items()
            if isinstance(metrics, dict)
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"[eval] Results saved to {path}")
