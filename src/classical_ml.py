"""
classical_ml.py – TF-IDF + Logistic Regression / SVM baselines.
Supports multi-seed training and returns structured result dicts.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from evaluation import compute_metrics
from config import (
    TFIDF_WORD_NGRAM, TFIDF_CHAR_NGRAM, TFIDF_MAX_FEAT, SEEDS
)


def _get_class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return dict(zip(classes, weights))


def build_tfidf_pipeline(model_type: str = "lr",
                          ngram_type: str = "word",
                          seed: int = 42) -> Pipeline:
    """
    model_type: 'lr' (Logistic Regression) or 'svm' (LinearSVC)
    ngram_type: 'word' or 'char'
    """
    ngram_range = TFIDF_WORD_NGRAM if ngram_type == "word" else TFIDF_CHAR_NGRAM
    analyzer    = "word" if ngram_type == "word" else "char_wb"

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        analyzer=analyzer,
        max_features=TFIDF_MAX_FEAT,
        sublinear_tf=True,
    )

    if model_type == "lr":
        clf = LogisticRegression(
            max_iter=1000, C=1.0,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )
    elif model_type == "svm":
        clf = LinearSVC(
            max_iter=2000, C=1.0,
            class_weight="balanced",
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def train_and_evaluate_classical(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "hate_binary",
    seeds: list = SEEDS,
) -> dict:
    """
    Train four classical models (LR word, LR char, SVM word, SVM char)
    with multiple seeds, aggregate results.
    Returns a dict: model_name → {val_metrics, test_metrics, predictions}.
    """
    configs = [
        ("LR_word",  "lr",  "word"),
        ("LR_char",  "lr",  "char"),
        ("SVM_word", "svm", "word"),
        ("SVM_char", "svm", "char"),
    ]

    X_train = train_df[text_col].tolist()
    y_train = train_df[label_col].tolist()
    X_val   = val_df[text_col].tolist()
    y_val   = val_df[label_col].tolist()
    X_test  = test_df[text_col].tolist()
    y_test  = test_df[label_col].tolist()

    all_results = {}

    for model_name, model_type, ngram_type in configs:
        print(f"\n[classical_ml] Training {model_name} …")
        seed_val_metrics  = []
        seed_test_metrics = []
        final_preds = None

        for seed in seeds:
            pipeline = build_tfidf_pipeline(model_type, ngram_type, seed)
            pipeline.fit(X_train, y_train)

            val_preds  = pipeline.predict(X_val)
            test_preds = pipeline.predict(X_test)

            vm = compute_metrics(y_val,  val_preds)
            tm = compute_metrics(y_test, test_preds)

            seed_val_metrics.append(vm)
            seed_test_metrics.append(tm)
            final_preds = test_preds  # last seed preds for error analysis

        # Aggregate over seeds
        all_results[model_name] = {
            "val":  _aggregate_seed_metrics(seed_val_metrics),
            "test": _aggregate_seed_metrics(seed_test_metrics),
            "test_predictions": final_preds,
            "true_labels": y_test,
        }
        _print_result(model_name, all_results[model_name])

    return all_results


def _aggregate_seed_metrics(metrics_list: list) -> dict:
    """Average metrics across seeds; also store std."""
    keys = metrics_list[0].keys()
    aggregated = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if isinstance(m[k], (int, float))]
        if vals:
            aggregated[k]           = float(np.mean(vals))
            aggregated[f"{k}_std"]  = float(np.std(vals))
    return aggregated


def _print_result(name: str, result: dict):
    test = result["test"]
    print(f"  {name:15s} | Test  Acc={test.get('accuracy', 0):.3f} "
          f"MacroF1={test.get('macro_f1', 0):.3f} ± {test.get('macro_f1_std', 0):.3f}")
