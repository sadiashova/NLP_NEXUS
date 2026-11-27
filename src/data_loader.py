"""
data_loader.py – Load BanglaMultiHate (primary) or BanTH (fallback),
                 unify label columns, and produce stratified train/val/test splits.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from config import (
    PRIMARY_DATASET, FALLBACK_DATASET,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED, DATA_DIR
)


# ─── HuggingFace datasets (optional, falls back to local CSV/JSON) ─────────────
def _load_hf_dataset(dataset_name: str) -> pd.DataFrame:
    from datasets import load_dataset
    print(f"[data_loader] Loading '{dataset_name}' from Hugging Face …")
    ds = load_dataset(dataset_name)
    # Merge all splits into one DataFrame so we re-split deterministically
    frames = []
    for split_name in ds.keys():
        df = ds[split_name].to_pandas()
        df["_split"] = split_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _load_local(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[-1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    elif ext in (".json", ".jsonl"):
        return pd.read_json(path, lines=(ext == ".jsonl"))
    raise ValueError(f"Unsupported file format: {ext}")


# ─── Label unification ────────────────────────────────────────────────────────
def _unify_banglamultihate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map BanglaMultiHate columns to unified names.
    Expected columns (from paper/HF card):
        text, label (hate type), severity, target
    """
    col_map = {}
    # text column
    for c in ["text", "comment", "sentence"]:
        if c in df.columns:
            col_map[c] = "text"
            break

    # hate_type column
    for c in ["type_of_hate", "label", "hate_type", "type"]:
        if c in df.columns:
            col_map[c] = "hate_type"
            break

    # severity
    for c in ["severity_of_hate", "severity"]:
        if c in df.columns:
            col_map[c] = "severity"
            break

    # target
    for c in ["target_of_hate", "target", "target_group"]:
        if c in df.columns:
            col_map[c] = "target"
            break

    df = df.rename(columns=col_map)

    # Ensure required columns exist
    for col in ["text", "hate_type"]:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found after mapping. "
                f"Available columns: {list(df.columns)}"
            )

    # Binary hate label derived from hate_type
    # 'None' / 'non-hate' / 'not hate' -> 0, everything else -> 1
    hate_values = df["hate_type"].astype(str).str.strip().str.lower()
    df["hate_binary"] = (~hate_values.isin(["non-hate", "none", "not hate", "nan", ""])).astype(int)

    # Encode hate_type, severity, target as integers
    for col in ["hate_type", "severity", "target"]:
        if col in df.columns:
            df[f"{col}_enc"] = pd.Categorical(
                df[col].astype(str)
            ).codes

    return df


def _unify_banth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map BanTH columns to unified names.
    Expected columns: text, label (hate/non-hate), category (target group)
    """
    col_map = {}
    for c in ["text", "comment", "sentence"]:
        if c in df.columns:
            col_map[c] = "text"
            break
    for c in ["label", "hate"]:
        if c in df.columns:
            col_map[c] = "hate_binary"
            break
    for c in ["category", "target", "target_group"]:
        if c in df.columns:
            col_map[c] = "target"
            break

    df = df.rename(columns=col_map)
    for col in ["hate_binary", "target"]:
        if col in df.columns:
            df[f"{col}_enc"] = pd.Categorical(
                df[col].astype(str)
            ).codes
    return df


# ─── Main loader ──────────────────────────────────────────────────────────────
def load_dataset(local_path: str = None, dataset_choice: str = "auto",
                 fallback_to_banth: bool = True) -> tuple[pd.DataFrame, str]:
    """
    Returns (df, dataset_name).
    Priority: local_path > primary HF > fallback HF.
    """
    if local_path and os.path.exists(local_path):
        print(f"[data_loader] Loading local file: {local_path}")
        raw = _load_local(local_path)
        name = "BanglaMultiHate" if "multihate" in local_path.lower() else "BanTH"
    else:
        try:
            raw = _load_hf_dataset(PRIMARY_DATASET)
            name = "BanglaMultiHate"
        except Exception as e:
            print(f"[data_loader] Primary dataset failed ({e}). Trying fallback …")
            if not fallback_to_banth:
                raise
            raw = _load_hf_dataset(FALLBACK_DATASET)
            name = "BanTH"

    print(f"[data_loader] Loaded {name}: {len(raw):,} rows, columns={list(raw.columns)}")

    if name == "BanglaMultiHate":
        df = _unify_banglamultihate(raw)
    else:
        df = _unify_banth(raw)

    # Drop rows with empty text
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    print(f"[data_loader] After cleaning: {len(df):,} rows")
    return df, name


def make_splits(df: pd.DataFrame,
                stratify_col: str = "hate_binary") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / val / test split (fixed seed)."""
    strat = df[stratify_col] if stratify_col in df.columns else None

    train_df, temp_df = train_test_split(
        df, test_size=(1 - TRAIN_RATIO),
        random_state=RANDOM_SEED, stratify=strat
    )

    val_size_of_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    strat_temp = temp_df[stratify_col] if stratify_col in temp_df.columns else None

    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_size_of_temp),
        random_state=RANDOM_SEED, stratify=strat_temp
    )

    for split, name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        print(f"[data_loader] {name}: {len(split):,} rows")

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_splits(train_df, val_df, test_df, out_dir: str = DATA_DIR):
    """Save processed splits to disk for reproducibility."""
    os.makedirs(out_dir, exist_ok=True)
    for df, name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        path = os.path.join(out_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"[data_loader] Saved {path}")


def load_splits(data_dir: str = DATA_DIR):
    """Reload previously saved splits."""
    splits = {}
    for name in ["train", "val", "test"]:
        path = os.path.join(data_dir, f"{name}.csv")
        splits[name] = pd.read_csv(path)
    return splits["train"], splits["val"], splits["test"]
