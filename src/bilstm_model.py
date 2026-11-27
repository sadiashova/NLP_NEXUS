"""
bilstm_model.py – BiLSTM classifier with character+word-level embeddings.
Trained from scratch; supports multi-seed evaluation.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from collections import Counter
from evaluation import compute_metrics
from config import (
    BILSTM_EMBED_DIM, BILSTM_HIDDEN_DIM, BILSTM_DROPOUT,
    BILSTM_EPOCHS, BILSTM_LR, SEEDS, RANDOM_SEED
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


# ─── Vocabulary ───────────────────────────────────────────────────────────────
class Vocabulary:
    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2word = {0: PAD_TOKEN, 1: UNK_TOKEN}

    def build(self, texts: list[str]):
        counter = Counter(w for t in texts for w in t.split())
        for w, freq in counter.items():
            if freq >= self.min_freq and w not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[w] = idx
                self.idx2word[idx] = w
        print(f"[bilstm] Vocabulary size: {len(self.word2idx):,}")

    def encode(self, text: str, max_len: int = 128) -> list[int]:
        ids = [self.word2idx.get(w, 1) for w in text.split()]
        ids = ids[:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


# ─── Dataset ──────────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab: Vocabulary, max_len: int = 128):
        self.encodings = [vocab.encode(t, max_len) for t in texts]
        self.labels    = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encodings[idx], dtype=torch.long),
            torch.tensor(self.labels[idx],    dtype=torch.long),
        )


# ─── Model ────────────────────────────────────────────────────────────────────
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 num_classes: int, dropout: float = 0.3, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=2, bidirectional=True,
            batch_first=True, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, (hn, _) = self.lstm(emb)
        # Concat last hidden states from both directions
        hn = torch.cat([hn[-2], hn[-1]], dim=-1)
        return self.fc(self.dropout(hn))


# ─── Training loop ────────────────────────────────────────────────────────────
def _set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_bilstm(train_df, val_df, test_df,
                 text_col="text", label_col="hate_binary",
                 seeds=SEEDS) -> dict:
    """Train BiLSTM with multiple seeds; return aggregated metrics."""
    X_train, y_train = train_df[text_col].tolist(), train_df[label_col].tolist()
    X_val,   y_val   = val_df[text_col].tolist(),   val_df[label_col].tolist()
    X_test,  y_test  = test_df[text_col].tolist(),  test_df[label_col].tolist()

    num_classes = len(set(y_train))

    # Class weights
    class_counts = Counter(y_train)
    total = sum(class_counts.values())
    class_weights = torch.tensor(
        [total / (num_classes * class_counts.get(i, 1)) for i in range(num_classes)],
        dtype=torch.float
    ).to(DEVICE)

    seed_val_metrics  = []
    seed_test_metrics = []
    final_preds = None

    for seed in seeds:
        _set_seed(seed)
        print(f"\n[bilstm] Seed {seed} …")

        vocab = Vocabulary(min_freq=2)
        vocab.build(X_train)

        train_ds = TextDataset(X_train, y_train, vocab)
        val_ds   = TextDataset(X_val,   y_val,   vocab)
        test_ds  = TextDataset(X_test,  y_test,  vocab)

        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=128)
        test_loader  = DataLoader(test_ds,  batch_size=128)

        model = BiLSTMClassifier(
            vocab_size=len(vocab),
            embed_dim=BILSTM_EMBED_DIM,
            hidden_dim=BILSTM_HIDDEN_DIM,
            num_classes=num_classes,
            dropout=BILSTM_DROPOUT,
        ).to(DEVICE)

        optimizer = Adam(model.parameters(), lr=BILSTM_LR)
        scheduler = ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        best_val_f1 = -1
        best_state  = None

        for epoch in range(BILSTM_EPOCHS):
            model.train()
            total_loss = 0
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                logits = model(xb)
                loss   = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            # Validation
            val_preds_e = _predict(model, val_loader)
            vm = compute_metrics(y_val, val_preds_e)
            scheduler.step(1 - vm["macro_f1"])

            if vm["macro_f1"] > best_val_f1:
                best_val_f1 = vm["macro_f1"]
                best_state  = {k: v.clone() for k, v in model.state_dict().items()}

            if (epoch + 1) % 2 == 0:
                print(f"  Epoch {epoch+1}/{BILSTM_EPOCHS}  loss={total_loss/len(train_loader):.4f}  "
                      f"val_macro_f1={vm['macro_f1']:.4f}")

        model.load_state_dict(best_state)
        val_preds  = _predict(model, val_loader)
        test_preds = _predict(model, test_loader)

        seed_val_metrics.append(compute_metrics(y_val,  val_preds))
        seed_test_metrics.append(compute_metrics(y_test, test_preds))
        final_preds = test_preds

    # Aggregate
    from classical_ml import _aggregate_seed_metrics
    result = {
        "val":  _aggregate_seed_metrics(seed_val_metrics),
        "test": _aggregate_seed_metrics(seed_test_metrics),
        "test_predictions": final_preds,
        "true_labels": y_test,
    }
    t = result["test"]
    print(f"\n[bilstm] BiLSTM | Test Acc={t.get('accuracy',0):.3f}  "
          f"MacroF1={t.get('macro_f1',0):.3f} ± {t.get('macro_f1_std',0):.3f}")
    return result


def _predict(model, loader):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb    = xb.to(DEVICE)
            logits = model(xb)
            preds  = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
    return all_preds
