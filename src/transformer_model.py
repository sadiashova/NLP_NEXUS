"""
transformer_model.py – BanglaBERT (and optionally XLM-RoBERTa) fine-tuning
with both single-task and multi-task heads.

Multi-task head predicts: hate_type + severity + target simultaneously.
Single-task head predicts one label at a time.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from evaluation import compute_metrics
from config import (
    BANGLABERT_MODEL, XLM_ROBERTA_MODEL,
    MAX_SEQ_LEN, BATCH_SIZE, LEARNING_RATE,
    NUM_EPOCHS, WARMUP_RATIO, WEIGHT_DECAY, FP16,
    CHECKPOINT_DIR, TRANSFORMER_SEEDS
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[transformer] Using device: {DEVICE}")


# ─── Dataset ──────────────────────────────────────────────────────────────────
class HateSpeechDataset(Dataset):
    """Single-task dataset."""
    def __init__(self, texts, labels, tokenizer, max_len=MAX_SEQ_LEN):
        self.encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class MultiTaskDataset(Dataset):
    """Multi-task dataset: hate_type + severity + target."""
    def __init__(self, texts, labels_dict, tokenizer, max_len=MAX_SEQ_LEN):
        """
        labels_dict: {"hate_type": [...], "severity": [...], "target": [...]}
        """
        self.encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = {
            k: torch.tensor(v, dtype=torch.long)
            for k, v in labels_dict.items()
        }

    def __len__(self):
        return len(next(iter(self.labels.values())))

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        for task, lbls in self.labels.items():
            item[f"label_{task}"] = lbls[idx]
        return item


# ─── Multi-task Model ─────────────────────────────────────────────────────────
class MultiTaskBanglaBERT(nn.Module):
    """
    Shared BanglaBERT encoder + separate classification head per task.
    tasks_config: {"hate_type": num_classes_ht, "severity": num_classes_sv, "target": num_classes_tg}
    """
    def __init__(self, model_name: str, tasks_config: dict, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size  = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads   = nn.ModuleDict({
            task: nn.Linear(hidden_size, n_cls)
            for task, n_cls in tasks_config.items()
        })

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out    = self.encoder(**kwargs)
        pooled = self.dropout(out.last_hidden_state[:, 0, :])  # [CLS] token
        return {task: head(pooled) for task, head in self.heads.items()}


# ─── Training helpers ─────────────────────────────────────────────────────────
def _set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_class_weights(labels, num_classes, device):
    from collections import Counter
    counts  = Counter(labels)
    total   = sum(counts.values())
    weights = [total / (num_classes * counts.get(i, 1)) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float).to(device)


# ─── Single-task fine-tuning ──────────────────────────────────────────────────
def fine_tune_single_task(
    train_df, val_df, test_df,
    text_col="text", label_col="hate_binary",
    model_name=BANGLABERT_MODEL,
    task_name="hate_binary",
    seeds=TRANSFORMER_SEEDS,
    save_dir=None,
) -> dict:
    """Fine-tune a transformer for one classification task."""
    X_train = train_df[text_col].tolist()
    y_train = train_df[label_col].tolist()
    X_val   = val_df[text_col].tolist()
    y_val   = val_df[label_col].tolist()
    X_test  = test_df[text_col].tolist()
    y_test  = test_df[label_col].tolist()

    num_classes = len(set(y_train))
    tokenizer   = AutoTokenizer.from_pretrained(model_name)

    seed_val_metrics  = []
    seed_test_metrics = []
    final_preds = None

    for seed in seeds:
        _set_seed(seed)
        print(f"\n[transformer] Single-task {task_name} | model={model_name} | seed={seed}")

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes
        ).to(DEVICE)

        train_ds = HateSpeechDataset(X_train, y_train, tokenizer)
        val_ds   = HateSpeechDataset(X_val,   y_val,   tokenizer)
        test_ds  = HateSpeechDataset(X_test,  y_test,  tokenizer)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE * 2)
        test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE * 2)

        class_weights = _get_class_weights(y_train, num_classes, DEVICE)
        criterion     = nn.CrossEntropyLoss(weight=class_weights)

        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_steps = len(train_loader) * NUM_EPOCHS
        warmup_steps = int(total_steps * WARMUP_RATIO)
        scheduler   = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        scaler = torch.cuda.amp.GradScaler() if (FP16 and DEVICE.type == "cuda") else None

        best_val_f1 = -1
        best_state  = None

        for epoch in range(NUM_EPOCHS):
            model.train()
            total_loss = 0
            for batch in train_loader:
                input_ids      = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels         = batch["labels"].to(DEVICE)

                optimizer.zero_grad()
                if scaler:
                    with torch.cuda.amp.autocast():
                        logits = model(input_ids, attention_mask=attention_mask).logits
                        loss   = criterion(logits, labels)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = model(input_ids, attention_mask=attention_mask).logits
                    loss   = criterion(logits, labels)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                total_loss += loss.item()

            val_preds_e = _predict_single(model, val_loader)
            vm = compute_metrics(y_val, val_preds_e)
            print(f"  Epoch {epoch+1}/{NUM_EPOCHS}  loss={total_loss/len(train_loader):.4f}  "
                  f"val_macro_f1={vm['macro_f1']:.4f}")

            if vm["macro_f1"] > best_val_f1:
                best_val_f1 = vm["macro_f1"]
                best_state  = {k: v.clone() for k, v in model.state_dict().items()}
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save(best_state,
                               os.path.join(save_dir, f"{task_name}_seed{seed}_best.pt"))

        model.load_state_dict(best_state)
        val_preds  = _predict_single(model, val_loader)
        test_preds = _predict_single(model, test_loader)

        seed_val_metrics.append(compute_metrics(y_val,  val_preds))
        seed_test_metrics.append(compute_metrics(y_test, test_preds))
        final_preds = test_preds

    from classical_ml import _aggregate_seed_metrics
    result = {
        "val":  _aggregate_seed_metrics(seed_val_metrics),
        "test": _aggregate_seed_metrics(seed_test_metrics),
        "test_predictions": final_preds,
        "true_labels": y_test,
    }
    t = result["test"]
    print(f"\n[transformer] SingleTask-{task_name} ({model_name.split('/')[-1]}) "
          f"| Test Acc={t.get('accuracy',0):.3f}  MacroF1={t.get('macro_f1',0):.3f}")
    return result


# ─── Multi-task fine-tuning ───────────────────────────────────────────────────
def fine_tune_multi_task(
    train_df, val_df, test_df,
    text_col="text",
    task_label_cols: dict = None,  # {"hate_type": "hate_type_enc", ...}
    model_name=BANGLABERT_MODEL,
    seeds=TRANSFORMER_SEEDS,
    save_dir=None,
) -> dict:
    """
    Fine-tune multi-task BanglaBERT.
    task_label_cols: maps task name → DataFrame column name for that task's integer labels.
    """
    if task_label_cols is None:
        task_label_cols = {
            "hate_type": "hate_type_enc",
            "severity":  "severity_enc",
            "target":    "target_enc",
        }

    # Filter to available columns
    available_tasks = {
        t: col for t, col in task_label_cols.items()
        if col in train_df.columns
    }
    if not available_tasks:
        raise ValueError("No task label columns found in DataFrame!")
    print(f"[transformer] Multi-task tasks: {list(available_tasks.keys())}")

    tasks_config = {
        t: int(train_df[col].max()) + 1
        for t, col in available_tasks.items()
    }

    X_train = train_df[text_col].tolist()
    X_val   = val_df[text_col].tolist()
    X_test  = test_df[text_col].tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    seed_results = {t: {"val": [], "test": []} for t in available_tasks}
    final_preds  = {t: None for t in available_tasks}

    for seed in seeds:
        _set_seed(seed)
        print(f"\n[transformer] Multi-task | seed={seed}")

        def make_labels_dict(df):
            return {t: df[col].tolist() for t, col in available_tasks.items()}

        train_ds = MultiTaskDataset(X_train, make_labels_dict(train_df), tokenizer)
        val_ds   = MultiTaskDataset(X_val,   make_labels_dict(val_df),   tokenizer)
        test_ds  = MultiTaskDataset(X_test,  make_labels_dict(test_df),  tokenizer)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE * 2)
        test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE * 2)

        model = MultiTaskBanglaBERT(model_name, tasks_config).to(DEVICE)

        # Per-task class weights
        criterions = {
            t: nn.CrossEntropyLoss(
                weight=_get_class_weights(train_df[col].tolist(), tasks_config[t], DEVICE)
            )
            for t, col in available_tasks.items()
        }

        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_steps  = len(train_loader) * NUM_EPOCHS
        warmup_steps = int(total_steps * WARMUP_RATIO)
        scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler       = torch.cuda.amp.GradScaler() if (FP16 and DEVICE.type == "cuda") else None

        best_avg_f1 = -1
        best_state  = None

        for epoch in range(NUM_EPOCHS):
            model.train()
            total_loss = 0
            for batch in train_loader:
                input_ids      = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                optimizer.zero_grad()

                if scaler:
                    with torch.cuda.amp.autocast():
                        logits_dict = model(input_ids, attention_mask)
                        loss = sum(
                            criterions[t](logits_dict[t], batch[f"label_{t}"].to(DEVICE))
                            for t in available_tasks
                        )
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits_dict = model(input_ids, attention_mask)
                    loss = sum(
                        criterions[t](logits_dict[t], batch[f"label_{t}"].to(DEVICE))
                        for t in available_tasks
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                total_loss += loss.item()

            # Validation
            val_preds_e, _ = _predict_multi(model, val_loader, list(available_tasks.keys()))
            avg_f1 = np.mean([
                compute_metrics(val_df[col].tolist(), val_preds_e[t])["macro_f1"]
                for t, col in available_tasks.items()
            ])
            print(f"  Epoch {epoch+1}/{NUM_EPOCHS}  loss={total_loss/len(train_loader):.4f}  "
                  f"avg_val_macro_f1={avg_f1:.4f}")

            if avg_f1 > best_avg_f1:
                best_avg_f1 = avg_f1
                best_state  = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        val_preds_fin,  _ = _predict_multi(model, val_loader,  list(available_tasks.keys()))
        test_preds_fin, _ = _predict_multi(model, test_loader, list(available_tasks.keys()))

        for t, col in available_tasks.items():
            seed_results[t]["val"].append(
                compute_metrics(val_df[col].tolist(),  val_preds_fin[t])
            )
            seed_results[t]["test"].append(
                compute_metrics(test_df[col].tolist(), test_preds_fin[t])
            )
            final_preds[t] = test_preds_fin[t]

    from classical_ml import _aggregate_seed_metrics
    result = {}
    for t, col in available_tasks.items():
        result[t] = {
            "val":  _aggregate_seed_metrics(seed_results[t]["val"]),
            "test": _aggregate_seed_metrics(seed_results[t]["test"]),
            "test_predictions": final_preds[t],
            "true_labels": test_df[col].tolist(),
        }
        tm = result[t]["test"]
        print(f"  MultiTask-{t} | Test MacroF1={tm.get('macro_f1',0):.3f}")

    return result


# ─── Prediction helpers ───────────────────────────────────────────────────────
def _predict_single(model, loader):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            logits = model(input_ids, attention_mask=attention_mask).logits
            preds  = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
    return all_preds


def _predict_multi(model, loader, task_names):
    model.eval()
    all_preds  = {t: [] for t in task_names}
    all_logits = {t: [] for t in task_names}
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            logits_dict    = model(input_ids, attention_mask)
            for t in task_names:
                preds = logits_dict[t].argmax(dim=-1).cpu().tolist()
                all_preds[t].extend(preds)
                all_logits[t].extend(logits_dict[t].cpu().tolist())
    return all_preds, all_logits
