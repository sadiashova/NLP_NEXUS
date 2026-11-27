# ═══════════════════════════════════════════════════════════════════════════════
# NLP Nexus – Bangla Hate Speech Detection (Kaggle Notebook)
# Research: Spelling-Robust & Multi-task Hate Speech Detection in Code-mixed Bangla
# Team: NLP Nexus | NLP Lab (4288)
# Authors: Sadia Zaman (1018), Afifa Jahan (1003)
# ═══════════════════════════════════════════════════════════════════════════════
#
# HOW TO USE THIS NOTEBOOK:
#  1. Upload to Kaggle → New Notebook
#  2. Enable GPU (Settings → Accelerator → GPU T4 x2)
#  3. Enable Internet (Settings → Internet → On)
#  4. Run all cells
# ───────────────────────────────────────────────────────────────────────────────

# ── Cell 1: Install dependencies ──────────────────────────────────────────────
import subprocess
subprocess.run(["pip", "install", "-q",
                "datasets", "transformers", "torch", "emoji",
                "scikit-learn", "pandas", "numpy", "matplotlib",
                "accelerate", "sentencepiece"], check=False)
print("✓ Packages ready")

# ── Cell 2: Imports ───────────────────────────────────────────────────────────
import os, sys, json, random, re, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW, Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

from transformers import (AutoTokenizer, AutoModel,
                           AutoModelForSequenceClassification,
                           get_linear_schedule_with_warmup)
from datasets import load_dataset as hf_load_dataset

import unicodedata
try:
    import emoji as emoji_lib
    EMOJI_OK = True
except ImportError:
    EMOJI_OK = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✓ Device: {DEVICE}")

# ── Cell 3: Config ────────────────────────────────────────────────────────────
CFG = {
    # Data
    "primary_dataset":   "AridHasan/BanglaMultiHate",
    "fallback_dataset":  "aplycaebous/BanTH",
    "train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15,
    "seed": 42,
    # Transformer
    "model_name":    "csebuetnlp/banglabert",
    "max_seq_len":   128,
    "batch_size":    16,
    "lr":            2e-5,
    "num_epochs":    3,
    "warmup_ratio":  0.1,
    "weight_decay":  0.01,
    "fp16":          True,
    # Classical ML
    "tfidf_max_feat": 50_000,
    # BiLSTM
    "embed_dim": 128, "hidden_dim": 256,
    "bilstm_dropout": 0.3, "bilstm_epochs": 10, "bilstm_lr": 1e-3,
    # Noise
    "noise_rates": [0.10, 0.20],
    "seeds": [42, 123, 7],
    "transformer_seeds": [42],
    # Paths (auto-detect Kaggle vs Google Colab)
    "output_dir": "/kaggle/working/results" if os.path.exists("/kaggle/working") else "/content/results",
    "checkpoint_dir": "/kaggle/working/checkpoints" if os.path.exists("/kaggle/working") else "/content/checkpoints",
}
os.makedirs(CFG["output_dir"],    exist_ok=True)
os.makedirs(CFG["checkpoint_dir"],exist_ok=True)
os.makedirs(CFG["output_dir"] + "/figures", exist_ok=True)
print("✓ Config ready")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION A: PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

BANGLISH_MAP = {
    "khrap": "kharap", "kharab": "kharap", "vai": "bhai", "bai": "bhai",
    "bhaiya": "bhai", "sala": "shala", "haramee": "harami",
    "pagla": "pagol", "besya": "beshya",
    "ae": "e", "aa": "a", "ii": "i", "uu": "u",
}
SUBSTITUTION_MAP = {
    "a": ["@","4"], "e": ["3"], "i": ["1","!"], "o": ["0"],
    "s": ["$","5"], "t": ["+"], "l": ["1"],
}

def normalize_unicode(text):
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)

def remove_noise_text(text):
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def collapse_repeats(text, max_r=3):
    return re.sub(r"(.)\1{%d,}" % max_r, r"\1" * max_r, text)

def emoji_to_text(text):
    if EMOJI_OK:
        return emoji_lib.demojize(text, delimiters=(" ", " "))
    return text.encode("ascii","ignore").decode("ascii")

def normalize_banglish(text):
    words = text.split()
    return " ".join(BANGLISH_MAP.get(w.lower(), w) for w in words)

def inject_noise(text, rate=0.10, seed=None):
    if seed: random.seed(seed)
    chars = list(text)
    n = max(1, int(len(chars) * rate))
    for idx in random.sample(range(len(chars)), min(n, len(chars))):
        ch = chars[idx].lower()
        if ch in SUBSTITUTION_MAP and random.random() < 0.7:
            chars[idx] = random.choice(SUBSTITUTION_MAP[ch])
        elif random.random() < 0.3:
            chars[idx] = ""
    return "".join(chars)

def preprocess(text, normalize_spelling=True):
    text = normalize_unicode(text)
    text = remove_noise_text(text)
    text = collapse_repeats(text)
    text = emoji_to_text(text)
    if normalize_spelling:
        text = normalize_banglish(text)
    return text.strip()

def preprocess_df(df, text_col="text", normalize_spelling=True):
    df = df.copy()
    df[text_col] = df[text_col].fillna("").apply(
        lambda t: preprocess(t, normalize_spelling))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION B: DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_unify():
    """Try BanglaMultiHate first, fall back to BanTH."""
    try:
        print(f"Loading {CFG['primary_dataset']} …")
        ds = hf_load_dataset(CFG["primary_dataset"])
        frames = [ds[s].to_pandas() for s in ds.keys()]
        raw = pd.concat(frames, ignore_index=True)
        name = "BanglaMultiHate"
        print(f"✓ BanglaMultiHate: {len(raw):,} rows | cols={list(raw.columns)}")
    except Exception as e:
        print(f"Primary failed ({e}). Loading BanTH …")
        ds = hf_load_dataset(CFG["fallback_dataset"])
        frames = [ds[s].to_pandas() for s in ds.keys()]
        raw = pd.concat(frames, ignore_index=True)
        name = "BanTH"
        print(f"✓ BanTH: {len(raw):,} rows | cols={list(raw.columns)}")

    # ── Unify column names ──
    if name == "BanglaMultiHate":
        for c in ["text","comment","sentence"]:
            if c in raw.columns: raw = raw.rename(columns={c: "text"}); break
        for c in ["type_of_hate","label","hate_type","type"]:
            if c in raw.columns: raw = raw.rename(columns={c: "hate_type"}); break
        for c in ["severity_of_hate","severity"]:
            if c in raw.columns: raw = raw.rename(columns={c: "severity"}); break
        for c in ["target_of_hate","target","target_group"]:
            if c in raw.columns: raw = raw.rename(columns={c: "target"}); break
        if "hate_type" not in raw.columns:
            raise ValueError(f"Cannot find hate_type column. Got: {list(raw.columns)}")
        hate_vals = raw["hate_type"].astype(str).str.strip().str.lower()
        raw["hate_binary"] = (~hate_vals.isin(["non-hate", "none", "not hate", "nan", ""])).astype(int)
        for col in ["hate_type","severity","target"]:
            if col in raw.columns:
                raw[f"{col}_enc"] = pd.Categorical(raw[col].astype(str)).codes
    else:  # BanTH
        for c in ["text","comment","sentence"]:
            if c in raw.columns: raw = raw.rename(columns={c: "text"}); break
        for c in ["label","hate"]:
            if c in raw.columns: raw = raw.rename(columns={c: "hate_binary"}); break
        for c in ["category","target","target_group"]:
            if c in raw.columns: raw = raw.rename(columns={c: "target"}); break
        if "hate_binary" in raw.columns:
            raw["hate_binary"] = pd.Categorical(raw["hate_binary"].astype(str)).codes
        for col in ["hate_binary","target"]:
            if col in raw.columns:
                raw[f"{col}_enc"] = pd.Categorical(raw[col].astype(str)).codes

    raw = raw[raw["text"].astype(str).str.strip().astype(bool)].reset_index(drop=True)
    print(f"✓ After cleaning: {len(raw):,} rows")
    print(raw["hate_binary"].value_counts())
    return raw, name


def make_splits(df, strat_col="hate_binary"):
    strat = df[strat_col] if strat_col in df.columns else None
    train, temp = train_test_split(df, test_size=0.30, random_state=CFG["seed"], stratify=strat)
    strat_t = temp[strat_col] if strat_col in temp.columns else None
    val, test  = train_test_split(temp, test_size=0.50, random_state=CFG["seed"], stratify=strat_t)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION C: EVALUATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    labels = sorted(set(y_true)|set(y_pred))
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="macro",
                                           zero_division=0, labels=labels), 4),
        "recall":    round(recall_score(y_true, y_pred, average="macro",
                                        zero_division=0, labels=labels), 4),
        "macro_f1":  round(f1_score(y_true, y_pred, average="macro",
                                    zero_division=0, labels=labels), 4),
    }

def agg_metrics(ml):
    if not ml: return {}
    keys = ml[0].keys()
    return {k: round(float(np.mean([m[k] for m in ml])), 4) for k in keys} | \
           {f"{k}_std": round(float(np.std([m[k] for m in ml])), 4) for k in keys}

def plot_cm(y_true, y_pred, label_names=None, title="Confusion Matrix", path=None):
    cm = confusion_matrix(y_true, y_pred)
    n  = cm.shape[0]
    if label_names is None: label_names = [str(i) for i in range(n)]
    fig, ax = plt.subplots(figsize=(max(5,n*1.2), max(4,n*1.1)))
    ax.imshow(cm, cmap=plt.cm.Blues)
    ax.set(xticks=range(n), yticks=range(n), xticklabels=label_names,
           yticklabels=label_names, title=title, xlabel="Predicted", ylabel="True")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max()/2
    for i in range(n):
        for j in range(n):
            ax.text(j,i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j]>thresh else "black")
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150, bbox_inches="tight"); print(f"Saved: {path}")
    plt.show(); plt.close(fig)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION D: CLASSICAL ML
# ══════════════════════════════════════════════════════════════════════════════

def run_classical(train_df, val_df, test_df,
                  text_col="text", label_col="hate_binary"):
    configs = [
        ("LR_word","lr","word"), ("LR_char","lr","char"),
        ("SVM_word","svm","word"),("SVM_char","svm","char"),
    ]
    all_res = {}
    X_tr,y_tr = train_df[text_col].tolist(), train_df[label_col].tolist()
    X_v, y_v  = val_df[text_col].tolist(),   val_df[label_col].tolist()
    X_te,y_te = test_df[text_col].tolist(),  test_df[label_col].tolist()

    for name, mtype, ntype in configs:
        print(f"\n── {name} ──")
        ngram = (1,2) if ntype=="word" else (2,4)
        analyzer = "word" if ntype=="word" else "char_wb"
        vect = TfidfVectorizer(ngram_range=ngram, analyzer=analyzer,
                               max_features=CFG["tfidf_max_feat"], sublinear_tf=True)
        sv_m, tm_l = [], []
        last_preds = None
        for seed in CFG["seeds"]:
            if mtype=="lr":
                clf = LogisticRegression(max_iter=1000, C=1.0,
                                         class_weight="balanced", random_state=seed)
            else:
                clf = LinearSVC(max_iter=2000, C=1.0,
                                class_weight="balanced", random_state=seed)
            pipe = Pipeline([("v",vect),("c",clf)])
            pipe.fit(X_tr, y_tr)
            sv_m.append(compute_metrics(y_v,  pipe.predict(X_v)))
            tm_l.append(compute_metrics(y_te, pipe.predict(X_te)))
            last_preds = pipe.predict(X_te).tolist()

        res = {"val": agg_metrics(sv_m), "test": agg_metrics(tm_l),
               "test_predictions": last_preds, "true_labels": y_te}
        all_res[name] = res
        t = res["test"]
        print(f"  Test: Acc={t['accuracy']}  MacroF1={t['macro_f1']} ± {t.get('macro_f1_std',0):.4f}")
        plot_cm(y_te, last_preds, title=f"{name} Confusion Matrix",
                path=f"{CFG['output_dir']}/figures/{name}_cm.png")

    return all_res


# ══════════════════════════════════════════════════════════════════════════════
# SECTION E: BILSTM
# ══════════════════════════════════════════════════════════════════════════════

class Vocab:
    def __init__(self, min_freq=2):
        self.w2i = {"<PAD>":0,"<UNK>":1}; self.min_freq = min_freq
    def build(self, texts):
        cnt = Counter(w for t in texts for w in t.split())
        for w,f in cnt.items():
            if f >= self.min_freq and w not in self.w2i:
                self.w2i[w] = len(self.w2i)
        print(f"  Vocab: {len(self.w2i):,} words")
    def enc(self, text, maxlen=128):
        ids = [self.w2i.get(w,1) for w in text.split()][:maxlen]
        return ids + [0]*(maxlen-len(ids))
    def __len__(self): return len(self.w2i)

class TextDS(Dataset):
    def __init__(self, texts, labels, vocab, maxlen=128):
        self.X = [torch.tensor(vocab.enc(t,maxlen),dtype=torch.long) for t in texts]
        self.y = [torch.tensor(l, dtype=torch.long) for l in labels]
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.X[i], self.y[i]

class BiLSTM(nn.Module):
    def __init__(self, vsz, edim, hdim, ncls, drop=0.3):
        super().__init__()
        self.emb  = nn.Embedding(vsz, edim, padding_idx=0)
        self.lstm = nn.LSTM(edim, hdim, num_layers=2, bidirectional=True,
                             batch_first=True, dropout=drop)
        self.drop = nn.Dropout(drop)
        self.fc   = nn.Linear(hdim*2, ncls)
    def forward(self,x):
        e = self.drop(self.emb(x))
        _, (hn,_) = self.lstm(e)
        h = torch.cat([hn[-2],hn[-1]], dim=-1)
        return self.fc(self.drop(h))

def run_bilstm(train_df, val_df, test_df,
               text_col="text", label_col="hate_binary"):
    X_tr,y_tr = train_df[text_col].tolist(), train_df[label_col].tolist()
    X_v, y_v  = val_df[text_col].tolist(),   val_df[label_col].tolist()
    X_te,y_te = test_df[text_col].tolist(),  test_df[label_col].tolist()
    ncls = len(set(y_tr))

    cnt   = Counter(y_tr); tot = sum(cnt.values())
    cw    = torch.tensor([tot/(ncls*cnt.get(i,1)) for i in range(ncls)],
                         dtype=torch.float).to(DEVICE)
    sv_m, tm_l = [], []
    last_preds = None

    for seed in CFG["seeds"]:
        set_seed(seed); print(f"\n── BiLSTM seed={seed} ──")
        vocab = Vocab(min_freq=2); vocab.build(X_tr)
        trl = DataLoader(TextDS(X_tr,y_tr,vocab), batch_size=64, shuffle=True)
        vl  = DataLoader(TextDS(X_v, y_v, vocab), batch_size=128)
        tel = DataLoader(TextDS(X_te,y_te,vocab), batch_size=128)

        model = BiLSTM(len(vocab), CFG["embed_dim"], CFG["hidden_dim"],
                       ncls, CFG["bilstm_dropout"]).to(DEVICE)
        opt   = Adam(model.parameters(), lr=CFG["bilstm_lr"])
        sch   = ReduceLROnPlateau(opt, patience=2, factor=0.5)
        crit  = nn.CrossEntropyLoss(weight=cw)
        best_f1, best_st = -1, None

        for ep in range(CFG["bilstm_epochs"]):
            model.train(); tloss=0
            for xb,yb in trl:
                xb,yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step(); tloss += loss.item()
            model.eval()
            vp = []
            with torch.no_grad():
                for xb,_ in vl: vp += model(xb.to(DEVICE)).argmax(-1).cpu().tolist()
            vf1 = f1_score(y_v, vp, average="macro", zero_division=0)
            sch.step(1-vf1)
            if vf1 > best_f1: best_f1=vf1; best_st={k:v.clone() for k,v in model.state_dict().items()}
            if (ep+1)%2==0:
                print(f"  Ep {ep+1}/{CFG['bilstm_epochs']} loss={tloss/len(trl):.4f} val_f1={vf1:.4f}")

        model.load_state_dict(best_st)
        model.eval()
        def _pred(loader):
            p=[]
            with torch.no_grad():
                for xb,_ in loader: p += model(xb.to(DEVICE)).argmax(-1).cpu().tolist()
            return p
        sv_m.append(compute_metrics(y_v,  _pred(vl)))
        tm_l.append(compute_metrics(y_te, _pred(tel)))
        last_preds = _pred(tel)

    result = {"val": agg_metrics(sv_m), "test": agg_metrics(tm_l),
              "test_predictions": last_preds, "true_labels": y_te}
    t = result["test"]
    print(f"\nBiLSTM | Test Acc={t['accuracy']}  MacroF1={t['macro_f1']} ± {t.get('macro_f1_std',0):.4f}")
    plot_cm(y_te, last_preds, title="BiLSTM Confusion Matrix",
            path=f"{CFG['output_dir']}/figures/bilstm_cm.png")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# SECTION F: TRANSFORMER (BANGLABERT – SINGLE-TASK + MULTI-TASK)
# ══════════════════════════════════════════════════════════════════════════════

class SingleTaskDS(Dataset):
    def __init__(self, texts, labels, tok, maxlen):
        self.enc = tok(texts, max_length=maxlen, padding="max_length",
                       truncation=True, return_tensors="pt")
        self.lbl = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.lbl)
    def __getitem__(self,i):
        return {k:v[i] for k,v in self.enc.items()} | {"labels": self.lbl[i]}

class MultiTaskDS(Dataset):
    def __init__(self, texts, labels_dict, tok, maxlen):
        self.enc = tok(texts, max_length=maxlen, padding="max_length",
                       truncation=True, return_tensors="pt")
        self.lbl = {k: torch.tensor(v, dtype=torch.long) for k,v in labels_dict.items()}
    def __len__(self): return len(next(iter(self.lbl.values())))
    def __getitem__(self,i):
        item = {k:v[i] for k,v in self.enc.items()}
        for t,v in self.lbl.items(): item[f"lbl_{t}"] = v[i]
        return item

class MTBanglaBERT(nn.Module):
    def __init__(self, model_name, tasks_cfg, drop=0.1):
        super().__init__()
        self.enc  = AutoModel.from_pretrained(model_name)
        hsz       = self.enc.config.hidden_size
        self.drop = nn.Dropout(drop)
        self.heads= nn.ModuleDict({t: nn.Linear(hsz,n) for t,n in tasks_cfg.items()})
    def forward(self, input_ids, attention_mask, **kw):
        out    = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.drop(out.last_hidden_state[:,0,:])
        return {t: h(pooled) for t,h in self.heads.items()}

def _cw(labels, ncls):
    cnt = Counter(labels); tot=sum(cnt.values())
    return torch.tensor([tot/(ncls*cnt.get(i,1)) for i in range(ncls)],
                        dtype=torch.float).to(DEVICE)

def run_single_task_transformer(train_df, val_df, test_df,
                                 text_col="text", label_col="hate_binary",
                                 model_name=None):
    if model_name is None: model_name = CFG["model_name"]
    tok  = AutoTokenizer.from_pretrained(model_name)
    X_tr,y_tr = train_df[text_col].tolist(), train_df[label_col].tolist()
    X_v, y_v  = val_df[text_col].tolist(),   val_df[label_col].tolist()
    X_te,y_te = test_df[text_col].tolist(),  test_df[label_col].tolist()
    ncls      = len(set(y_tr))
    sv_m, tm_l = [], []
    last_preds = None

    for seed in CFG["transformer_seeds"]:
        set_seed(seed); print(f"\n── BanglaBERT SingleTask seed={seed} ──")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=ncls).to(DEVICE)
        trl = DataLoader(SingleTaskDS(X_tr,y_tr,tok,CFG["max_seq_len"]),
                         batch_size=CFG["batch_size"], shuffle=True)
        vl  = DataLoader(SingleTaskDS(X_v, y_v, tok,CFG["max_seq_len"]),
                         batch_size=CFG["batch_size"]*2)
        tel = DataLoader(SingleTaskDS(X_te,y_te,tok,CFG["max_seq_len"]),
                         batch_size=CFG["batch_size"]*2)
        crit  = nn.CrossEntropyLoss(weight=_cw(y_tr,ncls))
        opt   = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
        total = len(trl)*CFG["num_epochs"]
        sch   = get_linear_schedule_with_warmup(opt, int(total*CFG["warmup_ratio"]), total)
        scaler= torch.cuda.amp.GradScaler() if (CFG["fp16"] and DEVICE.type=="cuda") else None
        best_f1,best_st = -1,None

        for ep in range(CFG["num_epochs"]):
            model.train(); tloss=0
            for batch in trl:
                ids  = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                lbl  = batch["labels"].to(DEVICE)
                opt.zero_grad()
                if scaler:
                    with torch.cuda.amp.autocast():
                        logits = model(ids,attention_mask=mask).logits
                        loss   = crit(logits,lbl)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    scaler.step(opt); scaler.update()
                else:
                    logits = model(ids,attention_mask=mask).logits
                    loss   = crit(logits,lbl)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step()
                sch.step(); tloss += loss.item()

            model.eval()
            vp=[]
            with torch.no_grad():
                for b in vl:
                    vp += model(b["input_ids"].to(DEVICE),
                                attention_mask=b["attention_mask"].to(DEVICE)).logits.argmax(-1).cpu().tolist()
            vf1 = f1_score(y_v, vp, average="macro", zero_division=0)
            print(f"  Ep {ep+1}/{CFG['num_epochs']} loss={tloss/len(trl):.4f} val_f1={vf1:.4f}")
            if vf1>best_f1:
                best_f1=vf1
                best_st={k:v.clone() for k,v in model.state_dict().items()}
                torch.save(best_st, f"{CFG['checkpoint_dir']}/banglabert_st_{label_col}_seed{seed}.pt")

        model.load_state_dict(best_st)
        model.eval()
        def _pred(loader):
            p=[]
            with torch.no_grad():
                for b in loader:
                    p += model(b["input_ids"].to(DEVICE),
                               attention_mask=b["attention_mask"].to(DEVICE)).logits.argmax(-1).cpu().tolist()
            return p
        sv_m.append(compute_metrics(y_v, _pred(vl)))
        tm_l.append(compute_metrics(y_te, _pred(tel)))
        last_preds = _pred(tel)

    result = {"val": agg_metrics(sv_m), "test": agg_metrics(tm_l),
              "test_predictions": last_preds, "true_labels": y_te}
    t = result["test"]
    print(f"\nBanglaBERT_ST | Acc={t['accuracy']}  MacroF1={t['macro_f1']}")
    plot_cm(y_te, last_preds, title="BanglaBERT SingleTask CM",
            path=f"{CFG['output_dir']}/figures/banglabert_st_{label_col}_cm.png")
    return result


def run_multi_task_transformer(train_df, val_df, test_df,
                                text_col="text", task_cols=None,
                                model_name=None):
    if model_name is None: model_name = CFG["model_name"]
    if task_cols is None:
        task_cols = {t: f"{t}_enc" for t in ["hate_type","severity","target"]
                     if f"{t}_enc" in train_df.columns}
    if not task_cols:
        print("No multi-task columns found. Skipping."); return {}
    print(f"\nMulti-task tasks: {list(task_cols.keys())}")

    tok  = AutoTokenizer.from_pretrained(model_name)
    tasks_cfg = {t: int(train_df[col].max())+1 for t,col in task_cols.items()}
    X_tr = train_df[text_col].tolist()
    X_v  = val_df[text_col].tolist()
    X_te = test_df[text_col].tolist()

    seed_res = {t: {"val":[],"test":[]} for t in task_cols}
    last_preds = {t: None for t in task_cols}

    for seed in CFG["transformer_seeds"]:
        set_seed(seed); print(f"\n── BanglaBERT MultiTask seed={seed} ──")
        mk_ldict = lambda df: {t: df[col].tolist() for t,col in task_cols.items()}
        trl = DataLoader(MultiTaskDS(X_tr, mk_ldict(train_df), tok, CFG["max_seq_len"]),
                         batch_size=CFG["batch_size"], shuffle=True)
        vl  = DataLoader(MultiTaskDS(X_v,  mk_ldict(val_df),   tok, CFG["max_seq_len"]),
                         batch_size=CFG["batch_size"]*2)
        tel = DataLoader(MultiTaskDS(X_te, mk_ldict(test_df),  tok, CFG["max_seq_len"]),
                         batch_size=CFG["batch_size"]*2)

        model = MTBanglaBERT(model_name, tasks_cfg).to(DEVICE)
        crits = {t: nn.CrossEntropyLoss(weight=_cw(train_df[col].tolist(), tasks_cfg[t]))
                 for t,col in task_cols.items()}
        opt   = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
        total = len(trl)*CFG["num_epochs"]
        sch   = get_linear_schedule_with_warmup(opt, int(total*CFG["warmup_ratio"]), total)
        scaler= torch.cuda.amp.GradScaler() if (CFG["fp16"] and DEVICE.type=="cuda") else None
        best_avg,best_st = -1,None

        for ep in range(CFG["num_epochs"]):
            model.train(); tloss=0
            for batch in trl:
                ids  = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                opt.zero_grad()
                if scaler:
                    with torch.cuda.amp.autocast():
                        logd = model(ids,mask)
                        loss = sum(crits[t](logd[t], batch[f"lbl_{t}"].to(DEVICE))
                                   for t in task_cols)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    scaler.step(opt); scaler.update()
                else:
                    logd = model(ids,mask)
                    loss = sum(crits[t](logd[t], batch[f"lbl_{t}"].to(DEVICE))
                               for t in task_cols)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step()
                sch.step(); tloss += loss.item()

            model.eval()
            vp = {t:[] for t in task_cols}
            with torch.no_grad():
                for b in vl:
                    ids=b["input_ids"].to(DEVICE); mask=b["attention_mask"].to(DEVICE)
                    ld = model(ids,mask)
                    for t in task_cols: vp[t] += ld[t].argmax(-1).cpu().tolist()
            avg_f1 = np.mean([f1_score(val_df[col].tolist(), vp[t],
                                        average="macro", zero_division=0)
                               for t,col in task_cols.items()])
            print(f"  Ep {ep+1}/{CFG['num_epochs']} loss={tloss/len(trl):.4f} avg_val_f1={avg_f1:.4f}")
            if avg_f1>best_avg:
                best_avg=avg_f1
                best_st={k:v.clone() for k,v in model.state_dict().items()}
                torch.save(best_st, f"{CFG['checkpoint_dir']}/banglabert_mt_seed{seed}.pt")

        model.load_state_dict(best_st)
        model.eval()
        def _pred_mt(loader):
            pd_ = {t:[] for t in task_cols}
            with torch.no_grad():
                for b in loader:
                    ids=b["input_ids"].to(DEVICE); mask=b["attention_mask"].to(DEVICE)
                    ld=model(ids,mask)
                    for t in task_cols: pd_[t] += ld[t].argmax(-1).cpu().tolist()
            return pd_

        vp_fin  = _pred_mt(vl)
        tep_fin = _pred_mt(tel)
        for t,col in task_cols.items():
            seed_res[t]["val"].append(compute_metrics(val_df[col].tolist(), vp_fin[t]))
            seed_res[t]["test"].append(compute_metrics(test_df[col].tolist(), tep_fin[t]))
            last_preds[t] = tep_fin[t]

    results = {}
    for t,col in task_cols.items():
        results[t] = {
            "val":  agg_metrics(seed_res[t]["val"]),
            "test": agg_metrics(seed_res[t]["test"]),
            "test_predictions": last_preds[t],
            "true_labels": test_df[col].tolist(),
        }
        tm = results[t]["test"]
        print(f"\nBanglaBERT_MT_{t} | MacroF1={tm['macro_f1']}")
        plot_cm(test_df[col].tolist(), last_preds[t],
                title=f"BanglaBERT MultiTask – {t}",
                path=f"{CFG['output_dir']}/figures/banglabert_mt_{t}_cm.png")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# SECTION G: ABLATIONS
# ══════════════════════════════════════════════════════════════════════════════

def ablation_normalization(train_raw, val_raw, test_raw,
                            text_col="text", label_col="hate_binary"):
    """Train LR_word with & without Banglish normalization."""
    print("\n── Ablation: Normalization ──")
    results = {}
    for use_norm in [True, False]:
        label = "with_norm" if use_norm else "without_norm"
        tr = preprocess_df(train_raw, text_col, use_norm)
        va = preprocess_df(val_raw,   text_col, use_norm)
        te = preprocess_df(test_raw,  text_col, use_norm)
        X_tr,y_tr = tr[text_col].tolist(), tr[label_col].tolist()
        X_te,y_te = te[text_col].tolist(), te[label_col].tolist()
        pipe = Pipeline([("v", TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True,
                                               max_features=CFG["tfidf_max_feat"])),
                          ("c", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                   random_state=42))])
        pipe.fit(X_tr, y_tr)
        m = compute_metrics(y_te, pipe.predict(X_te))
        results[label] = m
        print(f"  {label:20s}: MacroF1={m['macro_f1']}  Acc={m['accuracy']}")
    delta = round(results["with_norm"]["macro_f1"] - results["without_norm"]["macro_f1"], 4)
    print(f"  Δ (with - without) = {delta:+.4f}")
    return results


def ablation_robustness(pipe_or_fn, test_df, text_col="text", label_col="hate_binary"):
    """Test a pre-fitted pipeline at increasing character noise."""
    print("\n── Ablation: Robustness to Noise ──")
    results = {}
    y_te = test_df[label_col].tolist()

    if callable(pipe_or_fn) and not hasattr(pipe_or_fn, "predict"):
        predict = pipe_or_fn
    else:
        predict = lambda df: pipe_or_fn.predict(df[text_col].tolist()).tolist()

    for rate in [0.0] + CFG["noise_rates"]:
        label = f"{int(rate*100)}%"
        df_n  = test_df.copy()
        if rate > 0:
            df_n[text_col] = df_n[text_col].apply(
                lambda t: inject_noise(t, rate=rate, seed=CFG["seed"]))
        m = compute_metrics(y_te, predict(df_n))
        results[label] = m
        print(f"  noise={label:4s}  MacroF1={m['macro_f1']}  Acc={m['accuracy']}")
    return results


def ablation_mt_vs_st(st_results, mt_results):
    """RQ1: Multi-task vs. single-task per-task comparison."""
    print("\n── RQ1: Multi-task vs Single-task ──")
    rows = []
    for t in mt_results:
        st_f1 = st_results.get(f"BanglaBERT_ST_{t}", {}).get("test",{}).get("macro_f1", np.nan)
        mt_f1 = mt_results[t]["test"].get("macro_f1", np.nan)
        rows.append({"Task": t, "SingleTask-F1": st_f1, "MultiTask-F1": mt_f1,
                     "Δ": round(mt_f1-st_f1, 4) if not np.isnan(mt_f1+st_f1) else np.nan})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(f"{CFG['output_dir']}/rq1_mt_vs_st.csv", index=False)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION H: ERROR ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def error_analysis(test_df, y_true, y_pred, text_col="text"):
    df = test_df.copy().reset_index(drop=True)
    df["y_true"]  = list(y_true)
    df["y_pred"]  = list(y_pred)
    df["correct"] = df["y_true"] == df["y_pred"]
    errors = df[~df["correct"]].copy()

    errors["implicit"]      = errors[text_col].apply(
        lambda t: any(w in t.lower() for w in ["maybe","probably","seem","kind of"]))
    errors["sarcastic"]     = errors[text_col].apply(
        lambda t: any(w in t.lower() for w in ["lol","wow","oh great","sure","right"]))
    errors["emoji_heavy"]   = errors[text_col].apply(
        lambda t: sum(1 for c in t if ord(c) > 127000) >= 2)
    errors["transliterated"]= errors[text_col].apply(
        lambda t: bool(re.search(r"[a-zA-Z]{3,}", t) and not re.match(r"^[a-zA-Z\s]+$", t)))

    print(f"\n── Error Analysis ── ({len(errors)} errors / {len(df)} total)")
    for cat in ["implicit","sarcastic","emoji_heavy","transliterated"]:
        n = errors[cat].sum()
        print(f"  {cat:20s}: {n:4d}  ({100*n/max(len(errors),1):.1f}%)")

    errors.to_csv(f"{CFG['output_dir']}/error_analysis.csv", index=False)
    return errors


# ══════════════════════════════════════════════════════════════════════════════
# SECTION I: RESULTS TABLE + PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def results_table(all_results, split="test"):
    rows = []
    for name, res in all_results.items():
        m = res.get(split, {})
        rows.append({
            "Model": name,
            "Accuracy":  m.get("accuracy", np.nan),
            "Precision": m.get("precision", np.nan),
            "Recall":    m.get("recall",    np.nan),
            "Macro-F1":  m.get("macro_f1",  np.nan),
            "F1-std":    m.get("macro_f1_std", np.nan),
        })
    df = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)
    return df

def save_all_results(all_results):
    path = f"{CFG['output_dir']}/all_results.json"
    out  = {}
    for m, res in all_results.items():
        out[m] = {split: {k:v for k,v in met.items()
                           if isinstance(v,(int,float,str,list))}
                  for split, met in res.items() if isinstance(met, dict)}
    with open(path,"w",encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved: {path}")

def plot_f1_bar(table_df, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#2196F3" if "BanglaBERT" in m else
              "#FF9800" if "BiLSTM" in m else "#4CAF50"
              for m in table_df["Model"]]
    bars = ax.barh(table_df["Model"], table_df["Macro-F1"], color=colors, edgecolor="black")
    ax.set_xlabel("Macro-F1")
    ax.set_title("Model Comparison – Test Macro-F1")
    ax.set_xlim(0, 1)
    for bar, f1 in zip(bars, table_df["Macro-F1"]):
        ax.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
                f"{f1:.3f}", va="center")
    fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("NLP NEXUS – Bangla Hate Speech Detection Experiment")
print("="*70)

# 1. Load data
raw_df, dataset_name = load_and_unify()
train_raw, val_raw, test_raw = make_splits(raw_df)
print(f"\nTrain={len(train_raw):,} | Val={len(val_raw):,} | Test={len(test_raw):,}")

# 2. Preprocess
train_df = preprocess_df(train_raw, normalize_spelling=True)
val_df   = preprocess_df(val_raw,   normalize_spelling=True)
test_df  = preprocess_df(test_raw,  normalize_spelling=True)

LABEL_COL = "hate_binary"
TASK_COLS  = {t: f"{t}_enc" for t in ["hate_type","severity","target"]
              if f"{t}_enc" in train_df.columns}
print(f"\nLabel col: {LABEL_COL}")
print(f"Task cols: {TASK_COLS}")
print(f"Class dist (train):\n{train_df[LABEL_COL].value_counts()}\n")

# 3. Classical ML
print("\n" + "─"*50)
print("3. Classical ML")
classical_res = run_classical(train_df, val_df, test_df,
                               text_col="text", label_col=LABEL_COL)
ALL_RESULTS = dict(classical_res)

# 4. BiLSTM
print("\n" + "─"*50)
print("4. BiLSTM")
bilstm_res = run_bilstm(train_df, val_df, test_df,
                         text_col="text", label_col=LABEL_COL)
ALL_RESULTS["BiLSTM"] = bilstm_res

# 5. BanglaBERT – single-task
print("\n" + "─"*50)
print("5. BanglaBERT Single-task")
st_res = run_single_task_transformer(train_df, val_df, test_df,
                                      label_col=LABEL_COL)
ALL_RESULTS["BanglaBERT_ST_hate_binary"] = st_res

# Per-task single-task (for RQ1 comparison)
st_per_task = {}
for t, col in TASK_COLS.items():
    print(f"\n  Single-task: {t}")
    r = run_single_task_transformer(train_df, val_df, test_df, label_col=col)
    ALL_RESULTS[f"BanglaBERT_ST_{t}"] = r
    st_per_task[t] = r

# 6. BanglaBERT – multi-task (RQ1)
print("\n" + "─"*50)
print("6. BanglaBERT Multi-task")
mt_res = run_multi_task_transformer(train_df, val_df, test_df, task_cols=TASK_COLS)
for t, r in mt_res.items():
    ALL_RESULTS[f"BanglaBERT_MT_{t}"] = r

# 7. Ablation: Normalization
print("\n" + "─"*50)
print("7. Ablation: Normalization")
ablation_normalization(train_raw, val_raw, test_raw,
                        text_col="text", label_col=LABEL_COL)

# 8. Ablation: Robustness
print("\n" + "─"*50)
print("8. Ablation: Robustness")
best_pipe = Pipeline([
    ("v", TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True,
                          max_features=CFG["tfidf_max_feat"])),
    ("c", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
best_pipe.fit(train_df["text"].tolist(), train_df[LABEL_COL].tolist())
ablation_robustness(best_pipe, test_df, text_col="text", label_col=LABEL_COL)

# 9. RQ1: Multi-task vs Single-task
if mt_res:
    print("\n" + "─"*50)
    ablation_mt_vs_st(ALL_RESULTS, mt_res)

# 10. Error analysis on best transformer model
print("\n" + "─"*50)
print("10. Error Analysis")
best_res = ALL_RESULTS.get("BanglaBERT_ST_hate_binary", bilstm_res)
if best_res.get("test_predictions") is not None and best_res.get("true_labels") is not None:
    error_analysis(test_df, best_res["true_labels"],
                   best_res["test_predictions"], text_col="text")

# 11. Final results table
print("\n" + "="*70)
print("FINAL RESULTS TABLE")
print("="*70)
table = results_table(ALL_RESULTS, split="test")
print(table.to_string(index=False))
table.to_csv(f"{CFG['output_dir']}/results_table.csv", index=False)
plot_f1_bar(table, save_path=f"{CFG['output_dir']}/figures/model_comparison.png")
save_all_results(ALL_RESULTS)

print(f"\n✓ All done! Results saved to {CFG['output_dir']}")
print("  Files:")
for f in os.listdir(CFG["output_dir"]):
    print(f"    {f}")
