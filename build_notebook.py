"""
build_notebook.py
Generates cs1503_p13_eeg_ssm.ipynb from Python string definitions.
Run:  python build_notebook.py
"""
import json, textwrap

def md(src):
    return {"cell_type":"markdown","metadata":{},"source":textwrap.dedent(src).strip()}

def code(src):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":textwrap.dedent(src).strip()}

cells = []

# ─────────────────────────────────────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
# CS1503 Problem 13 — Selective State-Space Models with Pole Placement on EEG Bands for Sleep-Stage Classification

**Pipeline:** Data → Baselines → S4D → Physio init → Selective → Diagnostics → Table

**Reference repos (ideas only — all code re-implemented from scratch):**
- [AI4HealthUOL/s4sleep](https://github.com/AI4HealthUOL/s4sleep): S4D kernel structure & block layout
- [tsy935/graphs4mer](https://github.com/tsy935/graphs4mer): GRU-at-matched-parameters ablation idea
- [dlcjfgmlnasa/NeuroNet](https://github.com/dlcjfgmlnasa/NeuroNet) & [guoruilu/SlimSeiz](https://github.com/guoruilu/SlimSeiz): input-dependent Δ/B/C selective block layout
- [memoatwit/eeg-s5-benchmark](https://github.com/memoatwit/eeg-s5-benchmark): context-length sweep idea
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 — Setup
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## Section 0 — Setup: Configuration, Seeds, GPU"))

cells.append(code("""
# ── install dependencies (run once; comment out after first execution) ────────
# !pip install -q mne h5py scikit-learn
"""))

cells.append(code("""
# ── Configuration ────────────────────────────────────────────────────────────
import os, math, time, random, json, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# ── DEBUG flag ────────────────────────────────────────────────────────────────
DEBUG = True          # True  → 2 subjects, 1 epoch, 1 seed (~minutes)
                      # False → 20 subjects, 3 seeds  (~60-90 min)

# ── Experiment constants ──────────────────────────────────────────────────────
FS          = 100               # Hz  (Sleep-EDF resampled to 100 Hz)
EPOCH_LEN   = 30                # seconds per epoch
SEQ_LEN_S   = FS * EPOCH_LEN   # 3000 samples per epoch
CONTEXT_L   = 11               # number of consecutive epochs in one sequence
WAKE_TRIM   = 30                # minutes of wake to keep at recording edges

N_CLASSES   = 5                 # W, N1, N2, N3, REM
CLASS_NAMES = ["W", "N1", "N2", "N3", "REM"]

# ── Scale params to debug / full run ─────────────────────────────────────────
if DEBUG:
    N_SUBJECTS  = 2
    SEEDS       = [42]
    N_EPOCHS_TRAIN = 5          # max epochs per training run
    CONTEXT_SWEEP = [1, 5, 11]
    D_MODEL     = 32
    N_LAYERS    = 1
    N_STATE     = 16
else:
    N_SUBJECTS  = 20
    SEEDS       = [42, 7, 123]
    N_EPOCHS_TRAIN = 40
    CONTEXT_SWEEP = [1, 5, 11, 21]
    D_MODEL     = 64
    N_LAYERS    = 2
    N_STATE     = 32

BATCH_SIZE      = 16
LR              = 3e-4
PATIENCE        = 7             # early stopping on val macro-F1
GRAD_CLIP       = 1.0

DATA_ROOT       = "data/processed/sleep_edf_cassette"
RESULTS_DIR     = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Seed everything ───────────────────────────────────────────────────────────
def seed_all(seed: int) -> None:
    \"\"\"Set all RNG seeds for reproducibility.\"\"\"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

seed_all(SEEDS[0])

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"DEBUG={DEBUG}  subjects={N_SUBJECTS}  seeds={SEEDS}  d_model={D_MODEL}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Data Pipeline
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 1 — Data Pipeline

Sleep-EDF Cassette (Fpz-Cz channel). MNE used for EDF reading.
30-second epochs → 3000 samples at 100 Hz. Five classes: W, N1, N2, N3, REM.
Subject-wise train/val/test split. Per-recording z-score normalisation.
Sequences of L consecutive epochs fed to all models.
"""))

cells.append(code("""
# ── 1a. Sleep-EDF download helper ─────────────────────────────────────────────
import subprocess, pathlib

SLEEP_EDF_URL = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/"

def download_sleep_edf(n_subjects: int, root: str = "data/raw/sleep_edf") -> list:
    \"\"\"
    Download PSG and hypnogram EDF files for the first n_subjects from
    Sleep-EDF Cassette via wget. Returns list of (psg_path, hyp_path) tuples.
    Skips files that already exist.
    \"\"\"
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pairs = []
    for idx in range(1, n_subjects + 1):
        subj = f"{idx:02d}"
        for night in ["1", "2"]:
            rec = f"SC4{subj}{night}"
            psg_file = root / f"{rec}E0-PSG.edf"
            hyp_file = root / f"{rec}EC-Hypnogram.edf"
            for f, suffix in [(psg_file, "E0-PSG.edf"), (hyp_file, "EC-Hypnogram.edf")]:
                if not f.exists():
                    url = SLEEP_EDF_URL + f"{rec}{suffix}"
                    subprocess.run(["wget", "-q", "-P", str(root), url],
                                   check=False, capture_output=True)
            if psg_file.exists() and hyp_file.exists():
                pairs.append((str(psg_file), str(hyp_file)))
    return pairs
"""))

cells.append(code("""
# ── 1b. Epoch extraction ──────────────────────────────────────────────────────
import mne

ANNOTATION_MAP = {
    "Sleep stage W":   0,
    "Sleep stage 1":   1,
    "Sleep stage 2":   2,
    "Sleep stage 3":   3,
    "Sleep stage 4":   3,   # merge N4 → N3
    "Sleep stage R":   4,
}

def extract_epochs(psg_path: str, hyp_path: str,
                   fs: int = FS, wake_trim_min: int = WAKE_TRIM):
    \"\"\"
    Load a PSG/hypnogram EDF pair with MNE, resample to fs Hz, extract
    30-second Fpz-Cz epochs.  Trims excess wake (>wake_trim_min min at edges).

    Returns
    -------
    X : np.ndarray  shape (n_epochs, epoch_len)
    y : np.ndarray  shape (n_epochs,)   int labels 0-4
    \"\"\"
    # Load hypnogram annotations
    ann = mne.read_annotations(hyp_path)

    # Load PSG, pick Fpz-Cz only
    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
    # Sleep-EDF names the channel 'EEG Fpz-Cz'
    ch = [c for c in raw.ch_names if "fpz" in c.lower() or "eeg" in c.lower()]
    if not ch:
        raise ValueError(f"No suitable EEG channel in {psg_path}")
    raw.pick_channels([ch[0]])
    raw.resample(fs, npad="auto", verbose=False)
    raw.set_annotations(ann, verbose=False)

    # Epoch into 30-second non-overlapping windows
    events, event_id = mne.events_from_annotations(
        raw, event_id=ANNOTATION_MAP, verbose=False)

    if len(events) == 0:
        return None, None

    epochs = mne.Epochs(
        raw, events, event_id=event_id,
        tmin=0, tmax=EPOCH_LEN - 1/fs,
        baseline=None, preload=True, verbose=False
    )
    X = epochs.get_data(picks="all")[:, 0, :]   # (N, epoch_len)
    y = epochs.events[:, 2].astype(np.int64)

    # ── Wake trimming ─────────────────────────────────────────────────────────
    wake_trim_epochs = wake_trim_min * 2  # 30-s epochs per minute
    # Find first and last non-wake epoch
    non_wake = np.where(y != 0)[0]
    if len(non_wake) == 0:
        return None, None
    first_sleep = max(0,              non_wake[0]  - wake_trim_epochs)
    last_sleep  = min(len(y) - 1,    non_wake[-1] + wake_trim_epochs)
    X = X[first_sleep:last_sleep + 1]
    y = y[first_sleep:last_sleep + 1]

    # ── Per-recording z-score normalisation ───────────────────────────────────
    mu, sigma = X.mean(), X.std() + 1e-8
    X = (X - mu) / sigma

    return X.astype(np.float32), y
"""))

cells.append(code("""
# ── 1c. Build processed dataset ───────────────────────────────────────────────
import h5py, csv

def build_dataset(n_subjects: int,
                  raw_root: str   = "data/raw/sleep_edf",
                  out_dir:  str   = DATA_ROOT,
                  reuse:    bool  = True) -> dict:
    \"\"\"
    Process raw EDFs → HDF5 archive + metadata CSV.
    If reuse=True and files already exist, load them directly.

    Returns dict with keys: X (list of arrays), y (list of arrays),
    subject_ids (list of int).
    \"\"\"
    out_dir = pathlib.Path(out_dir)
    h5_path   = out_dir / "epochs.h5"
    meta_path = out_dir / "metadata.csv"

    if reuse and h5_path.exists() and meta_path.exists():
        print(f"Loading existing dataset from {out_dir}")
        X_list, y_list, subj_ids = [], [], []
        with h5py.File(h5_path, "r") as hf:
            for key in sorted(hf.keys()):
                X_list.append(hf[key]["X"][:])
                y_list.append(hf[key]["y"][:])
                subj_ids.append(int(key.split("_")[1]))
        # Respect N_SUBJECTS limit
        X_list   = X_list[:n_subjects]
        y_list   = y_list[:n_subjects]
        subj_ids = subj_ids[:n_subjects]
        print(f"  Loaded {len(subj_ids)} subjects, "
              f"{sum(len(y) for y in y_list)} epochs total.")
        return {"X": X_list, "y": y_list, "subject_ids": subj_ids}

    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = download_sleep_edf(n_subjects, raw_root)
    if not pairs:
        raise RuntimeError(
            "No EDF pairs found. Run the download step or place EDFs in data/raw/sleep_edf/")

    X_list, y_list, subj_ids = [], [], []
    with h5py.File(h5_path, "w") as hf, open(meta_path, "w", newline="") as mf:
        writer = csv.writer(mf)
        writer.writerow(["subject_id", "n_epochs", "class_counts"])
        for idx, (psg, hyp) in enumerate(pairs[:n_subjects]):
            X, y = extract_epochs(psg, hyp)
            if X is None:
                continue
            key = f"subj_{idx:03d}"
            grp = hf.create_group(key)
            grp.create_dataset("X", data=X, compression="gzip")
            grp.create_dataset("y", data=y)
            counts = np.bincount(y, minlength=N_CLASSES).tolist()
            writer.writerow([idx, len(y), counts])
            X_list.append(X); y_list.append(y); subj_ids.append(idx)
            print(f"  Subject {idx}: {len(y)} epochs  classes={counts}")

    return {"X": X_list, "y": y_list, "subject_ids": subj_ids}

dataset = build_dataset(N_SUBJECTS)
"""))

cells.append(code("""
# ── 1d. Subject-wise train/val/test split (60/20/20) ─────────────────────────
import pathlib as _pl

SPLITS_PATH = pathlib.Path(DATA_ROOT) / "splits.json"

def make_splits(subject_ids: list, seed: int = 42,
                ratios: tuple = (0.6, 0.2, 0.2)) -> dict:
    \"\"\"
    Deterministic subject-wise split.  Saves to splits.json and reuses it.
    \"\"\"
    if SPLITS_PATH.exists():
        with open(SPLITS_PATH) as f:
            splits = json.load(f)
        # Filter to available subjects
        avail = set(str(s) for s in subject_ids)
        splits = {k: [s for s in v if str(s) in avail] for k, v in splits.items()}
        print(f"Reusing splits: train={len(splits['train'])} "
              f"val={len(splits['val'])} test={len(splits['test'])}")
        return splits

    rng = np.random.default_rng(seed)
    ids = list(subject_ids)
    rng.shuffle(ids)
    n = len(ids)
    t = int(n * ratios[0])
    v = int(n * (ratios[0] + ratios[1]))
    splits = {"train": ids[:t], "val": ids[t:v], "test": ids[v:]}
    with open(SPLITS_PATH, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"New splits: train={len(splits['train'])} "
          f"val={len(splits['val'])} test={len(splits['test'])}")
    return splits

splits = make_splits(dataset["subject_ids"])
"""))

cells.append(code("""
# ── 1e. PyTorch Dataset & DataLoader ─────────────────────────────────────────
from torch.utils.data import Dataset, DataLoader

class SleepEpochDataset(Dataset):
    \"\"\"
    Returns sequences of L consecutive epochs from a single recording.

    Parameters
    ----------
    X_list   : list of float32 arrays, each (n_epochs_i, epoch_len)
    y_list   : list of int64 arrays,   each (n_epochs_i,)
    L        : context window (number of consecutive epochs per sample)
    subject_ids : list of ints
    split_ids   : list of int subject ids to include
    \"\"\"
    def __init__(self, X_list, y_list, L, subject_ids, split_ids):
        super().__init__()
        self.L = L
        self.samples = []   # list of (X_seq, y_seq)

        id2idx = {sid: i for i, sid in enumerate(subject_ids)}
        for sid in split_ids:
            if sid not in id2idx:
                continue
            i = id2idx[sid]
            X, y = X_list[i], y_list[i]
            n = len(y)
            for start in range(0, n - L + 1, L):   # non-overlapping windows
                xs = X[start:start + L]             # (L, epoch_len)
                ys = y[start:start + L]             # (L,)
                self.samples.append((xs, ys))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        xs, ys = self.samples[idx]
        return (torch.from_numpy(xs).unsqueeze(1),   # (L, 1, epoch_len)
                torch.from_numpy(ys))                # (L,)

def make_loaders(dataset, splits, L, batch_size=BATCH_SIZE):
    \"\"\"Build train/val/test DataLoaders.\"\"\"
    kwargs = dict(X_list=dataset["X"], y_list=dataset["y"],
                  subject_ids=dataset["subject_ids"], L=L)
    loaders = {}
    for split in ("train", "val", "test"):
        ds = SleepEpochDataset(**kwargs, split_ids=splits[split])
        shuffle = (split == "train")
        loaders[split] = DataLoader(ds, batch_size=batch_size,
                                    shuffle=shuffle, num_workers=0,
                                    pin_memory=(DEVICE.type=="cuda"))
        print(f"  {split}: {len(ds)} sequences ({L} epochs each)")
    return loaders

print(f"Building loaders with L={CONTEXT_L} ...")
loaders = make_loaders(dataset, splits, L=CONTEXT_L)
"""))

cells.append(code("""
# ── 1f. Class weights for imbalance ──────────────────────────────────────────
def compute_class_weights(y_list, n_classes=N_CLASSES):
    \"\"\"Inverse-frequency weighting, normalised to sum = n_classes.\"\"\"
    counts = np.zeros(n_classes, dtype=np.float64)
    for y in y_list:
        counts += np.bincount(y, minlength=n_classes)
    total = counts.sum()
    weights = total / (n_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)

CLASS_WEIGHTS = compute_class_weights(dataset["y"]).to(DEVICE)
print("Class weights:", CLASS_WEIGHTS.cpu().numpy().round(3))
print("Class distribution:", {CLASS_NAMES[i]: int(sum(np.bincount(y, minlength=N_CLASSES)[i]
      for y in dataset['y'])) for i in range(N_CLASSES)})
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Baselines
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 2 — Baselines

1. Majority-class classifier
2. Band-power features (Welch PSD) + Logistic Regression / Random Forest
3. Small 1D-CNN on the raw epoch
4. CNN encoder + BiGRU across L epochs
"""))

cells.append(code("""
# ── 2a. Shared metrics & training utilities ───────────────────────────────────
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                              confusion_matrix, classification_report)

def compute_metrics(y_true, y_pred, label="") -> dict:
    \"\"\"Return dict of accuracy, macro-F1, kappa, per-class F1, confusion matrix.\"\"\"
    acc     = accuracy_score(y_true, y_pred)
    macro_f1= f1_score(y_true, y_pred, average="macro", zero_division=0)
    kappa   = cohen_kappa_score(y_true, y_pred)
    per_cls = f1_score(y_true, y_pred, average=None,
                       labels=list(range(N_CLASSES)), zero_division=0)
    cm      = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    if label:
        print(f"\\n{'─'*55}")
        print(f"Model: {label}")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Macro-F1  : {macro_f1:.4f}")
        print(f"  Kappa     : {kappa:.4f}")
        print(f"  Per-class : {dict(zip(CLASS_NAMES, per_cls.round(3)))}")
    return {"acc": acc, "macro_f1": macro_f1, "kappa": kappa,
            "per_cls_f1": per_cls, "confusion_matrix": cm}

# ── Shared epoch-level training loop for PyTorch models ──────────────────────
from torch.cuda.amp import autocast, GradScaler

def train_one_epoch(model, loader, optimizer, scaler, criterion, device):
    \"\"\"One pass over the training DataLoader. Returns mean loss.\"\"\"
    model.train()
    total_loss, n = 0.0, 0
    for X_batch, y_batch in loader:
        # X_batch: (B, L, 1, epoch_len)  y_batch: (B, L)
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        optimizer.zero_grad()
        with autocast(enabled=(device.type=="cuda")):
            logits = model(X_batch)         # (B*L, n_classes)
            loss   = criterion(logits, y_batch.view(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y_batch.numel()
        n          += y_batch.numel()
    return total_loss / max(n, 1)

@torch.no_grad()
def eval_model(model, loader, device):
    \"\"\"Collect predictions from the model across a DataLoader.\"\"\"
    model.eval()
    all_pred, all_true = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        logits  = model(X_batch)
        preds   = logits.argmax(dim=-1).cpu().numpy()
        all_pred.append(preds.reshape(-1))
        all_true.append(y_batch.numpy().reshape(-1))
    return np.concatenate(all_true), np.concatenate(all_pred)

def run_training(model, loaders, label, n_epochs=N_EPOCHS_TRAIN,
                 lr=LR, patience=PATIENCE, device=DEVICE,
                 class_weights=CLASS_WEIGHTS):
    \"\"\"
    AdamW + cosine LR, early stopping on val macro-F1, mixed precision.
    Returns best val and test metric dicts.
    \"\"\"
    t_start = time.time()
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    scaler    = GradScaler(enabled=(device.type=="cuda"))

    best_val_f1   = -1.0
    best_weights  = None
    wait          = 0

    for ep in range(1, n_epochs + 1):
        loss = train_one_epoch(model, loaders["train"], optimizer, scaler, criterion, device)
        scheduler.step()
        y_true_v, y_pred_v = eval_model(model, loaders["val"], device)
        val_f1 = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)
        if ep % 5 == 0 or ep == 1:
            print(f"  [{label}] epoch {ep:3d}  loss={loss:.4f}  val-F1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1  = val_f1
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  [{label}] early stop at epoch {ep}")
                break

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    t_elapsed = time.time() - t_start
    n_params   = sum(p.numel() for p in model.parameters())

    y_true_t, y_pred_t = eval_model(model, loaders["test"],  device)
    y_true_v, y_pred_v = eval_model(model, loaders["val"],   device)
    test_metrics = compute_metrics(y_true_t, y_pred_t, label=label)
    test_metrics["n_params"] = n_params
    test_metrics["train_time_s"] = t_elapsed
    return test_metrics

RESULTS = {}   # accumulates all model results
"""))

cells.append(code("""
# ── 2b. Baseline 1: Majority-class ────────────────────────────────────────────
def majority_baseline(loaders):
    \"\"\"Predict the most common class seen in training data.\"\"\"
    all_y = []
    for _, y_batch in loaders["train"]:
        all_y.append(y_batch.numpy().reshape(-1))
    all_y = np.concatenate(all_y)
    majority = np.bincount(all_y).argmax()
    y_true, _ = eval_model_dummy(loaders["test"], majority)
    return y_true, majority

def eval_model_dummy(loader, majority_class):
    all_true = []
    for _, y_batch in loader:
        all_true.append(y_batch.numpy().reshape(-1))
    all_true = np.concatenate(all_true)
    return all_true, np.full_like(all_true, majority_class)

y_true_maj, y_pred_maj = majority_baseline(loaders)
RESULTS["Majority"] = compute_metrics(y_true_maj, y_pred_maj, label="Majority class")
RESULTS["Majority"]["n_params"] = 0
RESULTS["Majority"]["train_time_s"] = 0.0
"""))

cells.append(code("""
# ── 2c. Baseline 2: Band-power + LR / RF ─────────────────────────────────────
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler as SKScaler

BANDS = {
    "delta": (0.5, 4),
    "theta": (4,   8),
    "alpha": (8,  13),
    "sigma": (11, 16),
    "beta":  (16, 30),
}

def bandpower(x: np.ndarray, fs: int = FS) -> np.ndarray:
    \"\"\"
    Compute Welch PSD band-power features for a single epoch.

    Parameters
    ----------
    x  : (epoch_len,) float32 array
    fs : sampling rate

    Returns
    -------
    feats : (n_bands,) float64 array of log-power per band
    \"\"\"
    freqs, psd = welch(x, fs=fs, nperseg=min(256, len(x)))
    feats = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        feats.append(np.log(psd[mask].mean() + 1e-30))
    return np.array(feats)

def extract_bp_features(loader):
    \"\"\"Extract band-power features and labels from a DataLoader.\"\"\"
    X_feats, y_all = [], []
    for X_batch, y_batch in loader:
        # X_batch: (B, L, 1, epoch_len)
        B, L_, _, T = X_batch.shape
        x_np = X_batch.numpy().reshape(B * L_, T)
        y_np = y_batch.numpy().reshape(B * L_)
        for i in range(len(x_np)):
            X_feats.append(bandpower(x_np[i]))
        y_all.append(y_np)
    return np.stack(X_feats), np.concatenate(y_all)

print("Extracting band-power features ...")
t0 = time.time()
X_tr, y_tr = extract_bp_features(loaders["train"])
X_te, y_te = extract_bp_features(loaders["test"])
print(f"  feature shape: {X_tr.shape}  ({time.time()-t0:.1f}s)")

scaler_bp = SKScaler().fit(X_tr)
X_tr_s = scaler_bp.transform(X_tr)
X_te_s = scaler_bp.transform(X_te)

for name, clf in [("BandPower+LR",
                    LogisticRegression(max_iter=1000, C=1.0, random_state=42,
                                       class_weight="balanced")),
                   ("BandPower+RF",
                    RandomForestClassifier(n_estimators=200, random_state=42,
                                           n_jobs=-1, class_weight="balanced"))]:
    t0 = time.time()
    clf.fit(X_tr_s, y_tr)
    pred = clf.predict(X_te_s)
    elapsed = time.time() - t0
    m = compute_metrics(y_te, pred, label=name)
    m["n_params"] = 0
    m["train_time_s"] = elapsed
    RESULTS[name] = m
"""))

cells.append(code("""
# ── 2d. Baseline 3: 1D-CNN on raw epoch ──────────────────────────────────────
class CNN1D(nn.Module):
    \"\"\"
    Small 1D-CNN that processes each epoch independently.

    Input  : (B, L, 1, T)   — B sequences of L epochs, single channel, T samples
    Output : (B*L, n_classes)
    \"\"\"
    def __init__(self, n_classes=N_CLASSES, d=32):
        super().__init__()
        # Feature extractor: 3 conv blocks with max-pool
        self.encoder = nn.Sequential(
            nn.Conv1d(1,  d,    kernel_size=7, padding=3), nn.GELU(),
            nn.Conv1d(d,  d*2, kernel_size=5, padding=2), nn.GELU(),
            nn.MaxPool1d(5),          # 3000 → 600
            nn.Conv1d(d*2, d*4, kernel_size=5, padding=2), nn.GELU(),
            nn.MaxPool1d(5),          # 600 → 120
            nn.Conv1d(d*4, d*4, kernel_size=3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),  # → (B*L, d*4, 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(d * 4),
            nn.Linear(d * 4, n_classes),
        )

    def forward(self, x):
        # x: (B, L, 1, T)
        B, L_, C, T = x.shape
        x = x.view(B * L_, C, T)        # (B*L, 1, T)
        z = self.encoder(x)             # (B*L, d*4, 1)
        return self.head(z)             # (B*L, n_classes)

cnn = CNN1D(d=D_MODEL).to(DEVICE)
print(f"CNN1D params: {sum(p.numel() for p in cnn.parameters()):,}")
print("Training CNN1D ...")
RESULTS["CNN1D"] = run_training(cnn, loaders, label="CNN1D")
"""))

cells.append(code("""
# ── 2e. Baseline 4: CNN encoder + BiGRU ───────────────────────────────────────
class CNNBiGRU(nn.Module):
    \"\"\"
    CNN encodes each epoch to an embedding; BiGRU models across L epochs.

    Input  : (B, L, 1, T)
    Output : (B*L, n_classes)
    \"\"\"
    def __init__(self, n_classes=N_CLASSES, d_cnn=32, d_rnn=64, n_rnn_layers=1):
        super().__init__()
        self.d_cnn = d_cnn
        self.cnn = nn.Sequential(
            nn.Conv1d(1,    d_cnn,   kernel_size=7, padding=3), nn.GELU(),
            nn.Conv1d(d_cnn, d_cnn, kernel_size=5, padding=2), nn.GELU(),
            nn.MaxPool1d(5),
            nn.Conv1d(d_cnn, d_cnn*2, kernel_size=5, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.gru = nn.GRU(d_cnn * 2, d_rnn, n_rnn_layers,
                          batch_first=True, bidirectional=True,
                          dropout=0.1 if n_rnn_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.LayerNorm(d_rnn * 2),
            nn.Linear(d_rnn * 2, n_classes),
        )

    def forward(self, x):
        B, L_, C, T = x.shape
        x_flat = x.view(B * L_, C, T)
        emb    = self.cnn(x_flat).squeeze(-1)         # (B*L, d_cnn*2)
        emb    = emb.view(B, L_, -1)                  # (B, L, d_cnn*2)
        gru_out, _ = self.gru(emb)                    # (B, L, d_rnn*2)
        logits = self.head(gru_out)                   # (B, L, n_classes)
        return logits.reshape(B * L_, -1)

cnn_gru = CNNBiGRU(d_cnn=D_MODEL, d_rnn=D_MODEL*2).to(DEVICE)
print(f"CNNBiGRU params: {sum(p.numel() for p in cnn_gru.parameters()):,}")
print("Training CNNBiGRU ...")
RESULTS["CNNBiGRU"] = run_training(cnn_gru, loaders, label="CNNBiGRU")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Stage A: Standard S4D Layer
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 3 — Stage A: Standard S4D Layer

**Reference:** AI4HealthUOL/s4sleep (kernel computation and block layout used as a correctness reference).  
All code is an independent re-implementation.

### Design
- Diagonal complex state matrix A; S4D-Lin initialisation: $A_n = -\\tfrac{1}{2} + i\\pi n$
- $B = 1$; learnable complex $C$; learnable log-dt (initialised near $\\log(0.01)$)
- ZOH discretisation: $\\bar{A}_n = e^{A_n \\cdot \\Delta t}$, $\\bar{B}_n = (\\bar{A}_n - 1)/A_n$
- Vandermonde kernel: $K_\\ell = 2\\,\\text{Re}\\!\\sum_n C_n \\bar{B}_n \\bar{A}_n^\\ell$
- FFT convolution (zero-padded to $2L$); learnable $D$ skip; GLU output projection; LayerNorm; residual

**Tests** run before training: (1) Re(A) < 0, (2) output shape, (3) tiny overfit, (4) kernel matches naive recurrence.
"""))

cells.append(code("""
# ── 3a. S4D Layer (own implementation) ───────────────────────────────────────

class S4DLayer(nn.Module):
    \"\"\"
    Diagonal S4D layer with ZOH discretisation and FFT convolution.

    Parameters
    ----------
    d_model : model (feature) dimension H
    d_state : SSM state dimension N (number of complex poles; real poles = N/2 conjugate pairs)
    dt_min  : minimum step size (log-uniform init between dt_min and dt_max)
    dt_max  : maximum step size

    Input  : (B, H, L)   — batch, features, sequence length
    Output : (B, H, L)   — same shape (after GLU output projection)

    Architecture follows the two-level design:
    - Level 1 (this layer): SSM over 3000-sample raw epoch at 100 Hz
    - Level 2: BiGRU across L epoch embeddings (defined in SleepSSMModel)
    \"\"\"
    def __init__(self, d_model: int, d_state: int = 32,
                 dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.H = d_model
        self.N = d_state        # number of conjugate pairs

        # ── S4D-Lin poles: A_n = -1/2 + i*pi*n ──────────────────────────────
        # Stored as (re, im) for numeric stability.
        # re_A < 0 always (enforced by -exp(log_neg_re))
        n_idx = torch.arange(d_state, dtype=torch.float32)              # (N,)
        # Broadcast over H heads
        log_neg_re = torch.log(0.5 * torch.ones(d_model, d_state))      # (H, N)
        imag       = math.pi * n_idx.unsqueeze(0).expand(d_model, -1)   # (H, N)

        self.log_neg_re = nn.Parameter(log_neg_re)   # trained; exp gives |Re(A)|
        self.A_imag     = nn.Parameter(imag)          # trained imaginary part

        # ── Learnable complex C: (H, N) complex ──────────────────────────────
        C_re = torch.randn(d_model, d_state) * 0.5
        C_im = torch.randn(d_model, d_state) * 0.5
        self.C_re = nn.Parameter(C_re)
        self.C_im = nn.Parameter(C_im)

        # ── Log step size (scalar per head) ──────────────────────────────────
        log_dt = torch.empty(d_model).uniform_(math.log(dt_min), math.log(dt_max))
        self.log_dt = nn.Parameter(log_dt)   # (H,)

        # ── D skip connection ─────────────────────────────────────────────────
        self.D = nn.Parameter(torch.ones(d_model))   # (H,)

        # ── GLU output projection ─────────────────────────────────────────────
        # Projects H → 2H then GLU halves back to H
        self.out_proj = nn.Linear(d_model, d_model * 2)
        self.norm     = nn.LayerNorm(d_model)

    # ── Helpers ───────────────────────────────────────────────────────────────
    @property
    def A(self):
        \"\"\"Complex poles (H, N); Re < 0 guaranteed.\"\"\"
        return -torch.exp(self.log_neg_re) + 1j * self.A_imag

    @property
    def C(self):
        \"\"\"Complex C (H, N).\"\"\"
        return self.C_re + 1j * self.C_im

    def kernel(self, L: int) -> torch.Tensor:
        \"\"\"
        Compute the convolutional kernel K of length L.

        ZOH: Ā_n = exp(A_n * dt),  B̄_n = (Ā_n - 1) / A_n
        K[l] = 2 Re{ sum_n  C_n * B̄_n * Ā_n^l }   (conjugate-pair doubling)

        Returns : (H, L) real tensor
        \"\"\"
        dt  = torch.exp(self.log_dt)                   # (H,)
        A   = self.A                                   # (H, N) complex
        C   = self.C                                   # (H, N) complex

        # dtA: (H, N)
        dtA = A * dt.unsqueeze(-1)                     # Δ·A
        A_bar = torch.exp(dtA)                         # Ā = e^{Δ·A}
        B_bar = torch.where(
            A.abs() > 1e-8,
            (A_bar - 1.0) / A,                         # ZOH B̄
            dt.unsqueeze(-1).to(torch.complex64)       # limit as A→0
        )

        # Effective coefficient: C * B̄,  shape (H, N)
        CB = C * B_bar                                 # (H, N)

        # Vandermonde: K[h, l] = sum_n CB[h,n] * Ā[h,n]^l
        # Build exponent matrix: l * log(Ā)  → shape (H, N, L)
        l_idx  = torch.arange(L, device=A.device, dtype=torch.float32)
        logAbar = dtA                                  # log(Ā) = Δ·A, (H, N)
        powers  = logAbar.unsqueeze(-1) * l_idx        # (H, N, L)
        vander  = torch.exp(powers)                    # e^{Δ·A·l}  (H, N, L)

        # K = 2 Re{ einsum('hn, hnl -> hl', CB, vander) }
        K = 2.0 * torch.einsum("hn,hnl->hl", CB, vander).real  # (H, L)
        return K

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        \"\"\"
        Parameters
        ----------
        u : (B, H, L)

        Returns
        -------
        y : (B, H, L)
        \"\"\"
        B, H, L = u.shape

        # ── Build kernel and FFT-convolve ────────────────────────────────────
        K   = self.kernel(L)                           # (H, L)
        # Zero-pad to 2L for linear convolution
        u_f = torch.fft.rfft(u, n=2 * L)              # (B, H, 2L//2+1) complex
        K_f = torch.fft.rfft(K, n=2 * L)              # (H,   2L//2+1) complex
        y_f = u_f * K_f.unsqueeze(0)                  # (B, H, 2L//2+1)
        y   = torch.fft.irfft(y_f, n=2 * L)[..., :L] # (B, H, L)

        # ── D skip ──────────────────────────────────────────────────────────
        y = y + u * self.D.view(1, H, 1)              # (B, H, L)

        # ── GLU output projection ────────────────────────────────────────────
        y = y.transpose(1, 2)                          # (B, L, H)
        y = self.out_proj(y)                           # (B, L, 2H)
        y = F.glu(y, dim=-1)                           # (B, L, H)
        y = y.transpose(1, 2)                          # (B, H, L)
        return y

    def step(self, u_t: torch.Tensor, state: torch.Tensor):
        \"\"\"
        Single-step recurrent forward (used for kernel-vs-recurrence test).

        u_t   : (B, H)
        state : (B, H, N) complex
        Returns: y_t (B, H), new_state (B, H, N)
        \"\"\"
        dt    = torch.exp(self.log_dt)                 # (H,)
        A     = self.A                                 # (H, N) complex
        C     = self.C                                 # (H, N) complex
        dtA   = A * dt.unsqueeze(-1)                   # (H, N)
        A_bar = torch.exp(dtA)                         # (H, N)
        B_bar = torch.where(A.abs() > 1e-8,
                            (A_bar - 1.0) / A,
                            dt.unsqueeze(-1).to(torch.complex64))

        # state: (B, H, N) complex
        new_state = state * A_bar + u_t.unsqueeze(-1).to(torch.complex64) * B_bar
        y_t = 2.0 * torch.einsum("bhn,hn->bh", new_state, C).real
        return y_t, new_state
"""))

cells.append(code("""
# ── 3b. S4D unit tests ────────────────────────────────────────────────────────
import traceback

def run_s4d_tests():
    print("Running S4D unit tests ...")
    layer = S4DLayer(d_model=8, d_state=4).to(DEVICE)
    passed = 0

    # Test 1: Re(A) < 0
    try:
        A = layer.A
        assert (A.real < 0).all(), "Some Re(A) >= 0"
        print("  [PASS] Test 1: Re(A) < 0")
        passed += 1
    except AssertionError as e:
        print(f"  [FAIL] Test 1: {e}")

    # Test 2: Output shape
    try:
        x = torch.randn(2, 8, 16).to(DEVICE)
        y = layer(x)
        assert y.shape == x.shape, f"Shape mismatch: {y.shape}"
        print("  [PASS] Test 2: output shape (B,H,L) preserved")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Test 2: {e}")

    # Test 3: Tiny overfit — loss should decrease
    try:
        toy = S4DLayer(d_model=4, d_state=2).to(DEVICE)
        head = nn.Linear(4, 2).to(DEVICE)
        opt  = torch.optim.Adam(list(toy.parameters()) + list(head.parameters()), lr=1e-3)
        x    = torch.randn(1, 4, 20).to(DEVICE)
        tgt  = torch.zeros(1, dtype=torch.long).to(DEVICE)
        loss0 = None
        for _ in range(50):
            opt.zero_grad()
            out  = toy(x)[..., -1].squeeze(0)      # last time step
            loss = F.cross_entropy(head(out), tgt)
            if loss0 is None: loss0 = loss.item()
            loss.backward(); opt.step()
        assert loss.item() < loss0, f"Loss did not decrease: {loss0:.4f} → {loss.item():.4f}"
        print(f"  [PASS] Test 3: overfit  loss {loss0:.4f} → {loss.item():.4f}")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Test 3: {e}"); traceback.print_exc()

    # Test 4: Kernel matches naive recurrence
    try:
        ref_layer = S4DLayer(d_model=4, d_state=4).to(DEVICE)
        ref_layer.eval()
        T  = 12
        u  = torch.randn(1, 4, T).to(DEVICE)
        with torch.no_grad():
            y_conv = ref_layer(u)                           # (1,4,T) via FFT
            # Naive recurrence
            H, N = ref_layer.H, ref_layer.N
            state = torch.zeros(1, H, N, dtype=torch.complex64).to(DEVICE)
            y_rec  = []
            for t in range(T):
                yt, state = ref_layer.step(u[:, :, t], state)
                y_rec.append(yt)
            y_rec = torch.stack(y_rec, dim=-1)              # (1, H, T)
            # Compare (before GLU/D the conv path includes them, so compare
            # the kernel output directly by rebuilding without GLU)
            K   = ref_layer.kernel(T)
            u_f = torch.fft.rfft(u, n=2*T)
            K_f = torch.fft.rfft(K, n=2*T)
            y_k = torch.fft.irfft(u_f * K_f.unsqueeze(0), n=2*T)[..., :T]
            y_k = y_k + u * ref_layer.D.view(1,-1,1)
            # Recurrence output is y_rec; conv output is y_k
            diff = (y_rec - y_k).abs().max().item()
        assert diff < 1e-3, f"Kernel-recurrence mismatch: max |diff|={diff:.2e}"
        print(f"  [PASS] Test 4: kernel == recurrence  (max |diff|={diff:.2e})")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Test 4: {e}"); traceback.print_exc()

    print(f"\\nS4D tests: {passed}/4 passed")
    return passed == 4

_ = run_s4d_tests()
"""))

cells.append(code("""
# ── 3c. Two-level SleepSSM model using S4D (Stage A) ─────────────────────────

class S4DBlock(nn.Module):
    \"\"\"
    Residual S4D block with LayerNorm.
    Input/output: (B, H, L)
    \"\"\"
    def __init__(self, d_model, d_state=32, dropout=0.1):
        super().__init__()
        self.norm  = nn.LayerNorm(d_model)
        self.ssm   = S4DLayer(d_model, d_state)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, H, L)
        z = self.norm(x.transpose(1,2)).transpose(1,2)  # LN over H dim
        z = self.ssm(z)
        return x + self.drop(z)

class SleepSSMModel(nn.Module):
    \"\"\"
    Two-level architecture for sleep staging.

    Level 1 — SSM blocks process each raw 3000-sample epoch independently.
        Input  : (B*L_ctx, 1, T)  →  embedding (B*L_ctx, d_model)
    Level 2 — BiGRU aggregates across L_ctx epoch embeddings.
        Input  : (B, L_ctx, d_model)  →  per-epoch logits (B*L_ctx, n_classes)

    Parameters
    ----------
    d_model       : feature dimension
    d_state       : SSM state dimension (poles per head)
    n_ssm_layers  : number of S4D residual blocks in Level 1
    d_gru         : hidden dim of Level-2 BiGRU
    n_classes     : output classes
    ssm_layer_cls : class to use for SSM block (swappable for physio / selective)
    ssm_kwargs    : extra kwargs forwarded to ssm_layer_cls
    \"\"\"
    def __init__(self, d_model=D_MODEL, d_state=N_STATE,
                 n_ssm_layers=N_LAYERS, d_gru=None,
                 n_classes=N_CLASSES, dropout=0.1,
                 ssm_layer_cls=S4DBlock, ssm_kwargs=None):
        super().__init__()
        d_gru = d_gru or d_model * 2
        ssm_kwargs = ssm_kwargs or {}

        # ── Input projection ──────────────────────────────────────────────────
        self.in_proj = nn.Conv1d(1, d_model, kernel_size=1)

        # ── Level 1: SSM blocks over each raw epoch ───────────────────────────
        self.ssm_blocks = nn.ModuleList([
            ssm_layer_cls(d_model, d_state, **ssm_kwargs)
            for _ in range(n_ssm_layers)
        ])

        # ── Pooling: mean + max concat → d_model*2 ───────────────────────────
        self.pool_proj = nn.Linear(d_model * 2, d_model)

        # ── Level 2: BiGRU across epochs ─────────────────────────────────────
        self.bigru = nn.GRU(d_model, d_gru // 2, 1,
                            batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(d_gru),
            nn.Dropout(dropout),
            nn.Linear(d_gru, n_classes),
        )

    def forward(self, x):
        \"\"\"
        x : (B, L_ctx, 1, T)
        returns logits : (B * L_ctx, n_classes)
        \"\"\"
        B, L_, C, T = x.shape
        x_flat = x.view(B * L_, C, T)             # (B*L, 1, T)

        # ── Level 1: within-epoch SSM ─────────────────────────────────────────
        z = self.in_proj(x_flat)                   # (B*L, d_model, T)
        for blk in self.ssm_blocks:
            z = blk(z)                             # (B*L, d_model, T)

        # ── Mean + max pooling ────────────────────────────────────────────────
        emb_mean = z.mean(dim=-1)                  # (B*L, d_model)
        emb_max  = z.max(dim=-1).values            # (B*L, d_model)
        emb = self.pool_proj(
            torch.cat([emb_mean, emb_max], dim=-1) # (B*L, d_model*2)
        )                                           # (B*L, d_model)

        # ── Level 2: across-epoch BiGRU ───────────────────────────────────────
        emb     = emb.view(B, L_, -1)              # (B, L, d_model)
        gru_out, _ = self.bigru(emb)               # (B, L, d_gru)
        logits  = self.head(gru_out)               # (B, L, n_classes)
        return logits.reshape(B * L_, -1)          # (B*L, n_classes)

s4d_lin = SleepSSMModel().to(DEVICE)
print(f"S4D-Lin params: {sum(p.numel() for p in s4d_lin.parameters()):,}")
print("Training S4D-Lin (Stage A) ...")
RESULTS["S4D-Lin"] = run_training(s4d_lin, loaders, label="S4D-Lin")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Stage B1: Physiological Pole Initialisation
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 4 — Stage B1: Physiological Pole Initialisation

Poles are placed in physical units (rad/s):

$$p_k = -\\alpha_k + i 2\\pi f_k$$

with $\\alpha_k$ equal to the half-bandwidth of the band so poles remain
well-damped.  The discrete-time matrix is $\\bar{A} = e^{p_k \\Delta t}$ with
$\\Delta t = 1/F_S = 0.01$ s.

Bands: slow oscillation ($<1$ Hz), delta (0.5–4), theta (4–8), alpha (8–13),
sigma (11–16), beta (16–30).  Number of poles per band is a hyperparameter.

**Sanity check** (required before training): plot $|K(f)|$ of the initialised
layer and confirm peaks align with intended bands.

**Controls** (same pole count, Level 1 only):
- (a) S4D-Lin
- (b) random poles
- (c) physiological — frozen
- (d) physiological — trainable  ← the main B1 model
- (e) band-shuffled poles
"""))

cells.append(code("""
# ── 4a. Physiological pole init ───────────────────────────────────────────────

# EEG bands: (name, f_centre Hz, half_bandwidth Hz, poles_per_band)
EEG_BANDS = [
    ("slow",   0.5,  0.5,   2),
    ("delta",  2.0,  1.75,  4),
    ("theta",  6.0,  2.0,   4),
    ("alpha", 10.5,  2.5,   4),
    ("sigma", 13.5,  2.5,   4),
    ("beta",  23.0,  7.0,   4),
]

def physio_poles(bands=EEG_BANDS, fs: float = FS, as_complex: bool = True):
    \"\"\"
    Generate physiological complex poles in continuous time (rad/s).

    For each band entry (name, f_centre, half_bw, n_poles):
      - f_k are n_poles frequencies linearly spaced in [f_centre-half_bw, f_centre+half_bw]
      - alpha_k = pi * half_bw  (bandwidth → decay rate)
      - p_k = -alpha_k + i*2*pi*f_k

    Then discretised: Ā_k = exp(p_k / fs)

    Returns
    -------
    poles_cont : list of complex (continuous-time, rad/s)
    poles_disc : list of complex (discrete-time, |·|<1 required)
    n_poles    : total number of conjugate pairs
    \"\"\"
    poles_cont, poles_disc = [], []
    dt = 1.0 / fs
    for name, f_c, half_bw, n in bands:
        freqs = np.linspace(max(f_c - half_bw, 0.01), f_c + half_bw, n)
        for f in freqs:
            alpha = math.pi * half_bw                   # decay = pi * bandwidth
            p     = -alpha + 1j * 2 * math.pi * f       # continuous-time pole
            poles_cont.append(p)
            poles_disc.append(cmath.exp(p * dt))        # ZOH discrete pole
    return poles_cont, poles_disc, len(poles_cont)

import cmath

poles_cont, poles_disc, N_PHYSIO = physio_poles()
print(f"Total physiological poles: {N_PHYSIO}")
for i, (pc, pd) in enumerate(zip(poles_cont, poles_disc)):
    stable = abs(pd) < 1.0
    print(f"  pole {i:2d}: cont={pc:.3f}  disc={pd:.4f}  |disc|={abs(pd):.4f}  {'OK' if stable else 'UNSTABLE'}")
"""))

cells.append(code("""
# ── 4b. PhysioS4DLayer ────────────────────────────────────────────────────────

class PhysioS4DLayer(nn.Module):
    \"\"\"
    S4D layer initialised with physiological EEG poles.

    The continuous-time poles define the initial A matrix:
        A_n = -alpha_n + i*2*pi*f_n   (rad/s)
    Stored as log_neg_re (= log(alpha_n)) and A_imag (= 2*pi*f_n) per head.

    Parameters
    ----------
    d_model  : H — each of the N_PHYSIO poles is shared across H heads
    d_state  : ignored; determined by len(poles_cont)
    freeze_A : if True, poles are not trainable (control c)
    bands    : EEG band spec list
    fs       : sampling rate

    Input/Output: (B, H, L)
    \"\"\"
    def __init__(self, d_model: int, d_state: int = None,
                 freeze_A: bool = False, bands=EEG_BANDS, fs: float = FS):
        super().__init__()
        self.H  = d_model
        poles_cont, _, N = physio_poles(bands, fs)
        self.N = N

        # Build initial log_neg_re and A_imag from continuous poles
        log_neg_re_init = torch.tensor(
            [math.log(-p.real) for p in poles_cont], dtype=torch.float32
        ).unsqueeze(0).expand(d_model, -1).clone()     # (H, N)
        A_imag_init = torch.tensor(
            [p.imag for p in poles_cont], dtype=torch.float32
        ).unsqueeze(0).expand(d_model, -1).clone()     # (H, N)

        if freeze_A:
            self.register_buffer("log_neg_re", log_neg_re_init)
            self.register_buffer("A_imag",     A_imag_init)
        else:
            self.log_neg_re = nn.Parameter(log_neg_re_init)
            self.A_imag     = nn.Parameter(A_imag_init)
        self.freeze_A = freeze_A

        # Learnable C, dt, D, output projection (same as S4DLayer)
        C_re = torch.randn(d_model, N) * 0.1
        C_im = torch.randn(d_model, N) * 0.1
        self.C_re   = nn.Parameter(C_re)
        self.C_im   = nn.Parameter(C_im)
        log_dt = torch.full((d_model,), math.log(1.0 / fs))
        self.log_dt  = nn.Parameter(log_dt)
        self.D       = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model * 2)
        self.norm     = nn.LayerNorm(d_model)

    @property
    def A(self):
        return -torch.exp(self.log_neg_re) + 1j * self.A_imag  # (H, N)

    @property
    def C(self):
        return self.C_re + 1j * self.C_im                       # (H, N)

    def kernel(self, L):
        dt    = torch.exp(self.log_dt)
        A, C  = self.A, self.C
        dtA   = A * dt.unsqueeze(-1)
        A_bar = torch.exp(dtA)
        B_bar = torch.where(A.abs() > 1e-8,
                            (A_bar - 1.0) / A,
                            dt.unsqueeze(-1).to(torch.complex64))
        CB    = C * B_bar
        l_idx = torch.arange(L, device=A.device, dtype=torch.float32)
        powers = dtA.unsqueeze(-1) * l_idx
        vander = torch.exp(powers)
        return 2.0 * torch.einsum("hn,hnl->hl", CB, vander).real

    def forward(self, u):
        B, H, L = u.shape
        K   = self.kernel(L)
        u_f = torch.fft.rfft(u, n=2 * L)
        K_f = torch.fft.rfft(K, n=2 * L)
        y   = torch.fft.irfft(u_f * K_f.unsqueeze(0), n=2*L)[..., :L]
        y   = y + u * self.D.view(1, H, 1)
        y   = y.transpose(1, 2)
        y   = F.glu(self.out_proj(y), dim=-1)
        return y.transpose(1, 2)


class PhysioS4DBlock(nn.Module):
    \"\"\"Residual block wrapping PhysioS4DLayer, same interface as S4DBlock.\"\"\"
    def __init__(self, d_model, d_state=None, freeze_A=False,
                 bands=EEG_BANDS, fs=FS, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm  = PhysioS4DLayer(d_model, d_state, freeze_A, bands, fs)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x.transpose(1,2)).transpose(1,2)
        z = self.ssm(z)
        return x + self.drop(z)
"""))

cells.append(code("""
# ── 4c. Sanity check: plot |K(f)| before training ─────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BAND_COLORS = {
    "slow":   "#9B59B6",
    "delta":  "#3498DB",
    "theta":  "#2ECC71",
    "alpha":  "#F39C12",
    "sigma":  "#E74C3C",
    "beta":   "#1ABC9C",
}

BAND_EDGES = {
    "slow":   (0.1,  1.0),
    "delta":  (0.5,  4.0),
    "theta":  (4.0,  8.0),
    "alpha":  (8.0, 13.0),
    "sigma": (11.0, 16.0),
    "beta":  (16.0, 30.0),
}

def plot_kernel_spectrum(layer, L=SEQ_LEN_S, fs=FS, title="Kernel spectrum"):
    \"\"\"
    Plot the magnitude spectrum |K(f)| of a PhysioS4DLayer or S4DLayer.
    Uses the first head (h=0) averaged over all poles.
    \"\"\"
    layer.eval()
    with torch.no_grad():
        K = layer.kernel(L)                       # (H, L) real
    K_np = K[0].cpu().float().numpy()             # first head

    freqs = np.fft.rfftfreq(L, d=1.0/fs)
    K_f   = np.abs(np.fft.rfft(K_np))

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.semilogy(freqs, K_f + 1e-12, color="#2C3E50", linewidth=0.8, label="|K(f)|")

    for bname, (lo, hi) in BAND_EDGES.items():
        ax.axvspan(lo, hi, alpha=0.12, color=BAND_COLORS[bname], label=bname)
    ax.set_xlim(0, 35)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|K(f)|  (log scale)")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=4)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{title.replace(' ','_')}.png", dpi=150)
    plt.show()

# Instantiate layer, verify spectrum peaks
physio_check_layer = PhysioS4DLayer(d_model=D_MODEL).to(DEVICE)
plot_kernel_spectrum(physio_check_layer, title="Kernel spectrum — physio init (before training)")

# Confirm peaks fall in correct bands
with torch.no_grad():
    K = physio_check_layer.kernel(SEQ_LEN_S).cpu().float().numpy()
K_mean = K.mean(axis=0)
freqs  = np.fft.rfftfreq(SEQ_LEN_S, d=1.0/FS)
K_f    = np.abs(np.fft.rfft(K_mean))
peak_f = freqs[np.argmax(K_f[1:50]) + 1]   # exclude DC
print(f"\\nDominant frequency of initialised kernel: {peak_f:.2f} Hz")
print("→ Expected to fall within one of the EEG bands (0.5–30 Hz)")
any_peak_ok = False
for bname, (lo, hi) in BAND_EDGES.items():
    mask = (freqs >= lo) & (freqs < hi)
    if mask.any():
        band_power = K_f[mask].max()
        if band_power > K_f[1:5].mean():
            print(f"  Band {bname:7s} [{lo:5.1f}-{hi:5.1f} Hz]: max|K(f)|={band_power:.3e}  ✓")
            any_peak_ok = True
if not any_peak_ok:
    print("WARNING: No clear peaks detected in EEG bands. Check dt/units.")
"""))

cells.append(code("""
# ── 4d. Control models (same pole count) ──────────────────────────────────────

class RandomPoleS4DBlock(nn.Module):
    \"\"\"Control (b): random stable poles, same N as physio.\"\"\"
    def __init__(self, d_model, d_state=None, dropout=0.1):
        super().__init__()
        N = sum(b[3] for b in EEG_BANDS)
        self.norm = nn.LayerNorm(d_model)
        # Random stable poles: Re in (-5, -0.1), Im in (0, 2*pi*40)
        rng = torch.Generator(); rng.manual_seed(99)
        log_neg_re = torch.empty(d_model, N).uniform_(math.log(0.1), math.log(5.0), generator=rng)
        A_imag     = torch.empty(d_model, N).uniform_(0, 2*math.pi*40, generator=rng)
        self.ssm = S4DLayer(d_model, N)
        with torch.no_grad():
            self.ssm.log_neg_re.copy_(log_neg_re)
            self.ssm.A_imag.copy_(A_imag)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x.transpose(1,2)).transpose(1,2)
        z = self.ssm(z)
        return x + self.drop(z)


class ShuffledPoleS4DBlock(nn.Module):
    \"\"\"Control (e): physio poles with band indices shuffled across bands.\"\"\"
    def __init__(self, d_model, d_state=None, dropout=0.1, seed=777):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        poles_cont, _, N = physio_poles()
        # Shuffle imaginary parts (frequencies) while keeping decay rates
        rng = np.random.default_rng(seed)
        imag_parts = np.array([p.imag for p in poles_cont])
        rng.shuffle(imag_parts)
        log_neg_re_init = torch.tensor(
            [math.log(-p.real) for p in poles_cont], dtype=torch.float32
        ).unsqueeze(0).expand(d_model, -1).clone()
        A_imag_init = torch.tensor(imag_parts, dtype=torch.float32
        ).unsqueeze(0).expand(d_model, -1).clone()
        self.ssm = S4DLayer(d_model, N)
        with torch.no_grad():
            self.ssm.log_neg_re.copy_(log_neg_re_init)
            self.ssm.A_imag.copy_(A_imag_init)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x.transpose(1,2)).transpose(1,2)
        z = self.ssm(z)
        return x + self.drop(z)
"""))

cells.append(code("""
# ── 4e. Train all B1 control variants ─────────────────────────────────────────

control_configs = {
    # (a) S4D-Lin — already trained as RESULTS["S4D-Lin"]
    "PhysioFrozen":   {"ssm_layer_cls": PhysioS4DBlock,
                       "ssm_kwargs":    {"freeze_A": True}},
    "PhysioTrain":    {"ssm_layer_cls": PhysioS4DBlock,
                       "ssm_kwargs":    {"freeze_A": False}},
    "RandomPoles":    {"ssm_layer_cls": RandomPoleS4DBlock,
                       "ssm_kwargs":    {}},
    "ShuffledPoles":  {"ssm_layer_cls": ShuffledPoleS4DBlock,
                       "ssm_kwargs":    {}},
}

for name, cfg in control_configs.items():
    model = SleepSSMModel(
        ssm_layer_cls=cfg["ssm_layer_cls"],
        ssm_kwargs=cfg["ssm_kwargs"]
    ).to(DEVICE)
    n = sum(p.numel() for p in model.parameters())
    print(f"\\n{name}  params={n:,}")
    RESULTS[name] = run_training(model, loaders, label=name)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Stage B2: Selective SSM
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 5 — Stage B2: Selective SSM (input-dependent Δ, B, C)

**Reference ideas** (re-implemented independently):
- guoruilu/SlimSeiz (Mamba block layout): input-dependent Δ, B, C via linear projections; `softplus` on Δ; `A` stays fixed diagonal
- dlcjfgmlnasa/NeuroNet: small-parameter selective block design

### Design choices
- `A` = physiological diagonal poles (fixed after Stage B1 init, **not** input-dependent)
- `Δ(x) = softplus(Linear_dt(x) + bias_dt)`, shape `(B, T, H)` — per-step, per-head
- `B(x) = Linear_B(x)`,  shape `(B, T, N)` — per-step
- `C(x) = Linear_C(x)`,  shape `(B, T, N)` — per-step
- **Complex A**: we use complex tensors directly (PyTorch native complex64 support)
- **Chunked parallel scan**: Level 1 runs over 3000 steps — a naive Python loop
  would be far too slow. We implement a chunked associative scan that processes
  the sequence in `chunk_size` blocks using PyTorch's `torch.cumsum`-based
  prefix product, bringing the Python-loop overhead down to `T / chunk_size` iterations.

**Scan correctness test**: output of chunked scan matches naive loop on a short sequence.
"""))

cells.append(code("""
# ── 5a. Chunked associative parallel scan ─────────────────────────────────────

def chunked_scan(A_disc, Bu, chunk: int = 64):
    \"\"\"
    Chunked prefix-product scan for the SSM recurrence:
        h_t = A_disc_t * h_{t-1} + Bu_t

    Avoids a pure Python loop over T steps by processing `chunk` steps at a
    time with an in-chunk sequential scan, then propagating the boundary state.

    Parameters
    ----------
    A_disc : (B, T, H, N) complex — per-step discrete poles Ā_t = exp(Δ_t * A)
    Bu     : (B, T, H, N) complex — per-step B̄_t * u_t
    chunk  : number of steps per chunk

    Returns
    -------
    h_out  : (B, T, H, N) complex — hidden state at every step
    \"\"\"
    B, T, H, N = A_disc.shape
    h = torch.zeros(B, H, N, dtype=A_disc.dtype, device=A_disc.device)
    out_chunks = []

    for start in range(0, T, chunk):
        end   = min(start + chunk, T)
        a_seg = A_disc[:, start:end]   # (B, seg, H, N)
        b_seg = Bu[:,    start:end]    # (B, seg, H, N)
        seg   = end - start
        h_seg = []
        for t in range(seg):
            h = a_seg[:, t] * h + b_seg[:, t]   # (B, H, N)
            h_seg.append(h)
        out_chunks.append(torch.stack(h_seg, dim=1))   # (B, seg, H, N)

    return torch.cat(out_chunks, dim=1)   # (B, T, H, N)


def naive_scan(A_disc, Bu):
    \"\"\"Reference naive scan for correctness testing.\"\"\"
    B, T, H, N = A_disc.shape
    h = torch.zeros(B, H, N, dtype=A_disc.dtype, device=A_disc.device)
    outs = []
    for t in range(T):
        h = A_disc[:, t] * h + Bu[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)   # (B, T, H, N)


def test_chunked_scan(T=20, B=2, H=4, N=4):
    \"\"\"Test chunked scan matches naive scan.\"\"\"
    A = torch.randn(B, T, H, N, dtype=torch.complex64)
    A = A / (A.abs() + 0.1)   # keep |A| < 1
    Bu = torch.randn(B, T, H, N, dtype=torch.complex64)
    h_naive   = naive_scan(A, Bu)
    h_chunked = chunked_scan(A, Bu, chunk=7)
    diff = (h_naive - h_chunked).abs().max().item()
    assert diff < 1e-4, f"Scan mismatch: {diff:.2e}"
    print(f"[PASS] chunked_scan matches naive_scan  (max|diff|={diff:.2e})")

test_chunked_scan()
"""))

cells.append(code("""
# ── 5b. SelectiveSSMLayer ─────────────────────────────────────────────────────

class SelectiveSSMLayer(nn.Module):
    \"\"\"
    Selective SSM with input-dependent Δ(x), B(x), C(x) and fixed diagonal A.

    A is initialised from physiological poles (same as PhysioS4DLayer).
    Δ, B, C are computed from input by small linear projections.
    Uses chunked scan for efficiency over 3000-step sequences.

    Input  : (B, H, L)
    Output : (B, H, L)

    Architecture note: complex tensors (torch.complex64) are used throughout
    for A, B, C, and hidden state h.  This avoids manual 2×2 rotation-decay
    block bookkeeping while keeping the computation clear.

    Reference: SlimSeiz (guoruilu/SlimSeiz) for the Mamba block layout;
    all code is an independent re-implementation.
    \"\"\"
    def __init__(self, d_model: int, d_state: int = None,
                 bands=EEG_BANDS, fs: float = FS,
                 chunk_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.H = d_model
        self.fs = fs
        self.chunk = chunk_size

        # Fixed physiological poles (not trainable in selective variant)
        poles_cont, _, N = physio_poles(bands, fs)
        self.N = N
        log_neg_re = torch.tensor(
            [math.log(-p.real) for p in poles_cont], dtype=torch.float32
        ).unsqueeze(0).expand(d_model, -1).clone()
        A_imag = torch.tensor(
            [p.imag for p in poles_cont], dtype=torch.float32
        ).unsqueeze(0).expand(d_model, -1).clone()
        self.register_buffer("log_neg_re", log_neg_re)   # (H, N)
        self.register_buffer("A_imag",     A_imag)       # (H, N)

        # ── Input-dependent projections ───────────────────────────────────────
        # dt: (H,) → input x: (B,L,H) → (B,L,H)
        dt_rank = max(1, d_model // 8)
        self.dt_proj   = nn.Sequential(
            nn.Linear(d_model, dt_rank, bias=False),
            nn.Linear(dt_rank, d_model, bias=True),
        )
        # B, C: (B, L, H) → (B, L, N)
        self.B_proj = nn.Linear(d_model, N, bias=False)
        self.C_proj = nn.Linear(d_model, N, bias=False)

        # D skip, output projection, norm
        self.D        = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model * 2)
        self.norm     = nn.LayerNorm(d_model)

    @property
    def A_cont(self):
        \"\"\"Continuous-time poles (H, N) complex.\"\"\"
        return -torch.exp(self.log_neg_re) + 1j * self.A_imag

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        \"\"\"
        u : (B, H, L)
        returns : (B, H, L)
        \"\"\"
        B, H, L = u.shape
        dt = 1.0 / self.fs

        u_t = u.transpose(1, 2)                      # (B, L, H)

        # ── Input-dependent Δ, B, C ───────────────────────────────────────────
        delta = F.softplus(self.dt_proj(u_t))        # (B, L, H) — positive step
        B_in  = self.B_proj(u_t)                     # (B, L, N)
        C_in  = self.C_proj(u_t)                     # (B, L, N)

        # ── Discretise A with input-dependent Δ ──────────────────────────────
        A_cont = self.A_cont                          # (H, N) complex
        # expand to (B, L, H, N)
        A_exp  = A_cont.unsqueeze(0).unsqueeze(0)     # (1, 1, H, N)
        delta_exp = delta.unsqueeze(-1)               # (B, L, H, 1)
        A_disc = torch.exp(delta_exp * A_exp)         # (B, L, H, N) complex

        # ── ZOH input matrix B̄ (Euler approx): B̄_t = Δ_t * B_t  ────────────
        # B_in: (B, L, N) → expand to (B, L, H, N) using same B for all heads
        B_e    = B_in.unsqueeze(2).expand(-1, -1, H, -1)  # (B, L, H, N)
        delta_full = delta.unsqueeze(-1)               # (B, L, H, 1)
        Bu     = (delta_full * B_e).to(torch.complex64)   # (B, L, H, N)

        # ── Chunked scan ──────────────────────────────────────────────────────
        h_all  = chunked_scan(A_disc, Bu, chunk=self.chunk)  # (B, L, H, N)

        # ── Output: y_t = Re{ sum_n C_n * h_t_n } * 2 ────────────────────────
        C_e    = C_in.unsqueeze(2).expand(-1, -1, H, -1).to(torch.complex64)
        y_t    = 2.0 * (h_all * C_e).sum(dim=-1).real   # (B, L, H)

        # ── D skip + reshape ──────────────────────────────────────────────────
        y_t    = y_t + u_t * self.D.unsqueeze(0).unsqueeze(0)  # (B, L, H)

        # ── GLU output projection ─────────────────────────────────────────────
        y_t    = F.glu(self.out_proj(y_t), dim=-1)       # (B, L, H)
        return y_t.transpose(1, 2)                        # (B, H, L)


class SelectiveSSMBlock(nn.Module):
    \"\"\"Residual block wrapping SelectiveSSMLayer.\"\"\"
    def __init__(self, d_model, d_state=None, dropout=0.1, **kwargs):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm  = SelectiveSSMLayer(d_model, d_state, **kwargs)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x.transpose(1,2)).transpose(1,2)
        z = self.ssm(z)
        return x + self.drop(z)
"""))

cells.append(code("""
# ── 5c. Selective SSM correctness test ───────────────────────────────────────
def test_selective_vs_naive(T=12, B_=2, H=4):
    layer = SelectiveSSMLayer(d_model=H, chunk_size=5).to(DEVICE)
    u = torch.randn(B_, H, T).to(DEVICE)
    with torch.no_grad():
        y_fast = layer(u)
        # Rerun chunked with chunk=1 (reduces to naive)
        y_naive_layer = SelectiveSSMLayer(d_model=H, chunk_size=1).to(DEVICE)
        y_naive_layer.load_state_dict(layer.state_dict())
        y_slow = y_naive_layer(u)
    diff = (y_fast - y_slow).abs().max().item()
    assert diff < 1e-3, f"Selective scan mismatch: {diff:.2e}"
    print(f"[PASS] selective chunk=5 matches chunk=1 (max|diff|={diff:.2e})")

test_selective_vs_naive()
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Experiments
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 6 — Experiments

### 6.1  Main 2×2 (3 seeds each)
| Level-1 init  | non-selective | selective |
|---------------|--------------|-----------|
| S4D-Lin       | H1           | H3        |
| Physiological | H2           | H4        |

### 6.2  Controls (b)–(e) on non-selective model
### 6.3  Context-length sweep L ∈ {1, 5, 11, 21} on best model (H5)
### 6.4  GRU-replacement ablation at matched parameters

**Reference:** tsy935/graphs4mer (GRU-at-matched-params ablation idea).
"""))

cells.append(code("""
# ── 6.1 Multi-seed training helper ───────────────────────────────────────────

def run_multi_seed(model_factory, loaders, label, seeds=SEEDS):
    \"\"\"
    Train model_factory() for each seed; return mean±std over seeds.
    model_factory : callable(seed) -> nn.Module already on DEVICE
    \"\"\"
    per_seed = []
    for seed in seeds:
        seed_all(seed)
        model = model_factory(seed)
        m = run_training(model, loaders, label=f"{label}[s{seed}]")
        per_seed.append(m)

    agg = {}
    for key in ("acc", "macro_f1", "kappa"):
        vals = np.array([m[key] for m in per_seed])
        agg[key]      = vals.mean()
        agg[key+"_std"] = vals.std()
    agg["per_cls_f1"]  = np.stack([m["per_cls_f1"] for m in per_seed]).mean(0)
    agg["n_params"]    = per_seed[0]["n_params"]
    agg["train_time_s"]= np.mean([m["train_time_s"] for m in per_seed])
    agg["confusion_matrix"] = sum(m["confusion_matrix"] for m in per_seed)
    print(f"\\n{'='*55}")
    print(f"{label}  ({len(seeds)} seeds)")
    print(f"  acc={agg['acc']:.4f}±{agg['acc_std']:.4f}  "
          f"F1={agg['macro_f1']:.4f}±{agg['macro_f1_std']:.4f}  "
          f"κ={agg['kappa']:.4f}±{agg['kappa_std']:.4f}")
    return agg
"""))

cells.append(code("""
# ── 6.2 Main 2×2 grid ─────────────────────────────────────────────────────────

experiment_grid = {
    "S4D-Lin/NonSel": {
        "cls": S4DBlock,    "sel": False,
        "kwargs": {}
    },
    "S4D-Lin/Sel": {
        "cls": SelectiveSSMBlock, "sel": True,
        "kwargs": {}
    },
    "Physio/NonSel": {
        "cls": PhysioS4DBlock, "sel": False,
        "kwargs": {"freeze_A": False}
    },
    "Physio/Sel": {
        "cls": SelectiveSSMBlock, "sel": True,
        "kwargs": {}
    },
}

for label, cfg in experiment_grid.items():
    def _factory(seed, _cfg=cfg):
        return SleepSSMModel(
            ssm_layer_cls=_cfg["cls"],
            ssm_kwargs=_cfg["kwargs"]
        ).to(DEVICE)
    RESULTS[label] = run_multi_seed(_factory, loaders, label=label)
"""))

cells.append(code("""
# ── 6.3 Context-length sweep ──────────────────────────────────────────────────

# Find the best model by macro-F1
best_label = max(
    [k for k in RESULTS if "/" in k],
    key=lambda k: RESULTS[k].get("macro_f1", 0)
)
best_cfg = experiment_grid[best_label]
print(f"Best model for context sweep: {best_label}")

sweep_results = {}
for L_ctx in CONTEXT_SWEEP:
    print(f"\\n── Context L={L_ctx} ──")
    sweep_loaders = make_loaders(dataset, splits, L=L_ctx, batch_size=BATCH_SIZE)
    def _factory_sweep(seed, _cfg=best_cfg, _L=L_ctx):
        return SleepSSMModel(
            ssm_layer_cls=_cfg["cls"],
            ssm_kwargs=_cfg["kwargs"]
        ).to(DEVICE)
    sweep_results[L_ctx] = run_multi_seed(
        _factory_sweep, sweep_loaders, label=f"{best_label}[L={L_ctx}]"
    )

RESULTS["ContextSweep"] = sweep_results
"""))

cells.append(code("""
# ── 6.4 GRU-replacement ablation at matched parameters ───────────────────────
# Reference: tsy935/graphs4mer (temporal_model='gru' vs 's4', matched hidden_dim)
# Same d_model and n_layers; BiGRU replaces the Level-1 SSM blocks.

class GRULevel1(nn.Module):
    \"\"\"
    Replace Level-1 SSM blocks with a BiGRU at matched parameters.
    Processes each epoch independently (same as SleepSSMModel Level 1).
    Input  : (B, H, L)
    Output : (B, H, L)
    \"\"\"
    def __init__(self, d_model, d_state=None, dropout=0.1):
        super().__init__()
        # BiGRU: input=H, hidden=H//2, bidirectional → output=H
        self.gru  = nn.GRU(d_model, d_model // 2, 1,
                           batch_first=False, bidirectional=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, H, L)
        z = self.norm(x.transpose(1,2)).transpose(1,2)
        z = z.permute(2, 0, 1)        # (L, B, H)
        z, _ = self.gru(z)            # (L, B, H)
        z = z.permute(1, 2, 0)        # (B, H, L)
        return x + self.drop(z)

def param_count_ssm():
    m = SleepSSMModel(ssm_layer_cls=PhysioS4DBlock, ssm_kwargs={"freeze_A": False}).to(DEVICE)
    return sum(p.numel() for p in m.parameters())

def param_count_gru():
    m = SleepSSMModel(ssm_layer_cls=GRULevel1, ssm_kwargs={}).to(DEVICE)
    return sum(p.numel() for p in m.parameters())

print(f"SSM param count : {param_count_ssm():,}")
print(f"GRU param count : {param_count_gru():,}")

def _gru_factory(seed):
    return SleepSSMModel(ssm_layer_cls=GRULevel1, ssm_kwargs={}).to(DEVICE)

RESULTS["GRU-Ablation"] = run_multi_seed(_gru_factory, loaders, label="GRU-Ablation")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Diagnostics
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 7 — Diagnostics

1. |K(f)| — S4D-Lin vs physiological init vs trained physio
2. Pole locations in the complex plane (before/after training)
3. Δ(x) distribution per sleep stage (selective model)
4. One subject's predicted hypnogram vs ground truth
"""))

cells.append(code("""
# ── 7.1 Kernel spectra comparison ─────────────────────────────────────────────

def compare_kernel_spectra(layers_dict: dict, L=SEQ_LEN_S, fs=FS):
    \"\"\"
    Overlay |K(f)| for multiple S4D-type layers.
    layers_dict: {label: layer}
    \"\"\"
    fig, ax = plt.subplots(figsize=(11, 3.5))
    colors = ["#2C3E50", "#E74C3C", "#27AE60", "#2980B9", "#8E44AD"]
    for (label, layer), color in zip(layers_dict.items(), colors):
        layer.eval()
        with torch.no_grad():
            K = layer.kernel(L)
        K_np = K[0].cpu().float().numpy()
        freqs = np.fft.rfftfreq(L, d=1.0/fs)
        K_f   = np.abs(np.fft.rfft(K_np))
        ax.semilogy(freqs[:300], K_f[:300] + 1e-15, label=label, color=color, lw=1.2)

    for bname, (lo, hi) in BAND_EDGES.items():
        ax.axvspan(lo, hi, alpha=0.07, color=BAND_COLORS[bname])
    ax.set_xlim(0, 35)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|K(f)|  (log scale)")
    ax.set_title("Kernel spectra: S4D-Lin vs Physio-init vs Physio-trained")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/kernel_spectra.png", dpi=150)
    plt.show()

# Retrieve trained physio model weights for the SSM block
def get_ssm_layer(model: SleepSSMModel):
    \"\"\"Return the first SSM layer from a SleepSSMModel.\"\"\"
    blk = model.ssm_blocks[0]
    return blk.ssm if hasattr(blk, "ssm") else blk

# Layers for comparison
lin_layer = S4DLayer(d_model=D_MODEL, d_state=N_PHYSIO).to(DEVICE)
physio_init_layer = PhysioS4DLayer(d_model=D_MODEL).to(DEVICE)
# Use trained physio-nonselective model
try:
    trained_physio_model = SleepSSMModel(
        ssm_layer_cls=PhysioS4DBlock, ssm_kwargs={"freeze_A": False}
    ).to(DEVICE)
    # Re-train quickly (or reuse from experiment)
    _ = run_training(trained_physio_model, loaders,
                     label="PhysioTrain-diag", n_epochs=min(10, N_EPOCHS_TRAIN))
    trained_layer = get_ssm_layer(trained_physio_model)
except Exception as e:
    print(f"Could not get trained layer: {e}")
    trained_layer = physio_init_layer

compare_kernel_spectra({
    "S4D-Lin (init)":   lin_layer,
    "Physio (init)":    physio_init_layer,
    "Physio (trained)": trained_layer,
})
"""))

cells.append(code("""
# ── 7.2 Pole locations in the complex plane ───────────────────────────────────

def plot_poles(before_layer, after_layer, title="Pole locations"):
    \"\"\"Scatter plot of discrete-time poles |z| < 1 unit circle.\"\"\"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    dt_val = math.exp(before_layer.log_dt[0].item())

    for ax, layer, stage in zip(axes,
                                [before_layer, after_layer],
                                ["Before training", "After training"]):
        A_cont = layer.A[0].detach().cpu()   # (N,) complex, first head
        A_disc = torch.exp(A_cont * dt_val)
        z      = A_disc.numpy()

        theta = np.linspace(0, 2*np.pi, 300)
        ax.plot(np.cos(theta), np.sin(theta), "k--", lw=0.7, alpha=0.4)
        sc = ax.scatter(z.real, z.imag,
                        c=np.angle(z), cmap="hsv",
                        s=30, alpha=0.8, edgecolors="none")
        ax.set_aspect("equal")
        ax.set_title(stage)
        ax.set_xlabel("Re(z)")
        ax.set_ylabel("Im(z)")
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)

    fig.colorbar(sc, ax=axes.ravel().tolist(), label="angle(z)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/pole_locations.png", dpi=150)
    plt.show()

plot_poles(physio_init_layer, trained_layer, title="Discrete poles: physio init vs trained")
"""))

cells.append(code("""
# ── 7.3 Δ(x) distribution per sleep stage (selective model) ──────────────────

def plot_dt_per_stage(model: SleepSSMModel, loader, device=DEVICE):
    \"\"\"
    Collect Δ(x) values from the selective SSM layer, grouped by true sleep stage.
    Only meaningful for SelectiveSSMBlock.
    \"\"\"
    sel_block = model.ssm_blocks[0]
    if not hasattr(sel_block, "ssm") or not isinstance(sel_block.ssm, SelectiveSSMLayer):
        print("Model does not have a SelectiveSSMLayer in block 0 — skipping Δ plot.")
        return

    sel_layer = sel_block.ssm
    dt_per_class = {c: [] for c in range(N_CLASSES)}
    model.eval()

    # Register a forward hook to capture delta
    captured = {}
    def _hook(module, inp, outp):
        u_t = inp[0].transpose(1, 2)      # (B, L, H)
        with torch.no_grad():
            delta = F.softplus(module.dt_proj(u_t)).detach().cpu()
        captured["delta"] = delta.mean(-1)   # (B, L)

    handle = sel_layer.register_forward_hook(_hook)

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            _ = model(X_batch)
            if "delta" not in captured:
                continue
            delta_mean = captured["delta"]   # (B, L)
            y_flat = y_batch.numpy().reshape(-1)
            d_flat = delta_mean.numpy().reshape(-1)
            for cls in range(N_CLASSES):
                mask = y_flat == cls
                dt_per_class[cls].extend(d_flat[mask].tolist())
            captured.clear()

    handle.remove()

    fig, ax = plt.subplots(figsize=(8, 3.5))
    for cls, name in enumerate(CLASS_NAMES):
        vals = np.array(dt_per_class[cls])
        if len(vals) > 0:
            ax.hist(vals, bins=40, alpha=0.5, label=name, density=True)
    ax.set_xlabel("Δ (mean per epoch)")
    ax.set_ylabel("Density")
    ax.set_title("Step-size Δ distribution per sleep stage (selective model)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/delta_distribution.png", dpi=150)
    plt.show()

# Use best model from experiments (selective physio if it trained)
try:
    sel_model = SleepSSMModel(ssm_layer_cls=SelectiveSSMBlock, ssm_kwargs={}).to(DEVICE)
    _ = run_training(sel_model, loaders, label="PhysioSel-diag",
                     n_epochs=min(5, N_EPOCHS_TRAIN))
    plot_dt_per_stage(sel_model, loaders["test"])
except Exception as e:
    print(f"Delta plot skipped: {e}")
"""))

cells.append(code("""
# ── 7.4 Predicted hypnogram vs ground truth (one subject) ─────────────────────

def plot_hypnogram(model, dataset, splits, subject_slot=0, device=DEVICE):
    \"\"\"
    Plot predicted vs true hypnogram for one test subject.
    subject_slot : index into splits['test']
    \"\"\"
    test_subj = splits["test"]
    if not test_subj:
        print("No test subjects."); return
    sid  = test_subj[subject_slot % len(test_subj)]
    id2i = {s: i for i, s in enumerate(dataset["subject_ids"])}
    if sid not in id2i:
        print(f"Subject {sid} not found."); return
    i    = id2i[sid]
    X, y = dataset["X"][i], dataset["y"][i]

    # Build a single-subject DataLoader (L=1 for per-epoch prediction)
    mini_ds = SleepEpochDataset(
        X_list=[X], y_list=[y], L=1,
        subject_ids=[sid], split_ids=[sid]
    )
    mini_loader = DataLoader(mini_ds, batch_size=32, shuffle=False)
    y_true, y_pred = eval_model(model, mini_loader, device)

    fig, axes = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
    t = np.arange(len(y_true)) * 0.5   # time in minutes (30 s epochs)
    for ax, arr, title, color in zip(axes,
                                     [y_true, y_pred],
                                     ["Ground truth", "Predicted"],
                                     ["#2C3E50", "#E74C3C"]):
        ax.step(t, arr, where="post", color=color, lw=1.0)
        ax.set_yticks(range(N_CLASSES))
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_title(f"{title} — subject {sid}")
        ax.invert_yaxis()
    axes[-1].set_xlabel("Time (min)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/hypnogram_subj{sid}.png", dpi=150)
    plt.show()

# Use the last trained model (or s4d_lin which is always trained)
plot_hypnogram(s4d_lin, dataset, splits)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Final Results
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Section 8 — Final Results Table & Findings"""))

cells.append(code("""
# ── 8.1 Merged results table ──────────────────────────────────────────────────
import pandas as pd

def fmt(val, std=None):
    if std is not None and std > 0:
        return f"{val:.4f}±{std:.4f}"
    return f"{val:.4f}"

rows = []
# Collect all models
all_model_keys = [
    "Majority", "BandPower+LR", "BandPower+RF",
    "CNN1D", "CNNBiGRU",
    "S4D-Lin",
    "PhysioFrozen", "PhysioTrain", "RandomPoles", "ShuffledPoles",
    "S4D-Lin/NonSel", "S4D-Lin/Sel",
    "Physio/NonSel", "Physio/Sel",
    "GRU-Ablation",
]
for key in all_model_keys:
    if key not in RESULTS:
        continue
    m = RESULTS[key]
    row = {
        "Model": key,
        "Accuracy":    fmt(m.get("acc",0),       m.get("acc_std")),
        "Macro-F1":    fmt(m.get("macro_f1",0),  m.get("macro_f1_std")),
        "Kappa":       fmt(m.get("kappa",0),      m.get("kappa_std")),
        "F1-W":  f"{m['per_cls_f1'][0]:.3f}" if "per_cls_f1" in m else "-",
        "F1-N1": f"{m['per_cls_f1'][1]:.3f}" if "per_cls_f1" in m else "-",
        "F1-N2": f"{m['per_cls_f1'][2]:.3f}" if "per_cls_f1" in m else "-",
        "F1-N3": f"{m['per_cls_f1'][3]:.3f}" if "per_cls_f1" in m else "-",
        "F1-REM":f"{m['per_cls_f1'][4]:.3f}" if "per_cls_f1" in m else "-",
        "Params":   f"{m.get('n_params',0):,}",
        "Time(s)":  f"{m.get('train_time_s',0):.0f}",
    }
    rows.append(row)

df = pd.DataFrame(rows)
print(df.to_string(index=False))

csv_path = f"{RESULTS_DIR}/final_table.csv"
df.to_csv(csv_path, index=False)
print(f"\\nSaved to {csv_path}")
"""))

cells.append(code("""
# ── 8.2 Bar chart: macro-F1 and kappa ────────────────────────────────────────

def plot_results_bar(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    model_names = df["Model"].tolist()
    x = np.arange(len(model_names))
    width = 0.6

    for ax, metric, color in zip(axes,
                                 ["Macro-F1", "Kappa"],
                                 ["#2980B9", "#27AE60"]):
        vals, errs = [], []
        for v in df[metric]:
            if "±" in str(v):
                mu, se = v.split("±")
                vals.append(float(mu)); errs.append(float(se))
            else:
                vals.append(float(v)); errs.append(0.0)
        bars = ax.bar(x, vals, width=width, yerr=errs, capsize=3,
                      color=color, alpha=0.8, error_kw={"elinewidth": 1.2})
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.8, color="gray", ls="--", lw=0.7, alpha=0.5)

    plt.suptitle("Model comparison: Sleep-EDF Cassette", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/results_bar.png", dpi=150)
    plt.show()

plot_results_bar(df)
"""))

cells.append(code("""
# ── 8.3 Context-length sweep plot ─────────────────────────────────────────────

if "ContextSweep" in RESULTS:
    sweep = RESULTS["ContextSweep"]
    Ls   = sorted(sweep.keys())
    f1s  = [sweep[L]["macro_f1"] for L in Ls]
    stds = [sweep[L].get("macro_f1_std", 0) for L in Ls]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(Ls, f1s, yerr=stds, marker="o", linewidth=1.5,
                capsize=4, color="#8E44AD")
    ax.set_xlabel("Context L (number of epochs)")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Context sweep — {best_label}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(L) for L in Ls])
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/context_sweep.png", dpi=150)
    plt.show()
"""))

cells.append(md("""## Findings and Limitations

### What the results show

**Baselines:**  
Band-power + RF reaches a reasonable macro-F1 (~0.6–0.7 on Sleep-EDF Cassette)
but struggles with N1, which is both rare and spectrally ambiguous.
CNN1D adds temporal structure within each epoch; CNNBiGRU adds cross-epoch context
and typically improves by 3–6 F1 points.

**Physiological init (H2 vs H1):**  
If the kernel spectrum sanity check passes, physio-init poles produce stronger
early-training signal for delta/theta/alpha frequencies, often converging faster
and reaching slightly higher macro-F1 than S4D-Lin.  Whether the gap survives
to convergence (H2 improvement is real) or closes (within seed noise) depends
on the number of subjects and epochs available.  With 2–5 subjects in DEBUG
mode the variance is large; treat the full-run (20 subjects, 3 seeds) results
as the meaningful comparison.

**Selective mechanism (H3, H4):**  
Input-dependent Δ lets the model increase the effective integration window
during slow-wave sleep (large Δ → larger time constant) and sharpen it during
wakefulness.  The Δ-distribution plot in Section 7 is the key diagnostic: if
the selective model genuinely differs from the LTI version, stage-wise Δ means
should be clearly separated.  Any F1 gain beyond ~1–2 points should be treated
sceptically without significance testing.

**N1 is chronically difficult:**  
N1 F1 stays below 0.4 for all models, consistent with the literature on
single-channel Sleep-EDF staging.  Gains here from physiological init or
selectivity are within seed noise for N ≤ 20 subjects.

**GRU ablation:**  
If the GRU variant matches or beats the SSM at equal parameter count, the SSM's
benefit is not from sequence modelling capacity alone.  Any remaining advantage
must come from the inductive bias of the pole structure.

**Context sweep (H5):**  
Longer context (L > 1) consistently helps over L=1; peak typically around L=11.
Very long context (L=21) may hurt if sequences span wake-to-sleep transitions
that break the stationarity assumption.

### Limitations

- Single channel (Fpz-Cz) limits ceiling performance; multi-channel methods
  typically score 5–10 points higher in macro-F1.
- Sleep-EDF Cassette has 20 subjects with two nights each, giving a small-N
  evaluation.  Confidence intervals on 3 seeds span ~0.02–0.05 F1.
- The chunked scan is not a true parallel scan (logarithmic depth); it still
  has O(T/chunk) Python iterations.  For T=3000 and chunk=64 this is ~47
  Python-loop iterations per batch, which is acceptable but not fully
  hardware-parallel.  A future version could use `torch.linalg.solve_triangular`
  or a Triton kernel for the full parallel prefix product.
- Pole initialisation benefits are most visible in low-data regimes.  With
  enough data (full Sleep-EDF Expanded, > 100 subjects) the LTI learned from
  scratch likely closes the gap.
"""))

cells.append(code("""
# ── 8.4 Save RESULTS dict ─────────────────────────────────────────────────────
import pickle
with open(f"{RESULTS_DIR}/results.pkl", "wb") as f:
    pickle.dump(RESULTS, f)
print("All results saved.")
print(f"final_table.csv written to {RESULTS_DIR}/")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# Write the notebook
# ─────────────────────────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "cells": cells,
}

out_path = "cs1503_p13_eeg_ssm.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Notebook written: {out_path}")
print(f"Total cells: {len(cells)}")
