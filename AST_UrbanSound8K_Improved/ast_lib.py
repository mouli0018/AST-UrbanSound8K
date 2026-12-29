"""
ast_lib.py — shared library for the improved AST UrbanSound8K pipeline.

Used by:
  03_train_ast_improved.ipynb  (interactive single run)
  04_run_ablation.py           (headless variant x seed grid)

Changes vs. the original notebook (AST_UrbanSound8K_resumable_1.ipynb):
  1. Training folds 2-9 (7022 clips), not 2-5. 15 epochs, cosine schedule.
  2. Moderate regularization (run 1 overfit, run 2 underfit — see DIAGNOSTICS_REPORT.md).
  3. Leakage-free validation: fold 1 minus clips whose source recording (fsID)
     also occurs in the training folds. Best-model selection on macro-F1.
  4. Optional class-weighted loss (UrbanSound8K is class-imbalanced: 374..1000 per class).
  5. Gradient accumulation to a larger effective batch size.
  6. Epoch-boundary checkpointing (simpler and safer than mid-epoch batch replay).
  7. Feature files selectable by padding variant (filler / meanfill / edge / globalmean /
     meanfill_clean), produced by 01_preprocess_improved.py, plus the no-padding
     baseline "nopad" (first 398 frames, interpolated position embeddings).
"""

from __future__ import annotations

import os
import json
import random
import signal
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # notebooks call plt.show() explicitly; scripts stay headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from transformers import ASTForAudioClassification

# --------------------------------------------------------------------------- #
#  Paths and constants
# --------------------------------------------------------------------------- #

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
CLASS_NAMES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
               "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]
NUM_CLASSES = len(CLASS_NAMES)
id2label = dict(enumerate(CLASS_NAMES))
label2id = {name: i for i, name in id2label.items()}

EXPECTED_FEATURE_SHAPE = (1024, 128)  # (time frames, mel bins)
NOPAD_FRAMES = 398                     # real fbank frames produced by a 4 s waveform
PADDING_VARIANTS = ("filler", "meanfill", "edge", "globalmean", "meanfill_clean")
ALL_VARIANTS = PADDING_VARIANTS + ("nopad",)
SHORT_VARIANTS = ("nopad", "short")

_HERE = Path(__file__).resolve().parent


def _resolve_data_dir(env_var: str, names: list[str], fallback: str) -> Path:
    """Portable data-dir lookup: env var -> script/cwd-relative candidates -> cwd default."""
    value = os.environ.get(env_var)
    if value:
        return Path(value).expanduser()
    for base in (_HERE, _HERE.parent, Path.cwd()):
        for name in names:
            cand = base / name
            if cand.exists():
                return cand
    return Path.cwd() / fallback


DEFAULT_ORIGINAL_DIR = _resolve_data_dir(
    "US8K_ORIGINAL_DIR", ["UrbanSound8K_Preprocessed"], "UrbanSound8K_Preprocessed")
DEFAULT_IMPROVED_DIR = _resolve_data_dir(
    "US8K_IMPROVED_DIR",
    ["UrbanSound8K_Preprocessed_Improved", "UrbanSound8K_Preprocessed"],
    "UrbanSound8K_Preprocessed_Improved")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
#  Datasets
# --------------------------------------------------------------------------- #

class SavedFoldDataset(Dataset):
    """One fold*_processed.pt file -> (feature, label) pairs.

    keep_indices: optional list of row indices to expose (used for the
    leakage-free validation fold).
    """

    def __init__(self, file_path, expected_fold, keep_indices=None):
        self.file_path = Path(file_path)
        data = torch.load(self.file_path, map_location="cpu", weights_only=False, mmap=True)

        required = {"features", "labels", "filenames", "fold"}
        if not required.issubset(data.keys()):
            raise ValueError(f"Invalid dataset format: {self.file_path}")

        self.features = data["features"]
        self.labels = data["labels"]
        self.filenames = list(data["filenames"])
        self.fold = int(data["fold"])
        assert self.fold == expected_fold, f"Expected fold {expected_fold}, got {self.fold}"
        assert tuple(self.features.shape[1:]) == EXPECTED_FEATURE_SHAPE
        assert self.features.dtype == torch.float32
        assert self.labels.dtype == torch.int64
        assert len(self.features) == len(self.labels) == len(self.filenames)
        assert self.labels.min() >= 0 and self.labels.max() < NUM_CLASSES

        if keep_indices is not None:
            idx = np.asarray(keep_indices, dtype=np.int64)
            assert idx.max() < len(self.labels)
            self.features = self.features[idx]
            self.labels = self.labels[idx]
            self.filenames = [self.filenames[i] for i in idx.tolist()]

        self.n = len(self.labels)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


def resolve_feature_file(data_dir: Path, variant: str, fold: int) -> Path:
    """Map (data_dir, variant, fold) to a feature file.

    variant == "original"  -> <data_dir>/fold<k>_processed.pt        (Colab output)
    variant == "nopad"     -> <data_dir>/fold<k>_filler_processed.pt
                              (the first 398 frames are identical in every
                              padding variant; the no-padding model crops to them)
    otherwise              -> <data_dir>/fold<k>_<variant>_processed.pt
    """
    if variant == "original":
        return data_dir / f"fold{fold}_processed.pt"
    if variant in SHORT_VARIANTS:
        return data_dir / f"fold{fold}_filler_processed.pt"
    return data_dir / f"fold{fold}_{variant}_processed.pt"


def load_metadata(data_dir: Path) -> pd.DataFrame:
    meta = pd.read_csv(data_dir / "metadata.csv")
    meta["fold"] = meta["fold"].astype(int)
    meta["classID"] = meta["classID"].astype(int)
    return meta


# --------------------------------------------------------------------------- #
#  Leakage-free validation fold + grouped cross-validation splits
# --------------------------------------------------------------------------- #

def clean_val_indices(meta: pd.DataFrame, train_folds: list[int], val_fold: int = 1):
    """Row positions (within the val fold's .pt file) that are fsID-clean.

    A clip is dropped if its source recording (fsID) also appears in any training
    fold. Returns (keep_indices, n_dropped).
    """
    val_rows = meta[meta["fold"] == val_fold].reset_index(drop=True)
    train_ids = set(meta.loc[meta["fold"].isin(train_folds), "fsID"])
    leaked = val_rows["fsID"].isin(train_ids)
    keep = np.where(~leaked.to_numpy())[0]
    return keep.tolist(), int(leaked.sum())


def grouped_cv_splits(meta: pd.DataFrame, folds: list[int], n_splits: int = 5, seed: int = 42):
    """Source-recording-grouped CV over the given folds (test fold excluded).

    Returns list of dicts {"train_files": [...], "val_files": [...]} where files are
    slice_file_name values, so the splits are stable across machines.
    """
    from sklearn.model_selection import GroupKFold
    rows = meta[meta["fold"].isin(folds)].reset_index(drop=True)
    gkf = GroupKFold(n_splits=n_splits)
    splits = []
    for tr, va in gkf.split(rows, groups=rows["fsID"].values):
        splits.append({
            "train_files": rows.loc[tr, "slice_file_name"].tolist(),
            "val_files": rows.loc[va, "slice_file_name"].tolist(),
            "val_fsids": sorted(rows.loc[va, "fsID"].unique().tolist()),
        })
    return splits


def write_split_files(data_dir: Path, train_folds: list[int], out_dir: Path, n_splits: int = 5, seed: int = 42):
    """Build + persist the leakage-free val fold and grouped CV splits.

    Writes:
      val_clean_fold1.json  -> {"keep_files": [...], "dropped_files": [...], "n_dropped": k}
      grouped_cv_splits.json -> {"splits": [...], "folds": [...], "n_splits": k, "seed": s}
    """
    meta = load_metadata(data_dir)
    keep, n_dropped = clean_val_indices(meta, train_folds, val_fold=1)
    val_rows = meta[meta["fold"] == 1].reset_index(drop=True)
    keep_files = val_rows.loc[keep, "slice_file_name"].tolist()
    drop_files = val_rows.loc[~val_rows.index.isin(keep), "slice_file_name"].tolist()

    keep_rows = val_rows.loc[keep]
    val_class_counts = (keep_rows["class"].value_counts().sort_index().to_dict()
                        if "class" in keep_rows.columns else {})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "val_clean_fold1.json", "w") as f:
        json.dump({"keep_files": keep_files, "dropped_files": drop_files,
                   "n_dropped": n_dropped, "train_folds": train_folds,
                   "val_class_counts": val_class_counts}, f, indent=2)

    splits = grouped_cv_splits(meta, folds=[f for f in range(1, 10)], n_splits=n_splits, seed=seed)
    with open(out_dir / "grouped_cv_splits.json", "w") as f:
        json.dump({"splits": splits, "folds": list(range(1, 10)),
                   "n_splits": n_splits, "seed": seed}, f, indent=2)

    print(f"val_clean_fold1.json: {len(keep_files)} clean / {n_dropped} dropped clips")
    print(f"grouped_cv_splits.json: {len(splits)} splits over folds 1-9 grouped by fsID")
    return out_dir


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #

@dataclass
class TrainConfig:
    # --- data ---
    data_dir: Path = DEFAULT_IMPROVED_DIR
    # filler | meanfill | edge | globalmean | meanfill_clean | nopad | original
    variant: str = "meanfill"
    input_frames: int = 1024           # 398 for the no-padding baseline ("nopad")
    train_folds: list[int] = field(default_factory=lambda: list(range(2, 10)))
    val_fold: int = 1
    test_fold: int = 10
    val_mode: str = "clean"            # "clean" (leakage-free) | "official" (fold 1 as-is) | "grouped"
    batch_size: int = 8
    grad_accum: int = 2                # effective batch = batch_size * grad_accum
    num_workers: int = 0

    # --- optimization (moderate regime: between run-1 and run-2 failures) ---
    epochs: int = 15
    lr: float = 1e-5
    weight_decay: float = 2e-3
    hidden_dropout: float = 0.05
    attention_dropout: float = 0.0
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.12
    spec_augment: bool = True
    spec_time_masks: int = 2
    spec_time_mask_max: int = 80
    spec_freq_masks: int = 2
    spec_freq_mask_max: int = 16
    clip_grad_norm: float = 1.0
    early_stop_patience: int = 6
    # --- memory-constrained-GPU options (laptop GPU shared with other apps) ---
    # AdamW on this 86.2M-param model needs ~1.4 GB of optimizer state alone;
    # Adafactor's factorized second moment needs ~15 MB. Both keep the same
    # cosine schedule and update scale, so the ablation stays apples-to-apples
    # as long as every arm uses the same optimizer.
    optimizer: str = "adamw"            # "adamw" | "adafactor"
    grad_checkpointing: bool = False    # trade ~30% speed for ~5-10x less activation memory

    # --- loss ---
    class_weighted: bool = True

    # --- run bookkeeping ---
    seed: int = 42
    checkpoint_dir: Path = Path("./checkpoints_improved")
    model_dir: Path = Path("./ast-urbansound8k-improved")
    paper_dir: Path = Path("./paper_outputs_improved")

    def __post_init__(self):
        if self.data_dir is not None:
            self.data_dir = Path(self.data_dir)
        for name in ("checkpoint_dir", "model_dir", "paper_dir"):
            val = getattr(self, name)
            if val is not None:
                setattr(self, name, Path(val))
        if self.variant in SHORT_VARIANTS:
            self.input_frames = NOPAD_FRAMES
        if not (1 <= self.input_frames <= EXPECTED_FEATURE_SHAPE[0]):
            raise ValueError(f"input_frames must be in 1..{EXPECTED_FEATURE_SHAPE[0]}, "
                             f"got {self.input_frames}")

    def metadata(self, train_size, val_size, test_size, n_batches):
        return {
            "model_name": MODEL_NAME, "epochs": self.epochs, "lr": self.lr,
            "weight_decay": self.weight_decay, "seed": self.seed,
            "train_folds": self.train_folds, "val_fold": self.val_fold, "test_fold": self.test_fold,
            "val_mode": self.val_mode, "variant": self.variant,
            "input_frames": self.input_frames,
            "data_dir": str(self.data_dir), "batch_size": self.batch_size,
            "grad_accum": self.grad_accum, "train_batches_per_epoch": n_batches,
            "hidden_dropout": self.hidden_dropout, "attention_dropout": self.attention_dropout,
            "label_smoothing": self.label_smoothing, "mixup_alpha": self.mixup_alpha,
            "spec_augment": self.spec_augment, "spec_time_masks": self.spec_time_masks,
            "spec_time_mask_max": self.spec_time_mask_max, "spec_freq_masks": self.spec_freq_masks,
            "spec_freq_mask_max": self.spec_freq_mask_max, "clip_grad_norm": self.clip_grad_norm,
            "early_stop_patience": self.early_stop_patience, "class_weighted": self.class_weighted,
            "class_names": CLASS_NAMES,
            "train_size": train_size, "val_size": val_size, "test_size": test_size,
            "optimizer": {"adamw": "AdamW", "adafactor": "Adafactor"}.get(self.optimizer, self.optimizer),
            "grad_checkpointing": self.grad_checkpointing,
            "scheduler": "CosineAnnealingLR(T_max=epochs)",
            "mixed_precision": "fp16 autocast + GradScaler",
        }


# --------------------------------------------------------------------------- #
#  Model / loaders
# --------------------------------------------------------------------------- #

def adapt_position_embeddings(model, num_frames: int):
    """Resize AST position embeddings to `num_frames` time frames (no-padding baseline).

    The pretrained model has a fixed (12 freq x 101 time + cls + distill) position
    table for 1024 frames. For a shorter input we interpolate the 12 x 101 patch
    grid to 12 x T_new (bicubic), keep the cls/distill tokens, and update
    config.max_length so save_pretrained()/from_pretrained() round-trips cleanly.
    """
    cfg = model.config
    if num_frames == cfg.max_length:
        return model
    emb = model.audio_spectrogram_transformer.embeddings
    pe = emb.position_embeddings.data
    f_out = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t_old = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    t_new = (num_frames - cfg.patch_size) // cfg.time_stride + 1
    if t_new < 1:
        raise ValueError(f"num_frames={num_frames} is too short for patch_size={cfg.patch_size}")
    if pe.shape[1] != f_out * t_old + 2:
        raise ValueError(f"Unexpected position embedding shape {tuple(pe.shape)}")
    prefix, grid = pe[:, :2], pe[:, 2:]
    hidden = grid.shape[-1]
    # token order is row-major over (freq, time): index = f * t_old + t
    grid = grid.reshape(1, f_out, t_old, hidden).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(
        grid, size=(f_out, t_new), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, f_out * t_new, hidden)
    new_pe = torch.cat([prefix, grid], dim=1).contiguous()
    emb.position_embeddings = torch.nn.Parameter(new_pe)
    cfg.max_length = int(num_frames)
    return model


def build_model(cfg: TrainConfig, device: torch.device):
    model = ASTForAudioClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES,
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
        hidden_dropout_prob=cfg.hidden_dropout,
        attention_probs_dropout_prob=cfg.attention_dropout,
    )
    adapt_position_embeddings(model, cfg.input_frames)
    return model.to(device)


def compute_class_weights(cfg: TrainConfig, data_dir: Path,
                          labels: np.ndarray | None = None) -> torch.Tensor:
    """Inverse-frequency weights over the training labels, normalized to mean 1."""
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    if labels is None:
        for fold in cfg.train_folds:
            data = torch.load(resolve_feature_file(data_dir, cfg.variant, fold),
                              map_location="cpu", weights_only=False, mmap=True)
            labels_fold = data["labels"].numpy()
            for c in range(NUM_CLASSES):
                counts[c] += int((labels_fold == c).sum())
    else:
        for c in range(NUM_CLASSES):
            counts[c] = int((np.asarray(labels) == c).sum())
    n = counts.sum()
    w = n / (NUM_CLASSES * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def _collect_labels(dataset) -> np.ndarray:
    """Collect integer labels from nested ConcatDataset/Subset without loading features."""
    if isinstance(dataset, Subset):
        base = _collect_labels(dataset.dataset)
        return base[np.asarray(dataset.indices, dtype=np.int64)]
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([_collect_labels(d) for d in dataset.datasets]) if dataset.datasets \
            else np.array([], dtype=np.int64)
    if isinstance(dataset, SavedFoldDataset):
        return dataset.labels.numpy()
    # fallback: iterate (slow, but correct)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


def _datasets_from_file_lists(cfg: TrainConfig, split: dict):
    """Build train/val ConcatDatasets from an fsID-grouped split's file lists."""
    meta = load_metadata(cfg.data_dir)
    name_to_fold = dict(zip(meta["slice_file_name"], meta["fold"].astype(int)))

    def build(files):
        by_fold: dict[int, list[str]] = {}
        for name in files:
            if name not in name_to_fold:
                raise KeyError(f"{name} not found in metadata")
            by_fold.setdefault(int(name_to_fold[name]), []).append(name)
        parts = []
        for fold in sorted(by_fold):
            ds = SavedFoldDataset(resolve_feature_file(cfg.data_dir, cfg.variant, fold), fold)
            pos = {name: i for i, name in enumerate(ds.filenames)}
            parts.append(Subset(ds, [pos[n] for n in by_fold[fold]]))
        return ConcatDataset(parts)

    return build(split["train_files"]), build(split["val_files"])


def build_loaders(cfg: TrainConfig, device: torch.device,
                  splits_dir: Path | None = None, split: dict | None = None):
    """Returns (train_loader, val_loader, test_loader, class_weight).

    split: optional {"train_files": [...], "val_files": [...]} from
    grouped_cv_splits(). When given, overrides the fold-based train/val split;
    the test fold stays cfg.test_fold.
    """
    ds_dir = cfg.data_dir
    train_labels = None

    if split is not None:
        train_dataset, val_dataset = _datasets_from_file_lists(cfg, split)
        train_labels = _collect_labels(train_dataset)
        meta = load_metadata(ds_dir)
    else:
        # train: concat of training folds
        train_datasets = [SavedFoldDataset(resolve_feature_file(ds_dir, cfg.variant, f), f)
                          for f in cfg.train_folds]
        train_dataset = ConcatDataset(train_datasets)

        # validation
        meta = load_metadata(ds_dir)
        if cfg.val_mode == "official":
            val_dataset = SavedFoldDataset(resolve_feature_file(ds_dir, cfg.variant, cfg.val_fold),
                                           cfg.val_fold)
        else:
            split_dir = splits_dir if splits_dir is not None else cfg.data_dir
            keep_file = split_dir / "val_clean_fold1.json"
            if not keep_file.exists():
                raise FileNotFoundError(
                    f"Run write_split_files() first (needed for val_mode='clean'): {keep_file}")
            spec = json.load(open(keep_file))
            val_full = SavedFoldDataset(resolve_feature_file(ds_dir, cfg.variant, cfg.val_fold),
                                        cfg.val_fold)
            # map clean filenames -> row indices (same order as metadata fold-1 rows)
            val_rows = meta[meta["fold"] == cfg.val_fold].reset_index(drop=True)
            name_to_pos = {name: i for i, name in enumerate(val_rows["slice_file_name"])}
            keep_idx = [name_to_pos[n] for n in spec["keep_files"]]
            val_dataset = Subset(val_full, keep_idx)

    test_dataset = SavedFoldDataset(resolve_feature_file(ds_dir, cfg.variant, cfg.test_fold),
                                    cfg.test_fold)

    gen = torch.Generator(); gen.manual_seed(cfg.seed)
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True, generator=gen)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers, pin_memory=True)

    cw = compute_class_weights(cfg, ds_dir, labels=train_labels) if cfg.class_weighted else None
    return train_loader, val_loader, test_loader, cw


# --------------------------------------------------------------------------- #
#  Loss / augmentation / steps
# --------------------------------------------------------------------------- #

def soft_cross_entropy(logits, targets, label_smoothing, class_weight=None):
    """Cross-entropy against soft (one-hot or mixup) targets, float32.

    class_weight: (C,) tensor; each class's log-prob contribution is weighted.
    With hard targets this reduces to -w[y] * log p[y].
    """
    log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    if class_weight is None:
        nll = -(targets * log_probs).sum(dim=-1).mean()
    else:
        w = class_weight.to(device=logits.device, dtype=torch.float32)
        nll = -(targets * log_probs * w).sum(dim=-1).mean()
    if label_smoothing > 0:
        smooth = -log_probs.mean(dim=-1).mean()
        return (1.0 - label_smoothing) * nll + label_smoothing * smooth
    return nll


def spec_augment(inputs: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Random time / frequency masking of a (B, T, F) batch (training only)."""
    fill = inputs.mean(dim=(1, 2), keepdim=True)
    B, T, F = inputs.shape
    for axis, n_masks, max_width in ((1, cfg.spec_time_masks, cfg.spec_time_mask_max),
                                     (2, cfg.spec_freq_masks, cfg.spec_freq_mask_max)):
        L = T if axis == 1 else F
        max_width = min(max_width, L)
        for _ in range(n_masks):
            widths = torch.randint(0, max_width + 1, (B,), device=inputs.device)
            starts = (torch.rand(B, device=inputs.device) * (L - widths + 1).float()).long()
            pos = torch.arange(L, device=inputs.device).view(1, L)
            mask = (pos >= starts.view(B, 1)) & (pos < (starts + widths).view(B, 1))
            shape = (B, L, 1) if axis == 1 else (B, 1, L)
            inputs = torch.where(mask.view(shape), fill, inputs)
    return inputs


def train_step(model, batch, optimizer, scaler, cfg: TrainConfig, class_weight,
               device: torch.device, accum: int = 1):
    """One micro-batch. Returns (loss_sum, correct, n) for epoch statistics.

    Mixup is applied in float32 before autocast; the loss upcasts to float32.
    `accum` is only used by the caller for gradient scaling — backward is always
    on the micro-batch; the caller divides the loss by accum.
    """
    inputs, labels = batch
    if cfg.input_frames != inputs.size(1):
        inputs = inputs[:, :cfg.input_frames]
    inputs = inputs.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    n = labels.size(0)

    if cfg.spec_augment:
        inputs = spec_augment(inputs, cfg)

    targets = torch.nn.functional.one_hot(labels, NUM_CLASSES).float()
    perm, lam = None, 1.0
    if cfg.mixup_alpha and cfg.mixup_alpha > 0:
        lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
        perm = torch.randperm(n, device=inputs.device)
        inputs = lam * inputs + (1.0 - lam) * inputs[perm]
        targets = lam * targets + (1.0 - lam) * targets[perm]

    # gradients are zeroed by the caller (every grad_accum micro-batches)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        outputs = model(input_values=inputs)
    loss = soft_cross_entropy(outputs.logits, targets, cfg.label_smoothing, class_weight) / accum
    scaler.scale(loss).backward()

    preds = outputs.logits.argmax(1)
    correct = (preds == labels).sum()
    if perm is not None:
        correct = lam * correct + (1.0 - lam) * (preds == labels[perm]).sum()
    return loss.item() * accum * n, float(correct), n


@torch.no_grad()
def validate(model, loader, device: torch.device, cfg: TrainConfig):
    """Returns dict(loss, acc, macro_f1, preds, targets)."""
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    preds_all, targets_all = [], []
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for inputs, labels in loader:
            if cfg.input_frames != inputs.size(1):
                inputs = inputs[:, :cfg.input_frames]
            inputs, labels = inputs.to(device), labels.to(device)
            out = model(input_values=inputs, labels=labels)
            loss_sum += out.loss.item() * labels.size(0)
            p = out.logits.argmax(1)
            correct += (p == labels).sum().item()
            total += labels.size(0)
            preds_all.extend(p.cpu().tolist())
            targets_all.extend(labels.cpu().tolist())
    macro_f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    return {"loss": loss_sum / total, "acc": correct / total,
            "macro_f1": macro_f1, "preds": preds_all, "targets": targets_all}


# --------------------------------------------------------------------------- #
#  Checkpointing (epoch-boundary; graceful interrupt)
# --------------------------------------------------------------------------- #

class DeferredInterrupt:
    """First Interrupt: stop at the next batch boundary. Second: stop immediately."""

    def __init__(self):
        self.requested = False
        self.pid = None
        self.previous = None

    def __enter__(self):
        self.requested = False
        self.pid = os.getpid()
        self.previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def _handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        if os.getpid() == self.pid:
            print("\nInterrupt received: finishing the current batch, then saving...")

    def __exit__(self, *exc):
        signal.signal(signal.SIGINT, self.previous)
        return False


def atomic_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------- #
#  Training loop
# --------------------------------------------------------------------------- #

def fit(cfg: TrainConfig, device: torch.device,
        train_loader, val_loader, class_weight):
    """Train with epoch-boundary checkpoints; select best epoch on val macro-F1.

    Resume: LAST_CKPT -> continue at epoch completed+1.
            INTERRUPT_CKPT -> re-run the interrupted epoch from scratch.
    """
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = cfg.checkpoint_dir / "last_checkpoint.pt"
    int_ckpt = cfg.checkpoint_dir / "interrupt_checkpoint.pt"
    best_ckpt = cfg.checkpoint_dir / "best_model.pt"

    seed_everything(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = build_model(cfg, device)
    if cfg.grad_checkpointing:
        # ASTLayer subclasses GradientCheckpointingLayer, so the HF hook works:
        # recompute activations in backward instead of storing all 12 layers.
        # transformers 5.x renamed the API; use the new one when available.
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()
    if cfg.optimizer == "adafactor":
        # Factorized second moment: ~15 MB of state instead of AdamW's ~1.4 GB.
        # Same lr / weight decay / cosine schedule keeps all ablation arms
        # comparable as long as every arm uses the same optimizer.
        optimizer = torch.optim.Adafactor(model.parameters(),
                                          lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r} (use 'adamw' or 'adafactor')")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    completed, finished = 0, False
    best_metric, best_epoch = float("-inf"), 0
    epochs_without_improvement = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    # ---- resume ----
    candidates = [p for p in (last_ckpt, int_ckpt) if p.exists()]
    if candidates:
        ckpt_path = max(candidates, key=lambda p: load_checkpoint(p)["epoch"])
        ckpt = load_checkpoint(ckpt_path)
        meta_saved = ckpt.get("metadata", {})
        meta_now = cfg.metadata(
            len(train_loader.dataset), len(val_loader.dataset),
            -1, len(train_loader))
        diff = {k: (meta_saved.get(k, "<missing>"), meta_now.get(k, "<missing>"))
                for k in sorted(set(meta_saved) | set(meta_now))
                if meta_saved.get(k) != meta_now.get(k)}
        if diff:
            # The run config changed since these checkpoints were written (e.g.
            # switching optimizer, batch size or gradient checkpointing): their
            # optimizer state and LR schedule belong to the old config and
            # cannot be resumed.  Archive the stale files (renamed, kept on
            # disk) and start this arm from scratch instead of crashing.
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            print("WARNING: run config changed - archiving stale checkpoints:")
            for k, (old, new) in sorted(diff.items()):
                print(f"    {k}: {old!r} -> {new!r}")
            for p in (last_ckpt, int_ckpt, best_ckpt):
                if p.exists():
                    stale = p.with_name(p.name + f".stale_{stamp}")
                    os.replace(p, stale)
                    print(f"    {p.name} -> {stale.name}")
            print("    Starting this arm from scratch (stale files kept on disk).")
        else:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            completed = ckpt["epoch"]
            best_metric, best_epoch = ckpt["best_val_macro_f1"], ckpt["best_epoch"]
            epochs_without_improvement = ckpt.get("epochs_without_improvement", 0)
            finished = bool(ckpt.get("finished", False))
            history = ckpt["history"]
            if ckpt_path == int_ckpt:
                print(f"Resumed from INTERRUPT checkpoint: re-running epoch {completed + 1} from scratch.")
            else:
                print(f"Resumed from {ckpt_path.name}: {completed} epoch(s) done.")

    def ckpt_dict():
        return {
            "epoch": completed, "finished": finished,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_macro_f1": best_metric, "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history, "metadata": cfg.metadata(
                len(train_loader.dataset), len(val_loader.dataset), -1, len(train_loader)),
        }

    if not finished:
        with DeferredInterrupt() as guard:
            for epoch in range(completed + 1, cfg.epochs + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                stats = [0.0, 0, 0]
                micro = 0
                for i, batch in enumerate(train_loader):
                    if guard.requested:
                        # graceful pause: save partial-epoch state, stop
                        atomic_save(ckpt_dict(), int_ckpt)
                        print(f"Paused: epoch {epoch} incomplete; saved {int_ckpt.name}. "
                              f"Resume will re-run this epoch.")
                        raise KeyboardInterrupt
                    loss_sum, correct, n = train_step(model, batch, optimizer, scaler,
                                                      cfg, class_weight, device, cfg.grad_accum)
                    stats = [stats[0] + loss_sum, stats[1] + correct, stats[2] + n]
                    micro += 1
                    # clip + step every grad_accum micro-batches
                    if (i + 1) % cfg.grad_accum == 0 or (i + 1) == len(train_loader):
                        if cfg.clip_grad_norm and cfg.clip_grad_norm > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                result = validate(model, val_loader, device, cfg)
                train_loss, train_acc = stats[0] / stats[2], stats[1] / stats[2]
                scheduler.step()
                for key, value in zip(history, (train_loss, train_acc, result["loss"],
                                                result["acc"], result["macro_f1"])):
                    history[key].append(value)
                completed = epoch

                if result["macro_f1"] > best_metric:
                    best_metric, best_epoch = result["macro_f1"], epoch
                    epochs_without_improvement = 0
                    atomic_save({"epoch": epoch, "model_state_dict": model.state_dict(),
                                 "best_val_macro_f1": result["macro_f1"],
                                 "metadata": cfg.metadata(
                                     len(train_loader.dataset), len(val_loader.dataset),
                                     -1, len(train_loader))}, best_ckpt)
                else:
                    epochs_without_improvement += 1

                finished = epoch >= cfg.epochs or (
                    cfg.early_stop_patience > 0
                    and epochs_without_improvement >= cfg.early_stop_patience)

                atomic_save(ckpt_dict(), last_ckpt)
                int_ckpt.unlink(missing_ok=True)
                print(f"epoch {epoch:02d}/{cfg.epochs} | train loss {train_loss:.3f} "
                      f"acc {train_acc:.3f} | val loss {result['loss']:.3f} acc {result['acc']:.3f} "
                      f"macroF1 {result['macro_f1']:.3f} | best {best_metric:.3f} (ep {best_epoch})")
                if finished and epoch < cfg.epochs:
                    print(f"Early stopping at epoch {epoch}: no val macro-F1 improvement for "
                          f"{epochs_without_improvement} epoch(s) (patience {cfg.early_stop_patience}).")
                if guard.requested:
                    print("Paused at an epoch boundary.")
                    raise KeyboardInterrupt

    # Restore the best-validation checkpoint: `model` currently holds the last
    # epoch's weights (which may be up to `early_stop_patience` epochs past the best).
    if best_ckpt.exists():
        best_state = load_checkpoint(best_ckpt)
        model.load_state_dict(best_state["model_state_dict"])
        print(f"Training complete. Best val macro-F1 {best_metric:.4f} at epoch {best_epoch}; "
              f"restored best checkpoint for evaluation/saving.")
    else:
        print(f"WARNING: {best_ckpt.name} not found; returning the final-epoch model.")
    return model, history, best_metric, best_epoch


# --------------------------------------------------------------------------- #
#  Evaluation + paper outputs
# --------------------------------------------------------------------------- #

@torch.no_grad()
def evaluate(model, loader, device: torch.device, input_frames: int | None = None):
    """fp32 evaluation; returns dict with acc, macro_f1, per-class, confusion matrix.

    input_frames defaults to model.config.max_length so the no-padding model
    automatically receives the same 398-frame crop it was trained on.
    """
    model.eval()
    if input_frames is None:
        input_frames = int(getattr(model.config, "max_length", EXPECTED_FEATURE_SHAPE[0]))
    preds_all, targets_all = [], []
    for inputs, labels in loader:
        if input_frames != inputs.size(1):
            inputs = inputs[:, :input_frames]
        inputs = inputs.to(device)   # labels stay on CPU for metric computation
        out = model(input_values=inputs)
        preds_all.extend(out.logits.float().argmax(1).cpu().tolist())
        targets_all.extend(labels.tolist())
    ids = list(range(NUM_CLASSES))
    acc = accuracy_score(targets_all, preds_all)
    macro_f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    p, r, f1, _ = precision_recall_fscore_support(targets_all, preds_all, labels=ids,
                                                  average="macro", zero_division=0)
    per_class = precision_recall_fscore_support(targets_all, preds_all, labels=ids,
                                                average=None, zero_division=0)
    cm = confusion_matrix(targets_all, preds_all, labels=ids)
    return {"acc": acc, "macro_f1": macro_f1,
            "macro_precision": p, "macro_recall": r, "macro_f1_sk": f1,
            "per_class_precision": per_class[0].tolist(),
            "per_class_recall": per_class[1].tolist(),
            "per_class_f1": per_class[2].tolist(),
            "confusion_matrix": cm.tolist(),
            "targets": targets_all, "preds": preds_all}


def export_results(cfg: TrainConfig, model, history, best_metric, best_epoch,
                   test_metrics, device: torch.device, extra: dict | None = None):
    """Write history CSV, curves, config CSV, per-class + confusion outputs, comparison."""
    cfg.paper_dir.mkdir(parents=True, exist_ok=True)
    epochs_run = list(range(1, len(history["val_macro_f1"]) + 1))
    pd.DataFrame({"epoch": epochs_run, **history}).to_csv(
        cfg.paper_dir / "training_history.csv", index=False)

    val_label = ("validation (fsID-clean fold 1)" if cfg.val_mode == "clean"
                 else "validation (fold 1, official)" if cfg.val_mode == "official"
                 else "validation (grouped CV split)")
    train_label = f"train (folds {cfg.train_folds[0]}-{cfg.train_folds[-1]})"
    # Panels: (title, train history key or None, val history key)
    panels = [("Accuracy", "train_acc", "val_acc"),
              ("Loss", "train_loss", "val_loss"),
              ("Validation macro-F1", None, "val_macro_f1")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, (title, train_key, val_key) in zip(axes, panels):
        if train_key is not None and train_key in history:
            ax.plot(epochs_run[:len(history[train_key])], history[train_key],
                    marker="o", label=train_label)
        if val_key in history:
            ax.plot(epochs_run[:len(history[val_key])], history[val_key],
                    marker="o", label=val_label)
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.grid(alpha=0.25); ax.legend()
    plt.tight_layout()
    plt.savefig(cfg.paper_dir / "training_curves.png", dpi=300)
    plt.close(fig)

    # model export
    model.save_pretrained(cfg.model_dir)
    total_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(f.stat().st_size for f in cfg.model_dir.iterdir() if f.is_file()) / 1e6

    config = {
        **cfg.metadata(-1, -1, -1, -1),
        "best_epoch": best_epoch, "best_val_macro_f1": round(best_metric, 4),
        "test_accuracy_fold10": round(test_metrics["acc"], 4),
        "test_macro_f1_fold10": round(test_metrics["macro_f1"], 4),
        "total_parameters": total_params, "model_size_MB": round(size_mb, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        **(extra or {}),
    }
    pd.DataFrame(config.items(), columns=["parameter", "value"]).to_csv(
        cfg.paper_dir / "experiment_config.csv", index=False)

    ids = list(range(NUM_CLASSES))
    report = pd.DataFrame(classification_report_dict(
        test_metrics["targets"], test_metrics["preds"], ids)).T
    report.to_csv(cfg.paper_dir / "per_class_metrics_fold10.csv")

    cm = np.array(test_metrics["confusion_matrix"])
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        cfg.paper_dir / "confusion_matrix_fold10.csv")
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    for matrix, fmt, filename, title in (
            (cm, "d", "confusion_matrix_raw.png", "Confusion matrix"),
            (cm_norm, ".2f", "confusion_matrix_normalized.png", "Normalized confusion matrix")):
        fig, ax = plt.subplots(figsize=(9, 7.5))
        fig.colorbar(ax.imshow(matrix, cmap="Blues"), ax=ax)
        ax.set_xticks(ids); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticks(ids); ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
        ax.set_title(f"{title}: UrbanSound8K fold 10 ({cfg.variant})")
        for i in ids:
            for j in ids:
                ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        plt.tight_layout()
        plt.savefig(cfg.paper_dir / filename, dpi=300)
        plt.close(fig)
    print(f"Paper outputs written to {cfg.paper_dir.resolve()}")


def classification_report_dict(targets, preds, ids):
    from sklearn.metrics import classification_report
    return classification_report(targets, preds, labels=ids, target_names=CLASS_NAMES,
                                 zero_division=0, output_dict=True)
