# AST-UrbanSound8K

Fine-tuning an **Audio Spectrogram Transformer (AST)** on the **UrbanSound8K** dataset for urban sound classification (10 classes: air conditioner, car horn, children playing, dog barking, drilling, engine idling, gun shot, jackhammer, siren, street music).

> **Status: work in progress** — this repo tracks the project as it develops.

## Pipeline

1. **Dataset** — UrbanSound8K is auto-downloaded from Zenodo (with resume support) or located automatically in common folders. ~8,732 clips across 10 folds.
2. **Feature extraction** — each clip is converted once to a fixed `(1024, 128)` AST input via `ASTFeatureExtractor` and cached in a memory-mapped `.npy` file, so re-runs skip extraction entirely.
3. **Model** — `MIT/ast-finetuned-audioset-10-10-0.4593` checkpoint with a fresh 10-class classification head (`ignore_mismatched_sizes=True`).
4. **Training** — per-fold fine-tuning with AdamW (lr 1e-5), cosine annealing, mixed precision (fp16 autocast + GradScaler), and fixed seeds for reproducibility.
5. **Evaluation** — 10-fold cross-validation; results saved to `paper_outputs/` (`fold_results.csv`, `training_history.csv`) with mean ± std summary and training-curve plots.

## Requirements

- NVIDIA GPU with CUDA (the notebook enforces this)
- Python 3.10+

```bash
pip install -r requirements.txt
```

Or simply run the first cell of the notebook, which installs dependencies via `%pip`.

## Notebooks

| Notebook | Purpose |
|---|---|
| `Dataset_prerocessing.ipynb` | Downloads UrbanSound8K, extracts AST features and writes `fold*_processed.pt` files |
| `AST_UrbanSound8K_resumable.ipynb` | **Main training notebook** — resumable training on the preprocessed `.pt` folds (folds 2–5 train, fold 1 validation, fold 10 test) with overfitting regularisation |
| `AST_UrbanSound8K_Jupyter.ipynb` | Original 10-fold cross-validation notebook (WIP) |

### `AST_UrbanSound8K_resumable.ipynb`

Consumes the `fold*_processed.pt` files produced by `Dataset_prerocessing.ipynb`. Point `DATA_DIR` (section 3) at the folder that contains them, or set the `AST_DATA_DIR` environment variable. The default is `C:/Users/mouli/Downloads/UrbanSound8K_Preprocessed`.

**Faster recipe:** trains on 4 folds (2–5, ~3.7k clips) for at most 8 epochs (reduced from all 8 training folds and 15 epochs). Validation stays on fold 1 and the test set stays fold 10, so results remain directly comparable with the full-data runs. For an even shorter run, shrink `FOLDS["train"]` or `EPOCHS` in the config cell (use a new, empty `CHECKPOINT_DIR` when you change them).

**Pause / resume:** press the notebook **Interrupt** button once — the current batch finishes, a checkpoint is saved and the cell stops. Run all cells again with `RESUME_TRAINING = True` and training continues from the same batch (bit-identical to an uninterrupted run). Checkpoints are written to `checkpoints_v2/`; `best_model.pt` holds the best fold-1 accuracy model. A run that has already finished is loaded, not retrained.

**Overfitting regularisation** (added after the first baseline run reached 100% train accuracy vs ~86% fold-1 validation accuracy):

| Setting | Value | Purpose |
|---|---|---|
| `SPEC_AUGMENT` | `True` | Random time/frequency masking of each training batch (SpecAugment) |
| `SPEC_TIME_MASKS` / `SPEC_TIME_MASK_MAX` | `2` / `96` | Up to 2 time masks of up to 96 frames (input is 1024 frames) |
| `SPEC_FREQ_MASKS` / `SPEC_FREQ_MASK_MAX` | `2` / `16` | Up to 2 frequency masks of up to 16 mel bins (input is 128 bins) |
| `MIXUP_ALPHA` | `0.2` | Mixup between random clip pairs and their targets |
| `LABEL_SMOOTHING` | `0.1` | Label smoothing in the cross-entropy loss |
| `HIDDEN_DROPOUT` | `0.1` | Transformer dropout (`hidden_dropout_prob`; AST's default is 0.0) |
| `ATTENTION_DROPOUT` | `0.0` | Attention-probability dropout |
| `CLIP_GRAD_NORM` | `1.0` | Gradient clipping |
| `WEIGHT_DECAY` | `1e-2` | AdamW weight decay (was `1e-4`) |
| `EARLY_STOP_PATIENCE` | `3` | Stop after 3 epochs without fold-1 accuracy improvement (0 disables) |
| `FOLDS["train"]` | `2–5` (`list(range(2, 6))`) | 4 training folds, ~3,700 clips; validation = fold 1, test = fold 10 |
| `EPOCHS` | `8` | Maximum epochs (reduced from 15); early stopping usually ends sooner |
| `LR` | `1e-5` | Learning rate |
| `RUN_TEST_EVALUATION` | `True` | After training, export the best model and evaluate fold 10 |

Changing any of these after training has started makes existing checkpoints incompatible (the notebook reports which setting differs). Start a fresh run with a new, empty `CHECKPOINT_DIR`.

**Outputs** (in `paper_outputs/`): `training_history.csv`, `training_curves.png`, `per_class_metrics_fold10.csv`, `confusion_matrix_fold10.csv`, `confusion_matrix_raw.png`, `confusion_matrix_normalized.png`, `experiment_config.csv` and `comparison_table.csv`. The best model is exported to `ast-urbansound8k-finetuned/` and copied to `~/Documents/AST_UrbanSound8K/ast-urbansound8k-finetuned/`.

## Usage (`AST_UrbanSound8K_Jupyter.ipynb`)

Open the notebook and run all cells:

```bash
jupyter notebook AST_UrbanSound8K_Jupyter.ipynb
```

Key settings (in the config cell):

| Setting | Default | Notes |
|---|---|---|
| `EPOCHS` | 15 | Increase for longer experiments |
| `BATCH_SIZE` | 8 | Reduce to 4/2 if GPU memory is tight |
| `LR` | 1e-5 | Learning rate |
| `FOLDS_TO_RUN` | `[1]` | Smoke-test with one fold; `list(range(1, 11))` for full CV |
| `SEED` | 42 | Reproducibility |

## Not pushed to git (by design)

The `.gitignore` excludes large/generated artifacts: the UrbanSound8K dataset (~8 GB), feature caches, `paper_outputs*/`, `checkpoints*/` and fine-tuned model directories.
