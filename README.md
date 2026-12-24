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

## Usage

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

The `.gitignore` excludes large/generated artifacts: the UrbanSound8K dataset (~8 GB), feature caches, `paper_outputs/`, and fine-tuned model directories.
