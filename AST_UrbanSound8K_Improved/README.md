# Improved AST UrbanSound8K Pipeline

A corrected, leakage-controlled re-implementation of the Audio Spectrogram Transformer
(AST) fine-tuning pipeline for UrbanSound8K, with a padding-artifact ablation, a
no-padding baseline, grouped cross-validation, and real hardware measurements. The
original notebooks are **untouched** — everything here is additive.

## What was wrong in the original pipeline (see `DIAGNOSTICS_REPORT.md`)

| Finding | Detail |
|---|---|
| **F1 — Padding artifact** | Every AST input is `(1024, 128)` log-mel, but a 4 s waveform produces only **398** fbank frames (10 ms hop). The remaining **626 frames (61%)** are zero-filled in raw fbank space and normalized to **+0.467** — a perfectly constant bright band near the top of the real range. (Real normalized frames reach ~0.99–1.48 in fold 1, so +0.467 is **not** above every real value — the original report overstated that.) |
| **F2 — Validation leakage** | Fold 1 shares source recordings with training folds 2–9: **91/873 clips (10.4%) from 4 fsIDs**, of which 79 are jackhammer clips from one recording. After dropping them, the clean validation fold has 782 clips but only 41/120 jackhammer clips, so macro-F1 selection for jackhammer is noisy. Folds 2, 4, 7, 8 and 9 also share recordings with other folds; fold 10 is clean against folds 1–9. |
| **F3 — Run 1 overfit** | No regularization → train acc 1.00, best val 0.8648 @ ep 11. |
| **F4 — Run 2 underfit** | Heavy regularization → train acc 0.85, early-stopped ep 7, best val 0.7973. |
| **F5 — Wrong folds/epochs** | The notebook was edited to folds 2–5 / 8 epochs (a regression) and never re-run; the intended protocol was folds 2–9 / 15 epochs. |

## Current status (2026-12-30)

- **Data pipeline: done and verified.** `01_preprocess_improved.py` generates five feature variants per fold: `filler`, `meanfill`, `edge`, `globalmean`, `meanfill_clean` (50 files, ~22.8 GB, folds 1–10). The built-in `verify()` gate checks `filler` against the stored originals. The `globalmean` template is now computed from **training folds 2–9 only** (never from validation fold 1 or test fold 10), and the `globalmean` features were regenerated with it.
- **Code fixes applied:**
  - `fit()` now **loads `best_model.pt` before returning**, so evaluation/saving use the best-validation checkpoint, not the last epoch.
  - `04_run_ablation.py` now calls `export_results()` for every arm, so `model/` and `paper/` (curves, history, per-class metrics, confusion matrices) are written and `05` can find a model.
  - `export_results()` no longer plots training accuracy as a “Macro-F1” training curve.
  - `05_measure_latency_vram.py` works on CPU too (no unguarded CUDA events/synchronize).
  - Added `nopad` baseline, `meanfill_clean` variant, `07_grouped_cv.py`, `leak_check.py`, `requirements.txt` (including `torchaudio`), and portable path resolution (env vars or folder-relative defaults, no hardcoded user paths).
- **Smoke test: passed.** The `fit()` → `evaluate()` → `export_results()` → `05` → `06` path is covered by checks in this update.
- **Grid: not yet complete.** Atomic 8-arm launch on 12/29 was killed by a machine reboot; `filler_seed42` reached epoch 2 under a superseded config. Stale checkpoints are auto-archived (`.stale_*`) when the config changes, so a fresh launch starts cleanly.
- **Protocol caveats still to report honestly:** the main table uses a **single split** (train folds 2–9, clean fold 1 for selection, fold 10 for test). Two seeds on fold 10 do not replace 10-fold CV. Use `07_grouped_cv.py` (fsID-grouped 5-fold CV over folds 1–9, fold 10 held out) for the robustness table. The clean validation fold is class-skewed (jackhammer 41 clips). The `meanfill_clean` variant is the one that also removes short-clip waveform-zero floor frames; the other padding variants leave them untouched by design.

## Contributions / novelty

1. **Content-aware padding ablation** — compare `filler` (zero-pad baseline), `meanfill`, `edge`, `globalmean`, `meanfill_clean`, and the **no-padding baseline** (`nopad`: first 398 frames only, with bicubically interpolated AST position embeddings).
2. **Leakage-controlled evaluation** — fsID-clean validation fold, grouped CV splits, macro-F1 selection, and per-class clean-count reporting.
3. **Real hardware measurements** — latency / VRAM / energy on the actual RTX 5050 Laptop GPU, not quoted from other papers.

## Quick start

Install dependencies (tested with Python 3.12, torch 2.14.1+cu130, torchaudio 2.11.1, transformers 5.27.1):

```bash
python -m pip install -r requirements.txt
```

Data paths default to sibling folders (e.g. `<parent>/UrbanSound8K_Preprocessed_Improved`,
`<parent>/UrbanSound8K_Preprocessed`, `<parent>/datasets/UrbanSound8K/audio`) or the
current directory. To point somewhere else, set environment variables:

```bash
# Windows (cmd)
set US8K_IMPROVED_DIR=D:\data\UrbanSound8K_Preprocessed_Improved
set US8K_ORIGINAL_DIR=D:\data\UrbanSound8K_Preprocessed
set US8K_AUDIO_DIR=D:\data\UrbanSound8K\audio
# Linux/macOS
export US8K_IMPROVED_DIR=/data/UrbanSound8K_Preprocessed_Improved
export US8K_ORIGINAL_DIR=/data/UrbanSound8K_Preprocessed
export US8K_AUDIO_DIR=/data/UrbanSound8K/audio
```

Then:

```bash
# 1. Regenerate features with all padding variants (existing files are skipped)
python 01_preprocess_improved.py

# 2. Audit leakage and class skew in the official folds
python leak_check.py

# 3. Build the leakage-free val fold + grouped CV splits
python 02_split_files.py

# 4. Train the improved model (interactive notebook)
jupyter notebook 03_train_ast_improved.ipynb

# 5. Full padding ablation x multi-seed grid (all 6 variants x 2 seeds by default)
#    Memory-safe defaults for a shared GPU: Adafactor + gradient checkpointing, batch 4 x accum 4
python 04_run_ablation.py --seeds 42 43 --skip-existing
#    With a full GPU (solo): double-click run_grid_solo.bat, or:
python 04_run_ablation.py --optimizer adamw --no-grad-checkpointing --batch-size 8 --grad-accum 2 --skip-existing

# 6. Aggregate the grid into paper tables (csv / md / json)
python 06_aggregate_results.py --out-root ablation_runs

# 7. Real latency / VRAM / energy per finished arm
python 05_measure_latency_vram.py --model-dir ablation_runs/meanfill_seed42/model --out ablation_runs/meanfill_seed42/latency_report.json

# 8. Grouped cross-validation (folds 1-9 grouped by fsID; fold 10 held out)
python 07_grouped_cv.py --variants filler meanfill nopad --splits 0 1 2 3 4 --skip-existing
```

## Files

| File | Purpose |
|---|---|
| `DIAGNOSTICS_REPORT.md` | Findings F1–F5 with corrected numbers, contributions, roadmap |
| `ast_lib.py` | Shared library: datasets, leakage-free splits, grouped-CV splits, `TrainConfig`, model (+ position-embedding interpolation for `nopad`), loss, augmentation, training loop (restores best checkpoint), evaluation, export |
| `01_preprocess_improved.py` | Generates `fold{k}_{variant}_processed.pt` for `filler`, `meanfill`, `edge`, `globalmean`, `meanfill_clean`; built-in verification gate; train-fold-only `globalmean` template |
| `02_split_files.py` | Writes `val_clean_fold1.json` (fsID-clean + per-class counts) and `grouped_cv_splits.json` |
| `03_train_ast_improved.ipynb` | Thin, portable driver for a single run (`meanfill`, clean fold 1, best macro-F1) |
| `04_run_ablation.py` | Headless variant × seed grid; resumable; exports model + paper outputs per arm |
| `05_measure_latency_vram.py` | Real GPU (or CPU fallback) latency / VRAM / power / energy-per-clip |
| `06_aggregate_results.py` | Aggregates per-arm `result.json` into paper-ready tables |
| `07_grouped_cv.py` | fsID-grouped CV over folds 1–9 with fold 10 held out |
| `leak_check.py` | Reproducible fold-overlap / class-skew audit from metadata |
| `requirements.txt` | Full dependency list, including `torchaudio` |
| `run_grid_solo.bat` | One-click full-GPU grid launcher (runs from its own folder) |

## Training protocol (the “moderate regime”)

- **Data:** train folds 2–9 (7022 clips), fsID-clean fold 1 for selection (782 clips), fold 10 for test (837 clips, fsID-clean)
- **Schedule:** 15 epochs, cosine LR, `lr=1e-5`, AdamW (or Adafactor on a shared GPU)
- **Regularization:** `weight_decay=2e-3`, `hidden_dropout=0.05`, `label_smoothing=0.05`,
  `mixup_alpha=0.12`, SpecAugment (time/freq masks), `clip_grad_norm=1.0`
- **Batch:** 8 × grad-accum 2 = effective 16
- **Loss:** class-weighted soft cross-entropy (inverse-frequency, normalized to mean 1)
- **Selection:** best epoch on **val macro-F1** (leakage-free); early-stop patience 6; best checkpoint restored before evaluation/export
- **Checkpointing:** every epoch boundary; auto-resume on interrupt
- **Optimizer (machine-dependent):** AdamW on a full GPU; Adafactor + gradient checkpointing at batch 4 × 4 when shared. Every arm in a grid uses the same optimizer, so the comparison stays fair.

## Padding variants

“Audio frames” for `filler`/`meanfill`/`edge`/`globalmean` = first `min(n_frames, ceil(L/160))` frames, excluding the waveform-pad floor frames on short clips. `meanfill_clean` decodes only the genuine waveform, so floor frames never exist.

| Variant | Input / pad fill (raw fbank space) | Normalized pad-band mean |
|---|---|---|
| `filler` | 1024 frames; 0.0 (original) | **+0.467** (the artifact) |
| `meanfill` | 1024 frames; per-clip mean of genuine audio frames | ≈ −0.08 (content-aware) |
| `edge` | 1024 frames; replicate last genuine audio frame | ≈ −0.15 |
| `globalmean` | 1024 frames; mean log-mel of training folds 2–9 only | −0.077 (fixed template) |
| `meanfill_clean` | genuine fbank only (no waveform zero-pad), then mean fill to 1024 | no floor frames; pad mean ≈ content mean |
| `nopad` | first **398** frames only (no feature padding; uses existing `filler` file); AST position embeddings bicubically interpolated 101 → 39 time patches | n/a |

## Honest-results note

If `meanfill` does **not** beat `filler` across seeds, report the ablation honestly —
the padding-artifact analysis, the leakage-controlled protocol, the no-padding baseline,
and the real hardware measurements are themselves contributions. The goal is a defensible
paper, not a guaranteed win.

## Citation status (audited 2026-12-29)

The original draft's comparison table (0.898 / 0.9044 / 0.9246) was checked against
the actual sources:

- **0.898 — VERIFIED.** “Transformers for Urban Sound Classification—A Comprehensive
  Performance Evaluation”, *Sensors* 2022, 22, 8874 (doi:10.3390/s22228874): an
  AudioSet-pretrained Transformer with Adamax reaches 89.8% accuracy on UrbanSound8K.
  Cite it, but add a protocol note (their folds/augmentation differ from ours).
- **0.9246 — MISATTRIBUTED.** arXiv:2602.09321 reports 92.46% for its *CNN-1 with
  stacked MFCC+GTCC+CH+LM features* (validation accuracy), **not** for AST. Do not
  attribute this number to an Audio Spectrogram Transformer.
- **0.9044 — NO SOURCE FOUND.** The cited GitHub repo
  (shammeer-s/ASTUrbanSoundClassification) ships training stubs only — no reported
  accuracy anywhere — and no other traceable AST-on-UrbanSound8K result exists.
  **Drop it**; replace with our own test number measured under the leakage-controlled
  protocol in this repo.
