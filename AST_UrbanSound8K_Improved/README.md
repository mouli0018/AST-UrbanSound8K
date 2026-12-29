# Improved AST UrbanSound8K Pipeline

A corrected, leakage-controlled, and novel re-implementation of the Audio Spectrogram
Transformer (AST) fine-tuning pipeline for UrbanSound8K. Built after nine paper
rejections; the original files are **untouched** — everything here is additive.

## What was wrong (see `DIAGNOSTICS_REPORT.md`)

| Finding | Detail |
|---|---|
| **F1 — Padding artifact** | Every AST input is `(1024, 128)` log-mel, but real audio fills only ~398 frames (4 s @ 10 ms hop). The remaining **626 frames (61%)** are zero-filled in raw fbank space and normalized to **+0.467** — a "bright silence" band *brighter* than typical audio. The pretrained AST saw ~10 s real clips, so this is a train/pretrain distribution shift. |
| **F2 — Validation leakage** | Fold 1 (the validation fold) shares **91 fsIDs (10.4% of clips)** with training folds 2–9 — the same source recordings in both. Best-epoch selection was contaminated. |
| **F3 — Run 1 overfit** | No regularization → train acc 1.00, best val 0.8648 @ ep 11. |
| **F4 — Run 2 underfit** | Heavy regularization → train acc 0.85, early-stopped ep 7, best val 0.7973. |
| **F5 — Wrong folds/epochs** | The notebook was edited to folds 2–5 / 8 epochs (a regression) and never re-run; the intended protocol was folds 2–9 / 15 epochs. |

## Status (2026-12-29)

- **Data pipeline: done and verified.** 40 preprocessed variant files (folds 1–10 × 4 padding variants, 31,436 clips, 18.3 GB); leakage-free splits written (`leak_check.py`: fold 1 shared 91/873 fsIDs with training folds → clean subset of 782 used for validation; fold 10 clean).
- **Smoke test: passed.** Validated the full `fit()` → `evaluate()` → `result.json` path end-to-end; fixed two real bugs found by it (an `evaluate()` batch unpack; a transformers-5.x gradient-checkpointing deprecation shim).
- **Grid: not yet complete.** An unattended 8-arm launch (12/29 05:38) was killed by a machine reboot at 17:43; `filler_seed42` reached epoch 2 only. Stale checkpoints from a superseded config are now **auto-archived** (renamed `.stale_*`, kept on disk) instead of crashing, so re-running with different flags starts cleanly — no manual cleanup needed.
- **To run:** turn Strata off, then double-click `run_grid_solo.bat`. Expect ~2–3 days for all 8 arms on this GPU (early stopping may shorten it). Results land in `ablation_runs\<variant>_seed<seed>\`.

## The novelty

1. **Content-aware padding** — replace the 61% artificial pad band with a spectrally
   neutral fill (per-sample audio mean = `meanfill`). Four variants are generated and
   ablated: `filler` (baseline), `meanfill`, `edge`, `globalmean`.
2. **Leakage-controlled evaluation** — fsID-grouped validation fold + grouped CV;
   best-model selection on **macro-F1** (not accuracy, because classes are imbalanced
   374–929).
3. **Real hardware measurements** — latency / VRAM / energy measured on the actual
   RTX 5050 Laptop GPU, not quoted from other papers.

## Quick start

```bash
# 1. Regenerate features with all padding variants (≈2 min; original files untouched)
python 01_preprocess_improved.py

# 2. Build the leakage-free val fold + grouped CV splits
python 02_split_files.py

# 3. Train the improved model (interactive notebook)
jupyter notebook 03_train_ast_improved.ipynb

# 4. Full padding ablation × multi-seed grid (overnight).
#    With Strata ON (~1.4 GB free GPU) the defaults are already memory-safe
#    (Adafactor + gradient checkpointing, batch 4 × accum 4):
python 04_run_ablation.py --variants filler meanfill edge globalmean --seeds 42 43 --skip-existing

#    With Strata OFF (full GPU), just double-click run_grid_solo.bat:
#    checks VRAM, runs all 8 arms with the fast path (AdamW, batch 8 × 2,
#    resumable + retried), then aggregates tables (06) and measures hardware
#    numbers per arm (05).  Equivalent manual commands:
python 04_run_ablation.py --optimizer adamw --no-grad-checkpointing --batch-size 8 --grad-accum 2 --skip-existing

# 5. Aggregate the grid into paper tables (csv / md / json)
python 06_aggregate_results.py --out-root ablation_runs

# 6. Real latency / VRAM / energy on a trained arm
python 05_measure_latency_vram.py --model-dir ablation_runs\meanfill_seed42\model --variant meanfill --out ablation_runs\meanfill_seed42\latency_report.json
```

## Files

| File | Purpose |
|---|---|
| `DIAGNOSTICS_REPORT.md` | Findings F1–F5, novelty angles, 4-week roadmap |
| `ast_lib.py` | Shared library: datasets, leakage-free splits, `TrainConfig`, model, loss, augmentation, training loop, evaluation, paper outputs |
| `01_preprocess_improved.py` | Regenerates `fold{k}_{variant}_processed.pt` (4 variants). **Verified bit-faithful** to the original AST mel pipeline (manual `ta_kaldi.fbank` diff = 0.0; stored files match to ~8.5e-5 float noise). Only the pad-fill step differs. |
| `02_split_files.py` | Writes `val_clean_fold1.json` (fsID-clean) + `grouped_cv_splits.json` |
| `03_train_ast_improved.ipynb` | Thin, auditable driver: folds 2–9, 15 epochs, moderate regularization, `meanfill`, macro-F1 selection |
| `04_run_ablation.py` | Headless variant × seed grid; resumable; writes `ablation_summary.csv/json` |
| `05_measure_latency_vram.py` | Real GPU latency / VRAM / power / energy-per-clip |
| `06_aggregate_results.py` | Aggregates per-arm `result.json` into paper-ready tables (csv / md / json) |
| `run_grid_solo.bat` | One-click full-GPU grid launcher (Strata off): VRAM check → resumable 8-arm grid with retries → `06` tables → `05` hardware measurements |

## Training protocol (the "moderate regime")

Sits between the two observed failure modes (run 1 overfit, run 2 underfit):

- **Data:** train folds 2–9 (7022 clips), leakage-free val fold 1, test fold 10 (fsID-clean)
- **Schedule:** 15 epochs, cosine LR, `lr=1e-5`, AdamW
- **Regularization:** `weight_decay=2e-3`, `hidden_dropout=0.05`, `label_smoothing=0.05`,
  `mixup_alpha=0.12`, SpecAugment (time/freq masks), `clip_grad_norm=1.0`
- **Batch:** 8 × grad-accum 2 = effective 16
- **Loss:** class-weighted soft cross-entropy (inverse-frequency, normalized to mean 1)
- **Selection:** best epoch on **val macro-F1** (leakage-free); early-stop patience 6
- **Checkpointing:** every epoch boundary; auto-resume on interrupt
- **Optimizer (machine-dependent):** AdamW on a full GPU (`run_grid_solo.bat`); Adafactor + gradient checkpointing at batch 4 × 4 when the GPU is shared (~1.4 GB free). Every arm uses the same optimizer, so the padding comparison stays fair.

## Padding variants

| Variant | Pad fill (raw fbank space) | Normalized pad-band mean |
|---|---|---|
| `filler` | 0.0 (original) | **+0.467** (the artifact) |
| `meanfill` | per-sample mean of the clip's audio frames | ≈ −0.08 (content-aware) |
| `edge` | replicate the last audio frame | ≈ −0.15 |
| `globalmean` | dataset-wide mean log-mel frame | −0.077 (fixed template) |

"Audio frames" excludes the waveform-zero floor frames on short clips, so the fill
reflects genuine audio content.

## Honest-results note

If `meanfill` does **not** beat `filler` across seeds, report the ablation honestly —
the padding-artifact analysis, the leakage-controlled protocol, and the real hardware
measurements are themselves publishable contributions. The goal is a defensible paper,
not a guaranteed win.

## Citation status (audited 2026-12-29)

The original draft's comparison table (0.898 / 0.9044 / 0.9246) was checked against
the actual sources:

- **0.898 — VERIFIED.** "Transformers for Urban Sound Classification—A Comprehensive
  Performance Evaluation", *Sensors* 2022, 22, 8874 (doi:10.3390/s22228874): an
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