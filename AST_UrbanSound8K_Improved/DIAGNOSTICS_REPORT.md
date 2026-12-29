# UrbanSound8K AST Project — Diagnostics Report
**Date:** 2026-12-29 · **Scope:** error analysis of runs 1–2, dataset forensics, novelty plan, 1-month roadmap
**Deliverables target:** `C:\Users\mouli\Downloads\AST_UrbanSound8K_Improved\` (originals untouched)

---

## 1. Executive summary

Your pipeline has **four serious, fixable problems** and **two measurement weaknesses**. Each is documented with evidence below. None of them is "the model is bad" — the AST architecture is fine and the GPU setup works. The problems are: (1) **severe padding artifacts** (61% of every AST input is artificial constant filler), (2) **class imbalance** that the loss/eval ignores, (3) **a validation protocol that is partly contaminated and optimizes the wrong metric**, and (4) **hyperparameter regimes that failed in opposite directions** (run 1 overfit, run 2 underfit). The two measurement weaknesses are: comparison-table numbers are unverified placeholders, and there are no real latency/energy measurements (only an analytic cost model — the same weakness that got the ESC-50 paper rejected).

---

## 2. Findings, with evidence

### F1 — Padding geometry: 61% of every input is fake data
- The preprocessor pads each clip to **4 s**, then the AST mel pipeline zero-pads the spectrogram to **1024 frames**.
- Measured on all 10 folds: **every sample has exactly 626 constant-valued padding frames and ~398 "real" frames**, regardless of clip length. A 0.24 s clip and a 4.0 s clip have the *same* 398/626 split.
- Normalized zero log-mel maps to the constant **0.467032** (mean −4.2677, std 4.5690, ×2 denominator) — a value *above* every real audio value, i.e., a bright, loud-looking region that is pure silence.
- Short clips additionally show a **second constant region at the global minimum −1.2776** (the log-mel floor), so a short gun_shot is: real audio → floor constant → 0.4670 constant. The model sees "silence" as two different bright/dark patterns depending on clip length.
- AST was pretrained on AudioSet with **10 s real clips** (~1000 real frames). Feeding it 4 s of real audio + 6 s of filler is a **large distribution shift** the pretrained backbone never saw. This is plausibly a major driver of the weak classes (air_conditioner 0.74, siren 0.84) and of the air_conditioner↔engine_idling / siren↔dog_bark confusions.
- **This is a novel, publishable observation**: "AST audio-event classifiers are dominated by padding artifacts; content-aware padding recovers X%." No one has quantified this for AST on US8K.

### F2 — Class imbalance the loss ignores
- Dataset: car_horn 429, gun_shot 374, siren 929, rest 1000 (ratio 2.67:1).
- Fold 10 (the test fold) is *additionally* skewed: class 1 (car_horn) 33, class 6 (gun_shot) 32 vs 100 for others — because UrbanSound8K's official fold split is not class-balanced and you sliced differently.
- The training loss is plain cross-entropy (no class weights), and **best-model selection is fold-1 *accuracy***, which is dominated by the 100-sample classes and rewards ignoring the rare ones. Run 1's per-fold metrics confirm the failure mode: strong classes (jackhammer 0.99, gun_shot 1.0) but air_conditioner 0.74, siren 0.84.
- Test fold 10 accuracy 0.8769 > validation 0.7973 partly because fold 10 has different class composition than fold 1 (more car_horn/gun_shot weight → different accuracy weighting). **The reported number is not comparable to your validation number.**

### F3 — Validation protocol is contaminated and mis-targeted
- **Leakage:** fold 1 (your validation/early-stop fold) contains **91/873 clips (10.4%) whose source recording (`fsID`) also appears in training folds 2–9**. Only 5 recordings, but real contamination of the early-stop signal. Fold 10 (test) is clean (0/837), so the *reported* test number is not inflated — but your model selection is.
- **Wrong selection metric:** early stopping and best-model pick use fold-1 **accuracy**, not macro-F1 or val loss. With imbalanced folds this selects models that are good on the common classes and bad on car_horn/gun_shot.
- **Run 1 (baseline, no regularization):** train acc → 1.000, train loss → 0.0002, best val 0.8648 @ epoch 11 of 15. Classic overfit; the "baseline" is not a fair baseline.
- **Run 2 (regularized, wd 0.01 + dropout 0.1 + label smoothing 0.1 + mixup 0.2 + SpecAugment, patience 3):** train acc stuck at 0.85, best val 0.7973 @ epoch 4, early-stopped epoch 7. **Underfit** — the regularization stack is too aggressive for 7k samples at lr 1e-5. The reported test 0.8769 comes from this underfit model; you are leaving performance on the table.
- **Current notebook state (FOLDS 2–5, EPOCHS 8) has never been executed** and would be a regression (half the training data, fewer epochs). Do not run it as-is.

### F4 — Hyperparameter regime: two failures, one fix
- Run 1 failed by *under*-regularizing; run 2 by *over*-regularizing. The sweet spot for AST fine-tune on 7k samples at lr 1e-5 is roughly: wd 1e-3–3e-3, dropout 0.05–0.1, label smoothing 0.05, mixup 0.1–0.15, SpecAugment on (not off), patience 5–8, epochs 12–15 with a cosine schedule.
- **VRAM reality check (measured):** the harness processes hold ~6.7 GB of the 8.15 GB, leaving ~1.4 GB free. AdamW on the 86.2M-param AST needs ~1.4 GB for params+grads+moments *alone*, and batch-8 AdamW made fewer than 12 steps in 900 s without OOMing — i.e. it was WDDM-paging through system RAM, not computing. The improved protocol therefore runs **Adafactor (~15 MB optimizer state) + gradient checkpointing at batch 4 × accum 4 (effective batch 16)** on this machine; on a ≥4 GB-free GPU (Colab) keep AdamW with batch 8–32. Every ablation arm uses the same optimizer, so the padding comparison stays fair.

### F5 — Measurement weaknesses (the rejection pattern)
- **Comparison table (audited 2026-12-29):** 0.898 is **verified** — *Sensors* 2022, 22, 8874 (doi:10.3390/s22228874), AudioSet-pretrained Transformer+Adamax, 89.8% accuracy on UrbanSound8K; cite with a protocol note (different folds/augmentation than ours). 0.9246 is **misattributed** — it is arXiv:2602.09321's stacked-feature CNN-1 (MFCC+GTCC+CH+LM, validation accuracy), not an AST result. 0.9044 has **no traceable source** (the cited GitHub repo has no reported accuracy) — drop it and cite our own leakage-controlled measurement instead.
- **No real measurements:** the rejected paper's cost model was analytic-only. A laptop-GPU latency/energy measurement (per-clip inference ms, peak VRAM, joules/clip via a power sensor or nvidia-smi sampling) is a concrete, novel contribution and directly answers the "no real measurements" criticism.

---

## 3. Novelty angles (UrbanSound8K-based, not the ESC-50 paper)

The rejected paper is ESC-50 (50 classes, saturated, BEATs 98.1%). **Do not revise it.** Build the new paper on UrbanSound8K with these angles, in order of strength:

1. **Padding-artifact analysis + content-aware padding (strongest).** Quantify F1: show that 61% of AST input is filler, that short clips hit two different constant floors, and that content-aware padding / mean-fill / variable-length masking recovers several points on the weak classes. This is a clean, quantitative, reproducible story no one has told for AST on US8K.
2. **Leakage-controlled evaluation protocol.** Your own data has fold-1 contamination (F3). A protocol that (a) groups by source recording `fsID` across folds and (b) selects on macro-F1 over a clean held-out fold is a methodological contribution reviewers like.
3. **Real cost measurements on edge hardware.** Per-clip latency, VRAM, and energy on an RTX 5050 laptop GPU, with a model-size/accuracy trade-off curve. Replaces the rejected paper's analytic-only cost model.
4. **Robustness / low-resource slice.** Accuracy vs. training-set size (10%/25%/50%/100%) and vs. clip-length truncation — shows the model degrades gracefully (or not) with content-aware padding.

A combined paper: *"Padding artifacts dominate AST audio-event classifiers: diagnosis, content-aware correction, and leakage-controlled evaluation on UrbanSound8K"* — with the cost measurements as a secondary contribution.

---

## 4. One-month roadmap

| Week | Work | Output |
|---|---|---|
| 1 | Fix data pipeline (content-aware padding, class-balanced loss, clean val fold by `fsID`); re-run preprocessing | New `fold*_processed.pt` + leakage-free split |
| 2 | Re-tune (moderate regularization, cosine schedule, grad-accum, macro-F1 selection); run 3 seeds × folds 2–9 | Run 3 results, confusion matrices |
| 3 | Padding-artifact ablation (filler vs content-aware vs mean-fill) + robustness slice | Ablation table, figures |
| 4 | Real latency/VRAM/energy measurements; verify/replace comparison numbers; write paper | Measurements + full draft |

---

## 5. Immediate next actions
1. Run the improved preprocessing (content-aware padding) → new feature files.
2. Replace best-model selection with **macro-F1 on a leakage-free validation fold**.
3. Add class-weighted loss + a moderate regularization stack (F4 regime).
4. Build the padding-artifact ablation (the novelty centerpiece).
5. Measure real latency/VRAM/energy on the RTX 5050.

---

## 6. Build status (updated 2026-12-29, evening)

**Done**
- Data pipeline: 40 variant feature files (folds 1–10 × filler/meanfill/edge/globalmean; 31,436 clips; 18.3 GB), verification PASS. Leakage check: fold 1 contaminated (91/873 fsIDs overlap training folds 2–9) → clean validation subset of 782 clips; fold 10 (test) clean. Split files written.
- Improved protocol implemented in `ast_lib.py` + `04_run_ablation.py`: the F4 moderate regime (wd 2e-3, dropout 0.05, smoothing 0.05, mixup 0.12, SpecAugment on, patience 6, 15 epochs, cosine LR, macro-F1 selection on the leakage-free val fold, class-weighted loss).
- Smoke test passed end-to-end (`fit()` → `evaluate()` → `result.json`) and fixed two real bugs: an `evaluate()` batch unpack and a transformers-5.x checkpointing-deprecation shim.
- `05_measure_latency_vram.py` (real latency/VRAM/energy on the RTX 5050) and `06_aggregate_results.py` (paper tables from per-arm `result.json`) are built and compile-checked.
- `run_grid_solo.bat`: one-click launcher for solo runs with Strata off — checks ≥4 GB free VRAM, runs the 8-arm grid with the full-GPU protocol (AdamW, no gradient checkpointing, batch 8 × accum 2), retries crashed attempts up to 8 times, then aggregates (06) and measures hardware numbers per arm (05).

**Pending**
- The 8-arm ablation grid itself: an unattended launch (12/29 05:38) was killed by a machine reboot (17:43); only `filler_seed42` epoch 2 survived. **Re-launch via `run_grid_solo.bat` with Strata off.** Config changes (e.g., Adafactor→AdamW) now auto-archive stale checkpoints instead of crashing, so the surviving artifacts do not block the re-run.
- After the grid: fill the ablation table + hardware measurements into the paper draft. The honest-results note applies: if `meanfill` does not beat `filler` across seeds, report the ablation as-is — the artifact analysis, the leakage-controlled protocol, and the real hardware measurements are publishable on their own.