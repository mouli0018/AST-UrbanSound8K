# UrbanSound8K AST Project — Diagnostics Report
**Date:** 2026-12-29 · **Scope:** error analysis of runs 1–2, dataset forensics, novelty plan, 1-month roadmap
**Deliverables target:** this `AST_UrbanSound8K_Improved/` folder (originals untouched)

---

## 1. Executive summary

Your pipeline has **four serious, fixable problems** and **two measurement weaknesses**. Each is documented with evidence below. None of them is "the model is bad" — the AST architecture is fine and the GPU setup works. The problems are: (1) **severe padding artifacts** (61% of every AST input is artificial constant filler), (2) **class imbalance** that the loss/eval ignores, (3) **a validation protocol that is partly contaminated and optimizes the wrong metric**, and (4) **hyperparameter regimes that failed in opposite directions** (run 1 overfit, run 2 underfit). The two measurement weaknesses are: comparison-table numbers are unverified placeholders, and there are no real latency/energy measurements (only an analytic cost model).

---

## 2. Findings, with evidence

### F1 — Padding geometry: 61% of every input is fake data
- The preprocessor pads each clip to **4 s**, then the AST mel pipeline zero-pads the spectrogram to **1024 frames**.
- Measured on all 10 folds: **every sample has exactly 626 constant-valued padding frames and ~398 "real" frames**, regardless of clip length. A 0.24 s clip and a 4.0 s clip have the *same* 398/626 split.
- Normalized zero log-mel maps to the constant **0.467032** (mean −4.2677, std 4.5690, ×2 denominator). **Correction (2026-12-30):** this is *not* above every real audio value, as first stated. Real normalized frames in fold 1 range from −1.2776 to +0.9867 (some clips peak up to ~1.48), and 154 of 175 sampled clips contain a real frame above 0.467. The artifact is still real: a perfectly constant bright band near the top of the real range, which no real ~10 s AudioSet input contains.
- Short clips additionally show a **second constant region at the global minimum −1.2776** (the log-mel floor), so a short gun_shot is: real audio → floor constant → 0.4670 constant. The model sees "silence" as two different bright/dark patterns depending on clip length. `meanfill_clean` is the variant that removes these floor frames too; the other variants leave them untouched by design.
- AST was pretrained on AudioSet with **10 s real clips** (~1000 real frames). Feeding it 4 s of real audio + 6 s of filler is a **large distribution shift** the pretrained backbone never saw. This is plausibly a major driver of the weak classes (air_conditioner 0.74, siren 0.84) and of the air_conditioner↔engine_idling / siren↔dog_bark confusions.
- **This is a novel, publishable observation**: "AST audio-event classifiers are dominated by padding artifacts; content-aware padding recovers X%." To make the claim causal one must also compare against **removing** the padding (`nopad` baseline: ~398 frames with interpolated position embeddings), not just changing the fill; that baseline is now implemented.

### F2 — Class imbalance the loss ignores
- Dataset: 8,732 clips; class counts range 374–1000 — car_horn 429, gun_shot 374, siren 929, the other seven classes 1000 each (ratio 2.67:1).
- Fold 10 (the test fold) is *additionally* skewed: class 1 (car_horn) 33, class 6 (gun_shot) 32 vs 100 for others — because UrbanSound8K's official fold split is not class-balanced and you sliced differently.
- The training loss is plain cross-entropy (no class weights), and **best-model selection is fold-1 *accuracy***, which is dominated by the 100-sample classes and rewards ignoring the rare ones. Run 1's per-fold metrics confirm the failure mode: strong classes (jackhammer 0.99, gun_shot 1.0) but air_conditioner 0.74, siren 0.84.
- Test fold 10 accuracy 0.8769 > validation 0.7973 partly because fold 10 has different class composition than fold 1 (more car_horn/gun_shot weight → different accuracy weighting). **The reported number is not comparable to your validation number.**

### F3 — Validation protocol is contaminated and mis-targeted
- **Leakage:** fold 1 (your validation/early-stop fold) contains **91/873 clips (10.4%) whose source recording (`fsID`) also appears in training folds 2–9**. Those 91 clips come from **4** fsIDs (not 5): 79 jackhammer, 6 street_music, 4 siren, 2 car_horn. After dropping them, clean fold 1 has 782 clips, but only 41/120 jackhammer clips remain (4 recordings) — so macro-F1 selection on this single fold is noisy for jackhammer. **Other folds also share recordings:** folds 2 (15 clips), 4 (12), 7 (15), 8 (3), 9 (16); folds 3, 5, 6 and 10 have none. Fold 10 (test) is clean (0/837) against folds 1–9, so the *reported* test number is not inflated — but model selection on fold 1 is, and any CV that splits official folds naively leaks recordings.
- **Wrong selection metric:** early stopping and best-model pick use fold-1 **accuracy**, not macro-F1 or val loss. With imbalanced folds this selects models that are good on the common classes and bad on car_horn/gun_shot.
- **Run 1 (baseline, no regularization):** train acc → 1.000, train loss → 0.0002, best val 0.8648 @ epoch 11 of 15. Classic overfit; the "baseline" is not a fair baseline.
- **Run 2 (regularized, wd 0.01 + dropout 0.1 + label smoothing 0.1 + mixup 0.2 + SpecAugment, patience 3):** train acc stuck at 0.85, best val 0.7973 @ epoch 4, early-stopped epoch 7. **Underfit** — the regularization stack is too aggressive for 7k samples at lr 1e-5. The reported test 0.8769 comes from this underfit model; you are leaving performance on the table.
- **Current notebook state (FOLDS 2–5, EPOCHS 8) has never been executed** and would be a regression (half the training data, fewer epochs). Do not run it as-is.

### F4 — Hyperparameter regime: two failures, one fix
- Run 1 failed by *under*-regularizing; run 2 by *over*-regularizing. The sweet spot for AST fine-tune on 7k samples at lr 1e-5 is roughly: wd 1e-3–3e-3, dropout 0.05–0.1, label smoothing 0.05, mixup 0.1–0.15, SpecAugment on (not off), patience 5–8, epochs 12–15 with a cosine schedule.
- **VRAM reality check (measured):** the harness processes hold ~6.7 GB of the 8.15 GB, leaving ~1.4 GB free. AdamW on the 86.2M-param AST needs ~1.4 GB for params+grads+moments *alone*, and batch-8 AdamW made fewer than 12 steps in 900 s without OOMing — i.e. it was WDDM-paging through system RAM, not computing. The improved protocol therefore runs **Adafactor (~15 MB optimizer state) + gradient checkpointing at batch 4 × accum 4 (effective batch 16)** on this machine; on a ≥4 GB-free GPU (Colab) keep AdamW with batch 8–32. Every ablation arm uses the same optimizer, so the padding comparison stays fair.

### F5 — Measurement weaknesses
- **Comparison table (audited 2026-12-29):** 0.898 is **verified** — *Sensors* 2022, 22, 8874 (doi:10.3390/s22228874), AudioSet-pretrained Transformer+Adamax, 89.8% accuracy on UrbanSound8K; cite with a protocol note (different folds/augmentation than ours). 0.9246 is **misattributed** — it is arXiv:2602.09321's stacked-feature CNN-1 (MFCC+GTCC+CH+LM, validation accuracy), not an AST result. 0.9044 has **no traceable source** (the cited GitHub repo has no reported accuracy) — drop it and cite our own leakage-controlled measurement instead.
- **No real measurements:** the earlier draft's cost model was analytic-only. A laptop-GPU latency/energy measurement (per-clip inference ms, peak VRAM, joules/clip via a power sensor or nvidia-smi sampling) is a concrete, novel contribution and directly answers the "no real measurements" criticism.

---

## 3. Novelty angles (UrbanSound8K-based)

Build the new paper on UrbanSound8K with these angles, in order of strength:

1. **Padding-artifact analysis + content-aware padding (strongest).** Quantify F1: show that 61% of AST input is filler, that short clips hit two different constant floors, and compare content-aware padding / mean-fill against a **no-padding** baseline (`nopad`, ~398 frames with interpolated position embeddings) and a variant that also removes the short-clip floor frames (`meanfill_clean`). This is a clean, quantitative, reproducible story no one has told for AST on US8K.
2. **Leakage-controlled evaluation protocol.** Our own data has fold-1 contamination and cross-fold recording overlap (F3). A protocol that (a) groups by source recording `fsID` across folds, (b) selects on macro-F1 over a clean validation fold and (c) reports **fsID-grouped cross-validation** (not a single split) is a methodological contribution reviewers like. Note the clean validation fold is class-skewed (jackhammer 41/120), so report per-class counts and pair it with grouped CV.
3. **Real cost measurements on edge hardware.** Per-clip latency, VRAM, and energy on an RTX 5050 laptop GPU, with a model-size/accuracy trade-off curve. Replaces the earlier draft's analytic-only cost model.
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
- Data pipeline originally: 40 variant feature files (folds 1–10 × filler/meanfill/edge/globalmean; 31,436 clips; 18.3 GB — that count was folds 2–10 only; fold 1 was generated in an earlier run), verification PASS. Leakage check: fold 1 contaminated (91/873 clips = 10.4% from 4 fsIDs; 79 jackhammer) → clean validation subset of 782 clips; fold 10 (test) clean; folds 2, 4, 7, 8, 9 also share recordings with other folds. Split files written.
- Improved protocol implemented in `ast_lib.py` + `04_run_ablation.py`: the F4 moderate regime (wd 2e-3, dropout 0.05, smoothing 0.05, mixup 0.12, SpecAugment on, patience 6, 15 epochs, cosine LR, macro-F1 selection on the leakage-free val fold, class-weighted loss).
- Smoke test passed end-to-end (`fit()` → `evaluate()` → `result.json`) and fixed two real bugs: an `evaluate()` batch unpack and a transformers-5.x checkpointing-deprecation shim.
- `05_measure_latency_vram.py` (real latency/VRAM/energy on the RTX 5050) and `06_aggregate_results.py` (paper tables from per-arm `result.json`) are built and compile-checked.
- `run_grid_solo.bat`: one-click launcher for solo runs with Strata off — checks ≥4 GB free VRAM, runs the grid with the full-GPU protocol (AdamW, no gradient checkpointing, batch 8 × accum 2), retries crashed attempts up to 8 times, then aggregates (06) and measures hardware numbers per arm (05).

**Pending**
- The ablation grid itself: an unattended launch (12/29 05:38) was killed by a machine reboot (17:43); only `filler_seed42` epoch 2 survived. **Re-launch via `run_grid_solo.bat` with Strata off** (defaults now cover 6 variants × 2 seeds = 12 arms; adjust `--variants` if needed). Config changes (e.g., Adafactor→AdamW) auto-archive stale checkpoints instead of crashing, so the surviving artifacts do not block the re-run.
- After the grid: fill the ablation table + hardware measurements into the paper draft. The honest-results note applies: if `meanfill` does not beat `filler` across seeds, report the ablation as-is — the artifact analysis, the leakage-controlled protocol, and the real hardware measurements are publishable on their own.
- Run `07_grouped_cv.py` for the multi-split robustness table; the single split is not a substitute for cross-validation.

---

## 7. Corrections and additions after external review (2026-12-30)

| Review point | Verification | Action taken |
|---|---|---|
| `fit()` returns last-epoch model, not best | **Confirmed.** `best_model.pt` was saved but never reloaded. | `fit()` now restores `best_model.pt` before evaluation/export; prints best epoch restored. |
| `04` never exports model/paper outputs, so `05` fails | **Confirmed.** `run_one()` only wrote `result.json`. | `run_one()` calls `ast_lib.export_results()`, saving `model/` + `paper/` per arm. |
| `export_results` plots training accuracy as Macro-F1 train curve | **Confirmed.** | Macro-F1 panel now plots validation macro-F1 only; accuracy/loss panels plot both. |
| Single split is not enough | **Confirmed.** Dataset authors recommend CV; two seeds on one split do not replace it. | Added `07_grouped_cv.py` + `build_loaders(..., split=...)`: fsID-grouped 5-fold CV over folds 1–9, fold 10 held out. Main grid still single-split until run. |
| Missing no-padding baseline | **Confirmed.** All variants keep the 626-frame pad; comparing fills only does not isolate removing padding. | Added `nopad` variant: crop to first 398 frames + bicubically interpolated AST position embeddings (101 → 39 time patches), config max_length=398 so save/load round-trips. |
| Clean validation fold skewed | **Confirmed.** 91 leaked clips into fold 1 include 79 jackhammer; clean fold 1 has only 41/120 jackhammer clips (4 recordings). | Per-class counts written to `val_clean_fold1.json`; documented as caveat; grouped CV added as the robust protocol. |
| Other folds share recordings | **Confirmed.** Fold 2: 15 clips, fold 4: 12, fold 7: 15, fold 8: 3, fold 9: 16; folds 3, 5, 6, 10: none. | Documented; grouped CV prevents cross-split fsID leakage. |
| `globalmean` template used all folds (including test) | **Confirmed.** Original template pooled folds 1–10. | Template now computed from training folds 2–9 only; cache stores its fold list and self-invalidates; `globalmean` features regenerated. `--template-folds` is configurable. |
| Short clips keep waveform-zero floor frames | **Confirmed.** All four original variants pad waveform to 4 s before fbank. | Added `meanfill_clean`: fbank computed on genuine audio only, then mean-filled to 1024 frames; no floor frames. |
| Class counts stated as 374–929 | **Confirmed wrong.** True range is 374–1000 (gun_shot 374, seven classes 1000). | Corrected in docs, docstrings and notebook. |
| 0.467 claimed above every real value | **Confirmed wrong.** Real normalized frames in fold 1 reach up to 0.9867 in the first 398 frames and up to ~1.48 in some clips; 154/175 sampled clips have a real frame above 0.467. | Corrected statement in docs: +0.467 is a constant bright band near the top of the real range, not above every real value. |
| `requirements.txt` lacks `torchaudio` | **Confirmed.** Root requirements omitted it; the improved folder had no requirements file. | Added `requirements.txt` in this folder including `torchaudio` (and jupyter); root requirements updated too. |
| Docs mention missing `verify_manual_pipeline.py` / `leak_check.py` | **Confirmed.** | `leak_check.py` added; references to the standalone verification script now point to the built-in `verify()` gate in `01_preprocess_improved.py` (bit-identical check runs on every preprocessing run). |
| Hardcoded `C:/Users/mouli/...` paths | **Confirmed.** | All scripts/notebook use portable folder-relative/env-var lookup (`US8K_IMPROVED_DIR`, `US8K_ORIGINAL_DIR`, `US8K_AUDIO_DIR`); `.bat` runs from `%~dp0`. |
| Public docs mention paper rejections | **Confirmed.** | Removed from README/DIAGNOSTICS; kept only technical findings and contributions. |

**Still to be measured by running experiments (not code-verifiable here):** the 6-variant grid results, grouped-CV means/stds, and hardware latency/VRAM/energy. No ablation numbers are claimed in this report until those runs complete.