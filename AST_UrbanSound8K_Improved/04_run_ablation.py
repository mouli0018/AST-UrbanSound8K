"""
04_run_ablation.py — headless padding-variant x seed ablation grid.

Runs the improved training protocol (folds 2-9, 15 epochs, moderate regularization,
leakage-free val fold 1, macro-F1 selection, class-weighted loss) across every
padding variant and seed, and writes a summary table for the paper.

Each run gets its own checkpoint / model / paper directory under --out-root so
nothing is overwritten and runs can be inspected individually.  Every arm calls
ast_lib.export_results(), which saves the best-checkpoint model (model/),
training curves, history, per-class metrics and confusion matrices (paper/) so
05_measure_latency_vram.py can load the exported model.

Variants:
  filler, meanfill, edge, globalmean, meanfill_clean  (padding fills)
  nopad  (no padding: first 398 frames + interpolated position embeddings)

Usage
-----
  # full grid (overnight): 6 variants x 2 seeds
  python 04_run_ablation.py --seeds 42 43

  # smoke test first (2 epochs, single arm, separate output root)
  python 04_run_ablation.py --variants meanfill --seeds 42 --epochs 2 --out-root ./smoke

  # defaults are memory-safe for a GPU shared with other apps (~1.4 GB free):
  # Adafactor (~15 MB optimizer state vs AdamW's ~1.4 GB) + gradient checkpointing,
  # batch 4 x accum 4 = effective batch 16.  On a >=4 GB-free GPU (e.g. Colab):
  #   --optimizer adamw --no-grad-checkpointing --batch-size 8 --grad-accum 2

  # skip arms that already finished
  python 04_run_ablation.py --variants filler meanfill --seeds 42 43 --skip-existing

Outputs (under --out-root, default ./ablation_runs)
--------------------------------------------------
  {variant}_seed{seed}/
      checkpoints/  model/  paper/        (per-run artifacts)
      result.json                          (config + metrics for this run)
  ablation_summary.csv                     (one row per run)
  ablation_summary.json                    (all rows + grid metadata)

Resumability
------------
  fit() checkpoints every epoch and resumes automatically on restart.  With
  --skip-existing, a run whose result.json already exists is skipped, so the grid
  can be interrupted and resumed safely.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast_lib


def run_one(cfg: ast_lib.TrainConfig, device: torch.device, out_root: Path) -> dict:
    """Train + evaluate one (variant, seed) arm; return its summary row."""
    run_dir = out_root / f"{cfg.variant}_seed{cfg.seed}"
    cfg.checkpoint_dir = run_dir / "checkpoints"
    cfg.model_dir = run_dir / "model"
    cfg.paper_dir = run_dir / "paper"

    train_loader, val_loader, test_loader, cw = ast_lib.build_loaders(cfg, device)
    t0 = time.time()
    model, history, best_metric, best_epoch = ast_lib.fit(
        cfg, device, train_loader, val_loader, cw)
    test_metrics = ast_lib.evaluate(model, test_loader, device)
    elapsed = time.time() - t0
    # Saves model/ (best checkpoint) + paper/ tables/figures, and gives 05 a model to load.
    ast_lib.export_results(cfg, model, history, best_metric, best_epoch,
                           test_metrics, device,
                           extra={"protocol": "single split (folds 2-9 / clean fold 1 / fold 10)"})

    row = {
        "variant": cfg.variant,
        "seed": cfg.seed,
        "epochs_run": len(history["val_macro_f1"]),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_metric, 4),
        "test_acc": round(test_metrics["acc"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "train_seconds": round(elapsed, 1),
        "per_class_f1": [round(float(f), 4) for f in test_metrics["per_class_f1"]],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "result.json", "w") as f:
        json.dump({
            "config": {k: str(v) for k, v in cfg.__dict__.items()},
            "result": row,
            "test_metrics": {k: v for k, v in test_metrics.items()
                             if k not in ("targets", "preds")},
        }, f, indent=2)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ast_lib.DEFAULT_IMPROVED_DIR)
    ap.add_argument("--out-root", type=Path, default=Path("./ablation_runs"))
    ap.add_argument("--variants", nargs="+", default=list(ast_lib.ALL_VARIANTS),
                    choices=list(ast_lib.ALL_VARIANTS) + ["original"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=15, help="override epoch budget (smoke tests)")
    ap.add_argument("--train-folds", type=int, nargs="+", default=list(range(2, 10)))
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--test-fold", type=int, default=10)
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adafactor",
                    help="Adafactor keeps optimizer state ~15 MB instead of AdamW's ~1.4 GB; "
                         "pick adamw only when the GPU has >=4 GB free")
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction,
                    default=True, help="recompute activations in backward "
                    "(~5-10x less activation memory, ~30% slower)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="effective batch = batch_size * grad_accum")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip arms whose result.json already exists")
    ap.add_argument("--dry-run", action="store_true", help="print the grid, run nothing")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" | {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    # ensure split files exist (needed for val_mode="clean")
    meta = ast_lib.load_metadata(args.data_dir)
    ast_lib.write_split_files(args.data_dir, args.train_folds, args.data_dir,
                              n_splits=5, seed=42)

    grid = [(v, s) for v in args.variants for s in args.seeds]
    print(f"\ngrid: {len(grid)} runs = {len(args.variants)} variants x {len(args.seeds)} seeds")
    for v, s in grid:
        print(f"  {v:11s} seed {s}")
    if args.dry_run:
        print("\n(dry run - nothing executed)")
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / "ablation_summary.csv"
    existing = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    rows = []
    for variant, seed in grid:
        run_dir = args.out_root / f"{variant}_seed{seed}"
        if args.skip_existing and (run_dir / "result.json").exists():
            print(f"\n=== {variant} seed {seed}: already done, skipping ===")
            continue

        print(f"\n=== {variant} seed {seed} ===")
        cfg = ast_lib.TrainConfig(
            data_dir=args.data_dir,
            variant=variant,
            train_folds=args.train_folds,
            val_fold=args.val_fold,
            test_fold=args.test_fold,
            val_mode="clean",
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            num_workers=0,
            optimizer=args.optimizer,
            grad_checkpointing=args.grad_checkpointing,
            epochs=args.epochs,
            lr=1e-5,
            weight_decay=2e-3,
            hidden_dropout=0.05,
            label_smoothing=0.05,
            mixup_alpha=0.12,
            spec_augment=True,
            clip_grad_norm=1.0,
            early_stop_patience=6,
            class_weighted=True,
            seed=seed,
        )
        row = run_one(cfg, device, args.out_root)
        rows.append(row)
        # append to summary after every run so partial results survive a crash.
        # Header only when the file is brand new -- on watchdog retries the CSV
        # already exists, and re-adding a header mid-file would corrupt it.
        pd.DataFrame([row]).to_csv(summary_path, mode="a", index=False,
                                   header=not summary_path.exists())
        print(f"  -> test acc {row['test_acc']:.4f} | macro-F1 {row['test_macro_f1']:.4f} "
              f"| best val {row['best_val_macro_f1']:.4f} @ ep {row['best_epoch']} "
              f"| {row['train_seconds']/60:.1f} min")

    # final consolidated summary
    all_rows = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) \
        if not existing.empty else pd.DataFrame(rows)
    all_rows.to_csv(summary_path, index=False)
    grid_meta = {"variants": args.variants, "seeds": args.seeds, "epochs": args.epochs,
                 "train_folds": args.train_folds, "device": str(device),
                 "n_runs": len(all_rows)}
    with open(args.out_root / "ablation_summary.json", "w") as f:
        json.dump({"grid": grid_meta, "rows": all_rows.to_dict(orient="records")}, f, indent=2)

    print(f"\n{'='*70}\nABLATION SUMMARY ({len(all_rows)} runs)")
    # pivot: mean test macro-F1 per variant
    if not all_rows.empty:
        piv = all_rows.groupby("variant")[["test_acc", "test_macro_f1", "best_val_macro_f1"]].mean()
        print(piv.round(4).to_string())
    print(f"\nSummary: {summary_path.resolve()}")
    print(f"Grid metadata: {(args.out_root / 'ablation_summary.json').resolve()}")


if __name__ == "__main__":
    main()