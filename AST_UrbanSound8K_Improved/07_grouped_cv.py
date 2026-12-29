"""
07_grouped_cv.py - source-recording-grouped cross-validation for the improved
AST UrbanSound8K pipeline.

Why this exists
---------------
The single-split protocol (train folds 2-9, fsID-clean fold 1 for selection,
fold 10 for test) is not sufficient on its own: UrbanSound8K's official folds
share source recordings across folds, and the clean fold-1 validation set is
class-skewed (only 41/120 jackhammer clips remain after dropping leaked ones).
This script runs grouped K-fold CV over the training+validation folds (folds
1-9, grouped by fsID, test fold 10 excluded from CV and kept as a held-out test
set).  Every fold's training set is fsID-disjoint from its validation set.

Splits come from `grouped_cv_splits.json` written by `02_split_files.py` /
`ast_lib.write_split_files` (GroupKFold by fsID over folds 1-9).

Usage
-----
  python 07_grouped_cv.py --variants meanfill --splits 0 1 2 3 4
  python 07_grouped_cv.py --variants filler meanfill --optimizer adamw \
      --no-grad-checkpointing --batch-size 8 --grad-accum 2 --skip-existing

Outputs
-------
  <out-root>/<variant>_cv<k>/
      checkpoints/ model/ paper/ result.json
  <out-root>/grouped_cv_summary.json
  <out-root>/grouped_cv_summary.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast_lib


def run_split(cfg: ast_lib.TrainConfig, device: torch.device,
              split: dict, split_index: int, seed: int) -> dict:
    train_loader, val_loader, test_loader, cw = ast_lib.build_loaders(
        cfg, device, split=split)
    t0 = time.time()
    model, history, best_metric, best_epoch = ast_lib.fit(
        cfg, device, train_loader, val_loader, cw)
    val_metrics = ast_lib.evaluate(model, val_loader, device)
    test_metrics = ast_lib.evaluate(model, test_loader, device)
    elapsed = time.time() - t0
    ast_lib.export_results(
        cfg, model, history, best_metric, best_epoch, test_metrics, device,
        extra={"protocol": "fsID-grouped CV", "cv_split": split_index + 1,
               "cv_train_size": len(train_loader.dataset),
               "cv_val_size": len(val_loader.dataset),
               "cv_val_accuracy": round(val_metrics["acc"], 4),
               "cv_val_macro_f1": round(val_metrics["macro_f1"], 4)})
    row = {
        "variant": cfg.variant,
        "seed": seed,
        "split": split_index + 1,
        "epochs_run": len(history["val_macro_f1"]),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_metric, 4),
        "cv_val_acc": round(val_metrics["acc"], 4),
        "cv_val_macro_f1": round(val_metrics["macro_f1"], 4),
        "test_acc": round(test_metrics["acc"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "train_seconds": round(elapsed, 1),
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "per_class_f1": [round(float(f), 4) for f in test_metrics["per_class_f1"]],
    }
    with open(cfg.paper_dir.parent / "result.json", "w", encoding="utf-8") as f:
        json.dump({"config": {k: str(v) for k, v in cfg.__dict__.items()},
                   "result": row,
                   "test_metrics": {k: v for k, v in test_metrics.items()
                                    if k not in ("targets", "preds")}}, f, indent=2)
    return row


def _ms(vals: list[float]) -> dict:
    vals = [float(v) for v in vals]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": round(statistics.fmean(vals), 4),
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "n": len(vals)}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ast_lib.DEFAULT_IMPROVED_DIR)
    ap.add_argument("--variants", nargs="+", default=["meanfill"],
                    choices=list(ast_lib.ALL_VARIANTS) + ["original"])
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="1-based split numbers are written to outputs; these are 0-based indices")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--out-root", type=Path, default=Path("./grouped_cv_runs"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adafactor")
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" | {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    # Ensure split file exists; passes 2-9 as train_folds so val_clean_fold1.json is unchanged.
    ast_lib.write_split_files(args.data_dir, list(range(2, 10)), args.data_dir,
                              n_splits=args.n_splits, seed=args.seed)
    split_file = args.data_dir / "grouped_cv_splits.json"
    splits = json.load(open(split_file, encoding="utf-8"))["splits"]
    bad = [i for i in args.splits if i < 0 or i >= len(splits)]
    if bad:
        ap.error(f"split indices out of range 0..{len(splits)-1}: {bad}")

    grid = [(v, i) for v in args.variants for i in args.splits]
    print(f"grid: {len(grid)} runs = {len(args.variants)} variant(s) x {len(args.splits)} split(s)")
    if args.dry_run:
        for v, i in grid:
            print(f"  {v:15s} split {i+1}: train {len(splits[i]['train_files'])}, "
                  f"val {len(splits[i]['val_files'])}")
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for variant, split_index in grid:
        run_dir = args.out_root / f"{variant}_cv{split_index + 1}"
        result_path = run_dir / "result.json"
        if args.skip_existing and result_path.exists():
            print(f"\n=== {variant} split {split_index + 1}: already done, skipping ===")
            all_rows.append(json.loads(result_path.read_text(encoding="utf-8"))["result"])
            continue
        print(f"\n=== {variant} split {split_index + 1} ===")
        cfg = ast_lib.TrainConfig(
            data_dir=args.data_dir,
            variant=variant,
            train_folds=list(range(1, 10)),
            val_fold=1,
            test_fold=10,
            val_mode="grouped",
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
            seed=args.seed,
            checkpoint_dir=run_dir / "checkpoints",
            model_dir=run_dir / "model",
            paper_dir=run_dir / "paper",
        )
        row = run_split(cfg, device, splits[split_index], split_index, args.seed)
        all_rows.append(row)
        print(f"  -> cv val macro-F1 {row['cv_val_macro_f1']:.4f} | test acc "
              f"{row['test_acc']:.4f} | test macro-F1 {row['test_macro_f1']:.4f} "
              f"| {row['train_seconds']/60:.1f} min")

    df = pd.DataFrame(all_rows)
    summary = {"protocol": "fsID-grouped CV over folds 1-9; fold 10 held-out test",
               "n_splits": len(splits), "variants": {}}
    for v in args.variants:
        sub = df[df["variant"] == v]
        summary["variants"][v] = {
            "cv_val_macro_f1": _ms(sub["cv_val_macro_f1"].tolist()),
            "cv_val_acc": _ms(sub["cv_val_acc"].tolist()),
            "test_macro_f1": _ms(sub["test_macro_f1"].tolist()),
            "test_acc": _ms(sub["test_acc"].tolist()),
            "n_runs": int(len(sub)),
            "full_cv_complete": bool(len(sub) == len(splits)),
        }
    (args.out_root / "grouped_cv_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["# Grouped CV summary (fsID-grouped, folds 1-9; fold 10 held-out test)", "",
             "| Variant | Splits | CV val macro-F1 | Test acc | Test macro-F1 |",
             "|---|---|---|---|---|"]
    for v, s in summary["variants"].items():
        def fmt(k):
            m, sd = s[k]["mean"], s[k]["std"]
            return "-" if m is None else f"{m:.4f} ± {sd:.4f}"
        lines.append(f"| {v} | {s['n_runs']}/{len(splits)} | {fmt('cv_val_macro_f1')} | "
                     f"{fmt('test_acc')} | {fmt('test_macro_f1')} |")
    (args.out_root / "grouped_cv_summary.md").write_text("\n".join(lines) + "\n",
                                                         encoding="utf-8")
    print(f"\nSummary: {(args.out_root / 'grouped_cv_summary.md').resolve()}")


if __name__ == "__main__":
    main()
