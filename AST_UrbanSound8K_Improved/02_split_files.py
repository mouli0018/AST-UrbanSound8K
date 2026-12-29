"""
02_split_files.py — build the leakage-free validation fold and grouped CV splits.

Why this exists
---------------
leak_check.py found that fold 1 (the conventional validation fold) contains 91
clips (10.4% of 873) whose source recording (fsID) also appears in training folds
2-9.  Those 91 clips come from only 4 fsIDs — 79 are jackhammer clips from one
recording — so after dropping them the clean validation set keeps only 41/120
jackhammer clips.  Other folds also share recordings with each other (folds 2, 4,
7, 8, 9); fold 10 is clean against folds 1-9.  Evaluating on contaminated fold 1
inflates the validation signal, and the skewed clean subset makes per-class
macro-F1 selection noisy.  For a robust estimate use the grouped CV splits below
(see 07_grouped_cv.py), not the single clean fold alone.

This script writes two files into the data directory (default: the improved
preprocessing dir, falling back to the original dir):

  val_clean_fold1.json   -> {"keep_files": [...], "dropped_files": [...],
                             "n_dropped": k, "train_folds": [...],
                             "val_class_counts": {...}}
      Fold-1 clips whose fsID does NOT occur in the training folds.
      Used by ast_lib.build_loaders(val_mode="clean") as the early-stopping /
      best-model-selection fold.  Macro-F1 on this fold is the selection metric;
      val_class_counts surfaces the jackhammer skew.

  grouped_cv_splits.json -> {"splits": [...], "folds": [1..9], "n_splits": 5, "seed": s}
      Source-recording-grouped 5-fold CV over folds 1-9 (test fold 10 excluded),
      for the robustness experiment / grouped CV training (07_grouped_cv.py).

Usage
-----
  python 02_split_files.py                       # writes to the improved dir
  python 02_split_files.py --data-dir <dir>      # any dir containing metadata.csv
  python 02_split_files.py --train-folds 2 3 4 5 6 7 8 9
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast_lib


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ast_lib.DEFAULT_IMPROVED_DIR,
                    help="directory containing metadata.csv (and the feature files)")
    ap.add_argument("--train-folds", type=int, nargs="+", default=list(range(2, 10)),
                    help="folds used for training (default 2-9)")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta = ast_lib.load_metadata(args.data_dir)
    print(f"metadata: {len(meta)} clips | folds {sorted(meta['fold'].unique())}")

    # sanity: train folds + val fold must exist in metadata
    missing = set(args.train_folds) | {args.val_fold}
    missing -= set(meta["fold"].unique().tolist())
    if missing:
        raise SystemExit(f"metadata is missing folds: {sorted(missing)}")

    out_dir = args.data_dir
    ast_lib.write_split_files(out_dir, args.train_folds, out_dir,
                              n_splits=args.n_splits, seed=args.seed)
    print(f"\nDone. Split files written to {out_dir}")


if __name__ == "__main__":
    main()