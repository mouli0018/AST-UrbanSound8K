"""
leak_check.py - report source-recording (fsID) leakage and class skew in
UrbanSound8K's official folds.

UrbanSound8K clips are slices cut from longer field recordings; the `fsID`
column identifies the source recording. A clip in one fold can share its fsID
with clips in another fold. If the two folds end up on opposite sides of a
train/validation/test split, the same recording leaks across the split.

Usage
-----
  python leak_check.py
  python leak_check.py --data-dir <dir containing metadata.csv> --json leak_report.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent


def _default_data_dir() -> Path:
    value = os.environ.get("US8K_IMPROVED_DIR")
    if value:
        return Path(value).expanduser()
    for base in (_HERE, _HERE.parent, Path.cwd()):
        for name in ("UrbanSound8K_Preprocessed_Improved", "UrbanSound8K_Preprocessed"):
            cand = base / name
            if cand.exists():
                return cand
    return Path.cwd() / "UrbanSound8K_Preprocessed_Improved"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=_default_data_dir(),
                    help="directory containing metadata.csv")
    ap.add_argument("--json", type=Path, default=None, help="optional JSON report path")
    args = ap.parse_args()

    meta_path = args.data_dir / "metadata.csv"
    if not meta_path.exists():
        raise SystemExit(f"metadata.csv not found under {args.data_dir}")
    meta = pd.read_csv(meta_path)
    meta["fold"] = meta["fold"].astype(int)

    report = {"metadata": str(meta_path), "n_clips": int(len(meta)),
              "class_totals": meta["class"].value_counts().sort_index().to_dict(),
              "folds": {}}

    print(f"metadata: {meta_path} | clips: {len(meta)} | folds: "
          f"{sorted(meta['fold'].unique().tolist())}")
    counts = meta["class"].value_counts()
    print(f"class counts: min {counts.min()} ({counts.idxmin()}), "
          f"max {counts.max()} ({counts.idxmax()})")

    print("\nCross-fold fsID overlap (a clip is 'leaked' if its fsID appears in another fold):")
    for fold in sorted(meta["fold"].unique()):
        cur = meta[meta["fold"] == fold]
        other_ids = set(meta.loc[meta["fold"] != fold, "fsID"])
        leaked = cur[cur["fsID"].isin(other_ids)]
        entry = {
            "clips": int(len(cur)),
            "leaked_clips": int(len(leaked)),
            "leaked_pct": round(100 * len(leaked) / max(len(cur), 1), 1),
            "unique_leaked_fsids": int(leaked["fsID"].nunique()),
            "leaked_by_class": leaked["class"].value_counts().to_dict(),
            "clean_by_class": cur[~cur["fsID"].isin(other_ids)]["class"].value_counts().to_dict(),
        }
        report["folds"][int(fold)] = entry
        print(f"  fold {fold:2d}: {entry['leaked_clips']:3d}/{entry['clips']} clips "
              f"({entry['leaked_pct']:.1f}%) from {entry['unique_leaked_fsids']} fsIDs"
              + (f" | {entry['leaked_by_class']}" if entry["leaked_by_class"] else ""))

    # fold 1 official validation after removing leaked clips (training folds 2-9)
    train_ids = set(meta.loc[meta["fold"].between(2, 9), "fsID"])
    fold1 = meta[meta["fold"] == 1]
    leaked1 = fold1[fold1["fsID"].isin(train_ids)]
    clean1 = fold1[~fold1["fsID"].isin(train_ids)]
    report["fold1_vs_train_2_9"] = {
        "leaked_clips": int(len(leaked1)), "clean_clips": int(len(clean1)),
        "leaked_unique_fsids": int(leaked1["fsID"].nunique()),
        "leaked_by_class": leaked1["class"].value_counts().to_dict(),
        "clean_by_class": clean1["class"].value_counts().sort_index().to_dict(),
    }
    print(f"\nFold 1 vs training folds 2-9: {len(leaked1)}/{len(fold1)} clips leaked "
          f"({100*len(leaked1)/len(fold1):.1f}%) from {leaked1['fsID'].nunique()} fsIDs; "
          f"clean validation set = {len(clean1)} clips")
    print(f"  clean fold-1 class counts: {report['fold1_vs_train_2_9']['clean_by_class']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport: {args.json.resolve()}")


if __name__ == "__main__":
    main()
