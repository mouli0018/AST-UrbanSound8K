"""
06_aggregate_results.py - turn the ablation grid's per-arm result.json files
into the paper's comparison tables.

Reads <out-root>/{variant}_seed{seed}/result.json for every arm that finished
and writes, next to the out-root:

  ablation_table.csv   one row per arm (raw table)
  ablation_table.md    mean +- std per variant, delta vs the zero-padding
                       baseline (filler), and per-class F1
  ablation_table.json  structured version (per-arm rows + aggregates)

The source of truth is the per-arm result.json, not ablation_summary.csv,
so this works even while the grid is still in progress: finished arms are
aggregated and missing ones are listed at the end.

Usage
-----
  python 06_aggregate_results.py --out-root ablation_runs
  python 06_aggregate_results.py --out-root ablation_runs \
      --variants filler meanfill edge globalmean --seeds 42 43
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast_lib

METRIC_COLS = ["test_acc", "test_macro_f1", "best_val_macro_f1"]


def load_arms(out_root: Path) -> tuple[list[dict], list[str]]:
    """Return (arm rows, warnings). Malformed/partial result.json are skipped."""
    rows, warnings = [], []
    for rj in sorted(out_root.glob("*/result.json")):
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            warnings.append(f"{rj.name}: unreadable ({e}) - skipped")
            continue
        row = dict(data.get("result", {}))
        row.setdefault("variant", rj.parent.name.split("_seed")[0])
        row.setdefault("seed", int(rj.parent.name.rsplit("_seed", 1)[-1])
                       if "_seed" in rj.parent.name else None)
        row["train_hours"] = round(row.get("train_seconds", 0) / 3600, 2)
        rows.append(row)
    return rows, warnings


def mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    m = statistics.fmean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 4), round(s, 4)


def fmt(ms: tuple[float, float]) -> str:
    m, s = ms
    if m != m:  # NaN
        return "-"
    return f"{m:.4f} ± {s:.4f}" if s else f"{m:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=Path("./ablation_runs"))
    ap.add_argument("--variants", nargs="+",
                    default=["filler", "meanfill", "edge", "globalmean"],
                    help="expected grid axes (for the completeness check)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--baseline", default="filler",
                    help="variant the deltas are computed against")
    args = ap.parse_args()

    rows, warnings = load_arms(args.out_root)
    if not rows:
        print(f"no result.json found under {args.out_root.resolve()} - nothing to aggregate")
        return

    df = pd.DataFrame(rows)
    # one row per arm, CSV-friendly
    arm_cols = ["variant", "seed", "epochs_run", "best_epoch",
                "best_val_macro_f1", "test_acc", "test_macro_f1",
                "train_seconds", "train_hours"]
    df[arm_cols].to_csv(args.out_root / "ablation_table.csv", index=False)

    # ---- per-variant aggregates over seeds ----
    variants = list(dict.fromkeys(df["variant"]))  # discovery order, then expected
    for v in args.variants:
        if v not in variants:
            variants.append(v)

    agg = {}
    for v in variants:
        sub = df[df["variant"] == v]
        entry = {"n_seeds": int(len(sub))}
        for col in METRIC_COLS:
            m, s = mean_std(sub[col].dropna().tolist())
            entry[col] = {"mean": m, "std": s}
        entry["epochs_mean"] = round(float(sub["epochs_run"].mean()), 1)
        entry["train_hours_mean"] = round(float(sub["train_hours"].mean()), 2)
        # per-class F1 averaged over seeds
        pcf = sub["per_class_f1"].dropna().tolist()
        if pcf and isinstance(pcf[0], list):
            stacked = pd.DataFrame(pcf, columns=ast_lib.CLASS_NAMES)
            entry["per_class_f1_mean"] = {
                c: round(float(stacked[c].mean()), 4) for c in ast_lib.CLASS_NAMES}
        agg[v] = entry

    # ---- deltas vs baseline ----
    base = agg.get(args.baseline, {})
    deltas = {}
    for v in variants:
        if v == args.baseline or v not in agg:
            continue
        deltas[v] = {}
        for col in METRIC_COLS:
            b = base.get(col, {}).get("mean")
            cur = agg[v].get(col, {}).get("mean")
            if b is not None and cur is not None and b == b and cur == cur:
                deltas[v][col] = round(cur - b, 4)

    # ---- markdown table ----
    md = ["# Padding-variant ablation - UrbanSound8K (leakage-controlled protocol)", ""]
    md.append(f"Arms aggregated: {len(df)} | variants: {', '.join(variants)} | "
              f"baseline: `{args.baseline}` (zero-padding, the original AST input).")
    md.append("")
    md.append("## Main results (mean over seeds)")
    md.append("")
    md.append("| Variant | Test acc | Test macro-F1 | Best val macro-F1 | Epochs | Train (h) |")
    md.append("|---|---|---|---|---|---|")
    for v in variants:
        e = agg.get(v)
        if e is None:
            md.append(f"| {v} | - | - | - | - | - |")
            continue
        md.append(f"| {v} | {fmt((e['test_acc']['mean'], e['test_acc']['std']))} "
                  f"| {fmt((e['test_macro_f1']['mean'], e['test_macro_f1']['std']))} "
                  f"| {fmt((e['best_val_macro_f1']['mean'], e['best_val_macro_f1']['std']))} "
                  f"| {e['epochs_mean']} | {e['train_hours_mean']} |")
    md.append("")
    md.append(f"## Delta vs `{args.baseline}` (mean test macro-F1 / acc)")
    md.append("")
    md.append("| Variant | Δ test macro-F1 | Δ test acc | Δ best val macro-F1 |")
    md.append("|---|---|---|---|")
    for v in variants:
        if v == args.baseline:
            continue
        d = deltas.get(v, {})
        md.append(f"| {v} | {d.get('test_macro_f1', '-')} | {d.get('test_acc', '-')} "
                  f"| {d.get('best_val_macro_f1', '-')} |")
    md.append("")
    md.append("## Per-class F1 (mean over seeds)")
    md.append("")
    header = "| Class | " + " | ".join(variants) + " |"
    md.append(header)
    md.append("|---" * (len(variants) + 1) + "|")
    for c in ast_lib.CLASS_NAMES:
        cells = []
        for v in variants:
            e = agg.get(v, {})
            val = e.get("per_class_f1_mean", {}).get(c)
            cells.append(f"{val:.4f}" if val is not None else "-")
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md.append("")

    # ---- completeness check ----
    expected = {f"{v}_seed{s}" for v in args.variants for s in args.seeds}
    found = {f"{r.get('variant')}_seed{r.get('seed')}" for r in rows}
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    md.append("## Grid status")
    md.append("")
    md.append(f"- Found {len(found)}/{len(expected)} expected arms."
              + (f" Missing: {', '.join(missing)}" if missing else " Grid complete."))
    if extra:
        md.append(f"- Extra arms not in the expected grid: {', '.join(extra)}")
    for w in warnings:
        md.append(f"- Warning: {w}")
    md.append("")

    # ---- write outputs ----
    (args.out_root / "ablation_table.md").write_text("\n".join(md), encoding="utf-8")
    payload = {"generated_from": str(args.out_root.resolve()),
               "arms": rows, "aggregates": agg, "deltas_vs_baseline": deltas,
               "missing_arms": missing, "warnings": warnings,
               "class_names": ast_lib.CLASS_NAMES}
    with open(args.out_root / "ablation_table.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    # ---- console summary ----
    print(f"aggregated {len(df)} arm(s) from {args.out_root.resolve()}")
    print(f"tables: {(args.out_root / 'ablation_table.md').resolve()}")
    print(f"        {(args.out_root / 'ablation_table.csv').resolve()}")
    print(f"        {(args.out_root / 'ablation_table.json').resolve()}")
    if missing:
        print(f"\nWARNING: {len(missing)} expected arm(s) missing: {', '.join(missing)}")
    else:
        print("\nGrid complete - all expected arms present.")
    print(f"\nPer-variant mean test macro-F1 (baseline: {args.baseline}):")
    for v in variants:
        e = agg.get(v)
        if e:
            print(f"  {v:11s} {e['test_macro_f1']['mean']:.4f} "
                  f"(+-{e['test_macro_f1']['std']:.4f}, n={e['n_seeds']})")


if __name__ == "__main__":
    main()