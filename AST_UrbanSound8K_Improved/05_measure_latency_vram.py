"""
05_measure_latency_vram.py — real inference latency / VRAM / power measurements.

The original paper draft quoted latency numbers that were never measured on this
hardware.  This script produces real ones on the actual GPU (RTX 5050 Laptop):

  - per-clip inference latency at batch size 1 (warmup + N timed iterations)
  - throughput at batch size 8
  - peak CUDA memory (torch.cuda.max_memory_allocated)
  - model size (MB) and parameter count
  - average GPU power draw (nvidia-smi polling) -> energy per clip (joules)

Timing uses torch.cuda.Event (GPU-side) for the forward passes; wall-clock is
also reported.  Power is polled from `nvidia-smi --query-gpu=power.draw` in a
background thread; if nvidia-smi is unavailable the energy fields are null and
the script still reports latency/VRAM.

Usage
-----
  python 05_measure_latency_vram.py --model-dir ./ast-urbansound8k-improved
  python 05_measure_latency_vram.py --model-dir <dir> --iters 200 --batch-sizes 1 8

Outputs
-------
  latency_report.json   (all measurements)
  printed table
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast_lib


def query_power():
    """Return current GPU power draw in watts, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=2).strip()
        return float(out.splitlines()[0])
    except (subprocess.SubprocessError, FileNotFoundError, ValueError, IndexError):
        return None


class PowerSampler:
    """Background thread polling nvidia-smi power.draw every `interval` seconds."""

    def __init__(self, interval=0.2):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            p = query_power()
            if p is not None:
                self.samples.append((time.perf_counter(), p))
            time.sleep(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        return False

    def mean_power(self, t0, t1):
        """Mean power (W) over [t0, t1]; None if no samples in the window."""
        pts = [(t, p) for t, p in self.samples if t0 <= t <= t1]
        if len(pts) < 2:
            return None
        return float(np.mean([p for _, p in pts]))


def measure(model, inputs_by_batch, device, iters, warmup):
    """Time forward passes at each batch size. Returns (results, windows).

    All forwards run under torch.no_grad(): inference VRAM and latency must
    not include backward-graph construction.  `windows[bs]` is the wall-clock
    interval of each batch-size block, used to attribute power samples.
    On CPU (no CUDA) timing falls back to wall-clock perf_counter and no CUDA
    event/synchronize calls are made.
    """
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    results = {}
    windows = {}
    for bs, inputs in inputs_by_batch.items():
        # warmup
        for _ in range(warmup):
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=use_cuda):
                model(input_values=inputs)
        if use_cuda:
            torch.cuda.synchronize()

        # timed: GPU events per iteration on CUDA, perf_counter on CPU
        latencies = []
        t_wall0 = time.perf_counter()
        for _ in range(iters):
            if use_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                     enabled=True):
                    model(input_values=inputs)
                end.record()
                torch.cuda.synchronize()
                latencies.append(start.elapsed_time(end))  # ms
            else:
                t0 = time.perf_counter()
                with torch.no_grad():
                    model(input_values=inputs)
                latencies.append((time.perf_counter() - t0) * 1000)  # ms
        t_wall1 = time.perf_counter()
        windows[bs] = (t_wall0, t_wall1)
        wall_per_iter = (t_wall1 - t_wall0) / iters * 1000  # ms

        lat = np.array(latencies)
        results[f"batch_{bs}"] = {
            "gpu_ms_mean": round(float(lat.mean()), 3) if use_cuda else None,
            "gpu_ms_std": round(float(lat.std()), 3) if use_cuda else None,
            "gpu_ms_p50": round(float(np.percentile(lat, 50)), 3) if use_cuda else None,
            "gpu_ms_p95": round(float(np.percentile(lat, 95)), 3) if use_cuda else None,
            "device_ms_mean": round(float(lat.mean()), 3),
            "device_ms_std": round(float(lat.std()), 3),
            "device_ms_p50": round(float(np.percentile(lat, 50)), 3),
            "device_ms_p95": round(float(np.percentile(lat, 95)), 3),
            "wall_ms_mean": round(wall_per_iter, 3),
            "throughput_clips_per_s": round(bs / (float(lat.mean()) / 1000), 1),
            "iters": iters,
        }
    return results, windows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path,
                    default=Path("./ast-urbansound8k-improved"))
    ap.add_argument("--data-dir", type=Path, default=ast_lib.DEFAULT_IMPROVED_DIR)
    ap.add_argument("--variant", default=None,
                    help="feature variant to pull realistic test inputs from "
                         "(default: inferred from <variant>_seed<k>/model, else meanfill)")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--out", type=Path, default=Path("./latency_report.json"))
    args = ap.parse_args()

    if not args.model_dir.is_dir():
        ap.error(f"model dir not found: {args.model_dir.resolve()}")

    if args.variant is None:
        run_name = args.model_dir.parent.name if args.model_dir.name == "model" else args.model_dir.name
        args.variant = run_name.rsplit("_seed", 1)[0] if "_seed" in run_name else "meanfill"
        if args.variant not in ast_lib.ALL_VARIANTS and args.variant != "original":
            args.variant = "meanfill"
        print(f"feature variant inferred from model dir: {args.variant}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" | {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))
    if device.type != "cuda":
        print("WARNING: no CUDA — VRAM/power measurements will be unavailable.")

    # load the fine-tuned model
    model = ast_lib.ASTForAudioClassification.from_pretrained(str(args.model_dir))
    model.to(device)
    model.eval()

    # realistic inputs from the test fold; crop to the model's input length
    # (e.g. 398 frames for the no-padding "nopad" model, 1024 otherwise)
    input_frames = int(getattr(model.config, "max_length", 1024))
    feature_variant = "filler" if args.variant in ("nopad", "short") else args.variant
    test_ds = ast_lib.SavedFoldDataset(
        ast_lib.resolve_feature_file(args.data_dir, feature_variant, 10), 10)
    inputs_by_batch = {}
    for bs in args.batch_sizes:
        idx = np.arange(min(bs, len(test_ds)))
        feats = test_ds.features[torch.from_numpy(idx)]
        if input_frames < feats.shape[1]:
            feats = feats[:, :input_frames]
        inputs_by_batch[bs] = feats.to(device)

    # model size + params
    total_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(f.stat().st_size for f in args.model_dir.iterdir() if f.is_file()) / 1e6

    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    # VRAM baseline (model loaded)
    baseline_vram_mb = None
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        baseline_vram_mb = torch.cuda.memory_allocated() / 1e6

    # ---- benchmark with power sampling (CUDA only) ----
    if use_cuda:
        with PowerSampler() as sampler:
            timing, windows = measure(model, inputs_by_batch, device, args.iters, args.warmup)
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6
        # energy per clip: mean power over the batch-1 window x time per clip.
        # E[J] = P[W] x t[s]; t[s] = gpu_ms_mean / 1000.
        w1 = windows.get(1) or next(iter(windows.values()), None)
        mean_power = sampler.mean_power(*w1) if w1 else None
        b1 = timing.get("batch_1", {})
        energy_per_clip_j = None
        if mean_power is not None and b1.get("gpu_ms_mean"):
            energy_per_clip_j = mean_power * b1["gpu_ms_mean"] / 1000  # J
    else:
        timing, windows = measure(model, inputs_by_batch, device, args.iters, args.warmup)
        peak_vram_mb = None
        mean_power = None
        energy_per_clip_j = None

    report = {
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "device": str(device),
        "model_dir": str(args.model_dir),
        "model_size_MB": round(size_mb, 1),
        "total_parameters": total_params,
        "input_frames": input_frames,
        "batch_sizes": args.batch_sizes,
        "iters": args.iters,
        "warmup": args.warmup,
        "baseline_vram_MB": round(baseline_vram_mb, 1) if use_cuda else None,
        "peak_vram_MB": round(peak_vram_mb, 1) if use_cuda else None,
        "mean_power_W": round(mean_power, 1) if mean_power is not None else None,
        "energy_per_clip_mJ": round(energy_per_clip_j * 1000, 3) if energy_per_clip_j is not None else None,
        "timing": timing,
        "feature_variant": args.variant,
        "power_note": ("nvidia-smi power.draw is total GPU power including any "
                       "co-running processes; treat energy-per-clip as an upper bound."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*70}\nLATENCY / VRAM / POWER REPORT")
    print(f"GPU            : {report['gpu']}")
    print(f"model size     : {report['model_size_MB']} MB | {total_params:,} params")
    print(f"baseline VRAM  : {report['baseline_vram_MB']} MB (weights loaded)")
    print(f"peak VRAM      : {report['peak_vram_MB']} MB (during inference)")
    print(f"mean power     : {report['mean_power_W']} W")
    print(f"energy / clip  : {report['energy_per_clip_mJ']} mJ")
    ms_label = "gpu ms (mean)" if use_cuda else "cpu ms (mean)"
    print(f"\n{'batch':>6} | {ms_label:>13} | {'p50':>7} | {'p95':>7} | {'clips/s':>8}")
    for bs in args.batch_sizes:
        t = timing[f"batch_{bs}"]
        print(f"{bs:>6} | {t['device_ms_mean']:>13.3f} | {t['device_ms_p50']:>7.3f} | "
              f"{t['device_ms_p95']:>7.3f} | {t['throughput_clips_per_s']:>8.1f}")
    print(f"\nReport: {args.out.resolve()}")


if __name__ == "__main__":
    main()