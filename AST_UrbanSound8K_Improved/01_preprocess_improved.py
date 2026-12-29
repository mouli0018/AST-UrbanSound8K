"""
01_preprocess_improved.py — regenerate UrbanSound8K AST features with
content-aware padding variants.

Why this exists
---------------
The original pipeline (Dataset_prerocessing.ipynb, run on Colab) feeds every
UrbanSound8K clip to the AST as a (1024, 128) log-mel spectrogram, but real
audio only fills the first ~398 frames (4 s at a 10 ms hop).  The remaining
626 frames — 61% of every input — are zero-filled in *raw fbank space* and then
normalized to +0.467, a "bright silence" band brighter than typical real audio.
The pretrained AST (MIT/ast-finetuned-audioset-10-10-0.4593) saw ~10 s real
clips on AudioSet, so this artificial band is a train/pretrain distribution
shift.  See DIAGNOSTICS_REPORT.md.

Faithfulness (verified in verify_manual_pipeline.py)
----------------------------------------------------
This script reproduces the *exact* AST mel pipeline:
    soundfile float32 -> mono mean -> librosa resample 16 kHz
    -> truncate / zero-pad waveform to 4 s (64000 samples)
    -> torchaudio.compliance.kaldi.fbank (hanning, 128 mel, 16 kHz, float wav)
    -> [pad 398 -> 1024 frames]   <-- ONLY this step differs per variant
    -> normalize (x - (-4.2677393)) / (4.5689974 * 2)
A manual ta_kaldi.fbank call is bit-identical (diff 0.0) to the extractor's
internal call, and the stored Colab .pt files match to ~8.5e-5 (float noise).

Padding variants (fill applied to the 626 pad frames, in raw fbank space)
-------------------------------------------------------------------------
  filler     : 0.0                      baseline; reproduces the original files
                                       (normalized pad band = +0.467)
  meanfill   : per-sample mean of the clip's *audio* frames
                                       (primary improved variant; spectrally
                                        neutral band matching clip content)
  edge       : replicate the last audio frame
                                       (temporal-continuity alternative)
  globalmean : dataset-wide mean log-mel frame (fixed "silent" template)

"Audio frames" = the first n_audio = min(n_frames, ceil(L/160) frames, where L
is the resampled clip length in samples.  Frames beyond n_audio are waveform
zero-padding artifacts (log-mel floor, normalized -1.277) and are excluded from
the fill statistic so the fill reflects genuine audio content.  The floor frames
themselves are left untouched (we only change the feature-level pad, per the
controlled-experiment scope).

Outputs (same schema as the originals, loadable by ast_lib.SavedFoldDataset)
-----------------------------------------------------------------------------
  UrbanSound8K_Preprocessed_Improved/
      fold{k}_{variant}_processed.pt   for k in 1..10, variant in the 4 above
      metadata.csv                     (copy, so ast_lib can read splits from here)
      globalmean_template.npy          (cached dataset-mean log-mel frame)
      preprocessing_manifest.json      (per-variant pad-band statistics)

Usage
-----
  python 01_preprocess_improved.py                 # all folds, all variants
  python 01_preprocess_improved.py --folds 1 2 --variants meanfill filler
  python 01_preprocess_improved.py --force         # overwrite existing files
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import librosa
import torchaudio.compliance.kaldi as ta_kaldi

# ---- constants, verified against preprocessor_config.json -------------------
SR = 16000
MEAN = -4.2677393
STD = 4.5689974
NUM_MEL = 128
MAX_LEN = 1024
TARGET_DURATION = 4
HOP = 160                       # Kaldi fbank hop at 16 kHz (10 ms)
NORM_ZERO_FILL = (0.0 - MEAN) / (STD * 2)   # = 0.4670 (the artifact value)

DEFAULT_ORIGINAL_DIR = Path("C:/Users/mouli/Downloads/UrbanSound8K_Preprocessed")
DEFAULT_AUDIO_DIR = Path("C:/Users/mouli/Downloads/datasets/UrbanSound8K/audio")
DEFAULT_IMPROVED_DIR = Path("C:/Users/mouli/Downloads/UrbanSound8K_Preprocessed_Improved")

VARIANTS = ["filler", "meanfill", "edge", "globalmean"]


# --------------------------------------------------------------------------- #
#  Pipeline pieces (mirror the original notebook + the extractor exactly)
# --------------------------------------------------------------------------- #

def preprocess_audio(path: Path):
    """Return (waveform padded/truncated to 4 s, original resampled length L)."""
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    L = len(wav)                                   # genuine audio samples
    target = SR * TARGET_DURATION
    if L > target:
        wav = wav[:target]
    elif L < target:
        wav = np.pad(wav, (0, target - L))
    return wav, L


def manual_fbank(wav: np.ndarray) -> torch.Tensor:
    """Raw (unnormalized, un-padded) Kaldi fbank — bit-identical to the
    torchaudio branch of ASTFeatureExtractor._extract_fbank_features."""
    t = torch.from_numpy(wav).unsqueeze(0)
    return ta_kaldi.fbank(t, sample_frequency=SR,
                          window_type="hanning", num_mel_bins=NUM_MEL)


def n_audio_frames(n_frames: int, L: int) -> int:
    """Frames whose 25 ms window starts inside the genuine-audio region."""
    return min(n_frames, max(1, math.ceil(L / HOP)))


def normalize(fbank: torch.Tensor) -> torch.Tensor:
    return (fbank - MEAN) / (STD * 2)


def decode_clip(path: Path):
    """Decode + fbank a clip once. Returns (raw_fbank (nf,128), n_audio)."""
    wav, L = preprocess_audio(path)
    raw = manual_fbank(wav)
    na = n_audio_frames(raw.shape[0], L)
    return raw, na


# --------------------------------------------------------------------------- #
#  Variant fill (operates on the already-decoded raw fbank)
# --------------------------------------------------------------------------- #

def build_variant(raw: torch.Tensor, na: int, variant: str,
                  global_template: torch.Tensor | None):
    """Return (features (1024,128) normalized, fill_value (128,), n_audio)."""
    n_frames = raw.shape[0]
    pad = MAX_LEN - n_frames

    if variant == "filler":
        fill = torch.zeros(NUM_MEL, dtype=raw.dtype)
    elif variant == "meanfill":
        fill = raw[:na].mean(dim=0)                # per-sample audio mean
    elif variant == "edge":
        fill = raw[na - 1].clone()                 # last audio frame
    elif variant == "globalmean":
        assert global_template is not None, "globalmean needs the template"
        fill = global_template.to(raw.dtype).clone()
    else:
        raise ValueError(f"unknown variant {variant}")

    if pad > 0:
        pad_block = fill.unsqueeze(0).repeat(pad, 1)          # (pad, 128)
        feat = torch.cat([raw, pad_block], dim=0)
    elif pad < 0:
        feat = raw[:MAX_LEN]
    else:
        feat = raw

    assert feat.shape == (MAX_LEN, NUM_MEL), feat.shape
    return normalize(feat), fill, na


def compute_global_template(metadata: pd.DataFrame, audio_dir: Path,
                            cache: Path) -> torch.Tensor:
    """Dataset-wide mean log-mel over all genuine-audio frames (cached)."""
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=True)
    total = torch.zeros(NUM_MEL, dtype=torch.float64)
    count = 0
    t0 = time.time()
    for fold in sorted(metadata["fold"].unique()):
        rows = metadata[metadata["fold"] == fold]
        for name in rows["slice_file_name"]:
            raw, na = decode_clip(audio_dir / f"fold{int(fold)}" / name)
            total += raw[:na].double().sum(dim=0)
            count += na
    template = (total / count).float()
    torch.save(template, cache)
    print(f"  globalmean template computed in {time.time()-t0:.1f}s "
          f"(pooled over {count} audio frames) -> {cache.name}")
    return template


# --------------------------------------------------------------------------- #
#  Verification gate
# --------------------------------------------------------------------------- #

def verify(original_dir: Path, metadata: pd.DataFrame, audio_dir: Path):
    """Assert the 'filler' variant reproduces the stored original files."""
    stored = torch.load(original_dir / "fold1_processed.pt",
                        map_location="cpu", weights_only=False)
    fold1 = metadata[metadata["fold"] == 1].reset_index(drop=True)
    assert len(fold1) == len(stored["filenames"])
    import random
    random.seed(0)
    idx = sorted(random.sample(range(len(fold1)), 5)) + [0, len(fold1) - 1]
    print("verification gate (filler vs stored original):")
    worst = 0.0
    for i in idx:
        row = fold1.loc[i]
        raw, na = decode_clip(audio_dir / "fold1" / row["slice_file_name"])
        feat, _, _ = build_variant(raw, na, "filler", None)
        d = (feat - stored["features"][i]).abs().max().item()
        worst = max(worst, d)
        print(f"  {row['slice_file_name'][:24]:24s} n_audio={na:4d} "
              f"max|filler-stored|={d:.2e}")
    if worst > 1e-3:
        print("  *** FAIL: filler does not reproduce the originals — aborting ***")
        sys.exit(1)
    print(f"  PASS (worst diff {worst:.2e} < 1e-3; float noise only)")
    print(f"  normalized zero-fill = {NORM_ZERO_FILL:.4f} "
          "(the 'bright silence' artifact)\n")


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original-dir", type=Path, default=DEFAULT_ORIGINAL_DIR)
    ap.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_IMPROVED_DIR)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--variants", nargs="+", default=VARIANTS,
                    choices=VARIANTS)
    ap.add_argument("--force", action="store_true",
                    help="regenerate files that already exist")
    args = ap.parse_args()

    metadata = pd.read_csv(args.original_dir / "metadata.csv")
    metadata["fold"] = metadata["fold"].astype(int)
    metadata["classID"] = metadata["classID"].astype(int)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # copy metadata so ast_lib can read splits from the improved dir
    shutil.copy(args.original_dir / "metadata.csv", args.out_dir / "metadata.csv")

    verify(args.original_dir, metadata, args.audio_dir)

    # globalmean template (cached; only needed if that variant is requested)
    template = None
    if "globalmean" in args.variants:
        template = compute_global_template(metadata, args.audio_dir,
                                           args.out_dir / "globalmean_template.npy")

    manifest = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "sr": SR, "mean": MEAN, "std": STD, "num_mel": NUM_MEL,
                "max_len": MAX_LEN, "norm_zero_fill": round(NORM_ZERO_FILL, 4),
                "variants": args.variants, "folds": args.folds,
                "pad_band_stats": {}}

    total_clips = 0
    t_start = time.time()
    for fold in args.folds:
        rows = metadata[metadata["fold"] == fold].reset_index(drop=True)
        print(f"\n=== fold {fold} ({len(rows)} clips) ===")

        # decode + fbank each clip ONCE, then fill every requested variant
        clips = [decode_clip(args.audio_dir / f"fold{fold}" / name)
                 for name in rows["slice_file_name"]]

        for variant in args.variants:
            feats = np.empty((len(rows), MAX_LEN, NUM_MEL), dtype=np.float32)
            pad_means = np.empty(len(rows), dtype=np.float32)
            for j, (raw, na) in enumerate(clips):
                feat, fill, _ = build_variant(raw, na, variant, template)
                feats[j] = feat.numpy()
                # all 626 pad frames are identical (= fill), so the pad-band
                # mean equals the normalized fill value
                pad_means[j] = normalize(fill.unsqueeze(0)).mean().item()
            out = args.out_dir / f"fold{fold}_{variant}_processed.pt"
            if out.exists() and not args.force:
                print(f"  {out.name}: exists, skipping (use --force to overwrite)")
            else:
                torch.save({"features": torch.from_numpy(feats),
                            "labels": torch.from_numpy(
                                rows["classID"].to_numpy(np.int64).copy()),
                            "filenames": rows["slice_file_name"].tolist(),
                            "fold": fold}, out)
                mb = out.stat().st_size / 1e6
                print(f"  {out.name}: saved ({mb:.0f} MB) | "
                      f"pad-band mean(norm)={pad_means.mean():+.3f} "
                      f"[min {pad_means.min():+.3f}, max {pad_means.max():+.3f}]")
            manifest["pad_band_stats"].setdefault(variant, []).append({
                "fold": fold,
                "pad_band_mean_norm": round(float(pad_means.mean()), 4),
                "pad_band_min_norm": round(float(pad_means.min()), 4),
                "pad_band_max_norm": round(float(pad_means.max()), 4),
            })
            total_clips += len(rows)

    manifest["total_clips"] = total_clips
    manifest["elapsed_sec"] = round(time.time() - t_start, 1)
    with open(args.out_dir / "preprocessing_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone. {total_clips} clips x {len(args.variants)} variants in "
          f"{time.time()-t_start:.1f}s -> {args.out_dir}")
    print(f"Manifest: {args.out_dir / 'preprocessing_manifest.json'}")


if __name__ == "__main__":
    main()