"""
01_preprocess_improved.py — regenerate UrbanSound8K AST features with
content-aware padding variants.

Why this exists
---------------
The original pipeline (Dataset_prerocessing.ipynb, run on Colab) feeds every
UrbanSound8K clip to the AST as a (1024, 128) log-mel spectrogram, but a 4 s
waveform produces only 398 fbank frames (10 ms hop).  The remaining 626 frames
— 61% of every input — are zero-filled in *raw fbank space* and then normalized
to +0.467.  That is a constant, bright band near the top of the real value range
(real frames reach ~0.99-1.48 in the stored fold-1 features; it is NOT above
every real value).  It is still an artifact: a perfectly constant region that
the pretrained AST (MIT/ast-finetuned-audioset-10-10-0.4593) never saw on ~10 s
AudioSet clips.  See DIAGNOSTICS_REPORT.md for the corrected statement.

Faithfulness (checked by the built-in `verify()` gate below)
------------------------------------------------------------
This script reproduces the *exact* AST mel pipeline:
    soundfile float32 -> mono mean -> librosa resample 16 kHz
    -> truncate / zero-pad waveform to 4 s (64000 samples)
    -> torchaudio.compliance.kaldi.fbank (hanning, 128 mel, 16 kHz, float wav)
    -> [pad 398 -> 1024 frames]   <-- ONLY this step differs per variant
    -> normalize (x - (-4.2677393)) / (4.5689974 * 2)
A manual ta_kaldi.fbank call is bit-identical (diff 0.0) to the extractor's
internal call, and the stored Colab .pt files match to ~8.5e-5 (float noise).
Every run checks `filler` against the stored originals before writing anything.

Padding variants (fill applied to the 626 pad frames, in raw fbank space)
-------------------------------------------------------------------------
  filler         : 0.0                    baseline; reproduces the original files
                                         (normalized pad band = +0.467)
  meanfill       : per-sample mean of the clip's *audio* frames (primary variant)
  edge           : replicate the last audio frame (temporal continuity)
  globalmean     : mean log-mel frame computed on the TRAINING folds only
                   (default folds 2-9; excludes validation fold 1 and test fold 10)
  meanfill_clean : per-sample mean fill on the GENUINE-audio fbank only, i.e.
                   the waveform is NOT zero-padded to 4 s before the mel
                   transform.  This also removes the log-mel floor frames
                   (normalized -1.277) that short clips otherwise contain.

"Audio frames" for filler/meanfill/edge/globalmean = the first n_audio =
min(n_frames, ceil(L/160)) frames, where L is the resampled clip length in
samples.  Frames beyond n_audio are waveform zero-padding artifacts (log-mel
floor) and are excluded from the fill statistic; `meanfill_clean` removes them
entirely.  The other variants leave those floor frames untouched by design, so
each change is isolated.

The no-padding baseline (`nopad`) needs no new feature file: the first 398
frames are identical in every variant, and ast_lib crops to them + interpolates
the position embeddings.

Outputs (same schema as the originals, loadable by ast_lib.SavedFoldDataset)
-----------------------------------------------------------------------------
  UrbanSound8K_Preprocessed_Improved/
      fold{k}_{variant}_processed.pt   for k in 1..10, variant in VARIANTS
      metadata.csv                     (copy, so ast_lib can read splits from here)
      globalmean_template.npy          (cached training-fold mean log-mel frame)
      preprocessing_manifest.json      (per-variant pad-band statistics)

Usage
-----
  python 01_preprocess_improved.py                 # all folds, all variants
  python 01_preprocess_improved.py --folds 1 2 --variants meanfill filler
  python 01_preprocess_improved.py --force         # overwrite existing files
  python 01_preprocess_improved.py --variants globalmean --template-folds 2 3 4 5 6 7 8 9
"""
from __future__ import annotations

import argparse
import json
import math
import os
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

_HERE = Path(__file__).resolve().parent


def _resolve_dir(env_var: str, names: list[str], fallback: str) -> Path:
    """Portable path lookup: env var -> script/cwd-relative candidates -> cwd default."""
    value = os.environ.get(env_var)
    if value:
        return Path(value).expanduser()
    for base in (_HERE, _HERE.parent, Path.cwd()):
        for name in names:
            cand = base / name
            if cand.exists():
                return cand
    return Path.cwd() / fallback


DEFAULT_ORIGINAL_DIR = _resolve_dir(
    "US8K_ORIGINAL_DIR", ["UrbanSound8K_Preprocessed"], "UrbanSound8K_Preprocessed")
DEFAULT_AUDIO_DIR = _resolve_dir(
    "US8K_AUDIO_DIR",
    [str(Path("datasets") / "UrbanSound8K" / "audio"),
     str(Path("UrbanSound8K") / "audio"),
     "audio"],
    str(Path("datasets") / "UrbanSound8K" / "audio"))
DEFAULT_IMPROVED_DIR = _resolve_dir(
    "US8K_IMPROVED_DIR",
    ["UrbanSound8K_Preprocessed_Improved", "UrbanSound8K_Preprocessed"],
    "UrbanSound8K_Preprocessed_Improved")

VARIANTS = ["filler", "meanfill", "edge", "globalmean", "meanfill_clean"]
DEFAULT_TEMPLATE_FOLDS = list(range(2, 10))  # training folds only (val=1, test=10 excluded)


# --------------------------------------------------------------------------- #
#  Pipeline pieces (mirror the original notebook + the extractor exactly)
# --------------------------------------------------------------------------- #

def preprocess_audio(path: Path, pad_waveform: bool = True):
    """Return (waveform padded/truncated to 4 s, original resampled length L).

    With pad_waveform=False the genuine audio (truncated to <= 4 s) is returned
    without zero-padding, so the mel floor frames of short clips never exist.
    """
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    L = len(wav)                                   # genuine audio samples
    target = SR * TARGET_DURATION
    if L > target:
        wav = wav[:target]
    elif L < target and pad_waveform:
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


def decode_clip(path: Path, pad_waveform: bool = True):
    """Decode + fbank a clip once. Returns (raw_fbank (nf,128), n_audio).

    pad_waveform=False is used by `meanfill_clean`: no waveform zero-padding,
    so all returned frames are genuine audio frames (na == nf).
    """
    wav, L = preprocess_audio(path, pad_waveform=pad_waveform)
    raw = manual_fbank(wav)
    na = n_audio_frames(raw.shape[0], L)
    if not pad_waveform:
        na = min(na, raw.shape[0])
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
    elif variant == "meanfill_clean":
        # raw comes from the un-padded genuine waveform; pad everything after it
        fill = raw[:na].mean(dim=0)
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


def compute_global_template(metadata: pd.DataFrame, audio_dir: Path, cache: Path,
                            template_folds: list[int] | None = None):
    """Mean log-mel over genuine-audio frames of `template_folds` (cached).

    Returns (template, regenerated). The cache stores the fold list so a stale
    template computed with different folds (e.g. all folds, including test
    fold 10) is transparently recomputed instead of silently reused.
    """
    folds = sorted(int(f) for f in (template_folds or DEFAULT_TEMPLATE_FOLDS))
    if cache.exists():
        cached = torch.load(cache, map_location="cpu", weights_only=False)
        if isinstance(cached, dict) and cached.get("folds") == folds:
            return cached["template"].float(), False
        print(f"  cached {cache.name} was built with different folds; recomputing for "
              f"folds {folds}")
    total = torch.zeros(NUM_MEL, dtype=torch.float64)
    count = 0
    t0 = time.time()
    for fold in folds:
        rows = metadata[metadata["fold"] == fold]
        for name in rows["slice_file_name"]:
            raw, na = decode_clip(audio_dir / f"fold{int(fold)}" / name)
            total += raw[:na].double().sum(dim=0)
            count += na
    template = (total / count).float()
    torch.save({"template": template, "folds": folds}, cache)
    print(f"  globalmean template computed in {time.time()-t0:.1f}s "
          f"(pooled over {count} audio frames from folds {folds}) -> {cache.name}")
    return template, True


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
    ap.add_argument("--template-folds", type=int, nargs="+", default=DEFAULT_TEMPLATE_FOLDS,
                    help="folds used to compute the globalmean template (default: training "
                         "folds 2-9; never include validation/test folds in a templated feature)")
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
    template_regenerated = False
    if "globalmean" in args.variants:
        template, template_regenerated = compute_global_template(
            metadata, args.audio_dir, args.out_dir / "globalmean_template.npy",
            template_folds=args.template_folds)

    manifest = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "sr": SR, "mean": MEAN, "std": STD, "num_mel": NUM_MEL,
                "max_len": MAX_LEN, "norm_zero_fill": round(NORM_ZERO_FILL, 4),
                "variants": args.variants, "folds": args.folds,
                "template_folds": sorted(int(f) for f in args.template_folds)
                if "globalmean" in args.variants else None,
                "pad_band_stats": {}}

    total_clips = 0
    t_start = time.time()
    need_clean = "meanfill_clean" in args.variants
    for fold in args.folds:
        rows = metadata[metadata["fold"] == fold].reset_index(drop=True)
        print(f"\n=== fold {fold} ({len(rows)} clips) ===")

        # decode + fbank each clip ONCE per waveform mode, then fill every variant
        clips = []
        for name in rows["slice_file_name"]:
            path = args.audio_dir / f"fold{fold}" / name
            raw, na = decode_clip(path)
            clean = decode_clip(path, pad_waveform=False) if need_clean else None
            clips.append((raw, na, clean))

        for variant in args.variants:
            feats = np.empty((len(rows), MAX_LEN, NUM_MEL), dtype=np.float32)
            pad_means = np.empty(len(rows), dtype=np.float32)
            for j, (raw, na, clean) in enumerate(clips):
                if variant == "meanfill_clean":
                    raw_j, na_j = clean
                else:
                    raw_j, na_j = raw, na
                feat, fill, _ = build_variant(raw_j, na_j, variant, template)
                feats[j] = feat.numpy()
                # the pad band is constant (= fill), so the pad-band mean equals
                # the normalized fill value
                pad_means[j] = normalize(fill.unsqueeze(0)).mean().item()
            out = args.out_dir / f"fold{fold}_{variant}_processed.pt"
            force_this = args.force or (variant == "globalmean" and template_regenerated)
            if out.exists() and not force_this:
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