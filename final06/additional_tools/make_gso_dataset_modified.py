#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_gso_dataset.py

Build Demucs-style dataset (guitar/synthesizer/other/vocals) by slicing long stems.

Added features (2026-02):
- Volume-augmented dataset generation:
  * base (no gain difference)
  * for each active stem: make it louder while others quieter (all patterns)
- Anti-clipping for mixtures (post-mix limiter + optional global gain)
- Track-count control (t) with two modes:
  * equal: total tracks across patterns equals t (remainder assigned to base)
  * all:   generate t tracks for EACH pattern
- Test mode to quickly generate 10s × 1 track per pattern to audition volume differences.
"""
import argparse
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# -----------------------------
# Shell helpers
# -----------------------------
def which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)


def run(cmd: List[str]) -> None:
    print("[cmd]", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout)
        raise RuntimeError(f"Command failed with exit code {p.returncode}: {' '.join(cmd)}")
    if p.stdout.strip():
        lines = p.stdout.strip().splitlines()
        print("\n".join(lines[-10:]))


def probe_duration_seconds(wav_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(wav_path),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {wav_path}:\n{p.stderr}")
    s = p.stdout.strip()
    if not s:
        raise RuntimeError(f"ffprobe returned empty duration for {wav_path}")
    return float(s)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Audio building blocks
# -----------------------------
def make_silence(out_path: Path, sr: int, channels: int, segment: float) -> None:
    ch_layout = "stereo" if channels == 2 else "mono"
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sr}:cl={ch_layout}",
            "-t",
            f"{segment:.6f}",
            str(out_path),
        ]
    )


def cut_resample(
    in_path: Path,
    out_path: Path,
    start: float,
    segment: float,
    sr: int,
    channels: int,
    volume_mul: float = 1.0,
) -> None:
    # Apply per-stem volume scaling at slice time.
    # Note: volume filter expects a linear multiplier.
    # Prevent clipping on the stem itself after boosting.
    if volume_mul > 1.0:
        vol = f"volume={volume_mul:.8f},alimiter=limit=0.99"
    else:
        vol = f"volume={volume_mul:.8f}"
    run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.6f}",
            "-i",
            str(in_path),
            "-t",
            f"{segment:.6f}",
            "-ar",
            str(sr),
            "-ac",
            str(channels),
            "-vn",
            "-af",
            vol,
            str(out_path),
        ]
    )


def make_mixture(
    out_path: Path,
    inputs: Sequence[Path],
    mixture_gain: float,
    limiter: bool = True,
) -> None:
    """
    Mix N inputs with amix(normalize=0) then apply a global gain and (optionally) a limiter
    to avoid clipping caused by loud+quiet augmentation.

    Note: This does NOT try to match perceived loudness; it's a safety clip-prevention step.
    """
    if len(inputs) < 2:
        raise ValueError("make_mixture expects at least 2 inputs")
    cmd: List[str] = ["ffmpeg", "-y"]
    for p in inputs:
        cmd += ["-i", str(p)]

    filters = [f"amix=inputs={len(inputs)}:normalize=0", f"volume={mixture_gain:.8f}"]
    if limiter:
        # A simple hard limiter to keep peaks under ~0 dBFS.
        # limit is linear amplitude; 0.99 keeps a tiny headroom.
        filters.append("alimiter=limit=0.99")

    cmd += ["-filter_complex", ",".join(filters), str(out_path)]
    run(cmd)


# -----------------------------
# Augmentation patterns
# -----------------------------
def db_to_lin(db: float) -> float:
    return 10 ** (db / 20.0)


def build_patterns(active_stems: Sequence[str], boost_db: float, cut_db: float) -> List[Tuple[str, Dict[str, float]]]:
    """
    Returns list of (pattern_name, stem_gain_mul_map).
    Patterns:
      - base: all 1.0
      - for each stem s in active_stems: s boosted, others cut
    """
    boost = db_to_lin(boost_db)
    cut = db_to_lin(cut_db)

    patterns: List[Tuple[str, Dict[str, float]]] = []
    patterns.append(("base", {s: 1.0 for s in active_stems}))
    for loud in active_stems:
        gains = {}
        for s in active_stems:
            gains[s] = boost if s == loud else cut
        patterns.append((f"{loud}_loud", gains))
    return patterns


def allocate_counts(total_t: int, k_patterns: int, mode: str) -> List[int]:
    """
    mode:
      - none: only 1 pattern (base), count=total_t
      - equal: sum(counts)=total_t, remainder goes to pattern0 (base)
      - all: each pattern gets total_t
    """
    if mode == "none":
        return [total_t]
    if mode == "all":
        return [total_t for _ in range(k_patterns)]
    if mode == "equal":
        base = total_t // k_patterns
        rem = total_t % k_patterns
        counts = [base for _ in range(k_patterns)]
        counts[0] += rem  # as requested: remainder to "no volume difference"
        return counts
    raise ValueError(f"Unknown mode: {mode}")


def choose_segment_indices(
    n_available: int,
    n_needed: int,
    rng: random.Random,
    order: str = "random",
) -> List[int]:
    if n_available <= 0:
        return []
    if order == "sequential":
        if n_needed <= n_available:
            return list(range(n_needed))
        out: List[int] = []
        for i in range(n_needed):
            out.append(i % n_available)
        return out
    if order != "random":
        raise ValueError(f"Unknown order: {order}")
    if n_needed <= n_available:
        # sample without replacement for variety
        return rng.sample(list(range(n_available)), k=n_needed)
    # with replacement if you ask for more than the number of available slices
    return [rng.randrange(n_available) for _ in range(n_needed)]


# -----------------------------
# Core builder
# -----------------------------
def build_split(
    split_name: str,
    gt_path: Path,
    syn_path: Path,
    split_root: Path,
    segment: float,
    sr: int,
    channels: int,
    mixture_gain: float,
    aug_mode: str,
    t_limit: Optional[int],
    active_stems: Sequence[str],
    boost_db: float,
    cut_db: float,
    seed: int,
    limiter: bool,
    index_order: str,
    track_order: str,
) -> int:
    """
    Create split_root/<trackXXXX> with:
      guitar.wav, synthesizer.wav, other.wav, vocals.wav, mixture.wav

    Returns number of tracks created (including augmented patterns, if enabled).
    """
    print(f"\n=== Building {split_name} split ===")
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)
    if not syn_path.exists():
        raise FileNotFoundError(syn_path)

    dur_gt = probe_duration_seconds(gt_path)
    dur_syn = probe_duration_seconds(syn_path)
    dur = min(dur_gt, dur_syn)
    n_available = int(math.floor(dur / segment))

    print(f"[info] {split_name}: duration_gt={dur_gt:.3f}s duration_syn={dur_syn:.3f}s -> use {dur:.3f}s")
    print(f"[info] {split_name}: segment={segment}s -> full segments={n_available} (remainder {dur - n_available*segment:.3f}s ignored)")

    if n_available <= 0:
        print(f"[warn] {split_name}: no full segments; nothing generated.")
        return 0

    # Decide base t (tracks without augmentation) and augmentation patterns
    if t_limit is None:
        t = n_available
    else:
        t = int(t_limit)
        if t <= 0:
            print(f"[warn] {split_name}: t_limit<=0; nothing generated.")
            return 0

    patterns = build_patterns(active_stems, boost_db=boost_db, cut_db=cut_db)

    if aug_mode == "none":
        patterns = patterns[:1]  # base only

    counts = allocate_counts(t, len(patterns), aug_mode if aug_mode != "none" else "none")
    total_tracks = sum(counts)

    print(f"[info] {split_name}: aug_mode={aug_mode} patterns={len(patterns)} t={t} -> total_tracks={total_tracks}")
    if len(patterns) != len(counts):
        raise RuntimeError("internal: patterns/counts mismatch")

    ensure_dir(split_root)

    # ------------------------------------------------------------
    # Build segment indices per pattern, then build a generation plan.
    #   index_order: how to pick seg_i (random / sequential)
    #   track_order: how to order tracks (pattern-major / time-major)
    # ------------------------------------------------------------
    seg_indices_per_pattern: List[List[int]] = []
    for p_idx, _ in enumerate(patterns):
        c = counts[p_idx]
        if c <= 0:
            seg_indices_per_pattern.append([])
            continue

        # NOTE:
        # - random mode: keep old behavior (pattern-dependent RNG)
        # - sequential mode: ignore RNG; choose 0,1,2,... deterministically
        if index_order == "random":
            rng = random.Random((seed * 1000003) ^ (hash(split_name) & 0xFFFFFFFF) ^ (p_idx * 10007))
        else:
            rng = random.Random(0)  # unused in sequential, but keep signature
        seg_indices = choose_segment_indices(n_available, c, rng, order=index_order)
        seg_indices_per_pattern.append(seg_indices)

        # plan: list of (seg_i, p_idx) pairs to generate in that order
        plan: List[Tuple[int, int]] = []
        if track_order == "pattern":
            # pattern-major (old behavior): base tracks first, then guitar_loud, ...
            for p_idx, segs in enumerate(seg_indices_per_pattern):
                for seg_i in segs:
                    plan.append((seg_i, p_idx))
        elif track_order == "time":
            # time-major: sort by seg_i, then by pattern index
            for p_idx, segs in enumerate(seg_indices_per_pattern):
                for seg_i in segs:
                    plan.append((seg_i, p_idx))
            plan.sort(key=lambda x: (x[0], x[1]))
        else:
            raise ValueError(f"Unknown track_order: {track_order}")

    track_id = 1
    for seg_i, p_idx in plan:
        pname, gains = patterns[p_idx]
        start = seg_i * segment
        track_dir = split_root / f"track{track_id:04d}"
        track_dir.mkdir(parents=True, exist_ok=True)
        ensure_dir(track_dir)

        guitar_out = track_dir / "guitar.wav"
        synth_out = track_dir / "synthesizer.wav"
        other_out = track_dir / "other.wav"
        vocals_out = track_dir / "vocals.wav"
        mix_out = track_dir / "mixture.wav"

        # Gains: if you extend to more stems later, add here.
        g_guitar = gains.get("guitar", 1.0)
        g_synth = gains.get("synthesizer", 1.0)

        # 1) Cut/resample stems with per-stem scaling
        cut_resample(gt_path, guitar_out, start, segment, sr, channels, volume_mul=g_guitar)
        cut_resample(syn_path, synth_out, start, segment, sr, channels, volume_mul=g_synth)

        # 2) Silence other + vocals
        make_silence(other_out, sr, channels, segment)
        make_silence(vocals_out, sr, channels, segment)

        # 3) Mixture (apply limiter to avoid clipping)
        make_mixture(mix_out, [guitar_out, synth_out, other_out, vocals_out], mixture_gain, limiter=limiter)

        # Optional: write a small marker file indicating augmentation
        (track_dir / "pattern.txt").write_text(
            f"pattern={pname}\n"
            f"guitar_mul={g_guitar:.8f}\n"
            f"synthesizer_mul={g_synth:.8f}\n",
            encoding="utf-8",
        )

        if track_id % 50 == 0 or c <= 20:
            print(f"[ok] {split_name} {track_dir.name} ({pname}, seg={seg_i})")
        track_id += 1

    return total_tracks


def build_test_augmentation(
    out_root: Path,
    gt_path: Path,
    syn_path: Path,
    segment: float,
    sr: int,
    channels: int,
    mixture_gain: float,
    active_stems: Sequence[str],
    boost_db: float,
    cut_db: float,
    limiter: bool,
) -> None:
    """
    Create out_root/_aug_test/<pattern>/track0001 with 10s slices (start=0)
    for quickly auditioning the volume differences.
    """
    test_root = out_root / "_aug_test"
    if test_root.exists():
        shutil.rmtree(test_root)
    ensure_dir(test_root)

    patterns = build_patterns(active_stems, boost_db=boost_db, cut_db=cut_db)

    for pname, gains in patterns:
        pdir = test_root / pname / "track0001"
        ensure_dir(pdir)

        guitar_out = pdir / "guitar.wav"
        synth_out = pdir / "synthesizer.wav"
        other_out = pdir / "other.wav"
        vocals_out = pdir / "vocals.wav"
        mix_out = pdir / "mixture.wav"

        g_guitar = gains.get("guitar", 1.0)
        g_synth = gains.get("synthesizer", 1.0)

        cut_resample(gt_path, guitar_out, 0.0, segment, sr, channels, volume_mul=g_guitar)
        cut_resample(syn_path, synth_out, 0.0, segment, sr, channels, volume_mul=g_synth)
        make_silence(other_out, sr, channels, segment)
        make_silence(vocals_out, sr, channels, segment)
        make_mixture(mix_out, [guitar_out, synth_out, other_out, vocals_out], mixture_gain, limiter=limiter)

        (pdir / "pattern.txt").write_text(
            f"pattern={pname}\n"
            f"guitar_mul={g_guitar:.8f}\n"
            f"synthesizer_mul={g_synth:.8f}\n",
            encoding="utf-8",
        )

    print("\n=== Test augmentation done ===")
    print(f"[summary] test root: {test_root}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Demucs-style dataset (guitar/synthesizer/other/vocals) from long stems by slicing."
    )
    parser.add_argument("--gt-train", required=True, type=Path, help="Path to Gt_train.wav")
    parser.add_argument("--syn-train", required=True, type=Path, help="Path to Syn_train.wav")
    parser.add_argument("--gt-valid", required=True, type=Path, help="Path to Gt_valid.wav")
    parser.add_argument("--syn-valid", required=True, type=Path, help="Path to Syn_valid.wav")

    # Script location: train01/additional_tools/make_gso_dataset.py
    default_out = Path(__file__).resolve().parents[1] / "datasets" / "gso"
    parser.add_argument("--out-root", type=Path, default=default_out, help=f"Output root (default: {default_out})")

    parser.add_argument("--segment", type=float, default=10.0, help="Segment length in seconds (default 10)")
    parser.add_argument("--sr", type=int, default=44100, help="Sample rate (default 44100)")
    parser.add_argument("--channels", type=int, default=2, help="Channels (default 2=stereo)")
    parser.add_argument("--mixture-gain", type=float, default=0.90, help="Final mixture gain (default 0.90)")
    parser.add_argument("--limiter", action="store_true", default=True, help="Enable limiter (default on)")
    parser.add_argument("--no-limiter", action="store_false", dest="limiter", help="Disable limiter")
    parser.add_argument("--clean", action="store_true", help="Delete existing out-root/train and out-root/valid before building.")

    # Volume augmentation controls
    parser.add_argument(
        "--aug-mode",
        choices=["none", "equal", "all"],
        default="none",
        help=(
            "Volume augmentation mode. "
            "'none': only base dataset; "
            "'equal': total tracks across all patterns equals t; "
            "'all': generate t tracks for each pattern."
        ),
    )
    parser.add_argument(
        "--t-train",
        type=int,
        default=None,
        help="t for train (number of tracks without augmentation). If omitted, use all full segments.",
    )
    parser.add_argument(
        "--t-valid",
        type=int,
        default=None,
        help="t for valid (number of tracks without augmentation). If omitted, use all full segments.",
    )
    parser.add_argument("--boost-db", type=float, default=6.0, help="dB to boost the 'loud' stem (default +6dB)")
    parser.add_argument("--cut-db", type=float, default=-6.0, help="dB to cut the other stems (default -6dB)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for segment selection (default 0)")
    parser.add_argument("--index-order", choices=["random", "sequential"], default="random", help="How to choose segment indices. 'random' (default) or 'sequential' (0,1,2,...; no randomness).")
    parser.add_argument("--track-order", choices=["pattern", "time"], default="pattern", help="How to order generated tracks. 'pattern' (default: pattern-major) or 'time' (sort by segment time).")
    parser.add_argument("--sequential", action="store_true", help="Shortcut for deterministic time-ordered dataset: --index-order sequential --track-order time")

    # Test feature
    parser.add_argument(
        "--test-aug",
        action="store_true",
        help="Generate 10s × 1 track per pattern under out-root/_aug_test for auditioning.",
    )

    args = parser.parse_args()
    if args.sequential:
        args.index_order = "sequential"
        args.track_order = "time"

    if which("ffmpeg") is None or which("ffprobe") is None:
        print("ERROR: ffmpeg/ffprobe not found. Install first:", file=sys.stderr)
        print("  sudo apt update && sudo apt install -y ffmpeg", file=sys.stderr)
        return 2

    out_root = args.out_root.expanduser().resolve()
    train_root = out_root / "train"
    valid_root = out_root / "valid"

    if args.clean:
        if train_root.exists():
            shutil.rmtree(train_root)
        if valid_root.exists():
            shutil.rmtree(valid_root)

    ensure_dir(out_root)

    active_stems = ["guitar", "synthesizer"]  # current dataset has 2 real stems

    # Test-only mode
    if args.test_aug:
        build_test_augmentation(
            out_root=out_root,
            gt_path=args.gt_train.expanduser().resolve(),
            syn_path=args.syn_train.expanduser().resolve(),
            segment=args.segment,
            sr=args.sr,
            channels=args.channels,
            mixture_gain=args.mixture_gain,
            active_stems=active_stems,
            boost_db=args.boost_db,
            cut_db=args.cut_db,
            limiter=args.limiter,
        )
        return 0

    n_train = build_split(
        split_name="train",
        gt_path=args.gt_train.expanduser().resolve(),
        syn_path=args.syn_train.expanduser().resolve(),
        split_root=train_root,
        segment=args.segment,
        sr=args.sr,
        channels=args.channels,
        mixture_gain=args.mixture_gain,
        aug_mode=args.aug_mode,
        t_limit=args.t_train,
        active_stems=active_stems,
        boost_db=args.boost_db,
        cut_db=args.cut_db,
        seed=args.seed,
        limiter=args.limiter,
        index_order=args.index_order,
        track_order=args.track_order,
    )
    n_valid = build_split(
        split_name="valid",
        gt_path=args.gt_valid.expanduser().resolve(),
        syn_path=args.syn_valid.expanduser().resolve(),
        split_root=valid_root,
        segment=args.segment,
        sr=args.sr,
        channels=args.channels,
        mixture_gain=args.mixture_gain,
        aug_mode=args.aug_mode,
        t_limit=args.t_valid,
        active_stems=active_stems,
        boost_db=args.boost_db,
        cut_db=args.cut_db,
        seed=args.seed,
        limiter=args.limiter,
        index_order=args.index_order,
        track_order=args.track_order,
    )

    print("\n=== Done ===")
    print(f"[summary] train tracks: {n_train}")
    print(f"[summary] valid tracks: {n_valid}")
    print(f"[summary] dataset root: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
