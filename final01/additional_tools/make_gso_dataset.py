#!/usr/bin/env python3
import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional



def which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)



def run(cmd: list[str]) -> None:
    # Print command for traceability
    print("[cmd]", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout)
        raise RuntimeError(f"Command failed with exit code {p.returncode}: {' '.join(cmd)}")
    # ffmpeg prints progress to stdout/stderr; keep minimal output.
    if p.stdout.strip():
        # Keep short to avoid spamming; comment out if you want full logs.
        lines = p.stdout.strip().splitlines()
        print("\n".join(lines[-10:]))


def probe_duration_seconds(wav_path: Path) -> float:
    # Use ffprobe to get duration in seconds (float).
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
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


def make_other_silence(out_path: Path, sr: int, channels: int, segment: float) -> None:
    # anullsrc creates silence. Use exact duration segment.
    ch_layout = "stereo" if channels == 2 else "mono"
    run([
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"anullsrc=r={sr}:cl={ch_layout}",
        "-t", f"{segment:.6f}",
        str(out_path),
    ])


def cut_resample(in_path: Path, out_path: Path, start: float, segment: float, sr: int, channels: int) -> None:
    # -ss before -i is faster; for WAV accuracy is generally fine for this use.
    run([
        "ffmpeg", "-y",
        "-ss", f"{start:.6f}",
        "-i", str(in_path),
        "-t", f"{segment:.6f}",
        "-ar", str(sr),
        "-ac", str(channels),
        "-vn",
        str(out_path),
    ])


def make_mixture(
    out_path: Path,
    guitar_path: Path,
    synth_path: Path,
    other_path: Path,
    vocals_path: Path,
    mixture_gain: float,
) -> None:
    # Mix 4 inputs (guitar/synth/other/vocals). vocals can be silent.
    # normalize=0 prevents auto normalization that changes levels.
    run([
        "ffmpeg", "-y",
        "-i", str(guitar_path),
        "-i", str(synth_path),
        "-i", str(other_path),
        "-i", str(vocals_path),
        "-filter_complex", f"amix=inputs=4:normalize=0,volume={mixture_gain}",
        str(out_path),
    ])



def build_split(
    split_name: str,
    gt_path: Path,
    syn_path: Path,
    split_root: Path,
    segment: float,
    sr: int,
    channels: int,
    mixture_gain: float,
) -> int:
    """
    Create split_root/<trackXXXX> with:
      guitar.wav, synthesizer.wav, other.wav, mixture.wav
    Returns number of tracks created (full segments only).
    """
    print(f"\n=== Building {split_name} split ===")
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)
    if not syn_path.exists():
        raise FileNotFoundError(syn_path)

    dur_gt = probe_duration_seconds(gt_path)
    dur_syn = probe_duration_seconds(syn_path)
    dur = min(dur_gt, dur_syn)
    n = int(math.floor(dur / segment))

    print(f"[info] {split_name}: duration_gt={dur_gt:.3f}s duration_syn={dur_syn:.3f}s -> use {dur:.3f}s")
    print(f"[info] {split_name}: segment={segment}s -> full segments={n} (remainder {dur - n*segment:.3f}s ignored)")

    ensure_dir(split_root)

    for i in range(n):
        start = i * segment
        track_dir = split_root / f"track{i+1:04d}"
        ensure_dir(track_dir)

        guitar_out = track_dir / "guitar.wav"
        synth_out = track_dir / "synthesizer.wav"
        other_out = track_dir / "other.wav"
        vocals_out = track_dir / "vocals.wav"
        mix_out = track_dir / "mixture.wav"

        # 1) Cut/resample stems
        cut_resample(gt_path, guitar_out, start, segment, sr, channels)
        cut_resample(syn_path, synth_out, start, segment, sr, channels)

        # 2) Silence other + vocals (both silent)
        make_other_silence(other_out, sr, channels, segment)
        make_other_silence(vocals_out, sr, channels, segment)

        # 3) Mixture
        make_mixture(mix_out, guitar_out, synth_out, other_out, vocals_out, mixture_gain)

        print(f"[ok] {split_name} {track_dir.name}")

    return n


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Demucs-style dataset (guitar/synthesizer/other) from long train/valid stems by 10s slicing."
    )
    parser.add_argument("--gt-train", required=True, type=Path, help="Path to Gt_train.wav")
    parser.add_argument("--syn-train", required=True, type=Path, help="Path to Syn_train.wav")
    parser.add_argument("--gt-valid", required=True, type=Path, help="Path to Gt_valid.wav")
    parser.add_argument("--syn-valid", required=True, type=Path, help="Path to Syn_valid.wav")
    
    # スクリプト位置: train01/additional_tools/make_gso_dataset.py
    # train01 = parents[1]
    default_out = (Path(__file__).resolve().parents[1] / "datasets" / "gso")    

    parser.add_argument(
        "--out-root",
        type=Path,
        default=default_out,
        help=f"Output root (default: {default_out})"
    )   

    parser.add_argument("--segment", type=float, default=10.0, help="Segment length in seconds (default 10)")
    parser.add_argument("--sr", type=int, default=44100, help="Sample rate (default 44100)")
    parser.add_argument("--channels", type=int, default=2, help="Channels (default 2=stereo)")
    parser.add_argument("--mixture-gain", type=float, default=0.9, help="Final mixture gain to reduce clipping (default 0.9)")
    parser.add_argument("--clean", action="store_true", help="If set, delete existing out-root/train and out-root/valid before building.")
    args = parser.parse_args()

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

    n_train = build_split(
        "train",
        args.gt_train.expanduser().resolve(),
        args.syn_train.expanduser().resolve(),
        train_root,
        args.segment,
        args.sr,
        args.channels,
        args.mixture_gain,
    )
    n_valid = build_split(
        "valid",
        args.gt_valid.expanduser().resolve(),
        args.syn_valid.expanduser().resolve(),
        valid_root,
        args.segment,
        args.sr,
        args.channels,
        args.mixture_gain,
    )

    print("\n=== Done ===")
    print(f"[summary] train tracks: {n_train}")
    print(f"[summary] valid tracks: {n_valid}")
    print(f"[summary] dataset root: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
