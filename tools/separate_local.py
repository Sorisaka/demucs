import argparse
from pathlib import Path
import torch
import torchaudio as ta

from demucs.apply import apply_model
from demucs.pretrained import load_pretrained


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Path to checkpoint .th (e.g. outputs/xps/.../best.th)")
    p.add_argument("--infile", required=True, help="Input mixture wav")
    p.add_argument("--outdir", required=True, help="Output directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--shifts", type=int, default=0)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--split", action="store_true", help="Enable segment-wise processing (memory friendly)")
    p.add_argument("--segment", type=float, default=10.0, help="Segment length in seconds when --split")
    args = p.parse_args()

    weights = Path(args.weights)
    infile = Path(args.infile)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load model from local weights
    model = load_pretrained(weights)
    model.to(args.device)
    model.eval()

    wav, sr = ta.load(str(infile))
    # model expects shape: (batch, channels, time)
    wav = wav.to(args.device)
    if wav.dim() == 2:
        wav = wav.unsqueeze(0)

    with torch.no_grad():
        sources = apply_model(
            model,
            wav,
            shifts=args.shifts,
            split=args.split,
            overlap=args.overlap,
            segment=args.segment if args.split else None,
            progress=True,
        )

    # sources: (batch, nsrc, channels, time)
    sources = sources[0].cpu()

    # Save stems
    for i, name in enumerate(model.sources):
        path = outdir / f"{name}.wav"
        ta.save(str(path), sources[i], sr)
        print("wrote", path)


if __name__ == "__main__":
    main()
