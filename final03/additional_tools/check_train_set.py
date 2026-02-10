# train tracks: 1 以上
# bad examples: []
# なら OK。

from pathlib import Path

train = Path("/home/yukikago/ProKenB/demucs/final01/datasets/gso/train")
need = ["mixture.wav","guitar.wav","synthesizer.wav","vocals.wav","other.wav"]

tracks = sorted([p for p in train.iterdir() if p.is_dir() and p.name.startswith("track")])
print("train tracks:", len(tracks))
bad = []
for t in tracks[:200]:
    miss = [n for n in need if not (t/n).exists()]
    if miss:
        bad.append((t.name, miss))
print("bad examples (first 5):", bad[:5])