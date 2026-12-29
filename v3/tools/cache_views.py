"""Build missing views under v3 only. The V2 files remain immutable."""

from pathlib import Path
import sys, subprocess, json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2/tools"))
from scheduler import refine, load_policy, read_rows, ranked, images_at, EXE
from risk import R, MODEL

O = ROOT / "v3/results"


def run():
    policy = load_policy()
    val = O / "val4.jsonl"
    if not val.exists():
        subprocess.run(
            [EXE, MODEL, ROOT / "data/VisDrone2019-DET-val/images", val, "4", "4"], check=True
        )
    frames = ranked(read_rows(R / "adapted.jsonl"), policy)
    saved = read_rows(R / "refined.jsonl")
    paths = images_at(ROOT / "data/VisDrone2019-DET-test-dev/images")
    for r, x in zip(frames, saved, strict=True):
        assert r["id"] == x["id"]
        first = sorted(range(4), key=lambda j: -r["priority"][j])[:2]
        r["priority"] = [int(k not in first) for k in range(4)]
    if not (O / "refined.jsonl").exists():
        refine(frames, paths, O)
    print("done", flush=True)


if __name__ == "__main__":
    run()
