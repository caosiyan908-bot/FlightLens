"""Batch scheduler. A sparse pass decodes selected files and runs just two extra views."""

from pathlib import Path
import json
import subprocess
from risk import BASE, R, POLICY, MODEL, V, digest, features, score, accepted

EXE = V / "bin/flightlens.exe"


def load_policy():
    policy = json.loads(POLICY.read_text())
    if digest(MODEL) != policy["detector_sha256"] or policy["schema"] != 1:
        raise ValueError("Detector changed: recalibrate before scoring")
    return policy


def images_at(path):
    files = [path] if path.is_file() else path.iterdir()
    mapping = {}
    for p in files:
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            if p.stem in mapping:
                raise ValueError("Duplicate image stem: " + p.stem)
            mapping[p.stem] = p.resolve()
    if len({s.casefold() for s in mapping}) != len(mapping):
        raise ValueError("Ambiguous case-insensitive image names")
    if not mapping:
        raise ValueError("No JPG or PNG images")
    return mapping


def read_rows(file):
    with file.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def ranked(rows, policy):
    for row in rows:
        row["risk"] = score(features(row), policy)
        row["base"] = accepted(row, policy["cut"])
    return sorted(rows, key=lambda r: (-r["risk"], r["id"]))


def refine(rows, paths, out_dir):
    plan = out_dir / "schedule.txt"
    with plan.open("x", encoding="utf-8") as f:
        for row in rows:
            a, b = sorted(range(1, 5), key=lambda k: -row["priority"][k - 1])[:2]
            f.write(f'{a} {b} {paths[row["id"]]}\n')
    output = out_dir / "refined.jsonl"
    subprocess.run([EXE, MODEL, plan, output, "tiles", "4"], check=True)
    return read_rows(output)


def suppresses(a, b):
    if a[5] != b[5]:
        return False
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if min(w, h) <= 0:
        return False
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h > 0.5 * union


def merge_tiles(row, extra, policy):
    if row["wh"] != extra["wh"] or row["id"] != extra["id"]:
        raise ValueError("Misaligned second pass")
    more = [b for tile in extra["tiles"] for b in tile if b[4] >= policy["cut"][int(b[5])]]
    result = []
    for b in sorted(row["base"] + more, key=lambda b: -b[4]):
        if not any(suppresses(a, b) for a in result):
            result.append(b)
    return result


if __name__ == "__main__":
    # Record all counterfactuals once for the equal-cost comparison.
    policy = load_policy()
    rows = ranked(read_rows(R / "adapted.jsonl"), policy)
    paths = images_at(BASE / "data/VisDrone2019-DET-test-dev/images")
    assert len(rows) == len(paths) == 1610
    refine(rows, paths, R)
