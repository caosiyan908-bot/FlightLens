"""Pick image size and cutoffs on val. Keep every frame, including zero-output frames."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from predict import ROOT, CACHE, SIZES, SPLITS, dataset, files

sys.path.insert(0, str(ROOT / "v2/tools"))
from matching import counts, match, metrics, read_gt, KEYS


def read(split, side):
    stem = CACHE / f"{split}-{side}"
    info = json.loads(stem.with_suffix(".json").read_text())
    rows = []
    with stem.with_suffix(".jsonl").open(encoding="utf8") as src:
        for file, line in zip(files(split), src, strict=True):
            row = json.loads(line)
            if file.stem != row["id"]:
                raise ValueError("Cache order mismatch")
            gt, ignore = read_gt(dataset(split) / "annotations" / (file.stem + ".txt"))
            pred = np.array(row["boxes"], dtype=float).reshape(-1, 6)
            if not np.isfinite(pred).all() or not np.all(np.diff(pred[:, 4]) <= 0):
                raise ValueError("Invalid scores or boxes")
            rows.append((file.stem, row["sha"], pred, gt, ignore))
    if len(rows) != SPLITS[split][1] or info["side"] != side or info["split"] != split:
        raise ValueError("Cache metadata mismatch")
    return info, rows


def active(pred, cut):
    return pred[pred[:, 4] >= np.asarray(cut)[pred[:, 5].astype(int)]]


def trace(rows, cut):
    values = []
    for name, _, pred, gt, void in rows:
        p = active(pred, cut)
        values.append([*counts(p, gt, void), len(p)])
    a = np.asarray(values, dtype=int)
    total = a.sum(axis=0)
    summary = dict(zip(KEYS + ["boxes"], map(int, total)))
    summary.update(metrics(total[:-1]), empty=int((a[:, -1] == 0).sum()),
                   fn=int(total[2] - total[0]))
    return summary, a


def thresholds(rows, target):
    # Same-class greedy matching in score order: lower scores cannot change prior hits.
    pairs = [[], []]
    for _, _, pred, gt, void in rows:
        _, flags = match(pred, gt, void)
        for det, flag in zip(pred, flags):
            if flag >= 0:
                pairs[int(det[5])].append([det[4], int(flag)])
    result = []
    for group in pairs:
        data = np.asarray(group)
        options = []
        for t in range(5, 96):
            hits = data[data[:, 0] >= t / 100, 1]
            if hits.sum() >= 200 and hits.mean() >= target:
                options.append((int(hits.sum()), float(hits.mean()), t / 100))
        if not options:
            raise ValueError(f"No cutoff achieves {target} precision with >=200 true positives")
        result.append(max(options)[-1])
    return result


def save(name, data):
    (CACHE / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def calibrate():
    grid = []
    for side in SIZES:
        info, rows = read("val", side)
        result, _ = trace(rows, [0.25, 0.25])
        grid.append(dict(run=info, metrics=result))
        print(side, result, flush=True)
    validate_runs([entry["run"] for entry in grid])
    best = max(grid, key=lambda x: (x["metrics"]["f1"], -x["run"]["side"]))
    side = best["run"]["side"]
    info, rows = read("val", side)
    profiles = dict(standard=[0.25, 0.25], precise=thresholds(rows, 0.92))
    policy = dict(size=side, profiles=profiles, checkpoint=info["checkpoint"],
                  grid=grid, precise_val=trace(rows, profiles["precise"])[0])
    save("policy.json", policy)
    print("Frozen on val:", side, profiles, policy["precise_val"])


def validate_runs(runs):
    for field in ["checkpoint", "fp16", "device", "torch", "ultralytics", "batch"]:
        if len({r[field] for r in runs}) != 1:
            raise ValueError(f"Inconsistent {field}")


def evaluate(split):
    policy = json.loads((CACHE / "policy.json").read_text())
    base_info, base = read(split, 640)
    info, rows = read(split, policy["size"])
    validate_runs([base_info, info, policy["grid"][0]["run"]])
    ids = {r[0]: r[1] for r in rows}
    if len(ids) != len(rows) or ids != {r[0]: r[1] for r in base}:
        raise ValueError("Baseline images differ")
    if split == "reserve":
        ref = json.loads((ROOT / "v3/results/reserve.json").read_text())
        if ids != dict(zip(ref["ids"], ref["digests"], strict=True)):
            raise ValueError("Changed holdout")
    corpus = json.loads((ROOT / "v2/results/corpus.json").read_text())
    if set(ids.values()) & set(corpus["train_sha256"] + corpus["val_sha256"]):
        raise ValueError("Overlap with development images")
    results = dict(runs=[base_info, info], profiles={})
    names = ["image"]
    columns = []
    for name, frames, cut in [("base", base, [0.25, 0.25])] + [
        (k, rows, t) for k, t in policy["profiles"].items()
    ]:
        result, values = trace(frames, cut)
        results["profiles"][name] = result
        columns.append(values)
        names += [name + "_" + s for s in KEYS + ["boxes"]]
        print(split, name, result)
    with (CACHE / (split + ".csv")).open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(names)
        for frame, v in zip(rows, np.concatenate(columns, axis=1), strict=True):
            writer.writerow([frame[0], *v])
    save(split + ".json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    split = parser.parse_args().split
    if split == "val":
        calibrate()
    else:
        evaluate(split)
