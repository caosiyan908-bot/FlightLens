"""Independently recompute the public tables from per-frame sufficient statistics.
Python 3.11 standard library only. No model, imagery or package installation needed.
"""

import csv
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def check():
    study = json.loads((R / "benchmark.json").read_text())
    with (R / "frames.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    assert n == len({r["image"] for r in rows}) == study["images"] == 1610
    assert [int(r["rank"]) for r in rows] == list(range(1, n + 1))
    assert rows == sorted(rows, key=lambda r: (-float(r["score"]), r["image"]))
    k = sum(int(r["review"]) for r in rows)
    assert k == 322 and all(int(r["review"]) == (i < k) for i, r in enumerate(rows))

    def error(row):
        return int(row["operating_gt"]) + int(row["operating_fp"]) - int(row["operating_tp"])

    total = sum(map(error, rows))
    assert total == study["review"]["total_errors"]
    assert sum(map(error, rows[:k])) == study["review"]["covered"]
    for p in study["curve"]:
        m = p["frames"]
        for method, col in [("risk", "score"), ("weak", "weak"), ("count", "accepted")]:
            order = sorted(rows, key=lambda r: (-float(r[col]), r["image"]))
            assert abs(p[method] - 100 * sum(map(error, order[:m])) / total) < 1e-8
        assert abs(p["random"] - 100 * m / n) < 1e-8
    for key, expected in study["metrics"].items():

        def aggregate(field):
            def add(group, name):
                return sum(int(r[name + "_" + field]) for r in group)

            if key == "uniform_expected":
                return (k * add(rows, "full_tiles") + (n - k) * add(rows, "operating")) / n
            if key == "priority_tiles":
                return add(rows[:k], "full_tiles") + add(rows[k:], "operating")
            return add(rows, key)

        tp, fp, gt, small, ns = [aggregate(s) for s in ["tp", "fp", "gt", "small_tp", "small_gt"]]
        for field, x in dict(tp=tp, fp=fp, gt=gt, fn=gt - tp, small_gt=ns, small_tp=small).items():
            assert abs(expected[field] - x) < 1e-6
        for field, ratio in dict(
            precision=tp / (tp + fp),
            recall=tp / gt,
            f1=2 * tp / (gt + tp + fp),
            small_recall=small / ns,
        ).items():
            assert abs(expected[field] - 100 * ratio) < 0.000501
        print(f"{key:18s} F1={200*tp/(gt+tp+fp):.3f}%  small recall={100*small/ns:.3f}%")
    print(f"Verified {n} rows, {total} errors, {k} reviewed images and all budget points.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so integrity checks are enabled")
    check()
