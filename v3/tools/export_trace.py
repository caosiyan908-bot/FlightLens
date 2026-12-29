"""Strip raw detections from the public latency and correctness trace."""

from core import R, TEST, WORK, accepted, counts, load_policy, read_gt, read_rows

import csv
import numpy as np


def publish_trace():
    policy = load_policy()
    rows = [read_rows(WORK / name) for name in ["cpu_final.jsonl", "fp32.jsonl", "fp16.jsonl"]]
    with (R / "latency.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["image", "gt"]
            + [
                name + "_" + c
                for name in ("cpu", "fp32", "fp16")
                for c in ("ms", "found", "tp", "fp")
            ]
        )
        for triplet in zip(*rows, strict=True):
            assert len({r["id"] for r in triplet}) == 1
            name = triplet[0]["id"]
            gt, void = read_gt(TEST / "annotations" / (name + ".txt"))
            line = [name, len(gt)]
            for r in triplet:
                p = accepted(r, policy["cut"])
                t = counts(np.asarray(p).reshape(-1, 7), gt, void)
                line.extend([r["total_ms"], len(p), int(t[0]), int(t[1])])
            out.writerow(line)


if __name__ == "__main__":
    publish_trace()
