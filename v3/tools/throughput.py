"""Alternating paired runs, fixed accuracy fingerprint, production-like CPU/GPU overlap."""

import hashlib
from core import R, TEST, WORK, read_rows, save
from pipeline import Detector, produce

import time, numpy as np


def rows_digest(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(r["id"].encode())
        for a in (r["wh"], r["views"][0], r["priority"]):
            h.update(np.asarray(a, dtype="<f4").tobytes())
    return h.hexdigest()


def bench():
    paths = sorted((TEST / "images").glob("*.jpg"))
    assert len(paths) == 1610
    detector = Detector()
    for _ in range(12):
        detector.full(paths[0])
    records = []
    control = rows_digest(read_rows(WORK / "fp16.jsonl"))
    for order in [(0, 2), (2, 0), (0, 2)]:
        for workers in order:
            t = time.perf_counter()
            if workers:
                rows = list(produce(detector, paths, workers))
            else:
                rows = [detector.full(p) for p in paths]
            seconds = time.perf_counter() - t
            sig = rows_digest(rows)
            if sig != control:
                raise ValueError("prediction order/box/score mismatch")
            r = dict(workers=workers, seconds=round(seconds, 5), fps=round(len(paths) / seconds, 3))
            records.append(r)
            print(r, flush=True)
    perf = [
        float(np.median([r["fps"] for r in records if r["workers"] == mode])) for mode in (0, 2)
    ]
    save(
        R / "throughput.json",
        dict(
            images=len(paths),
            backend="fp16",
            rounds=records,
            serial=perf[0],
            bounded=perf[1],
            speedup=round(perf[1] / perf[0], 4),
            raw_outputs_match=True,
            sha256=control,
        ),
    )


if __name__ == "__main__":
    bench()
