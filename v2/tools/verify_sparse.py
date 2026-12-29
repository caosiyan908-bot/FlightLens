"""Re-run the sparse 322-frame plan, compare it against exhaustive replay and apply a gate."""

import json
import tempfile
import time
import numpy as np
from pathlib import Path
from risk import BASE, R, V
from scheduler import ranked, read_rows, images_at, load_policy, refine, merge_tiles
from matching import read_gt, counts, metrics


def verify():
    base = BASE / "data/VisDrone2019-DET-test-dev"
    paths = images_at(base / "images")
    policy = load_policy()
    frames = ranked(read_rows(R / "adapted.jsonl"), policy)
    archived = read_rows(R / "refined.jsonl")
    assert len(frames) == len(archived) == 1610
    k = 322
    (BASE / ".work/v2").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BASE / ".work/v2") as work:
        t = time.perf_counter()
        rerun = refine(frames[:k], paths, Path(work))
        sec = time.perf_counter() - t
        assert rerun == archived[:k], "Mismatch between sparse and exhaustive runs"
    bench = json.loads((R / "benchmark.json").read_text())
    initial = bench["metrics"]["operating"]
    total = np.zeros(10, dtype=int)
    for j, r in enumerate(frames):
        gt, void = read_gt(base / "annotations" / (r["id"] + ".txt"))
        pred = merge_tiles(r, rerun[j], policy) if j < k else r["base"]
        total += counts(np.asarray(pred).reshape(-1, 7), gt, void)
    observed = metrics(total)
    for name, x in observed.items():
        assert bench["metrics"]["priority_tiles"][name] == x
    info = dict(
        selected=k,
        additional_calls=k * 2,
        raw_replay_exact_match=True,
        rerun_seconds=round(sec, 3),
        sparse=observed,
        single_precision=initial["precision"],
        required_precision=100 * policy["desired_precision"],
        validation_goal_met_on_test=initial["precision"] >= 100 * policy["desired_precision"],
        sparse_goal_met_on_test=observed["precision"] >= 100 * policy["desired_precision"],
    )
    (R / "verification.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    verify()
