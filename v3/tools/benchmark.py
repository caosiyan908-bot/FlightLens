"""Full detector parity and matched, warm, single-image latency on Windows."""

import json
from core import (
    EXE,
    KEYS,
    MODEL,
    POLICY,
    R,
    ROOT,
    TEST,
    V,
    WORK,
    accepted,
    counts,
    digest,
    load_policy,
    metrics,
    read,
    read_gt,
    read_rows,
    save,
    trt_runtime,
)

from gpu import Detector
import numpy as np
import time, torch, subprocess
from collections import Counter


def stats(values):
    return {
        k: round(float(v), 4)
        for k, v in zip(
            ["median", "p95", "mean"], [*np.percentile(values, [50, 95]), np.mean(values)]
        )
    }


def bench_engine(net):
    net.stream.synchronize()
    streams = []
    for _ in range(250):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record(net.stream)
        if not net.ctx.execute_async_v3(net.stream.cuda_stream):
            raise RuntimeError("Failed engine benchmark")
        b.record(net.stream)
        streams.append((a, b))
    net.stream.synchronize()
    return stats([a.elapsed_time(b) for a, b in streams[20:]])


def evaluate(rows, policy):
    totals = []
    for r in rows:
        gt, void = read_gt(TEST / "annotations" / (r["id"] + ".txt"))
        pred = np.asarray(accepted(r, policy["cut"])).reshape(-1, 7)
        totals.append(counts(pred, gt, void))
    summed = np.sum(totals, axis=0)
    return dict(
        **metrics(summed),
        **dict(zip(KEYS, summed.tolist())),
        total_ms=stats([r["total_ms"] for r in rows]),
        postdecode_ms=stats([r["ms"] for r in rows]),
        decode_ms=stats([r["total_ms"] - r["ms"] for r in rows]),
    )


def gpu_test(name, paths, policy):
    t = time.perf_counter()
    net = Detector(name)
    init = time.perf_counter() - t
    for _ in range(20):
        net.full(paths[0])
    err = []
    for i in np.linspace(0, len(paths) - 1, 12, dtype=int):
        net.load(paths[i])
        for view in range(5):
            err.append(net.compare_pack(view))
    if max(err) > 2e-5:
        raise ValueError(f"Preprocessor mismatch {max(err)}")
    kernel = bench_engine(net)
    rows = []
    for p in paths:
        rows.append(net.full(p))
        if len(rows) % 400 == 0:
            print(name, len(rows), flush=True)
    out = WORK / (name + ".jsonl")
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    metrics_ = evaluate(rows, policy)
    metrics_.update(
        init_s=round(init, 4), engine_ms=kernel, preprocess_max_diff=max(err), regions=len(err)
    )
    print(name, metrics_, flush=True)
    return metrics_, rows


def test():
    paths = sorted((TEST / "images").glob("*.jpg"))
    assert len(paths) == 1610
    policy = load_policy()
    summary = dict(
        gpu=torch.cuda.get_device_name(0),
        trt=trt_runtime().__version__,
        torch=torch.__version__,
        samples=len(paths),
        batch=1,
        cpu_threads=4,
        thresholds=policy["cut"],
        model_sha256=digest(MODEL),
    )
    cpu = WORK / "cpu_final.jsonl"
    if cpu.exists():
        raise FileExistsError("Use a fresh experiment directory; cpu_final.jsonl already exists.")
    subprocess.run([EXE, MODEL, TEST / "images", cpu, "0", "4"], check=True)
    rows = read_rows(cpu)
    assert [r["id"] for r in rows] == [p.stem for p in paths]
    summary["cpu"] = evaluate(rows, policy)
    ref = summary["cpu"]
    frozen = read(ROOT / "v2/results/benchmark.json")["metrics"]["operating"]
    assert ref["tp"] == frozen["tp"] and ref["fp"] == frozen["fp"]
    summary["policy_sha256"] = digest(POLICY)
    for name in ["fp32", "fp16"]:
        report, accelerated = gpu_test(name, paths, policy)
        report["plan_sha256"] = digest(V / "models" / (name + ".engine"))
        report["f1_delta_pp"] = round(report["f1"] - ref["f1"], 4)
        report["latency_ratio"] = round(ref["total_ms"]["median"] / report["total_ms"]["median"], 3)
        report["changed_count_frames"] = sum(
            len(accepted(a, policy["cut"])) != len(accepted(b, policy["cut"]))
            for a, b in zip(rows, accelerated, strict=True)
        )
        report["passed"] = abs(report["f1_delta_pp"]) <= 0.25
        summary[name] = report
        save(R / "device.json", summary)
    print("benchmark complete")


if __name__ == "__main__":
    test()
