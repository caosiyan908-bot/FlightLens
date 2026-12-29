"""Check scores and performance from public traces. Requires only Python >=3.10."""

import csv, json, statistics, math
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((R / (name + ".json")).read_text(encoding="utf8"))


def csv_rows(name):
    with (R / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    if abs(x - y) > 0.00051:
        raise ValueError(f"trace mismatch {x} vs {y}")


def percentile(xs, q):
    xs = sorted(xs)
    p = (len(xs) - 1) * q
    return xs[math.floor(p)] * (1 - p % 1) + xs[math.ceil(p)] * (p % 1)


def check_speed():
    d = read("device")
    rows = csv_rows("latency")
    assert len({r["image"] for r in rows}) == len(rows) == d["samples"]
    gt = sum(int(r["gt"]) for r in rows)
    for backend in ["cpu", "fp32", "fp16"]:

        def total(k):
            return sum(int(r[backend + "_" + k]) for r in rows)

        times = [float(r[backend + "_ms"]) for r in rows]
        x = d[backend]
        close(x["total_ms"]["median"], percentile(times, 0.5))
        close(x["total_ms"]["p95"], percentile(times, 0.95))
        close(x["f1"], 200 * total("tp") / (total("tp") + total("fp") + gt))
        if backend != "cpu":
            close(
                x["changed_count_frames"],
                sum(r[backend + "_found"] != r["cpu_found"] for r in rows),
            )
            assert x["passed"] == (abs(x["f1"] - d["cpu"]["f1"]) <= 0.25)
    throughput = read("throughput")
    for workers, name in [(0, "serial"), (2, "bounded")]:
        group = [r for r in throughput["rounds"] if r["workers"] == workers]
        assert len(group) == 3
        for r in group:
            assert abs(throughput["images"] / r["seconds"] - r["fps"]) < 0.002
        close(throughput[name], statistics.median(r["fps"] for r in group))
    close(throughput["speedup"], throughput["bounded"] / throughput["serial"])
    j = read("job_final")
    for name, value in j["median"].items():
        group = [r for r in j["records"] if r["backend"] == name]
        assert len(group) == 3 and all(x["passes"] == 140 for x in group)
        close(value, statistics.median(x["total_s"] for x in group))
    print("Device, latency, throughput and job timings verified.")


def check_actions(split):
    rows = csv_rows(split + "_decisions")
    meta = read(split + "_results")
    ids = {r["image"] for r in rows}
    assert len(ids) == len(rows) == meta["images"]
    if split == "reserve":
        reserve = read("reserve")
        assert ids == set(reserve["ids"]) and len(reserve["digests"]) == len(
            set(reserve["digests"])
        ) == len(ids)
    assert (
        sum(int(r["gain_selected"]) * int(r["v2_selected"]) for r in rows)
        == meta["selected_overlap_v2"]
    )
    for key, item in meta["table"].items():

        def total(attr):
            return sum(float(r[key + "_" + attr]) for r in rows)

        tp, fp, gt, st, sn = map(total, ("tp", "fp", "gt", "small_tp", "small_gt"))
        for k, v in dict(
            tp=tp,
            fp=fp,
            fn=gt - tp,
            errors=gt - tp + fp,
            gt=gt,
            small_gt=sn,
            precision=100 * tp / (tp + fp),
            recall=100 * tp / gt,
            f1=200 * tp / (tp + fp + gt),
            small_recall=100 * st / sn,
        ).items():
            close(item[k], v)
        if key not in ("random", "single"):
            assert sum(int(r[key + "_selected"]) for r in rows) == meta["selected"]
    assert meta["forwards"] == len(rows) + 2 * meta["selected"]
    print(split, len(rows), "rows. Verified all strategies and budgets.")
    return {name.split("_")[0] for name in ids}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable verification with -O")
    check_speed()
    assert not check_actions("test") & check_actions("reserve")
