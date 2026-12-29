"""Local image batch -> detection -> bounded rescans -> review packets."""

from pathlib import Path
import json
from core import (
    EXE,
    MODEL,
    POLICY,
    R,
    V,
    digest,
    images_at,
    load_policy,
    merge_tiles,
    ranked,
    read,
    read_rows,
    save,
)

import argparse, csv, tempfile, time, subprocess
from PIL import Image
from review import publish, item, PAGE
from preview import packet_for
from gain import select, base_pair, FILE


def cpu(files, out, policy, method, k):
    plan_dir = out / "cpu"
    plan_dir.mkdir()
    # CPU path uses the original directory and requires a clean list for WIC.
    spec = list(files.values())
    source = spec[0] if len(spec) == 1 else spec[0].parent
    raw = plan_dir / "frames.jsonl"
    subprocess.run([EXE, MODEL, source, raw, "0", "4"], check=True)
    items = read_rows(raw)
    if {x["id"] for x in items} != set(files):
        raise ValueError("Image list changed")
    frames = arrange(items, policy, method)
    extra = []
    if k:
        plan = plan_dir / "plan.txt"
        with plan.open("w", encoding="utf8") as f:
            for row in frames[:k]:
                a, b = row["pair"]
                f.write(f'{a} {b} {files[row["id"]]}\n')
        path = plan_dir / "extra.jsonl"
        subprocess.run([EXE, MODEL, plan, path, "tiles", "4"], check=True)
        extra = read_rows(path)
    return frames, extra


def arrange(rows, policy, method):
    if method == "gain":
        return select(rows, policy)
    frames = ranked(rows, policy)
    for r in frames:
        r["pair"] = base_pair(r)
    return frames


def gpu(files, policy, method, k, precision):
    from pipeline import Detector, produce

    report = read(R / "device.json")
    if (
        report["model_sha256"] != digest(MODEL)
        or report.get("policy_sha256") != digest(POLICY)
        or report[precision].get("plan_sha256") != digest(V / "models" / (precision + ".engine"))
        or not report[precision]["passed"]
    ):
        raise RuntimeError("No matching precision acceptance result")
    net = Detector(precision)
    rows = list(produce(net, sorted(files.values())))
    frames = arrange(rows, policy, method)
    extra = [net.tiles(files[row["id"]], row["pair"]) for row in frames[:k]]
    return frames, extra


def batch(source, backend="auto", method="risk", pct=20, outroot=V / "batches", fast=True):
    policy = load_policy()
    if not 0 <= pct <= 100:
        raise ValueError("Budget out of range")
    files = images_at(source)
    if method == "gain" and digest(FILE) != read(R / "fit.json")["gain_sha"]:
        raise RuntimeError("Invalid scheduling model")
    for p in files.values():
        with Image.open(p) as im:
            if im.width * im.height > 60000000:
                raise ValueError("Oversized photo")
            im.verify()
    orig = {key: digest(p) for key, p in files.items()}
    outroot.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=outroot))
    k = max(1, round(pct * len(files) / 100)) if pct else 0
    started = time.perf_counter()
    fallback = None
    if backend != "cpu":
        mode = "fp16" if backend == "auto" else backend
        try:
            frames, extra = gpu(files, policy, method, k, mode)
        except (
            ImportError,
            RuntimeError,
            ValueError,
            OSError,
            AttributeError,
            KeyError,
            AssertionError,
        ) as e:
            if backend != "auto":
                raise
            fallback = type(e).__name__ + ": " + str(e)[:300]
            print("Using CPU after GPU preflight or execution failure:", fallback)
            mode = "cpu"
    else:
        mode = "cpu"
    if mode == "cpu":
        frames, extra = cpu(files, folder, policy, method, k)
    if len(frames) != len(files) or len(extra) != k:
        raise ValueError("Partial batch")
    elapsed = time.perf_counter() - started
    queue = []
    with (folder / "queue.csv").open("w", encoding="utf-8-sig", newline="") as f, (
        folder / "predictions.jsonl"
    ).open("w", encoding="utf8") as predictions:
        out = csv.writer(f)
        out.writerow(["rank", "image", "review_risk", "expected_net", "selected_pair", "boxes"])
        for i, r in enumerate(frames):
            path = files[r["id"]]
            result = merge_tiles(r, extra[i], policy) if i < k else r["base"]
            packet = (packet_for if fast else item)(r, i + 1, path, result)
            if packet["sha"] != orig[r["id"]]:
                raise ValueError("Input changed during processing")
            queue.append(packet)
            pair = r["pair"] if i < k else []
            out.writerow(
                [
                    i + 1,
                    "'" + path.name,
                    round(r["risk"], 2),
                    r.get("utility", ""),
                    " ".join(map(str, pair)),
                    len(result),
                ]
            )
            predictions.write(
                json.dumps(dict(id=r["id"], wh=r["wh"], boxes=result, pair=pair)) + "\n"
            )
            if len(queue) == PAGE or i == len(frames) - 1:
                publish(queue, folder / f"review-{i//PAGE+1:03}.html", len(frames))
                queue = []
    report = dict(
        status="ready_for_review",
        backend=mode,
        method=method,
        model=digest(MODEL),
        policy=digest(POLICY),
        images=len(files),
        selected=k,
        passes=len(files) + 2 * k,
        detector_and_scheduler_s=round(elapsed, 3),
        fallback=fallback,
        packet_count=(len(files) + PAGE - 1) // PAGE,
    )
    save(folder / "run.json", report)
    print(report)
    print("Open", folder / "review-001.html")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--backend", choices=["auto", "cpu", "fp32", "fp16"], default="auto")
    parser.add_argument("--method", choices=["risk", "gain"], default="risk")
    parser.add_argument("--percent", type=int, default=20)
    args = parser.parse_args()
    batch(args.source, args.backend, args.method, args.percent)
