"""Read the frozen models, then score untouched test-dev labels. No fitting here."""

import csv
import json
import argparse
import numpy as np
from matching import read_gt, counts, metrics, KEYS
from scheduler import read_rows, ranked, images_at, load_policy, merge_tiles
from risk import BASE, R, POLICY, digest, features

DATA = BASE / "data/VisDrone2019-DET-test-dev"
LIMIT = 0.2


def matrix(boxes):
    return np.array(boxes, dtype=float).reshape(-1, 7)


def report(total):
    return dict(
        **metrics(total),
        **dict(zip(KEYS, total.tolist())),
        fn=float(total[2] - total[0]),
        errors=float(total[1] + total[2] - total[0])
    )


def cover(order, e, k):
    return float(e[order[:k]].sum() / e.sum() * 100)


def bootstrap(ids, e, order, by_count, systems):
    # Resample sequence IDs, keeping neighbors together, and reallocate the same fraction.
    _, seq = np.unique([s.split("_")[0] for s in ids], return_inverse=True)
    n = int(seq.max() + 1)
    rng = np.random.default_rng(17)
    stats = []
    for _ in range(1000):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[seq]
        k = round(LIMIT * w.sum())

        def coverage(idx):
            ix = np.repeat(idx, w[idx])
            return cover(ix, e, k)

        val = coverage(order)

        def f1(key):
            m = w @ systems[key]
            return 200 * m[0] / (m[0] + m[1] + m[2])

        stats.append([val, val - coverage(by_count), f1("aerial") - f1("coco")])
    bands = np.percentile(stats, [2.5, 97.5], axis=0).T
    return dict(
        sequences=n,
        replicates=1000,
        coverage=bands[0].tolist(),
        vs_count_pp=bands[1].tolist(),
        f1_delta_pp=bands[2].tolist(),
    )


def audit(refined):
    policy = load_policy()
    assert digest(POLICY) == json.loads((R / "calibration.json").read_text())["policy_sha256"]
    paths = images_at(DATA / "images")
    m = json.loads((R / "corpus.json").read_text())
    hashes = {digest(p) for p in paths.values()}
    assert len(hashes) == len(paths) == 1610
    assert not hashes.intersection(m["train_sha256"] + m["val_sha256"])
    frames = ranked(read_rows(R / "adapted.jsonl"), policy)
    ids = [r["id"] for r in frames]
    control = {r["id"]: r for r in read_rows(R / "coco.jsonl")}
    assert len(frames) == len(set(ids)) == 1610 and set(ids) == set(paths) == set(control)
    if refined:
        tiles = {r["id"]: r for r in read_rows(R / "refined.jsonl")}
        assert set(tiles) == set(paths)
    systems = {k: [] for k in ["coco", "aerial", "operating"] + (["full_tiles"] if refined else [])}
    for r in frames:
        name = r["id"]
        gt, void = read_gt(DATA / "annotations" / (name + ".txt"))
        pred = [control[name]["boxes"], r["boxes"], r["base"]]
        if refined:
            pred.append(merge_tiles(r, tiles[name], policy))
        for key, boxes in zip(systems, pred):
            systems[key].append(counts(matrix(boxes), gt, void))
    systems = {k: np.stack(v) for k, v in systems.items()}
    op = systems["operating"]
    n = len(op)
    k = round(LIMIT * n)
    e = op[:, 1] + op[:, 2] - op[:, 0]
    risk_order = np.arange(n)

    def order(key):
        return np.array(sorted(range(n), key=lambda i: (-key(frames[i]), ids[i])))

    orders = dict(
        risk=risk_order,
        count=order(lambda r: len(r["base"])),
        weak=order(lambda r: features(r)["all_weak"]),
    )
    curve = []
    for pct in [1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]:
        budget = round(n * pct / 100)
        curve.append(
            dict(
                pct=pct,
                frames=budget,
                random=budget / n * 100,
                **{name: cover(idx, e, budget) for name, idx in orders.items()}
            )
        )
    results = {key: report(v.sum(0)) for key, v in systems.items()}
    main = next(r for r in curve if r["pct"] == 20)
    review = dict(
        **main,
        total_errors=int(e.sum()),
        covered=int(e[:k].sum()),
        covered_fp=int(op[:k, 1].sum()),
        covered_fn=int((op[:k, 2] - op[:k, 0]).sum()),
        no_accepted_frames=sum(not r["base"] for r in frames),
        zero_box_errors=int(sum(int(e[i]) for i, r in enumerate(frames) if not r["base"]))
    )
    calls = dict(coco=n, aerial=n, operating=n)
    if refined:
        zoom = systems["full_tiles"]
        results["priority_tiles"] = report(zoom[:k].sum(0) + op[k:].sum(0))
        results["uniform_expected"] = report(zoom.sum(0) * (k / n) + op.sum(0) * (1 - k / n))
        calls.update(full_tiles=3 * n, priority_tiles=n + 2 * k, uniform_expected=n + 2 * k)
    ms = [r["total_ms"] for r in frames]
    report_data = dict(
        images=n,
        duplicate_images=0,
        cut=policy["cut"],
        metrics=results,
        calls=calls,
        review=review,
        curve=curve,
        ci=bootstrap(ids, e, orders["risk"], orders["count"], systems),
        cpu_ms=dict(median=float(np.median(ms)), p95=float(np.percentile(ms, 95))),
        policy_sha256=digest(POLICY),
    )
    (R / "benchmark.json").write_text(json.dumps(report_data, indent=2))
    with (R / "frames.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(
            ["image", "rank", "score", "accepted", "weak", "review"]
            + [key + "_" + name for key in systems for name in KEYS]
        )
        for i, r in enumerate(frames):
            out.writerow(
                [r["id"], i + 1, r["risk"], len(r["base"]), features(r)["all_weak"], int(i < k)]
                + [int(x) for key in systems for x in systems[key][i]]
            )
    print(review)
    print(report_data["ci"])
    for name, a in results.items():
        print(name, *[a[j] for j in ("precision", "recall", "f1", "small_recall", "fp", "fn")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    audit(not ap.parse_args().single)
