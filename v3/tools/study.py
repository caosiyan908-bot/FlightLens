"""Aggregate the paired interventions; random is the per-image inclusion expectation."""

import sys
from core import R, ROOT, digest, features, load_policy, metrics, read, save
from gain import FILE, PAIRS, base_pair, select
from learn import collect, measure


import csv


def study(part):
    policy = load_policy()
    frames, folder = collect(part)
    source_feature_policy = digest(FILE)
    assert source_feature_policy == read(R / "fit.json")["gain_sha"]
    frames = select(frames, policy)
    n = len(frames)
    k = round(0.2 * n)
    counts_by_pair = np.stack([measure(r, folder, policy) for r in frames])
    initial = counts_by_pair[:, 0]
    fixed = np.array([PAIRS.index(base_pair(r)) + 1 for r in frames])
    opt = np.array([PAIRS.index(r["pair"]) + 1 for r in frames])
    idx = np.arange(n)

    def order(key):
        return np.array(sorted(range(n), key=lambda i: (-key(frames[i]), frames[i]["id"])))

    def mask(order):
        chosen = np.zeros(n, dtype=int)
        chosen[order[:k]] = 1
        return chosen

    risk = mask(order(lambda r: r["risk"]))
    weak = mask(order(lambda r: features(r)["all_weak"]))
    methods = {
        "single": idx * 0,
        "weak": weak * fixed,
        "v2": risk * fixed,
        "new_selection": mask(order(lambda r: r["fixed_utility"])) * fixed,
        "new_regions": risk * opt,
        "gain": mask(idx) * opt,
    }
    values = {key: counts_by_pair[idx, pairs] for key, pairs in methods.items()}
    values["random"] = initial + (counts_by_pair[idx, fixed] - initial) * (k / n)
    if part == "test":
        reference = read(ROOT / "v2/results/benchmark.json")["metrics"]["priority_tiles"]
        assert (
            int(values["v2"][:, 0].sum()) == reference["tp"]
            and int(values["v2"][:, 1].sum()) == reference["fp"]
        )

    def report(m):
        s = m.sum(0)
        tp, fp, gt = s[:3]
        return dict(
            **metrics(s),
            tp=round(float(tp), 3),
            fp=round(float(fp), 3),
            fn=round(float(gt - tp), 3),
            errors=round(float(gt - tp + fp), 3),
            gt=int(round(gt)),
            small_gt=int(round(s[4]))
        )

    table = {name: report(a) for name, a in values.items()}
    groups = np.array([r["id"].split("_")[0] for r in frames])

    def error(a):
        return a[:, 1] + a[:, 2] - a[:, 0]

    def uncertainty(control):
        # Conditional on these already-fixed sets of selected frames.
        _, g = np.unique(groups, return_inverse=True)
        d = error(values[control]) - error(values["gain"])
        ds = np.bincount(g, weights=d)
        lens = np.bincount(g)
        rng = np.random.default_rng(23)
        b = rng.integers(0, len(ds), (2000, len(ds)))
        return dict(
            n_groups=len(ds),
            improved=int((d > 0).sum()),
            worse=int((d < 0).sum()),
            ties=int((d == 0).sum()),
            difference_per_100=round(float(100 * d.mean()), 2),
            interval_per_100=np.percentile(100 * ds[b].sum(1) / lens[b].sum(1), [2.5, 97.5])
            .round(2)
            .tolist(),
        )

    delta = error(initial) - error(values["gain"])
    result = dict(
        split=part,
        images=n,
        selected=k,
        forwards=n + 2 * k,
        selected_overlap_v2=int(sum(risk[:k])),
        gain_sha=source_feature_policy,
        table=table,
        paired={label: uncertainty(label) for label in ["single", "v2", "weak"]},
        selected_better=int((delta[:k] > 0).sum()),
        selected_worse=int((delta[:k] < 0).sum()),
    )
    if part == "reserve":
        lock = read(R / "reserve.json")
        assert set(lock["ids"]) == {r["id"] for r in frames}
        result["selection_sha"] = digest(R / "reserve.json")
    save(R / (part + "_results.json"), result)
    path = R / (part + "_decisions.csv")
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["image", "expected_net", "v2_risk", "weak_count", "v2_pair", "new_pair"]
            + [z + "_selected" for z in methods]
            + [z + "_" + m for z in values for m in ("tp", "fp", "gt", "small_tp", "small_gt")]
        )
        for j, r in enumerate(frames):
            out.writerow(
                [
                    r["id"],
                    r["utility"],
                    r["risk"],
                    features(r)["all_weak"],
                    "".join(map(str, base_pair(r))),
                    "".join(map(str, r["pair"])),
                ]
                + [int(a[j] > 0) for a in methods.values()]
                + [round(float(v), 3) for a in values.values() for v in a[j, :5]]
            )
    print(part, n, k, result["paired"]["v2"])
    for name, m in table.items():
        print(name, m["errors"], m["fp"], m["fn"], m["f1"], m["small_recall"])


if __name__ == "__main__":
    for part in sys.argv[1:] or ["test", "reserve"]:
        study(part)
