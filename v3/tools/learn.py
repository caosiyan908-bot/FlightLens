"""Reconstruct four candidate views for replay, with range and identity checks."""

from core import (
    MODEL,
    POLICY,
    R,
    ROOT,
    TEST,
    VAL,
    WORK,
    accepted,
    counts,
    digest,
    load_policy,
    merge_tiles,
    ranked,
    read,
    read_gt,
    read_rows,
    save,
)
from gain import FILE, PAIRS, Predictor, describe, serialize


import numpy as np


def matrix(boxes):
    return np.asarray(boxes, dtype=float).reshape(-1, 7)


def collect(part):
    if part == "test":
        rows = ranked(read_rows(ROOT / "v2/results/adapted.jsonl"), load_policy())
        first = read_rows(ROOT / "v2/results/refined.jsonl")
        second = read_rows(R / "refined.jsonl")
        for r, a, b in zip(rows, first, second, strict=True):
            assert a["wh"] == b["wh"] == r["wh"] and a["id"] == b["id"] == r["id"]
            p = sorted(range(1, 5), key=lambda k: -r["priority"][k - 1])[:2]
            rest = sorted(set(range(1, 5)) - set(p))
            for k, boxes in zip(p + rest, a["tiles"] + b["tiles"], strict=True):
                assert all(int(x[6]) == k for x in boxes)
                r["views"][k] = boxes
        folder = TEST
    else:
        if part == "val":
            folder = VAL
        else:
            folder = WORK / "reserve"
        rows = read_rows(R / (part + "4.jsonl"))
        assert len(rows) == (548 if part == "val" else len(read(R / "reserve.json")["ids"]))
        assert all(r["mask"] == 15 for r in rows)
    return rows, folder


def outcome(r, pair, policy):
    if not pair:
        return r["base"]
    extra = {"wh": r["wh"], "id": r["id"], "tiles": [r["views"][k] for k in pair]}
    return merge_tiles(r, extra, policy)


def measure(row, folder, policy):
    gt, void = read_gt(folder / "annotations" / (row["id"] + ".txt"))
    return np.stack(
        [counts(matrix(outcome(row, pair, policy)), gt, void) for pair in [None] + PAIRS]
    )


def fit():
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.model_selection import GroupKFold

    policy = load_policy()
    rows, folder = collect("val")
    X = []
    Y = []
    groups = []
    for r in rows:
        r["base"] = accepted(r, policy["cut"])
        m = measure(r, folder, policy)
        X.extend(describe(r))
        Y.extend(m[1:, :2] - m[0, :2])
        groups.extend([r["id"].split("_")[0]] * len(PAIRS))
    X = np.array(X)
    Y = np.array(Y)

    def fit_model(x, y):
        return ExtraTreesRegressor(
            n_estimators=112,
            max_features=0.65,
            max_depth=12,
            min_samples_leaf=12,
            random_state=23,
            n_jobs=3,
        ).fit(x, y)

    pred = np.zeros(Y.shape, dtype=float)
    for train, test in GroupKFold(n_splits=5).split(X, Y, groups):
        pred[test] = fit_model(X[train], Y[train]).predict(X[test])
    model = fit_model(X, Y)
    roots, nodes = serialize(model)
    np.savez_compressed(
        FILE, detector=digest(MODEL), policy=digest(POLICY), roots=roots, nodes=nodes
    )
    assert np.allclose(model.predict(X), Predictor().predict(X), atol=1e-9)
    data = dict(
        images=len(rows),
        pairs=len(X),
        group_count=len(set(groups)),
        group_folds=5,
        unseen_pair_mae=np.abs(Y - pred).mean(axis=0).tolist(),
        validation_only=True,
        source_sha=digest(R / "val4.jsonl"),
        detector=digest(MODEL),
        policy=digest(POLICY),
        gain_sha=digest(FILE),
        export_equivalence=True,
    )
    print(data)
    save(R / "fit.json", data)


if __name__ == "__main__":
    fit()
