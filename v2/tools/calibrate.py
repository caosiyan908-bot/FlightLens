"""Lock the thresholds and the review rule on validation data only."""

import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from risk import BASE, POLICY, MODEL, R, digest, features, score, accepted
from matching import match, counts, read_gt, records

PRECISION = 0.85
MIN_HITS = 200


def choose(pairs):
    candidates = []
    for t in np.arange(5, 96) / 100:
        tp = sum(int(ok) for s, ok in pairs if s >= t)
        total = sum(1 for s, _ in pairs if s >= t)
        if tp >= MIN_HITS:
            candidates.append((float(t), tp, tp / total))
    if not candidates:
        raise ValueError("Too few examples to calibrate this group")
    feasible = [c for c in candidates if c[2] >= PRECISION]
    selected = (
        max(feasible, key=lambda c: (c[1], c[2]))
        if feasible
        else max(candidates, key=lambda c: c[2])
    )
    return dict(conf=selected[0], tp=selected[1], precision=selected[2], feasible=bool(feasible))


def main():
    frames = records(R / "val.jsonl")
    assert len(frames) == 548
    labels = []
    observations = [[], []]
    for row in frames:
        gt, void = read_gt(BASE / "data/VisDrone2019-DET-val/annotations" / (row["id"] + ".txt"))
        labels.append((gt, void))
        # Descending score + one-to-one greedy: lower scores cannot change higher-score matches.
        candidates = np.asarray(row["views"][0]).reshape(-1, 7)
        assert np.all(np.diff(candidates[:, 4]) <= 0)
        _, flags = match(candidates, gt, void)
        for b, flag in zip(candidates, flags):
            if flag != -1:
                observations[int(b[5])].append((b[4], flag == 1))
    thresholds = list(map(choose, observations))
    cut = [x["conf"] for x in thresholds]
    rows, targets = [], []
    for frame, (gt, void) in zip(frames, labels):
        pred = np.asarray(accepted(frame, cut)).reshape(-1, 7)
        tp, fp, n = counts(pred, gt, void)[:3]
        targets.append(n - tp + fp)
        rows.append(features(frame))
    X = [list(row.values()) for row in rows]
    reg = ExtraTreesRegressor(
        n_estimators=96,
        max_depth=9,
        min_samples_leaf=5,
        max_features=0.7,
        n_jobs=2,
        random_state=17,
    ).fit(X, targets)
    trees = []
    for estimator in reg.estimators_:
        a = estimator.tree_
        trees.append(
            [
                (
                    [-1, float(a.value[i, 0, 0])]
                    if a.children_left[i] < 0
                    else [
                        int(a.feature[i]),
                        float(a.threshold[i]),
                        int(a.children_left[i]),
                        int(a.children_right[i]),
                    ]
                )
                for i in range(a.node_count)
            ]
        )
    meta = dict(
        schema=1,
        detector_sha256=digest(MODEL),
        calibration="VisDrone2019-DET-val",
        frames=len(rows),
        desired_precision=PRECISION,
        minimum_tp=MIN_HITS,
        thresholds=thresholds,
        cut=cut,
        keys=list(rows[0]),
        trees=trees,
    )
    pred = [score(row, meta) for row in rows]
    assert np.allclose(pred, reg.predict(X), rtol=0, atol=1e-8)
    POLICY.write_text(json.dumps(meta, separators=(",", ":")))
    audit = dict(
        thresholds=thresholds,
        target_precision=PRECISION,
        policy_sha256=digest(POLICY),
        detector_sha256=digest(MODEL),
        validation_frames=len(rows),
        portable_evaluation_matches_sklearn=True,
        feature_importance=dict(zip(meta["keys"], reg.feature_importances_)),
    )
    (R / "calibration.json").write_text(json.dumps(audit, indent=2))
    print(thresholds, digest(POLICY))


if __name__ == "__main__":
    main()
