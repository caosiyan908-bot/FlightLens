"""Predict intervention effects from observable full-frame candidates, never annotated boxes."""

import itertools, math
import numpy as np
from core import V, MODEL, POLICY, features, digest, read, score, accepted

PAIRS = list(itertools.combinations(range(1, 5), 2))
FILE = V / "models/gain.npz"


def base_pair(r):
    return tuple(sorted(sorted(range(1, 5), key=lambda k: -r["priority"][k - 1])[:2]))


def describe(r):
    w, h = r["wh"]
    buckets = [[] for _ in range(4)]
    for b in r["views"][0]:
        idx = int(b[0] + b[2] >= w) + 2 * int(b[1] + b[3] >= h)
        buckets[idx].append(b)
    ctx = list(features(r).values())
    details = []
    for a, b in PAIRS:
        union = buckets[a - 1] + buckets[b - 1]
        pair = list(features({"wh": [w, h], "views": [union]}).values())
        px, py = r["priority"][a - 1], r["priority"][b - 1]
        loc = [len(buckets[a - 1]), len(buckets[b - 1])]
        # Spatial pair indicators and counts near crop edges.
        geom = [
            min(px, py),
            max(px, py),
            min(loc),
            max(loc),
            sum(loc) / max(1, len(r["views"][0])),
            sum(k <= 2 for k in [a, b]),
            int(a % 2 == b % 2),
            int((a, b) in [(1, 4), (2, 3)]),
            sum(abs(x[0] + x[2] - w) < 0.12 * w or abs(x[1] + x[3] - h) < 0.12 * h for x in union),
        ]
        details.append(ctx + pair + geom)
    return details


def serialize(estimator):
    # Dense tree table with absolute node offsets. Allow no pickle loading.
    parts = []
    roots = []
    offset = 0
    for tree in estimator.estimators_:
        t = tree.tree_
        roots.append(offset)
        part = np.column_stack(
            [
                t.feature,
                t.threshold,
                t.children_left + offset,
                t.children_right + offset,
                t.value[:, :, 0],
            ]
        )
        offset += len(part)
        parts.append(part)
    return np.array(roots), np.vstack(parts)


class Predictor:
    def __init__(self):
        with np.load(FILE, allow_pickle=False) as f:
            if str(f["detector"]) != digest(MODEL) or str(f["policy"]) != digest(POLICY):
                raise ValueError("Incompatible detector or operating point")
            self.roots = f["roots"]
            self.nodes = f["nodes"]

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        pred = []
        for a in range(0, len(X), 1024):
            x = X[a : a + 1024]
            idx = np.broadcast_to(self.roots, (len(x), len(self.roots))).copy()
            for _ in range(32):
                entry = self.nodes[idx]
                active = entry[:, :, 0] >= 0
                if not active.any():
                    break
                k = entry[:, :, 0].astype(int).clip(min=0)
                go = x[np.arange(len(x))[:, None], k] <= entry[:, :, 1]
                idx = np.where(active, np.where(go, entry[:, :, 2], entry[:, :, 3]), idx).astype(
                    int
                )
            else:
                raise ValueError("Invalid tree depth")
            pred.append(self.nodes[idx, 4:6].mean(axis=1))
        return np.concatenate(pred)


def select(frames, policy, weight=1.0):
    model = Predictor()
    X = [x for r in frames for x in describe(r)]
    deltas = model.predict(X).reshape(len(frames), len(PAIRS), 2)
    for r, d in zip(frames, deltas, strict=True):
        utilities = d[:, 0] * weight - d[:, 1]
        j = int(utilities.argmax())
        r["base"] = accepted(r, policy["cut"])
        r["risk"] = score(features(r), policy)
        r["pair"] = PAIRS[j]
        r["utility"] = float(utilities[j])
        r["change"] = [float(x) for x in d[j]]
        r["fixed_utility"] = float(utilities[PAIRS.index(base_pair(r))])
    return sorted(frames, key=lambda r: (-r["utility"], r["id"]))
