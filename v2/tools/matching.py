"""Two-group VisDrone diagnostic. All metrics derive from saved detections and labels."""

import json
import numpy as np

GROUPS = {1: 0, 2: 0, 4: 1, 5: 1, 6: 1, 9: 1}
KEYS = [
    "tp",
    "fp",
    "gt",
    "small_tp",
    "small_gt",
    "person_tp",
    "person_gt",
    "vehicle_tp",
    "vehicle_gt",
    "ignored",
]


def read_gt(file):
    gt = []
    void = []
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        x, y, w, h, valid, c, *_ = map(int, line.strip().rstrip(",").split(","))
        if w <= 0 or h <= 0:
            continue
        if valid == 0 or c in (0, 11):
            void.append([x, y, x + w, y + h])
        elif c in GROUPS:
            gt.append([x, y, x + w, y + h, GROUPS[c]])
    return np.asarray(gt, dtype=float).reshape(-1, 5), np.asarray(void, dtype=float).reshape(-1, 4)


def area(a):
    return (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])


def overlap(a, b, ioa=False):
    xy = np.minimum(a[:, None, 2:4], b[None, :, 2:4]) - np.maximum(a[:, None, :2], b[None, :, :2])
    inter = np.maximum(xy, 0).prod(axis=2)
    den = area(a)[:, None] if ioa else area(a)[:, None] + area(b)[None, :] - inter
    return inter / np.maximum(den, 1e-9)


def match(pred, gt, void):
    # Confidence-ordered greedy assignment, at most one TP per ground truth.
    sim = overlap(pred, gt)
    sim[pred[:, None, 5] != gt[None, :, 4]] = 0
    skipped = (overlap(pred, void, True) >= 0.5).any(axis=1)
    hits = np.full(len(gt), -1, int)
    flags = np.zeros(len(pred), int)
    for i, line in enumerate(sim):
        j = line.argmax() if len(gt) else None
        if j is not None and line[j] >= 0.5:
            hits[j] = i
            flags[i] = 1
            sim[:, j] = 0
        elif skipped[i]:
            flags[i] = -1
    return hits, flags


def counts(pred, gt, void):
    hits, flags = match(pred, gt, void)
    small = area(gt) < 32**2
    person = gt[:, 4] == 0
    hit = hits >= 0
    return np.array(
        [
            hit.sum(),
            (flags == 0).sum(),
            len(gt),
            (hit & small).sum(),
            small.sum(),
            (hit & person).sum(),
            person.sum(),
            (hit & ~person).sum(),
            (~person).sum(),
            (flags == -1).sum(),
        ]
    )


def metrics(x):
    tp, fp, n, st, sn, pt, pn, vt, vn, _ = x
    values = [
        tp / max(tp + fp, 1),
        tp / max(n, 1),
        2 * tp / max(n + tp + fp, 1),
        st / max(sn, 1),
        pt / max(pn, 1),
        vt / max(vn, 1),
    ]
    return dict(
        zip(
            ["precision", "recall", "f1", "small_recall", "person_recall", "vehicle_recall"],
            [round(float(v) * 100, 3) for v in values],
        )
    )


def records(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
