"""Portable queue scoring. Only raw detector outputs are used at inference."""

import math
import struct
import hashlib
from pathlib import Path

V = Path(__file__).resolve().parents[1]
BASE = V.parent
R = V / "results"
MODEL = V / "models/aerial.onnx"
POLICY = V / "models/review.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted(frame, thresholds):
    return [b for b in frame["views"][0] if b[4] >= thresholds[int(b[5])]]


def features(frame):
    """Scores are detector evidence, not probabilities of a correct detection."""
    boxes = frame["views"][0]
    w, h = frame["wh"]
    data = {}
    for group, name in [(None, "all"), (0, "person"), (1, "vehicle")]:
        candidates = [b for b in boxes if group is None or b[5] == group]
        spans = [
            math.sqrt(max(0, (b[2] - b[0]) * (b[3] - b[1]))) * 640 / max(w, h) for b in candidates
        ]
        scores = [b[4] for b in candidates]
        n = max(1, len(candidates))
        data[name + "_count"] = len(candidates)
        data[name + "_weak"] = sum(s < 0.25 for s in scores)
        data[name + "_tiny_weak"] = sum(s < 0.25 and d < 12 for s, d in zip(scores, spans))
        data[name + "_low"] = sum(s < 0.1 for s in scores)
        data[name + "_good"] = sum(s >= 0.5 for s in scores)
        data[name + "_tiny"] = sum(d < 12 for d in spans)
        data[name + "_small"] = sum(d < 20 for d in spans)
        data[name + "_span"] = sum(spans) / n
        data[name + "_score"] = sum(scores) / n
        data[name + "_ambiguity"] = sum(4 * s * (1 - s) for s in scores)
        data[name + "_density"] = sum(20 / max(4, d) for d in spans)
        data[name + "_spread"] = len(
            {(int(2 * (b[0] + b[2]) / w), int(2 * (b[1] + b[3]) / h)) for b in candidates}
        )
    return data


def score(features_dict, policy):
    # Mirror sklearn's float32 input conversion; no pickle or ML runtime on reviewers' PCs.
    xs = [struct.unpack("f", struct.pack("f", features_dict[k]))[0] for k in policy["keys"]]
    total = 0.0
    for nodes in policy["trees"]:
        i = 0
        while nodes[i][0] != -1:
            k, threshold, left, right = nodes[i]
            i = left if xs[k] <= threshold else right
        total += nodes[i][1]
    return total / len(policy["trees"])
