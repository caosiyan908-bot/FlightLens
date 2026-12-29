"""Offline audit of published per-image counts. Needs only the standard library."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "v4/results"
FIELDS = "tp fp gt small_tp small_gt person_tp person_gt vehicle_tp vehicle_gt ignored boxes".split()
MODES = ("base", "standard", "precise")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf8"))


def verify(c):
    require(all(v >= 0 for v in c.values()), "Negative count")
    require(c["tp"] + c["fp"] + c["ignored"] == c["boxes"], "Unaccounted detections")
    for key in ["gt", "tp"]:
        require(c[key] == c["person_"+key] + c["vehicle_"+key], "Class counts differ")
        require(c["small_"+key] <= c[key], "Small count exceeds total")
    for label in ["", "small_", "person_", "vehicle_"]:
        require(c[label+"tp"] <= c[label+"gt"], "Too many matches")
    require(c["tp"]-c["small_tp"] <= c["gt"]-c["small_gt"], "Invalid large count")


def summary(rows):
    c = {key: sum(row[key] for row in rows) for key in FIELDS}
    tp, fp, gt = c["tp"], c["fp"], c["gt"]

    def pct(n, d):
        return round(100 * (n / max(1, d)), 3)

    c.update(fn=gt-tp, empty=sum(r["boxes"] == 0 for r in rows),
             precision=pct(tp, tp+fp), recall=pct(tp, gt), f1=pct(2*tp, gt+tp+fp))
    for label in ["small", "person", "vehicle"]:
        c[label+"_recall"] = pct(c[label+"_tp"], c[label+"_gt"])
    return c


def audit(name, n, policy):
    expected = load(name)
    with (RESULTS / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    ids = [r["image"] for r in raw]
    require(len(set(ids)) == n == len(ids), "Duplicate or missing images")
    if name == "reserve":
        ref = json.loads((ROOT / "v3/results/reserve.json").read_text())
        require(set(ids) == set(ref["ids"]), "Wrong holdout")
        train = set((ROOT / "v2/train_ids.txt").read_text().splitlines())
        require(not train.intersection(ids), "Training sample included")
    runs = expected["runs"]
    require([x["side"] for x in runs] == [640, policy["size"]], "Wrong sizes")
    for run in runs:
        require(run["frames"] == n and run["split"] == name, "Wrong run")
        for field in ("batch", "device", "fp16", "checkpoint", "torch", "ultralytics"):
            require(run[field] == policy["grid"][0]["run"][field], field)
    for key in MODES:
        rows = [{f: int(row[key+"_"+f]) for f in FIELDS} for row in raw]
        for i, c in enumerate(rows):
            verify(c)
            for f in ("gt", "small_gt", "person_gt", "vehicle_gt"):
                require(c[f] == int(raw[i]["base_"+f]), "Ground truths changed")
            if key == "precise":
                for f in ("tp", "fp", "boxes"):
                    require(c[f] <= int(raw[i]["standard_"+f]), "Unexpected threshold effect")
        result = summary(rows)
        require(result == expected["profiles"][key], f"{name} {key} differs")
        print(f"{name:7} {key:9}", {k: result[k] for k in
              ("precision", "recall", "f1", "small_recall", "fn", "fp")})
    return set(ids)


def main():
    policy = load("policy")
    grid = policy["grid"]
    require([r["run"]["side"] for r in grid] == [640, 1280, 1600, 1920], "Grid changed")
    for row in grid:
        run = row["run"]
        require(run["frames"] == 548 and run["split"] == "val"
                and run["checkpoint"] == policy["checkpoint"], "Validation mismatch")
    best = max(grid, key=lambda r: (r["metrics"]["f1"], -r["run"]["side"]))
    require(best["run"]["side"] == policy["size"], "Wrong validation choice")
    require(policy["profiles"] == {"standard": [0.25, 0.25], "precise": [0.56, 0.52]},
            "Released thresholds changed")
    test = audit("test", 1610, policy)
    reserve = audit("reserve", 795, policy)
    require(not test.intersection(reserve), "Overlapping ID")
    timing = load("timing")
    require(timing["checkpoint"] == policy["checkpoint"], "Timing weights differ")
    for side, trials in timing["ms_per_image"].items():
        require(len(trials) == 6 and min(trials) > 0 and
                round(statistics.median(trials), 4) == timing["median_ms"][side], "Timing mismatch")
    print("OK: 2,405 images / 3 profiles. Counts only; no model inference.")


if __name__ == "__main__":
    main()
