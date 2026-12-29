"""Make offline, paginated review packets. No local server or cloud is involved."""

import argparse
import base64
import csv
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from risk import V, BASE, MODEL, R, POLICY, digest
from scheduler import EXE, read_rows, images_at, load_policy, ranked, refine, merge_tiles

PAGE = 24
OUT = V / "batches"


def prepare_photo(path, expected):
    # WIC uses raw raster coordinates. Remove EXIF orientation and GPS in the preview.
    with Image.open(path) as im:
        if list(im.size) != expected or im.width * im.height > 60000000:
            raise ValueError("Image size mismatch")
        preview = im.convert("RGB")
        preview.thumbnail((2400, 2400))
        buf = io.BytesIO()
        preview.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def item(row, rank, path, boxes, truth=None):
    packet = dict(
        rank=rank,
        name=path.name,
        sha=digest(path),
        risk=round(row["risk"], 2),
        wh=row["wh"],
        weak=sum(b[4] < 0.25 for b in row["views"][0]),
        boxes=boxes,
        thumbnail=prepare_photo(path, row["wh"]),
    )
    if truth:
        import numpy as np
        from matching import read_gt, match

        gt, void = read_gt(truth)
        hits, flags = match(np.asarray(boxes).reshape(-1, 7), gt, void)
        packet.update(status=flags.tolist(), miss=gt[hits < 0].tolist())
    return packet


def publish(rows, dest, n, demo=False):
    data = dict(items=rows, size=n, demo=demo, policy=digest(POLICY))
    if demo:
        data["study"] = json.loads((R / "benchmark.json").read_text())
    doc = (V / "web/index.html").read_text(encoding="utf8")
    for key, source in [("STYLE", "ui.css"), ("CODE", "ui.js")]:
        doc = doc.replace("{{" + key + "}}", (V / "web" / source).read_text(encoding="utf8"))
    data["batch"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    dest.write_text(
        doc.replace("{{DATA}}", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")),
        encoding="utf8",
    )


def replay():
    path = BASE / "data/VisDrone2019-DET-test-dev"
    files = images_at(path / "images")
    rows = ranked(read_rows(R / "adapted.jsonl"), load_policy())
    policy = load_policy()
    extras = read_rows(R / "refined.jsonl")
    sample = []
    # Public test replay only. Fixed ranks instead of selecting by success.
    for i in [
        12,
        46,
        80,
        114,
        153,
        184,
        221,
        254,
        281,
        322,
        374,
        462,
        555,
        702,
        845,
        999,
        1150,
        1345,
        1492,
        1600,
    ]:
        row = rows[i - 1]
        sample.append(
            item(row, i, files[row["id"]], row["base"], path / "annotations" / (row["id"] + ".txt"))
        )
        if i in [184, 46, 221, 322]:
            pred = merge_tiles(row, extras[i - 1], policy)
            before = sample[-1]
            after = item(
                row, i, files[row["id"]], pred, path / "annotations" / (row["id"] + ".txt")
            )
            before["zoomed"] = {k: after[k] for k in ("boxes", "status", "miss")}
    publish(sample, V / "FlightLens.html", len(rows), True)
    # The aggregate-only version is safe to share without embedding benchmark photos.
    publish([], V / "FlightLens-评测.html", len(rows), True)


def batch(path, zoom):
    policy = load_policy()
    files = images_at(path)
    OUT.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="batch-", dir=OUT))
    print("Output:", folder)
    result = folder / "detections.jsonl"
    subprocess.run([EXE, MODEL, path, result, "0", "4"], check=True)
    frames = ranked(read_rows(result), policy)
    if set(files) != {r["id"] for r in frames}:
        raise ValueError("Image list changed during inference")
    k = round(len(frames) * zoom / 100)
    if zoom > 0:
        k = max(1, k)
    extra = refine(frames[:k], files, folder) if k else []
    queue = []
    with (folder / "queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["rank", "image", "estimated_errors_before_zoom", "boxes", "passes"])
        for i, row in enumerate(frames):
            boxes = merge_tiles(row, extra[i], policy) if i < k else row["base"]
            p = files[row["id"]]
            queue.append(item(row, i + 1, p, boxes))
            out.writerow(
                [i + 1, "'" + p.name, round(row["risk"], 2), len(boxes), 3 if i < k else 1]
            )
            if len(queue) == PAGE or i + 1 == len(frames):
                publish(queue, folder / f"review-{i//PAGE+1:03}.html", len(frames))
                queue = []
    print("Open", folder / "review-001.html")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--images", type=Path)
    parser.add_argument("--zoom", type=int, default=0, choices=range(101), metavar="0..100")
    args = parser.parse_args()
    if args.demo:
        replay()
    else:
        batch(args.images.resolve(), args.zoom)
