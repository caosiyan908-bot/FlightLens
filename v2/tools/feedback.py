"""Accept only explicitly reviewed photos with byte-identical originals."""

import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile
from risk import V, POLICY, digest
from scheduler import images_at


def yolo_lines(boxes, w, h):
    lines = []
    for box in boxes:
        x, y, r, b, c = box
        if c not in (0, 1) or any(type(v) not in (float, int) or not math.isfinite(v) for v in box):
            raise ValueError("Invalid category or coordinate")
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError("Box outside image")
        lines.append(f"{int(c)} {(r+x)/2/w:.8f} {(b+y)/2/h:.8f} {(r-x)/w:.8f} {(b-y)/h:.8f}\n")
    return "".join(lines)


def ingest(json_path, originals):
    from PIL import Image

    doc = json.loads(json_path.read_text(encoding="utf8"))
    if doc.get("demo") is not False or doc.get("schema") != 1 or not doc["reviewed"]:
        raise ValueError("Only completed live reviews may be imported")
    if doc["policy"] != digest(POLICY):
        raise ValueError("Different model or review policy")
    files = {p.name: p for p in images_at(originals).values()}
    todo = {}
    for review in doc["reviewed"]:
        src = files.get(review["name"])
        if not src or src in todo or review["sha"] != digest(src):
            raise ValueError("Original missing, repeated or changed")
        with Image.open(src) as im:
            if list(im.size) != review["wh"]:
                raise ValueError("Incorrect dimensions")
            todo[src] = yolo_lines(review["boxes"], *im.size)
    root = V / "feedback"
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root, prefix="checked-"))
    (out / "images").mkdir()
    (out / "labels").mkdir()
    for src, labels in todo.items():
        shutil.copyfile(src, out / "images" / src.name)
        (out / "labels" / (src.stem + ".txt")).write_text(labels, encoding="ascii")
    shutil.copyfile(json_path, out / "review.json")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packet", type=Path)
    parser.add_argument("originals", type=Path)
    args = parser.parse_args()
    print(ingest(args.packet, args.originals))
