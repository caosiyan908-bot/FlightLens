"""Run the same two-class checkpoint at fixed square input sizes. No labels are read here."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".work/v4"
WEIGHTS = ROOT / "v2/models/aerial.pt"
SPLITS = {"val": ("val", 548), "test": ("test-dev", 1610), "reserve": ("train", 795)}
SIZES = (640, 1280, 1600, 1920)


def dataset(split):
    path = ROOT / "data" / ("VisDrone2019-DET-" + SPLITS[split][0])
    if split == "reserve" and not path.is_dir():
        path = ROOT / ".work/v3/reserve"
    return path


def files(split):
    base = dataset(split) / "images"
    if split == "reserve":
        manifest = json.loads((ROOT / "v3/results/reserve.json").read_text())
        images = sorted(base / (name + ".jpg") for name in manifest["ids"])
    else:
        images = sorted(base.glob("*.jpg"))
    if len(images) != SPLITS[split][1] or not all(p.is_file() for p in images):
        raise ValueError(f"Incomplete {split} in {base}: expected {SPLITS[split][1]} JPEGs")
    return images


def setup(weights, device):
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE / "config"))
    if not weights.is_file():
        raise FileNotFoundError(f"Missing locally trained two-class checkpoint: {weights}")
    import cv2
    import torch
    from ultralytics import YOLO

    cv2.setNumThreads(0)
    torch.set_num_threads(3)
    net = YOLO(str(weights))
    if net.names != {0: "person", 1: "vehicle"}:
        raise ValueError("Expected [person, vehicle] in this order")
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Select --device cpu for local use.")
    return net


def infer(net, batch, side, device):
    import numpy as np
    import cv2
    images = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR |
                           cv2.IMREAD_IGNORE_ORIENTATION) for b in batch]
    if any(im is None for im in images):
        raise ValueError("Unreadable input image")
    results = net.predict(images, imgsz=side, device=device, half=device != "cpu",
                          conf=0.05, iou=0.50, max_det=1000, rect=False,
                          augment=False, save=False, verbose=False)
    return [(list(reversed(r.orig_shape)), r.boxes.data.float().cpu().tolist()) for r in results]


def generate(net, split, side, images, args):
    import torch
    import ultralytics

    target = CACHE / f"{split}-{side}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    warm = [p.read_bytes() for p in images[:args.batch]]
    for _ in range(2):
        infer(net, warm, side, args.device)
    tmp = target.with_suffix(".partial")
    start = time.perf_counter()
    with tmp.open("w", encoding="utf8") as stream:
        for k in range(0, len(images), args.batch):
            group = images[k:k+args.batch]
            batch = [p.read_bytes() for p in group]
            predictions = infer(net, batch, side, args.device)
            for p, data, (wh, boxes) in zip(group, batch, predictions, strict=True):
                row = dict(id=p.stem, sha=hashlib.sha256(data).hexdigest(), wh=wh, boxes=boxes)
                print(json.dumps(row, separators=(",", ":")), file=stream)
    seconds = time.perf_counter() - start
    info = dict(split=split, side=side, frames=len(images), seconds=round(seconds, 3),
                batch=args.batch, fp16=args.device != "cpu",
                device="cpu" if args.device == "cpu" else torch.cuda.get_device_name(int(args.device)),
                torch=torch.__version__, ultralytics=ultralytics.__version__,
                checkpoint=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
    target.with_suffix(".json").write_text(json.dumps(info, indent=2))
    tmp.replace(target)
    print(info, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", choices=SPLITS)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.batch < 1:
        ap.error("--batch must be positive")
    sizes = SIZES
    if args.split != "val":
        config = json.loads((CACHE / "policy.json").read_text())
        sizes = sorted({640, config["size"]})
        if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != config["checkpoint"]:
            raise ValueError("Weights changed after validation")
    images = files(args.split)
    net = setup(WEIGHTS, args.device)
    for side in sizes:
        generate(net, args.split, side, images, args)


if __name__ == "__main__":
    main()
