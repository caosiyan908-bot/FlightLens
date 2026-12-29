"""Train a compact two-class detector on a pinned subset of official train."""

from pathlib import Path
import argparse, json, os, shutil, hashlib
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "v2"
WORK = ROOT / ".work/v2"
LABELS = {1: 0, 2: 0, 4: 1, 5: 1, 6: 1, 9: 1}


def prepare(source, split, names):
    out = WORK / "corpus"
    images = out / "images" / split
    labels = out / "labels" / split
    for target in [images, labels]:
        target.mkdir(exist_ok=True, parents=True)
    stats = [0, 0]
    digests = []
    for stem in names:
        img = source / "images" / (stem + ".jpg")
        with Image.open(img) as im:
            w, h = im.size
        digests.append(hashlib.sha256(img.read_bytes()).hexdigest())
        if (
            not (images / img.name).exists()
            or hashlib.sha256((images / img.name).read_bytes()).hexdigest() != digests[-1]
        ):
            shutil.copyfile(img, images / img.name)
        records = []
        for s in (
            (source / "annotations" / (stem + ".txt")).read_text(encoding="utf-8-sig").splitlines()
        ):
            if not s.strip():
                continue
            x, y, b, d, ok, c = map(int, s.split(",")[:6])
            if not ok or c not in LABELS:
                continue
            l, r = max(0, x), min(w, x + b)
            u, v = max(0, y), min(h, y + d)
            if r <= l or v <= u:
                continue
            stats[LABELS[c]] += 1
            records.append(
                f"{LABELS[c]} {(l+r)/(2*w):.7f} {(u+v)/(2*h):.7f} {(r-l)/w:.7f} {(v-u)/h:.7f}"
            )
        (labels / (stem + ".txt")).write_text("\n".join(records))
    assert set(p.stem for p in images.glob("*.jpg")) == set(names)
    print(split, len(names), stats, flush=True)
    return digests, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "data/VisDrone2019-DET-train")
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    for folder in [WORK, V / "models", V / "results", ROOT / ".work/yolo"]:
        folder.mkdir(exist_ok=True, parents=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".work/yolo")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".work/mpl")
    val = ROOT / "data/VisDrone2019-DET-val"
    selected = (V / "train_ids.txt").read_text().splitlines()
    names = sorted(p.stem for p in (val / "images").glob("*.jpg"))
    assert len(names) == 548 and len(set(selected)) == 1280
    hashes, counts = prepare(args.train, "train", selected)
    vh, vc = prepare(val, "val", names)
    assert not set(hashes) & set(vh)
    manifest = dict(
        train_images=len(hashes),
        train_counts=counts,
        val_images=len(vh),
        val_counts=vc,
        train_sha256=hashes,
        val_sha256=vh,
    )
    (V / "results/corpus.json").write_text(json.dumps(manifest, indent=2))
    yaml = WORK / "dataset.yaml"
    yaml.write_text(
        f"path: {(WORK/'corpus').as_posix()}\ntrain: images/train\nval: images/val\nnames: [person, vehicle]\n"
    )
    ckpt = ROOT / "models/yolo11n.pt"
    assert (
        hashlib.sha256(ckpt.read_bytes()).hexdigest()
        == "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    )
    os.chdir(WORK)
    shutil.copyfile(ckpt, ckpt.name)
    import torch, cv2

    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    from ultralytics import YOLO

    model = YOLO(ckpt.name)
    model.train(
        data=str(yaml),
        project=str(WORK / "trainruns"),
        name=args.name,
        exist_ok=False,
        imgsz=640,
        epochs=args.epochs,
        device=0,
        batch=8,
        workers=0,
        cache="ram",
        freeze=10,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.1,
        warmup_epochs=1.0,
        nbs=24,
        cos_lr=True,
        mosaic=0.25,
        close_mosaic=2,
        scale=0.4,
        translate=0.1,
        fliplr=0.5,
        seed=17,
        amp=True,
        plots=False,
        save=True,
        verbose=False,
        patience=6,
    )
    shutil.copyfile(model.trainer.best, V / "models/aerial.pt")
    shutil.copyfile(model.trainer.save_dir / "results.csv", V / "results/training.csv")


if __name__ == "__main__":
    main()
