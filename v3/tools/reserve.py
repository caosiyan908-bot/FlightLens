"""Pin disjoint official train members that were never used to learn the detector."""

from pathlib import Path
import hashlib
from core import R, ROOT, TEST, V, VAL, WORK, digest, images_at, read, save

import argparse, shutil, collections


def prefix(s):
    return s.split("_")[0]


def prepare(images, labels):
    items = images_at(images)
    corpus = read(ROOT / "v2/results/corpus.json")
    block = set(corpus["train_sha256"] + corpus["val_sha256"])
    names = set((ROOT / "v2/train_ids.txt").read_text().splitlines())
    for folder in [VAL, TEST]:
        for f in (folder / "images").glob("*.jpg"):
            block.add(digest(f))
            names.add(f.stem)
    seen = set(prefix(n) for n in names)
    dest = WORK / "reserve"
    for key in ["images", "annotations"]:
        (dest / key).mkdir(exist_ok=True, parents=True)
    lock = R / "reserve.json"
    if lock.exists():
        ids = read(lock)["ids"]
    else:
        keys = sorted(items, key=lambda k: hashlib.sha256(("seed-23:" + k).encode()).hexdigest())
        ids = []
        by_group = collections.Counter()
        for key in keys:
            group = prefix(key)
            if group in seen or by_group[group] >= 40:
                continue
            if not (labels / (key + ".txt")).is_file():
                continue
            if digest(items[key]) in block:
                continue
            ids.append(key)
            by_group[group] += 1
            if len(ids) == 800:
                break
        ids = ids[: len(ids) // 5 * 5]
    if len(ids) < 100:
        raise ValueError("Need a larger unused pool")
    assert not set(ids) & names and not set(map(prefix, ids)) & seen
    hashes = []
    for key in ids:
        src = items[key]
        h = digest(src)
        if h in block:
            raise ValueError("Overlap detected")
        block.add(h)
        hashes.append(h)
        shutil.copyfile(src, dest / "images" / (key + ".jpg"))
        shutil.copyfile(labels / (key + ".txt"), dest / "annotations" / (key + ".txt"))
    assert set(images_at(dest / "images")) == set(ids)
    manifest = dict(
        images=len(ids),
        prefixes=len(set(map(prefix, ids))),
        ids=ids,
        digests=hashes,
        maximum_per_group=40,
        fit_sha256=digest(V / "models/gain.npz"),
    )
    if lock.exists():
        frozen = read(lock)
        if manifest["digests"] != frozen["digests"]:
            raise ValueError("Image contents changed")
    else:
        save(lock, manifest)
    print(len(ids), manifest["prefixes"], digest(lock))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    source = ROOT / "data/VisDrone2019-DET-train"
    ap.add_argument("--images", default=source / "images", type=Path)
    ap.add_argument("--labels", default=source / "annotations", type=Path)
    args = ap.parse_args()
    prepare(args.images, args.labels)
