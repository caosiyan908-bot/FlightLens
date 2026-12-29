"""Measure batch throughput on a fixed, predecoded sample. CUDA device 0."""
import hashlib
import json
import statistics
import time
from predict import CACHE, WEIGHTS, files, setup


def main():
    policy = json.loads((CACHE / "policy.json").read_text())
    if policy["checkpoint"] != hashlib.sha256(WEIGHTS.read_bytes()).hexdigest():
        raise ValueError("Checkpoint mismatch")
    model = setup(WEIGHTS, "0")
    import cv2
    import numpy as np
    import torch

    src = files("test")
    sample = [src[i * len(src) // 128] for i in range(128)]
    images = [cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for p in sample]
    sizes = sorted({640, policy["size"]})
    trials = {s: [] for s in sizes}

    def run(group, size):
        results = model.predict(group, imgsz=size, device="0", half=True, rect=False,
                                conf=0.05, iou=0.5, max_det=1000, augment=False,
                                save=False, verbose=False)
        return [r.boxes.data.float().cpu().tolist() for r in results]

    for repeat in range(6):
        for size in sizes[::(-1)**repeat]:
            for _ in range(3):
                run(images[:4], size)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i in range(0, len(images), 4):
                run(images[i:i+4], size)
            torch.cuda.synchronize()
            trials[size].append(round(1000 * (time.perf_counter() - start) / len(images), 4))
    report = dict(checkpoint=policy["checkpoint"], gpu=torch.cuda.get_device_name(0),
                  frames=len(images), batch=4, fp16=True, ms_per_image=trials,
                  median_ms={s: round(statistics.median(t), 4) for s, t in trials.items()})
    (CACHE / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
