"""Check raw ONNX vs PyTorch before NMS on a fixed, stratified sample of frames."""

import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO


def main():
    torch.set_num_threads(4)
    net = YOLO("v2/models/aerial.pt").model.float().eval().fuse()
    head = net.model[-1]
    head.export = True
    head.format = "onnx"
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    session = ort.InferenceSession("v2/models/aerial.onnx", opt, providers=["CPUExecutionProvider"])
    files = sorted(Path("data/VisDrone2019-DET-val/images").glob("*.jpg"))
    err = []
    for i in np.linspace(0, len(files) - 1, 12, dtype=int):
        im = cv2.imread(str(files[i]))[:, :, ::-1]
        h, w = im.shape[:2]
        s = 640 / max(w, h)
        x, y = round(w * s), round(h * s)
        pad = np.full((640, 640, 3), 114, np.uint8)
        j, k = (640 - y) // 2, (640 - x) // 2
        pad[j : j + y, k : k + x] = cv2.resize(im, (x, y))
        inp = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], np.float32) / 255.0
        with torch.inference_mode():
            pt = net(torch.from_numpy(inp)).numpy()
        ox = session.run(None, {"images": inp})[0]
        err.append(
            [float(np.abs(pt[:, :4] - ox[:, :4]).max()), float(np.abs(pt[:, 4:] - ox[:, 4:]).max())]
        )
    coords, score = np.max(err, axis=0)
    result = dict(
        samples=len(err),
        max_abs_box_px=coords,
        max_abs_score=score,
        torch=torch.__version__,
        ort=ort.__version__,
    )
    print(result)
    assert coords < 0.1 and score < 0.001
    Path("v2/results/export_check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
