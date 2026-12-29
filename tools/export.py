"""Export the released COCO checkpoint; never loads arbitrary user-supplied pickles."""

from pathlib import Path
import hashlib
import urllib.request


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    from ultralytics import YOLO
    import onnx

    pt = Path("models/yolo11n.pt")
    pt.parent.mkdir(exist_ok=True)
    if not pt.exists():
        urllib.request.urlretrieve(
            "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt", pt
        )
    if checksum(pt) != "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1":
        raise ValueError("Unexpected weights")
    net = YOLO(str(pt)).model.float().eval().fuse()
    head = net.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    inp = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        for _ in range(2):
            assert net(inp).shape == (1, 84, 8400)
        out = pt.with_suffix(".onnx")
        torch.onnx.export(
            net,
            inp,
            str(out),
            input_names=["images"],
            output_names=["output0"],
            opset_version=17,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(out))
    print("onnx", checksum(out))


if __name__ == "__main__":
    main()
