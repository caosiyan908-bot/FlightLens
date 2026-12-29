"""Export the locally trained checkpoint; never loads arbitrary user-supplied pickles."""

from pathlib import Path
import hashlib


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    from ultralytics import YOLO
    import onnx

    pt = Path("v2/models/aerial.pt")
    net = YOLO(str(pt)).model.float().eval().fuse()
    head = net.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    inp = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        for _ in range(2):
            assert net(inp).shape == (1, 6, 8400)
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
