"""Shared locations and immutable v2 detector inputs."""

from pathlib import Path
import sys, os, json, hashlib

V = Path(__file__).resolve().parents[1]
ROOT = V.parent
WORK = ROOT / ".work/v3"
R = V / "results"
WORK.mkdir(parents=True, exist_ok=True)
R.mkdir(exist_ok=True)
(V / "models").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "v2/tools"))
from risk import MODEL, digest, POLICY, features, score, accepted
from scheduler import load_policy, read_rows, images_at, merge_tiles, EXE, ranked
from matching import metrics, counts, read_gt, match, KEYS


def save(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


TEST = ROOT / "data/VisDrone2019-DET-test-dev"
VAL = ROOT / "data/VisDrone2019-DET-val"


def trt_runtime():
    import torch

    native = WORK / "trt"
    if (native / "tensorrt_bindings").is_dir():
        sys.path.insert(0, str(native))
        os.environ["PATH"] = os.pathsep.join(
            [
                str(native / "tensorrt_libs"),
                str(Path(torch.__file__).parent / "lib"),
                os.environ["PATH"],
            ]
        )
        import tensorrt_bindings as trt
    else:
        import tensorrt as trt
    return trt
