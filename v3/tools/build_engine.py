"""Build a device-local fixed-shape TensorRT plan from the vetted two-class ONNX model."""

from core import MODEL, V, digest, save, trt_runtime

import argparse, time


def build(precision):
    import torch

    trt = trt_runtime()
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse(MODEL.read_bytes()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 768 << 20)
    config.builder_optimization_level = 2
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("Unsupported GPU")
        config.set_flag(trt.BuilderFlag.FP16)
    t = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    file = V / "models" / (precision + ".engine")
    file.write_bytes(bytes(plan))
    meta = dict(
        detector=digest(MODEL),
        plan=digest(file),
        gpu=torch.cuda.get_device_name(0),
        version=trt.__version__,
        precision=precision,
        bytes=file.stat().st_size,
        build_seconds=round(time.perf_counter() - t, 2),
    )
    save(file.with_suffix(".json"), meta)
    print(meta, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("precision", choices=["fp16", "fp32"], nargs="+")
    for p in ap.parse_args().precision:
        build(p)
