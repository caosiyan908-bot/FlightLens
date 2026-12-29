"""TensorRT execution with a fused CUDA input path and the reference WIC + NMS code."""

import ctypes as c
import time
import numpy as np
import torch
from core import V, read, digest, MODEL, trt_runtime

P = c.c_void_p
I = c.c_int


def _bind():
    lib = c.CDLL(str(V / "bin/vision.dll"))
    lib.load_rgb.argtypes = [c.c_wchar_p, P, c.c_size_t, P]
    lib.prepare_gpu.argtypes = [P, P, P, I, I, I, P]
    lib.prepare_cpu.argtypes = [P, P, I, I, I]
    lib.post.argtypes = [P, I, I, I, P, P]
    return lib


class Detector:
    def __init__(self, precision="fp16"):
        self.lib = _bind()
        trt = trt_runtime()
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        path = V / "models" / (precision + ".engine")
        meta = read(path.with_suffix(".json"))
        if (
            meta["plan"] != digest(path)
            or meta["detector"] != digest(MODEL)
            or meta["version"] != trt.__version__
            or meta["gpu"] != torch.cuda.get_device_name(0)
        ):
            raise ValueError("Device, model, library or engine mismatch. Rebuild the local plan.")
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError("Cannot deserialize engine")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.input = torch.empty((1, 3, 640, 640), device="cuda", dtype=torch.float32)
        self.output = torch.empty((1, 6, 8400), device="cuda", dtype=torch.float32)
        for name, tensor in [("images", self.input), ("output0", self.output)]:
            if (
                tuple(self.engine.get_tensor_shape(name)) != tuple(tensor.shape)
                or self.engine.get_tensor_dtype(name) != trt.float32
            ):
                raise RuntimeError("Unexpected input or output")
            if not self.ctx.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError("Failed to bind buffers")
        self.results = torch.empty(self.output.shape, dtype=torch.float32, pin_memory=True)
        self.boxes = np.empty((8400, 7), dtype=np.float32)
        self.weights = np.empty(4, dtype=np.float32)
        self.wh = (I * 2)()
        self._grow(3 * 2560 * 1440)
        self.reference = torch.empty(self.input.shape, dtype=torch.float32, pin_memory=True)
        torch.cuda.synchronize()

    def _grow(self, n):
        self.rgb = torch.empty(n, pin_memory=True, dtype=torch.uint8)
        self.raw = torch.empty(n, device="cuda", dtype=torch.uint8)

    def load(self, path):
        rc = self.lib.load_rgb(str(path), self.rgb.data_ptr(), self.rgb.numel(), self.wh)
        if rc == 1:
            self._grow(3 * self.wh[0] * self.wh[1])
            rc = self.lib.load_rgb(str(path), self.rgb.data_ptr(), self.rgb.numel(), self.wh)
        if rc:
            raise ValueError(f"Cannot decode {path.name}: {rc}")

    def pack(self, view):
        rc = self.lib.prepare_gpu(
            self.rgb.data_ptr(),
            self.raw.data_ptr(),
            self.input.data_ptr(),
            *self.wh,
            view,
            self.stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"CUDA input error {rc}")

    def compare_pack(self, view):
        self.pack(view)
        rc = self.lib.prepare_cpu(self.rgb.data_ptr(), self.reference.data_ptr(), *self.wh, view)
        if rc:
            raise RuntimeError("CPU transform failed")
        self.stream.synchronize()
        return float(np.max(np.abs(self.input.cpu().numpy() - self.reference.numpy())))

    def predict(self, view):
        with torch.cuda.stream(self.stream):
            self.pack(view)
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            self.results.copy_(self.output, non_blocking=True)
        self.stream.synchronize()
        n = self.lib.post(
            self.results.data_ptr(),
            *self.wh,
            view,
            self.boxes.ctypes.data,
            self.weights.ctypes.data,
        )
        if n < 0:
            raise ValueError(f"Non-finite prediction or decoder failure {n}")
        return self.boxes[:n].tolist(), self.weights.tolist()

    def full(self, path):
        start = time.perf_counter_ns()
        self.load(path)
        ready = time.perf_counter_ns()
        boxes, priority = self.predict(0)
        stop = time.perf_counter_ns()
        return dict(
            id=path.stem,
            wh=list(self.wh),
            views=[boxes],
            priority=priority,
            ms=(stop - ready) / 1e6,
            total_ms=(stop - start) / 1e6,
        )

    def tiles(self, path, pair):
        self.load(path)
        return dict(id=path.stem, wh=list(self.wh), tiles=[self.predict(k)[0] for k in pair])
