"""Bounded JPEG decode queue. One consumer owns all CUDA operations."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import ctypes as c
import torch
from gpu import Detector


class Slot:
    def __init__(self, lib):
        self.lib = lib
        self.raw = torch.empty(3 * 2560 * 1440, pin_memory=True, dtype=torch.uint8)
        self.wh = (c.c_int * 2)()

    def read(self, path):
        rc = self.lib.load_rgb(str(path), self.raw.data_ptr(), self.raw.numel(), self.wh)
        if rc == 1:
            self.raw = torch.empty(self.wh[0] * self.wh[1] * 3, pin_memory=True, dtype=torch.uint8)
            rc = self.lib.load_rgb(str(path), self.raw.data_ptr(), self.raw.numel(), self.wh)
        if rc:
            raise ValueError(f"Unreadable or unsupported image {path.name}")
        return self, path


def produce(net, paths, workers=2):
    if workers < 1 or workers > 4:
        raise ValueError("Choose 1 to 4 decoders")
    pending = deque()
    todo = iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def push(slot):
            path = next(todo, None)
            if path is not None:
                pending.append(pool.submit(slot.read, path))

        for _ in range(workers + 1):
            push(Slot(net.lib))
        while pending:
            slot, path = pending.popleft().result()
            if net.raw.numel() < slot.raw.numel():
                net.raw = torch.empty(slot.raw.numel(), device="cuda", dtype=torch.uint8)
            net.wh = slot.wh
            net.rgb = slot.raw
            boxes, priority = net.predict(0)  # D2H sync inside predict ends the slot's lifetime
            row = dict(id=path.stem, wh=list(slot.wh), views=[boxes], priority=priority)
            push(slot)
            yield row
