"""Time BF16 row extrema on the Vulkan device, including a float32-buffer bridge.

Run unchanged against main and this branch:
    python benchmark/benchmark_bf16_extrema.py --out extrema.json
Use TORCHVULKAN_EMULATE=1 to exercise emulated BF16 storage.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torchvulkan


def measure(fn, iters):
    deadline = time.perf_counter() + 0.5
    while time.perf_counter() < deadline:
        fn()
        torchvulkan.synchronize()
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torchvulkan.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": statistics.median(times), "min_ms": min(times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4150)
    parser.add_argument("--widths", type=int, nargs="+", default=[3072, 8192])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    result = {"torch": torch.__version__, "torchvulkan": torchvulkan.__version__,
              "device": torchvulkan.get_device_name(),
              "emulate": os.getenv("TORCHVULKAN_EMULATE", "0"), "cases": {}}
    for width in args.widths:
        x = torch.randn(args.rows, width, generator=torch.Generator().manual_seed(42))
        x = x.bfloat16().to("vulkan")
        for name, op in [("amax", torch.amax), ("amin", torch.amin)]:
            for bridge in [False, True]:
                def run():
                    value = op(x.float() if bridge else x, -1, keepdim=True)
                    return value.bfloat16() if bridge else value
                key = f"{name}_{args.rows}x{width}" + ("_via_f32" if bridge else "")
                result["cases"][key] = measure(run, args.iters)
                print(key, result["cases"][key], flush=True)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
