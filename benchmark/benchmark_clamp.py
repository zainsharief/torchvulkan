"""Compare scalar clamp and a quantization pointwise chain against main.

Run with the same script/environment and a different installed torchvulkan:
    python benchmark/benchmark_clamp.py --out clamp.json
TORCHVULKAN_EMULATE=1 also exercises emulated scalar types in the tests.
"""
import argparse
import json
import statistics
import time

import torch
import torchvulkan


def measure(fn, iters):
    deadline = time.perf_counter() + 0.5
    while time.perf_counter() < deadline:
        fn()
        torchvulkan.synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        result = fn()
        torchvulkan.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        del result
    torchvulkan.reset_peak_memory_stats()
    before = torchvulkan.memory_allocated()
    result = fn()
    torchvulkan.synchronize()
    extra = torchvulkan.max_memory_allocated() - before
    return {'median_ms': statistics.median(samples), 'min_ms': min(samples), 'extra_peak_bytes': extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--iters', type=int, default=100)
    args = parser.parse_args()
    report = {
        'torch': torch.__version__, 'torchvulkan': torchvulkan.__version__,
        'device': str(torchvulkan.get_device_properties()), 'results': [],
    }
    for width in [3072, 8192]:
        x = torch.randn(4150, width, device='vulkan')
        dst = torch.empty_like(x)
        operations = [
            ('clamp', lambda: x.clamp(-127, 127)),
            ('clamp_', lambda: x.clamp_(-127, 127)),
            ('out', lambda: torch.clamp(x, -127, 127, out=dst)),
            ('quantize_pointwise', lambda: (x * 0.1).round_().clamp_(-127, 127).to(torch.int8)),
        ]
        for name, fn in operations:
            report['results'].append({'shape': [4150, width], 'op': name, **measure(fn, args.iters)})
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
