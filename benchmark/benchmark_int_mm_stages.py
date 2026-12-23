"""Compare standalone INT8 buffering and workgroup-order tuning; use a fresh --cache-dir for each installed build."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--m', type=int, default=4150)
    parser.add_argument('--k', type=int, default=3072)
    parser.add_argument('--iters', type=int, default=60)
    parser.add_argument('--sampler-shapes', action='store_true',
                        help='benchmark the four MOSS sampler K/N pairs; overrides --k')
    args = parser.parse_args()
    cache = Path(args.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if any(cache.glob('tuning*.txt')):
        parser.error('--cache-dir must have no existing tuning records')
    os.environ['TORCHVULKAN_CACHE_DIR'] = str(cache)
    import torchvulkan

    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    report = {
        'torch': torch.__version__, 'torchvulkan': torchvulkan.__version__,
        'device': torchvulkan.get_device_properties()._asdict(), 'cases': [],
    }
    shapes = [(3072, 16384), (8192, 3072), (3072, 9216), (3072, 3072)] if args.sampler_shapes else [(args.k, 9216), (args.k, 16384)]
    for k, width in shapes:
        g = torch.Generator().manual_seed(args.m + k + width)
        cpu_x = torch.randint(-8, 9, (args.m, k), dtype=torch.int8, generator=g)
        cpu_w = torch.randint(-8, 9, (width, k), dtype=torch.int8, generator=g).t()
        x, w = cpu_x.to('vulkan'), cpu_w.to('vulkan')
        start = time.perf_counter()
        result = torch._int_mm(x, w)
        torchvulkan.synchronize()
        first = time.perf_counter() - start
        assert torch.equal(result[:16].cpu(), cpu_x[:16].int() @ cpu_w.int())
        deadline = time.perf_counter() + 1
        while time.perf_counter() < deadline:
            torch._int_mm(x, w)
            torchvulkan.synchronize()
        times = []
        for _ in range(args.iters):
            start = time.perf_counter()
            torch._int_mm(x, w)
            torchvulkan.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        row = {
            'm': args.m, 'k': k, 'n': width, 'first_s': first,
            'median_ms': statistics.median(times), 'min_ms': min(times),
            'cpu_reference_rows': min(args.m, 16), 'cpu_reference_exact': True,
        }
        report['cases'].append(row)
        print(json.dumps(row), flush=True)
    report['tuning_records'] = [p.read_text() for p in cache.glob('tuning*.txt')]
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
