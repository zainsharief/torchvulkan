"""Compare attention row tuning using the same script against installed wheels."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F
import torchvulkan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--iters', type=int, default=100)
    parser.add_argument('--layout', choices=['contiguous', 'token_major'], default='token_major')
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    report = {
        'torch': torch.__version__, 'torchvulkan': torchvulkan.__version__,
        'device': torchvulkan.get_device_properties()._asdict(), 'cases': {},
    }
    for length in [4150, 4159]:
        generator = torch.Generator().manual_seed(length)
        shape = (1, length, 24, 128) if args.layout == 'token_major' else (1, 24, length, 128)
        tensors = [torch.randn(shape, generator=generator).half().to('vulkan') for _ in range(3)]
        if args.layout == 'token_major':
            tensors = [x.transpose(1, 2) for x in tensors]
        start = time.perf_counter()
        out = F.scaled_dot_product_attention(*tensors)
        torchvulkan.synchronize()
        first = time.perf_counter() - start
        deadline = time.perf_counter() + 1
        while time.perf_counter() < deadline:
            F.scaled_dot_product_attention(*tensors)
            torchvulkan.synchronize()
        times = []
        for _ in range(args.iters):
            start = time.perf_counter()
            out = F.scaled_dot_product_attention(*tensors)
            torchvulkan.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        key = f'{length}_{args.layout}'
        report['cases'][key] = {
            'median_ms': statistics.median(times), 'min_ms': min(times), 'first_s': first,
            'stride': list(tensors[0].stride()), 'mean': float(out.float().mean().cpu()),
        }
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(key, json.dumps(report['cases'][key]), flush=True)


if __name__ == '__main__':
    main()
