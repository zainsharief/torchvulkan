import json
import os
import subprocess
import sys

import pytest
import torch
import torchvulkan  # noqa: F401  registers the vulkan device

DEVICE = 'vulkan'

SHAPES = [
    (1, 32, 8),
    (17, 40, 24),
    (64, 64, 64),
    (65, 33, 129),
    (130, 257, 70),
    (300, 1024, 512),
]


def ints(*shape, generator):
    return torch.randint(-128, 128, shape, dtype=torch.int8, generator=generator)


@pytest.mark.parametrize('m,k,n', SHAPES)
@pytest.mark.parametrize('layout', ['contiguous', 'transposed_b', 'transposed_a'])
def test_int_mm_matches_cpu(m, k, n, layout):
    g = torch.Generator().manual_seed(m * 1000003 + k * 101 + n)
    a = ints(m, k, generator=g)
    b = ints(k, n, generator=g)
    if layout == 'transposed_b':  # how a Linear weight is passed: weight[N, K].t()
        b = ints(n, k, generator=g).t()
    elif layout == 'transposed_a':
        a = ints(k, m, generator=g).t()
    expected = a.int() @ b.int()
    result = torch._int_mm(a.to(DEVICE), b.to(DEVICE))
    assert result.dtype == torch.int32
    assert result.device.type == DEVICE
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_int_mm_extreme_values_accumulate_exactly():
    k = 2048
    a = torch.full((8, k), -128, dtype=torch.int8)
    b = torch.full((k, 8), -128, dtype=torch.int8)
    result = torch._int_mm(a.to(DEVICE), b.to(DEVICE)).cpu()
    assert torch.all(result == 128 * 128 * k)


def test_int_mm_out_variant_and_strided_out():
    g = torch.Generator().manual_seed(7)
    a, b = ints(40, 64, generator=g), ints(64, 24, generator=g)
    expected = a.int() @ b.int()
    out = torch.empty((40, 24), dtype=torch.int32, device=DEVICE)
    torch._int_mm(a.to(DEVICE), b.to(DEVICE), out=out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    wide = torch.zeros((24, 40), dtype=torch.int32, device=DEVICE).t()  # non-row-major out
    torch._int_mm(a.to(DEVICE), b.to(DEVICE), out=wide)
    torch.testing.assert_close(wide.cpu(), expected, rtol=0, atol=0)


def test_int_mm_rejects_wrong_dtypes_and_shapes():
    a = torch.zeros((8, 16), dtype=torch.int8, device=DEVICE)
    with pytest.raises(RuntimeError):
        torch._int_mm(a.float(), a.t().float())
    with pytest.raises(RuntimeError):
        torch._int_mm(a, torch.zeros((8, 8), dtype=torch.int8, device=DEVICE))


def test_int_mm_has_a_vulkan_kernel():
    # without one, _int_mm goes through the CPU fallback (strict mode is read once at startup)
    for op in ('aten::_int_mm', 'aten::_int_mm.out'):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(op, 'PrivateUse1'), op


def test_widths_tune_independently(tmp_path):
    # Both widths have the same ceil(log2 N) and capped alignment. Their
    # different tile preferences must survive in separate cached choices.
    code = """
import json
from pathlib import Path
import torch
import torchvulkan

a = torch.ones((64, 64), dtype=torch.int8).to('vulkan')
for width in [96, 128]:
    b = torch.ones((width, 64), dtype=torch.int8).to('vulkan').t()
    result = torch._int_mm(a, b).cpu()
    assert torch.equal(result, torch.full((64, width), 64, dtype=torch.int32))
records = [line.split() for path in Path('.').glob('tuning*.txt')
           for line in path.read_text().splitlines() if line.strip()]
print(json.dumps(sorted({tuple(row[:2]) for row in records})))
"""
    env = dict(os.environ, TORCHVULKAN_CACHE_DIR=str(tmp_path))
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    choices = json.loads(result.stdout)
    if not choices:
        pytest.skip('Device does not use cooperative INT8 tuning')
    assert len(choices) == 2, choices
