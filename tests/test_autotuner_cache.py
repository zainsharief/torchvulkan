"""Revalidate RAM tuning hits when two shapes share a size bucket."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


WORKER = r'''
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import torchvulkan

torch.set_num_threads(2)
g = torch.Generator().manual_seed(941)
q = torch.randn(1, 1, 17, 32, generator=g)
k = torch.randn(1, 1, 512, 32, generator=g)
v = torch.randn(1, 1, 512, 32, generator=g)

def call(length):
    out = F.scaled_dot_product_attention(q.to('vulkan'), k[:, :, :length].to('vulkan'), v[:, :, :length].to('vulkan'))
    ref = F.scaled_dot_product_attention(q, k[:, :, :length], v[:, :, :length])
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)

def record():
    matches = []
    for path in Path(os.environ['TORCHVULKAN_CACHE_DIR']).rglob('tuning*.txt'):
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 11:
                values = [int(x) for x in fields[2:] if not x.startswith('ns=')]
                if len(values) == 9:
                    matches.append({'path': str(path), 'fields': fields[:2], 'values': values})
    return matches[-1] if matches else None

call(512)
loaded = record()
if os.environ['CACHE_TEST_PHASE'] == 'check':
    expected = json.loads(os.environ['CACHE_TEST_CONFIG'])
    assert loaded is not None and loaded['values'] == expected, loaded
    call(257)
print(json.dumps({'loaded': loaded, 'selected': record()}))
'''


def test_ram_cache_revalidates_split_configuration(tmp_path):
    env = dict(os.environ, TORCHVULKAN_CACHE_DIR=str(tmp_path),
               TORCHVULKAN_TUNE_BUDGET_S='0.1')

    def run(phase):
        proc = subprocess.run([sys.executable, '-c', WORKER],
                              env=dict(env, CACHE_TEST_PHASE=phase), cwd=tmp_path,
                              capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads(proc.stdout.splitlines()[-1])

    seed = run('seed')['selected']
    if seed is None:
        pytest.skip('Device does not use fused attention tuning')
    forced = seed['values'].copy()
    bc = forced[3]
    forced[6] = 512 // bc
    assert bc in (16, 32, 64, 128) and forced[6] in (4, 8, 16, 32)
    # Every split has keys at S512; the final split is empty at S257.
    with Path(seed['path']).open('a') as f:
        f.write(' '.join(seed['fields'] + list(map(str, forced)) + ['ns=1']) + '\n')
    env['CACHE_TEST_CONFIG'] = json.dumps(forced)
    after = run('check')['selected']
    assert after['fields'] == seed['fields'], 'Shapes must share the tuning key'
    selected = after['values']
    bc, splits = selected[3], selected[6]
    step = ((257 + splits - 1) // splits + bc - 1) // bc * bc
    assert (splits - 1) * step < 257, selected
