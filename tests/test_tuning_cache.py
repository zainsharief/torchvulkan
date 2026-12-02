"""Cache compatibility through existing SDPA calls and private worker caches."""
import json
import os
from pathlib import Path
import subprocess
import sys


def _worker(kind, root):
    import torch
    import torchvulkan
    from torchvulkan import tuning
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    generator = torch.Generator().manual_seed(941)
    q = torch.randn(1, 1, 17, 128, generator=generator).half()
    k = torch.randn(1, 1, 256, 128, generator=generator).half()
    v = torch.randn(1, 1, 256, 128, generator=generator).half()

    def call(length):
        out = torch.nn.functional.scaled_dot_product_attention(q.to('vulkan'), k[:, :, :length].to('vulkan'), v[:, :, :length].to('vulkan'))
        torchvulkan.synchronize()
        ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k[:, :, :length].float(), v[:, :, :length].float())
        torch.testing.assert_close(out.cpu().float(), ref, rtol=.003, atol=.003)

    def records():
        rows = []
        for line in Path(tuning.cache_file()).read_text().splitlines():
            fields = line.split()
            if len(fields) < 2:
                continue
            values = [int(x) for x in fields[2:] if not x.startswith('ns=')]
            if len(values) == 9:
                rows.append((fields[0], fields[1], values))
        return rows

    if kind == 'seed':
        call(256)
        available = records()
        row = available[-1] if available else None
        result = {'cache_file': tuning.cache_file(), 'pair': list(row[:2]) if row else None,
                  'geometry': row[2] if row else None}
    else:
        pair = tuple(json.loads((root / 'seed.json').read_text())['pair'])

        def latest():
            return [r[2] for r in records() if r[:2] == pair][-1]

        if kind == 'ram':
            call(256)
            loaded = latest()
            assert loaded == [2, 64, 0, 64, 16, 32, 4, 2, 1], loaded
            call(129)
            result = {'loaded_s256': loaded, 'selected_s129': latest()}
        else:
            call(129)
            result = {'selected_s129': latest()}
    (root / f'{kind}.json').write_text(json.dumps(result, indent=2))


def audit(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TORCHVULKAN_CACHE_DIR=str(root / 'cache'), TORCHVULKAN_ATTENTION_KERNEL='2',
               TORCHVULKAN_TUNE_PATH='synchronous', TORCHVULKAN_TUNE_BUDGET_S='0.1')

    def run(kind):
        proc = subprocess.run([sys.executable, __file__, '--worker', kind, str(root)], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads((root / f'{kind}.json').read_text())

    seed = run('seed')
    if seed['geometry'] is None or seed['geometry'][0] != 2:
        return {'unsupported': 'native warp-attention tuning is unavailable on this device', 'seed': seed}
    forced = [2, 64, 0, 64, 16, 32, 4, 2, 1]

    def inject(values):
        with Path(seed['cache_file']).open('a') as f:
            f.write(' '.join([*seed['pair'], *map(str, values), 'ns=0']) + '\n')

    def valid(selected):
        # No empty split is legal: four 64-key splits fit S256 but not S129.
        bc, parts = selected[3], selected[6]
        step = ((129 + parts - 1) // parts + bc - 1) // bc * bc
        return selected[0] == 2 and (parts - 1) * step < 129

    inject(forced)
    ram = run('ram')
    result = {'ram': ram, 'ram_revalidated': valid(ram['selected_s129']), 'disk': {}}
    for kind, bad in [('removed_kernel', [99, *forced[1:]]), ('removed_parameter', forced[:-1]), ('shape_invalid', forced)]:
        inject(bad)
        row = run(kind)
        result['disk'][kind] = {**row, 'revalidated': valid(row['selected_s129'])}
    return result


def test_cached_attention_revalidates_current_space(tmp_path):
    import pytest
    result = audit(tmp_path)
    if 'unsupported' in result:
        pytest.skip(result['unsupported'])
    assert result['ram_revalidated'], result
    assert all(r['revalidated'] for r in result['disk'].values()), result


if __name__ == '__main__':
    if sys.argv[1] == '--worker':
        _worker(sys.argv[2], Path(sys.argv[3]))
    else:
        result = audit(sys.argv[1])
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
