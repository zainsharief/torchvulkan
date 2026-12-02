import pytest
import torch
import torch.nn.functional as F
import torchvulkan  # noqa: F401
from torchvulkan import tuning


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape', [(1, 4, 4, 65, 97, 32, 64), (2, 6, 2, 73, 113, 48, 80)])
@pytest.mark.parametrize('kind', ['plain', 'causal', 'mask'])
def test_prefetch_preserves_output_and_backward(monkeypatch, dtype, shape, kind):
    # Unequal Q/K and V widths exercise the independent register-array strides;
    # tails, multiple batches, GQA and a fully masked row exercise loop bounds.
    B, H, HK, L, S, D, DV = shape
    generator = torch.Generator().manual_seed(L + S)
    cpu = [torch.randn(size, generator=generator).to(dtype) for size in
           [(B, H, L, D), (B, HK, S, D), (B, HK, S, DV)]]
    gradient = torch.randn((B, H, L, DV), generator=generator).to(dtype)
    kwargs = {'enable_gqa': H != HK, 'is_causal': kind == 'causal'}
    if kind == 'mask':
        mask = torch.ones((L, S), dtype=torch.bool)
        mask[3] = False
        mask[:, 2::5] = False
        kwargs['attn_mask'] = mask
    monkeypatch.setenv('TORCHVULKAN_ATTENTION_KERNEL', '2')
    results = []
    for path in ['synchronous', 'prefetch_kv']:
        monkeypatch.setenv('TORCHVULKAN_TUNE_PATH', path)
        q, k, v = [t.to('vulkan').requires_grad_() for t in cpu]
        options = {name: (t.to('vulkan') if isinstance(t, torch.Tensor) else t) for name, t in kwargs.items()}
        out = F.scaled_dot_product_attention(q, k, v, **options)
        grads = torch.autograd.grad(out, (q, k, v), gradient.to('vulkan'))
        values = [t.detach().cpu() for t in (out, *grads)]
        assert all(torch.isfinite(t).all() for t in values)
        results.append(values)
    for old, new in zip(*results):
        torch.testing.assert_close(new, old, rtol=0, atol=0)
    cq, ck, cv = [t.double().requires_grad_() for t in cpu]
    expected = F.scaled_dot_product_attention(cq, ck, cv, **kwargs)
    expected_grads = torch.autograd.grad(expected, (cq, ck, cv), gradient.double())
    tolerance = 0.016 if dtype == torch.bfloat16 else 0.003
    for got, want in zip(results[1], (expected, *expected_grads)):
        torch.testing.assert_close(got.double(), want, rtol=tolerance, atol=tolerance)
    if kind == 'mask':
        assert torch.count_nonzero(results[1][0][:, :, 3]) == 0


def test_initial_auto_tuning_preserves_backward(monkeypatch):
    # Unlike a forced path, the first automatic choice executes the forward
    # several times on the same fresh output/LSE buffers. Check the tensors
    # saved by autograd across that initial measurement, not only cache hits.
    monkeypatch.setenv('TORCHVULKAN_ATTENTION_KERNEL', '2')
    monkeypatch.delenv('TORCHVULKAN_TUNE_PATH', raising=False)
    generator = torch.Generator().manual_seed(941)
    cpu = [torch.randn(shape, generator=generator).half() for shape in
           [(1, 2, 41, 64), (1, 2, 67, 64), (1, 2, 67, 32)]]
    gradient = torch.randn((1, 2, 41, 32), generator=generator).half()

    def run():
        q, k, v = [t.to('vulkan').requires_grad_() for t in cpu]
        out = F.scaled_dot_product_attention(q, k, v)
        grads = torch.autograd.grad(out, (q, k, v), gradient.to('vulkan'))
        return [t.detach().cpu() for t in (out, *grads)]

    with tuning.retune():
        automatic = run()
    monkeypatch.setenv('TORCHVULKAN_TUNE_PATH', 'synchronous')
    synchronous = run()
    for got, want in zip(automatic, synchronous):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
