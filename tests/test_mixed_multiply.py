import pytest
import torch
import torchvulkan


def data(shape, dtype):
    g = torch.Generator().manual_seed(731)
    if dtype == torch.int32:
        return torch.randint(-(2**29), 2**29, shape, generator=g, dtype=dtype)
    return (torch.randn(shape, generator=g) / 7).to(dtype)


@pytest.mark.parametrize('dtype', [torch.int32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape', [(0, 17), (1, 1), (3, 17), (33, 128), (17, 129)])
@pytest.mark.parametrize('layout', ['dense', 'transpose', 'slice'])
@pytest.mark.parametrize('reverse', [False, True])
def test_mixed_multiply(dtype, shape, layout, reverse):
    a = data(shape, dtype)
    if layout == 'transpose':
        a = a.t().contiguous().t()
    elif layout == 'slice':
        storage = torch.empty(shape[0], shape[1]*2, dtype=dtype)
        storage[:, ::2] = a
        a = storage[:, ::2]
    b = data((shape[0], 1), torch.float32)
    args = (b, a) if reverse else (a, b)
    reference = torch.mul(*args)
    got = torch.mul(*(t.to('vulkan') for t in args))
    assert got.dtype == reference.dtype
    torch.testing.assert_close(got.cpu(), reference, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape', [(0, 17), (1, 1), (3, 17), (33, 128), (17, 129)])
@pytest.mark.parametrize('layout', ['dense', 'transpose', 'slice', 'resize'])
def test_low_precision_out(dtype, shape, layout):
    a, b = data(shape, torch.float32), data((1, shape[1]), torch.float32)
    out = torch.empty(shape, dtype=dtype)
    if layout == 'transpose': out = torch.empty(shape[::-1], dtype=dtype).t()
    if layout == 'slice': out = torch.empty(shape[0], shape[1]*2, dtype=dtype)[:, ::2]
    if layout == 'resize': out = torch.empty(0, dtype=dtype)
    expected = torch.mul(a, b).to(dtype)
    target = torch.empty_strided(out.shape, out.stride(), device='vulkan', dtype=dtype)
    result = torch.mul(a.to('vulkan'), b.to('vulkan'), out=target)
    assert result is target
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_gradients(dtype):
    a = data((7, 17), dtype).requires_grad_()
    b = data((1, 17), torch.float32).requires_grad_()
    ad, bd = (t.detach().to('vulkan').requires_grad_() for t in (a, b))
    ref, got = a * b, ad * bd
    grad = data(ref.shape, torch.float32)
    ref.backward(grad)
    got.backward(grad.to('vulkan'))
    torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0)
    torch.testing.assert_close(ad.grad.cpu(), a.grad, rtol=0, atol=0)
    torch.testing.assert_close(bd.grad.cpu(), b.grad, rtol=2e-6, atol=1e-7)


def test_nonfinite_and_signed_zero():
    a = torch.tensor([float('nan'), float('inf'), -float('inf'), -0., 0., 3., -7.])
    b = torch.tensor([1., 0., 1., 2., -2., .125, -2.])
    for dtype in [torch.float16, torch.bfloat16]:
        out = torch.empty_like(a, dtype=dtype, device='vulkan')
        torch.mul(a.to('vulkan'), b.to('vulkan'), out=out)
        expected = (a*b).to(dtype)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(torch.signbit(out.cpu()[3:]), torch.signbit(expected[3:]))


def test_no_full_size_cast_temporary():
    shape = (127, 2051)
    a = data(shape, torch.int32).to('vulkan')
    row = data((shape[0], 1), torch.float32).to('vulkan')
    out = torch.empty(shape, device='vulkan', dtype=torch.bfloat16)
    torchvulkan.synchronize()
    baseline = torchvulkan.memory_allocated()
    torchvulkan.reset_peak_memory_stats()
    tmp = torch.mul(a, row)
    torchvulkan.synchronize()
    extra = torchvulkan.max_memory_allocated() - baseline
    assert extra < tmp.numel()*4*1.5, f'promote temporary: {extra}'
    torchvulkan.reset_peak_memory_stats()
    baseline = torchvulkan.memory_allocated()
    torch.mul(tmp, row, out=out)
    torchvulkan.synchronize()
    extra = torchvulkan.max_memory_allocated() - baseline
    assert extra < 128*1024, f'store temporary: {extra}'


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('reverse', [False, True])
def test_strided_qkv_broadcast(dtype, reverse):
    packed = data((1, 13, 3, 3, 128), dtype)
    q = packed[:, :, 0]
    freqs = data((1, 13, 1, 128), torch.float32)
    qd = packed.to('vulkan')[:, :, 0]
    fd = freqs.to('vulkan')
    ref = freqs * q if reverse else q * freqs
    got = fd * qd if reverse else qd * fd
    torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('size', [1, 3, 129])
def test_contiguous_storage_offsets(dtype, size):
    a = data((size+1,), torch.float32)
    b = data((size+1,), torch.float32)
    ad, bd = a.to('vulkan')[1:], b.to('vulkan')[1:]
    out = torch.empty(size+1, dtype=dtype, device='vulkan')[1:]
    torch.mul(ad, bd, out=out)
    torch.testing.assert_close(out.cpu(), (a[1:]*b[1:]).to(dtype), rtol=0, atol=0)
