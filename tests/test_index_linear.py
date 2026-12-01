"""ATen unsafe vector indexing and its exact signed-INT4 lookup use case."""
import pytest
import torch
import torchvulkan

DEVICE = torch.device('vulkan:0')

def lookup(source, indices):
    return torch.ops.aten._unsafe_index.Tensor(source, [indices])

@pytest.mark.parametrize('dtype', [torch.bool, torch.uint8, torch.int8, torch.int16,
                                   torch.int32, torch.int64, torch.float16,
                                   torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('shape', [(), (0,), (7,), (2, 3)])
def test_unsafe_vector_index(dtype, index_dtype, shape):
    source = torch.arange(37, dtype=torch.int64).to(dtype)[1:]
    count = 1
    for n in shape: count *= n
    values = torch.arange(count, dtype=torch.int64) % source.numel()
    values[::2] -= source.numel()
    indices = values.to(index_dtype).reshape(shape)
    expected = lookup(source, indices)
    actual = lookup(source.to(DEVICE), indices.to(DEVICE)).cpu()
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

@pytest.mark.parametrize('source_stride,index_stride', [(2, 1), (1, 2), (2, 2)])
def test_strided_fallback(source_stride, index_stride):
    source = torch.arange(40, dtype=torch.int16)[::source_stride]
    indices = torch.tensor([0, -1, 4, -5, 2, 1], dtype=torch.int32)[::index_stride]
    # Slice after transfer so the Vulkan operands really are noncontiguous.
    src_v = torch.arange(40, dtype=torch.int16, device=DEVICE)[::source_stride]
    idx_v = torch.tensor([0, -1, 4, -5, 2, 1], dtype=torch.int32, device=DEVICE)[::index_stride]
    torch.testing.assert_close(lookup(src_v, idx_v).cpu(), lookup(source, indices), rtol=0, atol=0)

@pytest.mark.parametrize('dtype', [torch.bool, torch.uint8, torch.float32])
def test_rejects_non_integer_index(dtype):
    with pytest.raises(RuntimeError, match='unexpected index type'):
        lookup(torch.arange(4, device=DEVICE), torch.ones(2, dtype=dtype, device=DEVICE))

def test_empty_source_and_indices():
    x = torch.empty(0, dtype=torch.int16, device=DEVICE)
    out = lookup(x, torch.empty((2, 0), dtype=torch.int32, device=DEVICE))
    assert out.shape == (2, 0) and out.dtype == torch.int16

def test_multidimensional_source_fallback():
    source = torch.arange(24, dtype=torch.int64).reshape(6, 4)
    index = torch.tensor([1, -1, 0], dtype=torch.int32)
    torch.testing.assert_close(lookup(source.to(DEVICE), index.to(DEVICE)).cpu(), lookup(source, index), rtol=0, atol=0)

def test_offset_inputs():
    source = torch.arange(260, dtype=torch.int16, device=DEVICE)[2:258]
    index = torch.tensor([99, -256, -1, 0, 127, 255, 99], dtype=torch.int32, device=DEVICE)[1:-1]
    torch.testing.assert_close(lookup(source, index).cpu(), lookup(source.cpu(), index.cpu()), rtol=0, atol=0)

def test_backward():
    source = torch.arange(7, dtype=torch.float32, device=DEVICE).requires_grad_()
    index = torch.tensor([1, 1, -1, 0], dtype=torch.int32, device=DEVICE)
    lookup(source, index).sum().backward()
    torch.testing.assert_close(source.grad.cpu(), torch.tensor([1., 2., 0., 0., 0., 0., 1.]), rtol=0, atol=0)

def nibble_lut():
    values = []
    for byte in range(256):
        lo, hi = byte & 15, byte >> 4
        lo = lo - 16 if lo >= 8 else lo
        hi = hi - 16 if hi >= 8 else hi
        word = (lo & 255) | ((hi & 255) << 8)
        values.append(word - 65536 if word >= 32768 else word)
    return torch.tensor(values, dtype=torch.int16)

@pytest.mark.parametrize('shape', [(1, 256), (17, 129), (0, 5), (5, 0)])
def test_all_signed_nibbles(shape):
    n, k = shape
    packed = (torch.arange(n * k, dtype=torch.int64) % 256 - 128).to(torch.int8).reshape(shape)
    expected = torch.stack([(packed << 4) >> 4, packed >> 4], dim=-1).reshape(n, k * 2)
    result = lookup(nibble_lut().to(DEVICE), packed.to(DEVICE).to(torch.int32))
    result = result.view(torch.int8).reshape(n, k * 2)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
