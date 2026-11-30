import pytest
import torch
import torchvulkan  # noqa: F401


@pytest.mark.parametrize("op", [torch.amax, torch.amin])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("shape,dim", [
    ((17, 8192), -1),          # split into partial reductions
    ((4150, 8192), -1),       # per-token ConvRot activation scales
    ((1, 65537), -1),         # long row, ragged final chunk
    ((4, 9, 67), 1),          # non-unit reduction stride
    ((2, 3, 5, 37), (1, 3)), # multiple dimensions
    ((70001, 32), -1),        # output exceeds subgroup dispatch limit
    ((5, 0, 67), -1),         # empty output, nonempty reduction axis
    ((), 0),                 # scalar
])
def test_bf16_extrema(op, keepdim, shape, dim):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(17)).bfloat16()
    got = op(x.to("vulkan"), dim=dim, keepdim=keepdim).cpu()
    want = op(x, dim=dim, keepdim=keepdim)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("op", [torch.amax, torch.amin])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_strided_bf16_extrema(op, dim):
    x = torch.randn(257, 131, generator=torch.Generator().manual_seed(23)).bfloat16()
    # Slice on the GPU: copying a CPU view could make it contiguous.
    v = x.to("vulkan")[1::2, ::3].t()
    ref = x[1::2, ::3].t()
    torch.testing.assert_close(op(v, dim).cpu(), op(ref, dim), rtol=0, atol=0)


@pytest.mark.parametrize("op", [torch.amax, torch.amin])
def test_bf16_extrema_gapped_rows(op):
    x = torch.randn(17, 4097, generator=torch.Generator().manual_seed(27)).bfloat16()
    v = x.to("vulkan")[1::2, :]
    assert v.stride(-1) == 1 and not v.is_contiguous()
    torch.testing.assert_close(op(v, -1).cpu(), op(x[1::2, :], -1), rtol=0, atol=0)


@pytest.mark.parametrize("op", [torch.amax, torch.amin])
def test_bf16_extrema_special_values(op):
    x = torch.zeros(9, 8193, dtype=torch.bfloat16)
    x[0].fill_(float("-inf"))
    x[1].fill_(float("inf"))
    x[2, 17] = float("inf")
    x[2, 4097] = float("-inf")
    for row, col in [(3, 0), (4, 31), (5, 2048), (6, 8192)]:
        x[row, col] = float("nan")
    x[7].fill_(torch.finfo(torch.bfloat16).max)
    x[8].fill_(torch.finfo(torch.bfloat16).tiny)
    torch.testing.assert_close(op(x.to("vulkan"), -1).cpu(), op(x, -1),
                               rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("op", [torch.amax, torch.amin])
def test_bf16_extrema_out(op):
    x = torch.randn(31, 4097, generator=torch.Generator().manual_seed(29)).bfloat16()
    out = torch.empty(31, 1, dtype=x.dtype, device="vulkan")
    got = op(x.to("vulkan"), -1, keepdim=True, out=out)
    assert got is out
    torch.testing.assert_close(out.cpu(), op(x, -1, keepdim=True), rtol=0, atol=0)


@pytest.mark.parametrize("op", [torch.amax, torch.amin])
def test_bf16_extrema_empty_dimension_errors(op):
    x = torch.empty(3, 0, dtype=torch.bfloat16, device="vulkan")
    with pytest.raises((RuntimeError, IndexError), match="non-zero size"):
        op(x, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("op", [torch.amax, torch.amin, torch.sum])
def test_existing_subgroup_dtypes(dtype, op):
    x = torch.randn(67, 4097, generator=torch.Generator().manual_seed(31)).to(dtype)
    if op is torch.sum:
        # Exact binary fractions isolate dtype routing from cancellation and
        # platform-dependent reduction order in the unchanged float32 sum.
        x = torch.randint(-16, 17, x.shape, generator=torch.Generator().manual_seed(31)).to(dtype) / 16
    got = op(x.to("vulkan"), -1).cpu()
    want = op(x, -1)
    tol = 2e-3 if dtype == torch.float16 else 2e-5
    torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_bf16_sum_keeps_existing_f32_accumulation():
    x = torch.randn(31, 4097, generator=torch.Generator().manual_seed(37)).bfloat16()
    torch.testing.assert_close(x.to("vulkan").sum(-1).cpu(), x.sum(-1), rtol=8e-3, atol=1e-3)
