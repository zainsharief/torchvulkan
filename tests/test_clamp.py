"""Scalar clamp: one-pass bounds, output reuse, and existing single-bound paths."""
import pytest
import torch
import torchvulkan  # noqa: F401

DTYPES = [
    torch.float32, torch.float16, torch.bfloat16, torch.float64,
    torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
]


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('layout', ['dense', 'transpose', 'slice', 'scalar', 'empty'])
@pytest.mark.parametrize('bounds', [(-2, 3), (3, -2), (-1.5, 2.5), (None, 2), (-2, None)])
def test_clamp(dtype, layout, bounds):
    x = torch.arange(48).reshape(6, 8).remainder(13).sub(6).to(dtype)
    if layout == 'transpose':
        x = x.t()
    elif layout == 'slice':
        x = x[:, ::2]
    elif layout == 'scalar':
        x = x[0, 0]
    elif layout == 'empty':
        x = x[:0]
    lo, hi = bounds
    try:
        expected = x.clamp(lo, hi)
    except RuntimeError:
        with pytest.raises(RuntimeError):
            x.to('vulkan').clamp(lo, hi).cpu()
        return
    v = x.to('vulkan')
    torch.testing.assert_close(v.clamp(lo, hi).cpu(), expected, rtol=0, atol=0, equal_nan=True)
    out = torch.empty_like(expected, device='vulkan')
    assert torch.clamp(v, lo, hi, out=out) is out
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0, equal_nan=True)
    if expected.dtype == x.dtype:
        assert v.clamp_(lo, hi) is v
        torch.testing.assert_close(v.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize('bounds', [
    (-float('inf'), float('inf')), (float('nan'), 2), (-2, float('nan')), (-0., 0.),
])
def test_special(dtype, bounds):
    x = torch.tensor([float('nan'), float('inf'), -float('inf'), -0., 0., -3., 3.], dtype=dtype)
    torch.testing.assert_close(
        x.to('vulkan').clamp(*bounds).cpu(), x.clamp(*bounds), rtol=0, atol=0, equal_nan=True,
    )


@pytest.mark.parametrize('dtype', [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize('bounds', [(-1000, 1000), (-2**63, 2**63 - 1)])
def test_integer_bounds(dtype, bounds):
    x = torch.tensor([0, 1, 2], dtype=dtype)
    try:
        expected = x.clamp(*bounds)
    except (RuntimeError, OverflowError):
        with pytest.raises((RuntimeError, OverflowError)):
            x.to('vulkan').clamp(*bounds).cpu()
    else:
        torch.testing.assert_close(x.to('vulkan').clamp(*bounds).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('bounds', [(1, 2), (-1, 2), (2, 1)])
def test_noncontiguous_out(bounds):
    x = torch.randn(7, 13)
    v = x.to('vulkan')
    dst = torch.empty(13, 7, device='vulkan').t()
    torch.clamp(v, *bounds, out=dst)
    torch.testing.assert_close(dst.cpu(), x.clamp(*bounds), rtol=0, atol=0)
    torch.clamp(v, *bounds, out=v)
    torch.testing.assert_close(v.cpu(), x.clamp(*bounds), rtol=0, atol=0)


def test_inplace_promotion_rejected():
    x = torch.tensor([-3, 1, 5], dtype=torch.int32, device='vulkan')
    with pytest.raises(RuntimeError):
        x.clamp_(-1.5, 2.5)
    torch.testing.assert_close(x.cpu(), torch.tensor([-3, 1, 5], dtype=torch.int32))
