import pytest
import torch
import torch.nn.functional as F
import torchvulkan  # noqa: F401

DEVICE = "vulkan"


def make(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.uint8:
        return torch.randint(0, 255, shape, generator=g, dtype=torch.uint8)
    return torch.randn(shape, generator=g).to(dtype)


@pytest.mark.parametrize("mode", ["nearest", "nearest-exact"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.uint8])
@pytest.mark.parametrize("shape,kwargs", [
    ((2, 3, 7), {"scale_factor": 2}),                      # 1d
    ((1, 4, 5, 6), {"scale_factor": 2}),                   # a VAE's 2x
    ((1, 4, 5, 6), {"size": (15, 12)}),                    # factors 3 and 2 from a size
    ((1, 4, 5, 6), {"scale_factor": (2, 3)}),
    ((1, 2, 3, 4, 5), {"scale_factor": 2}),                # 3d
    ((1, 4, 5, 6), {"size": (7, 9)}),                      # not whole factors: the separable path
    ((1, 4, 6, 6), {"scale_factor": 1.5}),
])
def test_matches_cpu(mode, dtype, shape, kwargs):
    if dtype == torch.uint8 and len(shape) != 4:
        pytest.skip("uint8 nearest is 2d on the CPU too")
    x = make(shape, dtype, sum(shape))
    got = F.interpolate(x.to(DEVICE), mode=mode, **kwargs)
    want = F.interpolate(x, mode=mode, **kwargs)
    assert got.shape == want.shape
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_channels_last_in_channels_last_out(dtype):
    x = make((2, 8, 9, 11), dtype, 1).contiguous(memory_format=torch.channels_last)
    got = F.interpolate(x.to(DEVICE), scale_factor=2, mode="nearest")
    want = F.interpolate(x, scale_factor=2, mode="nearest")
    assert got.is_contiguous(memory_format=torch.channels_last) == want.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


def test_strided_input_and_preallocated_out():
    base = make((1, 6, 10, 12), torch.float32, 2)
    x = base[:, ::2, 1:, :]  # not contiguous
    out = torch.empty(1, 3, 18, 24, device=DEVICE)
    torch.ops.aten.upsample_nearest2d.out(x.to(DEVICE), [18, 24], None, None, out=out)
    torch.testing.assert_close(out.cpu(), F.interpolate(x, size=(18, 24), mode="nearest"), rtol=0, atol=0)


def test_vae_shape():
    x = make((1, 256, 384, 384), torch.float16, 3).contiguous(memory_format=torch.channels_last)
    got = F.interpolate(x.to(DEVICE), scale_factor=2.0, mode="nearest")
    torch.testing.assert_close(got.cpu(), F.interpolate(x, scale_factor=2.0, mode="nearest"), rtol=0, atol=0)


def test_backward_still_matches():
    x = make((1, 3, 4, 5), torch.float32, 4)
    g = make((1, 3, 8, 10), torch.float32, 5)
    xv = x.to(DEVICE).requires_grad_()
    F.interpolate(xv, scale_factor=2, mode="nearest").backward(g.to(DEVICE))
    xc = x.clone().requires_grad_()
    F.interpolate(xc, scale_factor=2, mode="nearest").backward(g)
    torch.testing.assert_close(xv.grad.cpu(), xc.grad, rtol=1e-6, atol=1e-6)
