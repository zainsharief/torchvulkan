import pytest
import torch

ck = pytest.importorskip("comfy_kitchen")
import torchvulkan  # noqa: E402
import torchvulkan.comfy_kitchen as tvck  # noqa: E402

DEVICE = "vulkan"
TOL = {torch.float32: 1e-4, torch.float16: 2e-3, torch.bfloat16: 2e-2}


@pytest.fixture(scope="module", autouse=True)
def registered():
    assert tvck.register()


def freqs(L, half, g):
    a = torch.rand(1, L, 1, half, generator=g) * 6.3
    return torch.stack((torch.stack((a.cos(), -a.sin()), -1), torch.stack((a.sin(), a.cos()), -1)), -2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rms_rope_split_half_goes_through_vulkan_and_matches_eager(dtype):
    g = torch.Generator().manual_seed(0)
    q, k = (torch.randn(1, 40, 4, 128, generator=g).to(dtype) for _ in range(2))
    f = freqs(40, 64, g)
    w = (torch.rand(128, generator=g) + 0.5).to(dtype)
    kwargs = dict(q=q.to(DEVICE), k=k.to(DEVICE), freqs_cis=f.to(DEVICE), q_scale=w.to(DEVICE))
    assert ck.registry.get_capable_backend("rms_rope_split_half", kwargs) == "vulkan"
    got = ck.rms_rope_split_half(q.to(DEVICE), k.to(DEVICE), f.to(DEVICE), w.to(DEVICE))
    want = tvck._eager("rms_rope_split_half")(q, k, f, w, w, 1e-6, 0)
    for a, b in zip(got, want):
        torch.testing.assert_close(a.cpu().float(), b.float(), rtol=TOL[dtype], atol=TOL[dtype])


def test_partial_rotary_falls_back_to_eager():
    g = torch.Generator().manual_seed(1)
    q, k = (torch.randn(1, 8, 2, 64, generator=g) for _ in range(2))
    f = freqs(8, 16, g)  # rotates the first 32 of 64
    got = tvck.rms_rope_split_half(q.to(DEVICE), k.to(DEVICE), f.to(DEVICE), None, None, 1e-6, 32)
    want = tvck._eager("rms_rope_split_half")(q, k, f, None, None, 1e-6, 32)
    torch.testing.assert_close(got[0].cpu(), want[0], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("scale_shape", [(1, 1, 64), (64,), (2, 1, 64)])
def test_rms_adaln_matches_eager(scale_shape):
    # (2, 1, 64): a modulation per sample, which the eager path takes
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 30, 64, generator=g).bfloat16()
    scale, shift = (0.1 * torch.randn(scale_shape, generator=g)).bfloat16(), torch.randn(scale_shape, generator=g).bfloat16()
    got = ck.rms_adaln(x.to(DEVICE), scale.to(DEVICE), shift.to(DEVICE))
    want = tvck._eager("rms_adaln")(x, scale, shift, 1e-6)
    torch.testing.assert_close(got.cpu().float(), want.float(), rtol=2e-2, atol=4e-2)
