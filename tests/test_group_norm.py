import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
import torchvulkan  # noqa: F401

DEVICE = "vulkan"
TOL = {torch.float32: 1e-4, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}


def run(x, groups, weight, bias, eps=1e-5):
    """native_group_norm on Vulkan and on the CPU in float64 (the reference)."""
    dev = lambda t: None if t is None else t.to(DEVICE)
    n, c = x.shape[:2]
    hw = x[0, 0].numel()
    got = torch.ops.aten.native_group_norm(dev(x), dev(weight), dev(bias), n, c, hw, groups, eps)
    want = torch.ops.aten.native_group_norm(x.double(), None if weight is None else weight.double(),
                                            None if bias is None else bias.double(), n, c, hw, groups, eps)
    return got, want


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,groups", [
    ((2, 64, 32, 32), 32),
    ((1, 6, 7, 5), 3),          # ragged, nothing a multiple of a tile
    ((3, 8, 10), 2),            # (N, C, L)
    ((2, 16, 9, 9), 1),         # one group: layer norm over C x H x W
    ((2, 16, 9, 9), 16),        # a group per channel: instance norm
    ((1, 4, 150, 150), 2),      # a row longer than one partial-sum chunk
])
@pytest.mark.parametrize("affine", [True, False])
def test_matches_cpu(dtype, shape, groups, affine):
    g = torch.Generator().manual_seed(sum(shape) + groups)
    x = torch.randn(shape, generator=g).to(dtype)
    weight = torch.randn(shape[1], generator=g).to(dtype) if affine else None
    bias = torch.randn(shape[1], generator=g).to(dtype) if affine else None
    (y, mean, rstd), (y_ref, mean_ref, rstd_ref) = run(x, groups, weight, bias)
    assert y.dtype == dtype and mean.dtype == dtype and rstd.dtype == dtype
    assert mean.shape == (shape[0], groups) and rstd.shape == (shape[0], groups)
    tol = TOL[dtype]
    torch.testing.assert_close(y.cpu().double(), y_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(mean.cpu().double(), mean_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(rstd.cpu().double(), rstd_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_channels_last_stays_channels_last(dtype):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 32, 17, 23, generator=g).to(dtype).contiguous(memory_format=torch.channels_last)
    weight, bias = torch.randn(32, generator=g).to(dtype), torch.randn(32, generator=g).to(dtype)
    got = F.group_norm(x.to(DEVICE), 8, weight.to(DEVICE), bias.to(DEVICE))
    assert got.is_contiguous(memory_format=torch.channels_last)
    want = F.group_norm(x.double(), 8, weight.double(), bias.double())
    torch.testing.assert_close(got.cpu().double(), want, rtol=TOL[dtype], atol=TOL[dtype])


def test_large_mean_does_not_cancel():
    # the variance comes from shifted sums: an offset of 1000 against a spread of 0.01 still gives the right rstd
    g = torch.Generator().manual_seed(2)
    x = 1000 + 0.01 * torch.randn(2, 8, 64, 64, generator=g)
    (y, _, rstd), (y_ref, _, rstd_ref) = run(x, 4, None, None, eps=1e-12)
    torch.testing.assert_close(rstd.cpu().double(), rstd_ref, rtol=1e-3, atol=0)
    torch.testing.assert_close(y.cpu().double(), y_ref, rtol=2e-2, atol=2e-2)


def test_vae_shape():
    # a VAE decoder's largest group norm at 768²: 32 rows of 2.4M elements, channels_last
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, 128, 768, 768, generator=g).half().contiguous(memory_format=torch.channels_last)
    weight, bias = torch.randn(128, generator=g).half(), torch.randn(128, generator=g).half()
    got = F.group_norm(x.to(DEVICE), 32, weight.to(DEVICE), bias.to(DEVICE))
    want = F.group_norm(x.float(), 32, weight.float(), bias.float())
    torch.testing.assert_close(got.cpu().float(), want, rtol=2e-3, atol=4e-3)


def test_backward_uses_the_saved_statistics():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, 12, 6, 6, generator=g)
    weight, bias = torch.randn(12, generator=g), torch.randn(12, generator=g)
    grad = torch.randn(2, 12, 6, 6, generator=g)
    leaves = [t.to(DEVICE).requires_grad_() for t in (x, weight, bias)]
    F.group_norm(leaves[0], 4, leaves[1], leaves[2]).backward(grad.to(DEVICE))
    ref = [t.double().requires_grad_() for t in (x, weight, bias)]
    F.group_norm(ref[0], 4, ref[1], ref[2]).backward(grad.double())
    for got, want in zip(leaves, ref):
        torch.testing.assert_close(got.grad.cpu().double(), want.grad, rtol=1e-4, atol=1e-4)


def test_env_switch_runs_the_decomposition():
    # TORCHVULKAN_GROUP_NORM_SHADER=0 gives the old path; both agree
    code = ("import torch, torchvulkan, torch.nn.functional as F; torch.manual_seed(0); "
            "x = torch.randn(2, 16, 20, 20); w = torch.randn(16); b = torch.randn(16); "
            "torch.save(F.group_norm(x.to('vulkan'), 4, w.to('vulkan'), b.to('vulkan')).cpu(), sys.argv[1])")
    outs = []
    for flag in ("1", "0"):
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"gn_{flag}_{os.getpid()}.pt")
        env = dict(os.environ, TORCHVULKAN_GROUP_NORM_SHADER=flag)
        subprocess.run([sys.executable, "-c", "import sys; " + code, path], check=True, env=env)
        outs.append(torch.load(path))
        os.remove(path)
    torch.testing.assert_close(outs[0], outs[1], rtol=1e-5, atol=1e-5)
