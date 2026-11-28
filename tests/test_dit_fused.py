import math

import pytest
import torch
import torchvulkan  # noqa: F401

DEVICE = "vulkan"
ops = torch.ops.torchvulkan
TOL = {torch.float32: 1e-4, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}


def regular_hadamard(size):
    # the same construction as ComfyUI-GGUF's ConvRot (Kronecker powers of H4, normalized)
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return h / math.sqrt(size)


# --- rotate_quantize_per_row ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,cols,block", [(4159, 3072, 256), (64, 8192, 256), (7, 64, 16), (5, 1024, 4), (3, 1024, 1024)])
def test_rotate_quantize_matches_rotation_then_quantization(dtype, rows, cols, block):
    g = torch.Generator().manual_seed(rows + cols + block)
    x = (torch.randn(rows, cols, generator=g) * torch.rand(rows, 1, generator=g) * 4).to(dtype)
    q, scale = ops.rotate_quantize_per_row(x.to(DEVICE), block, 127.0)
    assert q.dtype == torch.int8 and q.shape == (rows, cols) and scale.dtype == torch.float32 and scale.shape == (rows, 1)
    # independent reference: float64 rotation with the Python-built Hadamard, then the per-row quantization
    rotated = (x.double().reshape(rows, cols // block, block) @ regular_hadamard(block)).reshape(rows, cols)
    amax = rotated.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    torch.testing.assert_close(scale.cpu().double(), amax / 127, rtol=1e-5, atol=0)
    want = (rotated * (127 / amax)).round().clamp(-127, 127)
    diff = (q.cpu().double() - want).abs()
    assert diff.max() <= 1, "a code is off by more than one"
    assert (diff > 0).double().mean() < 1e-3, "too many codes off by one (only .5 boundaries may round differently)"


def test_rotate_quantize_reference_on_cpu_agrees():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(33, 512, generator=g)
    q_cpu, s_cpu = ops.rotate_quantize_per_row(x, 256, 7.0)
    q_vk, s_vk = ops.rotate_quantize_per_row(x.to(DEVICE), 256, 7.0)
    torch.testing.assert_close(s_vk.cpu(), s_cpu, rtol=1e-5, atol=0)
    assert (q_vk.cpu().int() - q_cpu.int()).abs().max() <= 1
    assert q_cpu.abs().max() <= 7


def test_rotate_quantize_strided_rows():
    g = torch.Generator().manual_seed(2)
    base = torch.randn(10, 1024, generator=g)
    x = base[::2, :512]  # row stride 2048, not contiguous
    q, s = ops.rotate_quantize_per_row(x.to(DEVICE), 64, 127.0)
    q_ref, s_ref = ops.rotate_quantize_per_row(x.contiguous(), 64, 127.0)
    torch.testing.assert_close(s.cpu(), s_ref, rtol=1e-5, atol=0)
    assert (q.cpu().int() - q_ref.int()).abs().max() <= 1


@pytest.mark.parametrize("block,cols", [(8, 64), (32, 64), (256, 300)])
def test_rotate_quantize_rejects_bad_blocks(block, cols):
    with pytest.raises(RuntimeError):
        ops.rotate_quantize_per_row(torch.randn(2, cols, device=DEVICE), block, 127.0)


# --- unpack_int4 ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(3072, 1536), (5, 3), (1, 4), (7, 6)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_unpack_int4_matches_reference(shape, dtype):
    g = torch.Generator().manual_seed(shape[0] * shape[1])
    packed = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).to(dtype)
    got = ops.unpack_int4(packed.to(DEVICE))
    p = packed.to(torch.int8)
    lo = torch.bitwise_left_shift(p, 4) >> 4
    hi = p >> 4
    want = torch.stack((lo, hi), dim=-1).reshape(shape[0], shape[1] * 2)
    assert got.dtype == torch.int8
    assert torch.equal(got.cpu(), want)


def test_unpack_int4_every_byte():
    packed = torch.arange(256, dtype=torch.uint8).reshape(64, 4)
    got = ops.unpack_int4(packed.to(DEVICE)).cpu().reshape(256, 2).int()
    b = torch.arange(256)
    lo = torch.where(b % 16 >= 8, b % 16 - 16, b % 16)
    hi = torch.where(b // 16 >= 8, b // 16 - 16, b // 16)
    assert torch.equal(got[:, 0], lo.int()) and torch.equal(got[:, 1], hi.int())


# --- rms_norm_rope -------------------------------------------------------------------------------------------------

def rope_freqs(B, L, H, half, generator):
    # rotation matrices [B|1, L, H|1, half, 2, 2] (any 2x2 works; real RoPE ones are rotations)
    angle = torch.rand(B, L, H, half, generator=generator) * 6.3
    c, s = angle.cos(), angle.sin()
    return torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)


def rms_rope_reference(x, freqs, weight, eps):
    # comfy_kitchen's eager rms_rope_split_half, in float64
    x = x.double()
    n = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        n = n * weight.double()
    half = x.shape[-1] // 2
    f = freqs[:, : x.shape[1]].double()
    a, c = n[..., :half], n[..., half:]
    return torch.cat((f[..., 0, 0] * a + f[..., 0, 1] * c, f[..., 1, 0] * a + f[..., 1, 1] * c), -1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("B,L,H,D,fH,extra", [
    (1, 300, 24, 128, 1, 0),     # MOSS-Image's heads, freqs shared by the heads
    (2, 17, 3, 64, 3, 0),        # freqs per head and per sample
    (1, 9, 2, 256, 1, 5),        # freqs longer than the sequence
    (1, 4159, 24, 128, 1, 0),    # 1024² image + text tokens
])
@pytest.mark.parametrize("weighted", [True, False])
def test_rms_norm_rope_matches_eager(dtype, B, L, H, D, fH, extra, weighted):
    g = torch.Generator().manual_seed(L * H + D)
    x = torch.randn(B, L, H, D, generator=g).to(dtype)
    weight = (torch.rand(D, generator=g) + 0.5).to(dtype) if weighted else None
    fB = B if fH > 1 else 1
    freqs = rope_freqs(fB, L + extra, fH, D // 2, g)
    got = ops.rms_norm_rope(x.to(DEVICE), freqs.to(DEVICE), None if weight is None else weight.to(DEVICE), 1e-6)
    want = rms_rope_reference(x, freqs, weight, 1e-6)
    assert got.dtype == dtype and got.shape == x.shape
    torch.testing.assert_close(got.cpu().double(), want, rtol=TOL[dtype], atol=TOL[dtype])


def test_rms_norm_rope_strided_heads():
    # a [B, H, L, D] tensor transposed to [B, L, H, D], the layout attention code often hands over
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, 8, 50, 128, generator=g).transpose(1, 2)
    freqs = rope_freqs(1, 50, 1, 64, g)
    got = ops.rms_norm_rope(x.to(DEVICE), freqs.to(DEVICE), None, 1e-6)
    torch.testing.assert_close(got.cpu().double(), rms_rope_reference(x, freqs, None, 1e-6), rtol=1e-4, atol=1e-4)


def test_rms_norm_rope_cpu_reference():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 10, 2, 64, generator=g)
    freqs = rope_freqs(1, 10, 1, 32, g)
    torch.testing.assert_close(ops.rms_norm_rope(x, freqs, None, 1e-6).double(), rms_rope_reference(x, freqs, None, 1e-6),
                               rtol=1e-5, atol=1e-5)


# --- rms_norm_affine -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 4159, 3072), (3, 5, 64), (7, 1000)])
def test_rms_norm_affine_is_rms_adaln(dtype, shape):
    # comfy_kitchen's rms_adaln: rms_norm(x) * (1 + scale) + shift, with scale and shift shared by the rows
    g = torch.Generator().manual_seed(sum(shape))
    x = torch.randn(shape, generator=g).to(dtype)
    scale, shift = (0.1 * torch.randn(shape[-1], generator=g)).to(dtype), torch.randn(shape[-1], generator=g).to(dtype)
    got = ops.rms_norm_affine(x.to(DEVICE), (1 + scale).to(DEVICE), shift.to(DEVICE), 1e-6)
    xd = x.double()
    want = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + scale.double()) + shift.double()
    torch.testing.assert_close(got.cpu().double(), want, rtol=TOL[dtype], atol=TOL[dtype] * 4)
