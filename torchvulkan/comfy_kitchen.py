"""Optional comfy_kitchen backend ("vulkan") on torchvulkan's fused ops.

comfy_kitchen (ComfyUI's kernel library) picks an implementation per op from its registered backends; on a Vulkan
tensor only its eager backend applies, which runs RMSNorm + rotary embedding and RMSNorm + adaLN modulation as
chains of elementwise ops. ``register()`` adds a backend ahead of eager that runs them as one torchvulkan kernel each.
Calls it can't take (partial rotary, per-sample modulation, mixed dtypes) go to the eager implementation.

    import torchvulkan.comfy_kitchen
    torchvulkan.comfy_kitchen.register()
"""
import sys

import torch

_FLOATS = frozenset({torch.float32, torch.float16, torch.bfloat16})


def _eager(name):
    import importlib
    if name.startswith("rms_rope"):
        return getattr(importlib.import_module("comfy_kitchen.backends.eager.rope"), name)
    return getattr(importlib.import_module("comfy_kitchen.backends.eager.adaln"), name)


def _rope_ok(x, freqs_cis, scale, rot_dim):
    return (x.device.type == "vulkan" and x.dim() == 4 and freqs_cis.dim() == 6 and freqs_cis.device == x.device
            and (not rot_dim or rot_dim == x.shape[-1]) and (scale is None or scale.dim() == 1))


def rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    if k_scale is None:
        k_scale = q_scale
    if not (_rope_ok(q, freqs_cis, q_scale, rot_dim) and _rope_ok(k, freqs_cis, k_scale, rot_dim)):
        return _eager("rms_rope_split_half")(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
    op = torch.ops.torchvulkan.rms_norm_rope
    return op(q, freqs_cis, q_scale, epsilon), op(k, freqs_cis, k_scale, epsilon)


def rms_rope_split_half_(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    q_out, k_out = rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
    q.copy_(q_out)
    k.copy_(k_out)
    return q, k


def rms_rope_split_half1(x, freqs_cis, scale, epsilon=1e-6):
    if not _rope_ok(x, freqs_cis, scale, 0):
        return _eager("rms_rope_split_half1")(x, freqs_cis, scale, epsilon)
    return torch.ops.torchvulkan.rms_norm_rope(x, freqs_cis, scale, epsilon)


def rms_adaln(x, scale, shift, eps=1e-6):
    # rms_norm(x) * (1 + scale) + shift with scale and shift shared by every row and in x's dtype; anything else
    # (a modulation per sample, a dtype the eager expression would promote to) stays eager
    c = x.shape[-1]
    if (x.device.type != "vulkan" or scale.numel() != c or shift.numel() != c or scale.dtype != x.dtype
            or shift.dtype != x.dtype or scale.device != x.device or shift.device != x.device):
        return _eager("rms_adaln")(x, scale, shift, eps)
    return torch.ops.torchvulkan.rms_norm_affine(x, (1 + scale).reshape(c), shift.reshape(c), eps)


def register(first=True):
    """Register the backend with comfy_kitchen (ahead of the others with ``first``). False without comfy_kitchen."""
    try:
        from comfy_kitchen.registry import registry
        from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint
    except ImportError:
        return False
    vulkan = frozenset({"vulkan"})
    floats = ParamConstraint(dtypes=_FLOATS)
    rope = lambda dims: ParamConstraint(dtypes=_FLOATS, shape_rules=(ExactDims(dims),))
    rope_params = {"q": rope(4), "k": rope(4), "freqs_cis": rope(6)}
    capabilities = {
        "rms_rope_split_half": FunctionConstraints(params=rope_params, default_devices=vulkan),
        "rms_rope_split_half_": FunctionConstraints(params=rope_params, default_devices=vulkan),
        "rms_rope_split_half1": FunctionConstraints(params={"x": rope(4), "freqs_cis": rope(6)}, default_devices=vulkan),
        "rms_adaln": FunctionConstraints(params={"x": floats, "scale": floats, "shift": floats}, default_devices=vulkan),
    }
    registry.register(name="vulkan", module=sys.modules[__name__], capabilities=capabilities)
    if first:
        current = list(getattr(registry, "_priority", ["ascend", "cuda", "triton", "eager"]))
        registry.set_priority(["vulkan"] + [name for name in current if name != "vulkan"])
    return True
