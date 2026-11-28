// Fused ops for a quantized diffusion transformer's hot path, each the one-pass form of a chain of elementwise and
// reduction ops: the activation rotation + quantization in front of int_mm_scaled, the int4 weight unpacking, the
// per-head RMSNorm + rotary embedding and the RMSNorm + modulation. Each has a reference implementation on any
// device (CompositeExplicitAutograd), the Vulkan one falls back to it where its kernel doesn't apply.
#include <torch/extension.h>
#include <bit>
#include <cmath>
#include <optional>
#include <tuple>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

// --- rotate_quantize_per_row -----------------------------------------------------------------------------------

bool is_power_of_four(int64_t n)
{
    return n >= 4 && (n & (n - 1)) == 0 && (std::countr_zero(static_cast<uint64_t>(n)) % 2) == 0;
}

// the normalized regular Hadamard of a power-of-4 size: Kronecker powers of H4
at::Tensor regular_hadamard(int64_t size, const at::TensorOptions& options)
{
    at::Tensor h4 = at::tensor({1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, 1.f}).view({4, 4});
    at::Tensor h = h4;
    while (h.size(0) < size) h = at::kron(h, h4);
    return (h / std::sqrt(static_cast<double>(size))).to(options);
}

void check_rotate_quantize(const at::Tensor& x, int64_t block, double qmax)
{
    TORCH_CHECK(x.dim() == 2, "rotate_quantize_per_row: expected a 2D tensor, got ", x.dim(), "D");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
        "rotate_quantize_per_row: expected a float32, float16 or bfloat16 tensor, got ", x.scalar_type());
    TORCH_CHECK(is_power_of_four(block), "rotate_quantize_per_row: block must be a power of 4, got ", block);
    TORCH_CHECK(x.size(1) % block == 0, "rotate_quantize_per_row: ", x.size(1), " columns are not a multiple of block ", block);
    TORCH_CHECK(qmax >= 1.0 && qmax <= 127.0, "rotate_quantize_per_row: qmax must be in [1, 127], got ", qmax);
}

std::tuple<at::Tensor, at::Tensor> rotate_quantize_per_row_reference(const at::Tensor& x, int64_t block, double qmax)
{
    check_rotate_quantize(x, block, qmax);
    const int64_t rows = x.size(0), cols = x.size(1);
    at::Tensor xf = x.to(at::kFloat);
    at::Tensor h = regular_hadamard(block, xf.options());
    at::Tensor rotated = at::matmul(xf.reshape({rows, cols / block, block}), h).reshape({rows, cols});
    at::Tensor amax = rotated.abs().amax(-1, /*keepdim=*/true).clamp_min_(1e-10);
    at::Tensor q = (rotated * (static_cast<float>(qmax) / amax)).round_().clamp_(-qmax, qmax).to(at::kChar);
    return {q, amax.div_(static_cast<float>(qmax))};
}

std::tuple<at::Tensor, at::Tensor> rotate_quantize_per_row_vulkan(const at::Tensor& x, int64_t block, double qmax)
{
    check_rotate_quantize(x, block, qmax);
    const int64_t rows = x.size(0), cols = x.size(1);
    DeviceContext* device = get_device_context(x);
    const auto& limits = device->properties.limits;
    if (rows > 0 && cols > 0 && x.scalar_type() != at::kFloat && !can_dispatch(device, torchvulkan::Kernel::ROTATE_QUANTIZE_ROWS, x.scalar_type()) &&
        can_dispatch(device, torchvulkan::Kernel::ROTATE_QUANTIZE_ROWS, at::kFloat)) {
        return rotate_quantize_per_row_vulkan(x.to(at::kFloat), block, qmax);
    }
    const uint32_t wg = std::min<uint32_t>(256, limits.maxComputeWorkGroupSize[0]);
    // the row in float32 plus the reduction array must fit the workgroup's shared memory
    uint64_t shared = uint64_t(cols) * 4 + wg * 4;
    if (rows == 0 || cols == 0 || !can_dispatch(device, torchvulkan::Kernel::ROTATE_QUANTIZE_ROWS, x.scalar_type()) ||
        shared > limits.maxComputeSharedMemorySize || cols > UINT32_MAX) {
        return rotate_quantize_per_row_reference(x, block, qmax);
    }
    at::Tensor input = x.stride(1) == 1 ? x : x.contiguous();
    if (input.stride(0) > UINT32_MAX || !fits_32bit_indexing({input})) return rotate_quantize_per_row_reference(x, block, qmax);
    at::Tensor q = at::empty({rows, cols}, x.options().dtype(at::kChar));
    at::Tensor scale = at::empty({rows, 1}, x.options().dtype(at::kFloat));

    SpecializationBuilder spd{};
    spd.push(uint32_t(1) << (31 - std::countl_zero(wg)))
       .push(static_cast<uint32_t>(cols))
       .push(static_cast<uint32_t>(block))
       .push(static_cast<uint32_t>(std::countr_zero(static_cast<uint64_t>(block)) / 2));
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(input))
       .push(get_tensor_address(q))
       .push(get_tensor_address(scale))
       .push(static_cast<uint32_t>(rows))
       .push(static_cast<uint32_t>(cols))
       .push(static_cast<uint32_t>(input.stride(0)))
       .push(static_cast<float>(qmax))
       .push(static_cast<float>(1.0 / std::sqrt(static_cast<double>(block))));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::ROTATE_QUANTIZE_ROWS, x.scalar_type()},
        device->default_subgroup_size,
        spd.build(),
        pcs.build(),
        /* read = */ {input},
        /* write = */ {q, scale},
        static_cast<uint32_t>(rows), 1, 1);
    return {q, scale};
}

// --- unpack_int4 ---------------------------------------------------------------------------------------------------

void check_unpack_int4(const at::Tensor& packed)
{
    TORCH_CHECK(packed.dim() == 2, "unpack_int4: expected a 2D tensor of packed codes, got ", packed.dim(), "D");
    TORCH_CHECK(packed.scalar_type() == at::kChar || packed.scalar_type() == at::kByte,
        "unpack_int4: expected int8 or uint8, got ", packed.scalar_type());
}

at::Tensor unpack_int4_reference(const at::Tensor& packed)
{
    check_unpack_int4(packed);
    at::Tensor p = packed.to(at::kChar);
    at::Tensor lo = at::bitwise_right_shift(at::bitwise_left_shift(p, 4), 4);
    at::Tensor hi = at::bitwise_right_shift(p, 4);
    return at::stack({lo, hi}, -1).reshape({packed.size(0), packed.size(1) * 2});
}

at::Tensor unpack_int4_vulkan(const at::Tensor& packed)
{
    check_unpack_int4(packed);
    DeviceContext* device = get_device_context(packed);
    at::Tensor p = packed.contiguous();
    uint64_t bytes = static_cast<uint64_t>(p.numel());
    if (bytes == 0 || bytes % 4 != 0 || get_tensor_address(p) % 4 != 0 || bytes / 4 > UINT32_MAX ||
        !can_dispatch(device, torchvulkan::Kernel::UNPACK_INT4, at::kChar)) {
        return unpack_int4_reference(packed);
    }
    at::Tensor out = at::empty({packed.size(0), packed.size(1) * 2}, packed.options().dtype(at::kChar));
    const uint32_t wg = std::min<uint32_t>(256, device->properties.limits.maxComputeWorkGroupSize[0]);
    SpecializationBuilder spd{};
    spd.push(wg);
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(p))
       .push(get_tensor_address(out))
       .push(static_cast<uint32_t>(bytes / 4));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::UNPACK_INT4, at::kChar},
        device->default_subgroup_size,
        spd.build(),
        pcs.build(),
        /* read = */ {p},
        /* write = */ {out},
        get_group_count(bytes / 4, wg), 1, 1);
    return out;
}

// --- rms_norm_rope -------------------------------------------------------------------------------------------------

void check_rms_norm_rope(const at::Tensor& x, const at::Tensor& freqs, const c10::optional<at::Tensor>& weight)
{
    TORCH_CHECK(x.dim() == 4, "rms_norm_rope: expected x as [B, L, H, D], got ", x.dim(), "D");
    TORCH_CHECK(x.size(3) % 2 == 0, "rms_norm_rope: head size must be even, got ", x.size(3));
    TORCH_CHECK(freqs.dim() == 6 && freqs.size(3) == x.size(3) / 2 && freqs.size(4) == 2 && freqs.size(5) == 2,
        "rms_norm_rope: expected freqs as [B|1, L, H|1, D/2, 2, 2], got ", freqs.sizes());
    TORCH_CHECK(freqs.size(1) >= x.size(1), "rms_norm_rope: freqs cover ", freqs.size(1), " positions, x has ", x.size(1));
    TORCH_CHECK((freqs.size(0) == 1 || freqs.size(0) == x.size(0)) && (freqs.size(2) == 1 || freqs.size(2) == x.size(2)),
        "rms_norm_rope: freqs ", freqs.sizes(), " don't broadcast over x ", x.sizes());
    if (weight.has_value() && weight->defined()) {
        TORCH_CHECK(weight->dim() == 1 && weight->size(0) == x.size(3), "rms_norm_rope: weight must be [D], got ", weight->sizes());
    }
}

at::Tensor rms_norm_rope_reference(const at::Tensor& x, const at::Tensor& freqs, const c10::optional<at::Tensor>& weight, double eps)
{
    check_rms_norm_rope(x, freqs, weight);
    const int64_t half = x.size(3) / 2;
    at::Tensor xf = x.to(at::kFloat);
    at::Tensor n = xf * at::rsqrt(xf.pow(2).mean(-1, /*keepdim=*/true) + eps);
    if (weight.has_value() && weight->defined()) n = n * weight->to(at::kFloat);
    at::Tensor f = freqs.narrow(1, 0, x.size(1)).to(at::kFloat);
    at::Tensor a = n.narrow(-1, 0, half), c = n.narrow(-1, half, half);
    at::Tensor out_a = f.select(-2, 0).select(-1, 0) * a + f.select(-2, 0).select(-1, 1) * c;
    at::Tensor out_c = f.select(-2, 1).select(-1, 0) * a + f.select(-2, 1).select(-1, 1) * c;
    return at::cat({out_a, out_c}, -1).to(x.scalar_type());
}

at::Tensor rms_norm_rope_vulkan(const at::Tensor& x, const at::Tensor& freqs, const c10::optional<at::Tensor>& weight, double eps)
{
    check_rms_norm_rope(x, freqs, weight);
    DeviceContext* device = get_device_context(x);
    const int64_t B = x.size(0), L = x.size(1), H = x.size(2), D = x.size(3), half = D / 2;
    const uint32_t wg = std::min<uint32_t>(256, device->properties.limits.maxComputeWorkGroupSize[0]);
    bool weighted = weight.has_value() && weight->defined();
    at::Tensor f = freqs.scalar_type() == at::kFloat ? freqs : freqs.to(at::kFloat);
    bool ok = x.numel() > 0 && (half & (half - 1)) == 0 && half <= wg && wg % half == 0 && x.stride(3) == 1 &&
        f.is_privateuseone() && f.stride(5) == 1 && f.stride(4) == 2 && (!weighted || weight->is_privateuseone()) &&
        can_dispatch(device, torchvulkan::Kernel::RMS_NORM_ROPE, x.scalar_type()) &&
        fits_32bit_indexing({x, f}) && B * L * H <= UINT32_MAX;
    for (int64_t d = 0; ok && d < 3; d++) ok = x.stride(d) <= UINT32_MAX && f.stride(d) <= UINT32_MAX;
    if (!ok) return rms_norm_rope_reference(x, freqs, weight, eps);

    at::Tensor w = weighted ? weight->to(x.scalar_type()).contiguous() : at::Tensor();
    at::Tensor out = at::empty({B, L, H, D}, x.options());
    const uint64_t rows = static_cast<uint64_t>(B * L * H);
    const uint32_t rows_per_group = wg / static_cast<uint32_t>(half);
    SpecializationBuilder spd{};
    spd.push(wg).push(static_cast<uint32_t>(half)).push(static_cast<uint32_t>(weighted));
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(x))
       .push(get_tensor_address(f))
       .push(weighted ? get_tensor_address(w) : uint64_t(0))
       .push(get_tensor_address(out))
       .push(static_cast<uint32_t>(rows))
       .push(static_cast<uint32_t>(H))
       .push(static_cast<uint32_t>(L))
       .push(static_cast<uint32_t>(x.stride(0)))
       .push(static_cast<uint32_t>(x.stride(1)))
       .push(static_cast<uint32_t>(x.stride(2)))
       .push(static_cast<uint32_t>(f.size(0) == 1 ? 0 : f.stride(0)))
       .push(static_cast<uint32_t>(f.stride(1)))
       .push(static_cast<uint32_t>(f.size(2) == 1 ? 0 : f.stride(2)))
       .push(static_cast<uint32_t>(f.stride(3)))
       .push(static_cast<float>(eps));
    std::vector<at::Tensor> reads = {x, f};
    if (weighted) reads.push_back(w);
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::RMS_NORM_ROPE, x.scalar_type()},
        device->default_subgroup_size,
        spd.build(),
        pcs.build(),
        reads,
        /* write = */ {out},
        get_group_count(rows, rows_per_group), 1, 1);
    return out;
}

// --- rms_norm_affine -----------------------------------------------------------------------------------------------

void check_rms_norm_affine(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias)
{
    TORCH_CHECK(x.dim() >= 1, "rms_norm_affine: expected at least one dimension");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(-1) && bias.dim() == 1 && bias.size(0) == x.size(-1),
        "rms_norm_affine: weight and bias must be [", x.size(-1), "], got ", weight.sizes(), " and ", bias.sizes());
}

at::Tensor rms_norm_affine_reference(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias, double eps)
{
    check_rms_norm_affine(x, weight, bias);
    at::Tensor xf = x.to(at::kFloat);
    at::Tensor n = xf * at::rsqrt(xf.pow(2).mean(-1, /*keepdim=*/true) + eps);
    return (n * weight.to(at::kFloat) + bias.to(at::kFloat)).to(x.scalar_type());
}

at::Tensor rms_norm_affine_vulkan(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias, double eps)
{
    check_rms_norm_affine(x, weight, bias);
    if (auto fused = torchvulkan::rms_norm_affine_shader(x, weight, bias, eps)) return *fused;
    return rms_norm_affine_reference(x, weight, bias, eps);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(torchvulkan, m) {
    m.def("rotate_quantize_per_row(Tensor x, int block, float qmax=127.0) -> (Tensor, Tensor)");
    m.def("unpack_int4(Tensor packed) -> Tensor");
    m.def("rms_norm_rope(Tensor x, Tensor freqs, Tensor? weight=None, float eps=1e-6) -> Tensor");
    m.def("rms_norm_affine(Tensor x, Tensor weight, Tensor bias, float eps=1e-6) -> Tensor");
}

TORCH_LIBRARY_IMPL(torchvulkan, CompositeExplicitAutograd, m) {
    m.impl("rotate_quantize_per_row", &rotate_quantize_per_row_reference);
    m.impl("unpack_int4", &unpack_int4_reference);
    m.impl("rms_norm_rope", &rms_norm_rope_reference);
    m.impl("rms_norm_affine", &rms_norm_affine_reference);
}

TORCH_LIBRARY_IMPL(torchvulkan, PrivateUse1, m) {
    m.impl("rotate_quantize_per_row", &rotate_quantize_per_row_vulkan);
    m.impl("unpack_int4", &unpack_int4_vulkan);
    m.impl("rms_norm_rope", &rms_norm_rope_vulkan);
    m.impl("rms_norm_affine", &rms_norm_affine_vulkan);
}
