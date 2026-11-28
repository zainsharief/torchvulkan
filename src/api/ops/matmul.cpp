#include <torch/extension.h>
#include <c10/core/MemoryFormat.h>
#include <ATen/native/Resize.h>
#include <functional>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/fallback.h"

namespace {

enum class MatmulActivation : uint32_t
{
    NONE = 0,
    RELU = 1,
    GELU = 2,
};

struct MatmulOperands {
    at::Tensor self_b;
    at::Tensor other_b;
    at::Tensor bias_b;
};

// prepare batched operand views for matmul, handling 2D inputs and optional bias.
MatmulOperands prepare_matmul_operands(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Tensor& bias_,
    bool has_bias,
    c10::ScalarType promoted_type,
    uint32_t M, uint32_t K, uint32_t N,
    int64_t B,
    const std::vector<int64_t>& batch_shape)
{
    MatmulOperands result;

    if (self.dim() == 2 && other.dim() == 2) 
    {
        result.self_b = self.to(promoted_type).unsqueeze(0);
        result.other_b = other.to(result.self_b.options()).unsqueeze(0);

        if (!has_bias) {
            result.bias_b = bias_;
            return result;
        }

        at::Tensor bias_2d = bias_.to(result.self_b.options());
        if (bias_2d.dim() != 2 || bias_2d.size(0) != (int64_t)M || bias_2d.size(1) != (int64_t)N) {
            bias_2d = bias_2d.expand({(int64_t)M, (int64_t)N});
        }
        result.bias_b = bias_2d.unsqueeze(0);
        return result;
    }

    std::vector<int64_t> self_expand_shape(batch_shape);
    self_expand_shape.push_back(M);
    self_expand_shape.push_back(K);

    std::vector<int64_t> other_expand_shape(batch_shape);
    other_expand_shape.push_back(K);
    other_expand_shape.push_back(N);

    result.self_b = self.to(promoted_type).expand(self_expand_shape).reshape({B, (int64_t)M, (int64_t)K});
    result.other_b = other.to(result.self_b.options()).expand(other_expand_shape).reshape({B, (int64_t)K, (int64_t)N});

    if (!has_bias) {
        result.bias_b = bias_;
        return result;
    }

    std::vector<int64_t> bias_expand_shape(batch_shape);
    bias_expand_shape.push_back(M);
    bias_expand_shape.push_back(N);
    result.bias_b = bias_.to(result.self_b.options()).expand(bias_expand_shape).reshape({B, (int64_t)M, (int64_t)N});
    return result;
}

at::Tensor apply_matmul_activation(
    const at::Tensor& out,
    MatmulActivation activation)
{
    switch (activation)
    {
        case MatmulActivation::RELU: return at::relu(out);
        case MatmulActivation::GELU: return at::gelu(out);
        default: return out;
    }
}

c10::ScalarType matmul_accumulate_dtype(c10::ScalarType dtype)
{
    return is_low_prec(dtype) ? at::kFloat : dtype;
}

struct MatmulShape {
    at::Tensor self;
    at::Tensor other;
    bool self_unsqueezed = false;
    bool other_unsqueezed = false;
    uint32_t M = 0, K = 0, N = 0;
    int64_t B = 1;
    std::vector<int64_t> batch_shape;
    std::vector<int64_t> out_shape;
};

MatmulShape get_matmul_shape(const at::Tensor& self_, const at::Tensor& other_)
{
    MatmulShape shape;
    shape.self = self_;
    shape.other = other_;
    if (shape.self.dim() < 2) {
        shape.self = shape.self.unsqueeze(0);
        shape.self_unsqueezed = true;
    }
    if (shape.other.dim() < 2) {
        shape.other = shape.other.unsqueeze(1);
        shape.other_unsqueezed = true;
    }

    TORCH_CHECK(shape.self.scalar_type() == shape.other.scalar_type(), "expected m1 and m2 to have the same dtype, but got: ",
        shape.self.dtype().name(), " != ", shape.other.dtype().name());
    TORCH_CHECK(shape.self.size(-1) == shape.other.size(-2), "mat1 and mat2 shapes cannot be multiplied (", shape.self.size(-2), "x", shape.self.size(-1),
        " and ", shape.other.size(-2), "x", shape.other.size(-1), ")");

    shape.M = static_cast<uint32_t>(shape.self.size(-2));
    shape.K = static_cast<uint32_t>(shape.self.size(-1));
    shape.N = static_cast<uint32_t>(shape.other.size(-1));

    at::IntArrayRef self_batch = shape.self.sizes().slice(0, shape.self.dim() - 2);
    at::IntArrayRef other_batch = shape.other.sizes().slice(0, shape.other.dim() - 2);
    shape.batch_shape = at::infer_size(self_batch, other_batch);
    for (int64_t s : shape.batch_shape) shape.B *= s;

    shape.out_shape = shape.batch_shape;
    shape.out_shape.push_back(shape.M);
    shape.out_shape.push_back(shape.N);
    return shape;
}

at::Tensor finish_matmul_output(const at::Tensor& out, const MatmulShape& shape)
{
    at::Tensor result = out.reshape(shape.out_shape);
    if (shape.self_unsqueezed && shape.other_unsqueezed) return result.squeeze(-1).squeeze(-1);
    if (shape.self_unsqueezed) return result.squeeze(-2);
    if (shape.other_unsqueezed) return result.squeeze(-1);
    return result;
}

bool fits_matmul_indexing(const MatmulOperands& ops, const at::Tensor& out)
{
    return fits_32bit_indexing({ops.self_b, ops.other_b, ops.bias_b, out});
}

const uint32_t MATMUL_TILE_N = 128;
const uint32_t MATMUL_TILE_K = 16;
const uint32_t MATMUL_WG = 16;

void strides_of(const at::Tensor& t, uint32_t (&strides)[4])
{
    for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
    strides[3] = 0;
}

uint64_t matmul_tune_key(const MatmulOperands& ops, uint32_t M, uint32_t N, uint32_t K, int64_t B)
{
    uint64_t self_transposed = ops.self_b.stride(-1) != 1;
    uint64_t other_transposed = ops.other_b.stride(-1) != 1;
    return self_transposed | (other_transposed << 1) | (log2_ceil(M) << 8) | (log2_ceil(N) << 16) | (log2_ceil(K) << 24) | (log2_ceil(B) << 32);
}

// whether the SIMD kernel can run an M x N output with this tile and subgroup size
bool matmul_simd_fits(DeviceContext* device, c10::ScalarType compute_type, uint32_t tile_m, uint32_t subgroup, uint32_t M, uint32_t N)
{
    const auto& limits = device->properties.limits;
    // emulated 8- and 16-bit integers accumulate in int32
    bool emulated_int = at::isIntegralType(compute_type, /*includeBool=*/true) &&
        device->dtype_mode[static_cast<size_t>(compute_type)] == torchvulkan::DtypeMode::EMULATED;
    size_t element = emulated_int ? std::max<size_t>(4, c10::elementSize(compute_type)) : c10::elementSize(compute_type);
    uint64_t shared_bytes = element * ((tile_m * (MATMUL_TILE_K + 1)) + (MATMUL_TILE_K * MATMUL_TILE_N));
    uint64_t max_m = uint64_t(1) << log2_ceil(M);
    uint64_t max_n = uint64_t(1) << log2_ceil(N);
    if (MATMUL_WG * MATMUL_WG > limits.maxComputeWorkGroupInvocations || shared_bytes > limits.maxComputeSharedMemorySize) return false;
    if (ceil_div(max_m, tile_m) > limits.maxComputeWorkGroupCount[1] || ceil_div(max_n, MATMUL_TILE_N) > limits.maxComputeWorkGroupCount[0]) return false;
    return !device->support_subgroup_control || MATMUL_WG * MATMUL_WG <= subgroup * device->max_workgroup_subgroups;
}

// the cooperative-matrix tuner times this too: emulated cooperative matrices can lose to it by far
TuneDispatch matmul_simd_dispatch(
    const MatmulOperands& ops,
    const at::Tensor& out,
    uint32_t has_bias,
    MatmulActivation activation,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    uint32_t tile_m,
    uint32_t subgroup,
    int64_t b0,
    int64_t batch)
{
    c10::ScalarType result_dtype = out.scalar_type();
    c10::ScalarType compute_type = matmul_accumulate_dtype(result_dtype);
    uint32_t M = static_cast<uint32_t>(out.size(1));
    uint32_t N = static_cast<uint32_t>(out.size(2));
    uint32_t K = static_cast<uint32_t>(ops.self_b.size(2));

    uint32_t vecSize = get_dtype_vec_size(result_dtype);
    uint32_t isBiasAligned = has_bias ? ops.bias_b.is_contiguous() : 1;
    uint32_t isAligned = (K % vecSize == 0) && (N % vecSize == 0) &&
                         ops.self_b.is_contiguous() && ops.other_b.is_contiguous() && isBiasAligned;

    uint32_t strides_a[4], strides_b[4], strides_c[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(ops.self_b, strides_a);
    strides_of(ops.other_b, strides_b);
    strides_of(out, strides_c);
    if (has_bias) strides_of(ops.bias_b, strides_bias);

    TuneDispatch d;
    d.key = ShaderKey{torchvulkan::Kernel::MATMUL_SIMD, result_dtype};
    d.subgroupSize = subgroup;
    d.spd.push(MATMUL_WG)
         .push(MATMUL_WG)
         .push(isAligned)
         .push(has_bias)
         .push(static_cast<uint32_t>(activation))
         .push(tile_m);

    d.pcs.push(get_batch_address(ops.self_b, b0))
         .push(get_batch_address(ops.other_b, b0))
         .push(get_batch_address(out, b0))
         .push(has_bias ? get_batch_address(ops.bias_b, b0) : uint64_t(0)) // the shader only reads the bias when it exists
         .push_array(strides_a)
         .push_array(strides_b)
         .push_array(strides_c)
         .push_array(strides_bias)
         .push(M)
         .push(N)
         .push(K)
         .push(uint32_t(0)) // padding
         .push_scalar(alpha, compute_type)
         .push_scalar(beta, compute_type);

    d.read = {ops.self_b, ops.other_b};
    if (has_bias) d.read.push_back(ops.bias_b);
    d.write = {out};
    d.groupX = static_cast<uint32_t>(ceil_div(N, MATMUL_TILE_N));
    d.groupY = static_cast<uint32_t>(ceil_div(M, tile_m));
    d.groupZ = static_cast<uint32_t>(batch);
    return d;
}

at::Tensor dispatch_matmul_simd_shader(
    const at::Tensor& self_,
    const at::Tensor& other_,
    const at::Tensor& bias_,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback)
{
    uint32_t has_bias = (bias_.defined() && beta.toDouble() != 0.0) ? 1 : 0;
    MatmulShape shape = get_matmul_shape(self_, other_);
    uint32_t M = shape.M, K = shape.K, N = shape.N;
    int64_t B = shape.B;

    DeviceContext* device = get_device_context(self_);
    const auto& limits = device->properties.limits;
    c10::ScalarType result_dtype = at::result_type(shape.self, shape.other);
    if (!can_dispatch(device, torchvulkan::Kernel::MATMUL_SIMD, result_dtype) ||
        MATMUL_WG * MATMUL_WG > limits.maxComputeWorkGroupInvocations) {
        TORCHVULKAN_FALLBACK("A ", result_dtype, " matmul can't run on the Vulkan device. Falling back to CPU.");
        return cpu_fallback();
    }

    c10::ScalarType compute_type = matmul_accumulate_dtype(result_dtype);

    TORCH_CHECK(
        activation != MatmulActivation::GELU || at::isFloatingType(result_dtype),
        "torchvulkan [ERROR]: gelu is only defined for floating point matmuls, not ", result_dtype
    );

    uint32_t max_shared_memory = limits.maxComputeSharedMemorySize;

    MatmulOperands ops = prepare_matmul_operands(shape.self, shape.other, bias_, has_bias, result_dtype, M, K, N, B, shape.batch_shape);
    at::Tensor out = at::empty({B, M, N}, ops.self_b.options());

    if (M == 0 || N == 0 || B == 0) return finish_matmul_output(out, shape);
    if (K == 0) {
        at::Tensor result = has_bias ? (ops.bias_b * beta) : out.zero_();
        return finish_matmul_output(apply_matmul_activation(result, activation), shape);
    }
    if (!fits_matmul_indexing(ops, out)) {
        TORCHVULKAN_FALLBACK("A matmul is too large for 32-bit indexing. Falling back to CPU.");
        return cpu_fallback();
    }

    // a 1D grid past the limit would be wrapped into rows by dispatchShader, which the tiles don't index for
    TORCH_CHECK(ceil_div(N, MATMUL_TILE_N) <= limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: matmul with N = ", N, " needs more column tiles than the device allows.");

    materialize_cow(out);
    auto make_dispatch = [&](const TuneConfig& config, int64_t b0, int64_t batch) {
        return matmul_simd_dispatch(ops, out, has_bias, activation, alpha, beta, config[0], config[1], b0, batch);
    };

    TuneSpace space;
    space.params = {
        {"tile_m", {128, 64}},
        {"subgroup", subgroup_size_options(device)},
    };
    space.valid = [&](const TuneConfig& config) { return matmul_simd_fits(device, compute_type, config[0], config[1], M, N); };

    const int64_t max_batch = limits.maxComputeWorkGroupCount[2];
    const TuneConfig& config = device->tuner->select(
        ShaderKey{torchvulkan::Kernel::MATMUL_SIMD, result_dtype},
        matmul_tune_key(ops, M, N, K, B),
        space,
        [&](const TuneConfig& c) { return make_dispatch(c, 0, std::min(max_batch, B)); }
    );
    if (config.empty()) {
        TORCHVULKAN_FALLBACK("no ", result_dtype, " matmul tile fits in the device's ", max_shared_memory, " bytes of shared memory. Falling back to CPU.");
        return cpu_fallback();
    }

    // the batch is the grid's z dimension, so it goes in chunks of the device's limit
    for (int64_t b0 = 0; b0 < B; b0 += max_batch)
    {
        dispatch_tuned_shader(device, make_dispatch(config, b0, std::min(max_batch, B - b0)));
    }

    return finish_matmul_output(out, shape);
}

CoopTiling matmul_coop_tiling(const TuneConfig& config)
{
    return CoopTiling{config[0], config[1], config[2], config[3], config[4], config[5], config[7], config[6]};
}

// the tuner's pick between the cooperative-matrix kernel and the SIMD one
bool matmul_coop_kernel(const TuneConfig& config)
{
    return config[8] == 1;
}

bool coop_transposed(const at::Tensor& t)
{
    return t.stride(-1) != 1 && t.stride(-2) == 1;
}

// cooperative-matrix loads and stores need 16-byte aligned rows
bool coop_aligned(const at::Tensor& t, bool transposed)
{
    int64_t bytes = t.element_size();
    int64_t lead = transposed ? t.stride(-1) : t.stride(-2);
    return get_tensor_address(t) % 16 == 0 && (lead * bytes) % 16 == 0 && (t.stride(0) * bytes) % 16 == 0;
}

at::Tensor complex_matmul(const at::Tensor& self, const at::Tensor& other, const at::Tensor& bias, const at::Scalar& alpha, const at::Scalar& beta,
                          c10::ScalarType promoted)
{
    at::ScalarType real = c10::toRealValueType(promoted == at::kComplexHalf ? at::kComplexFloat : promoted);
    auto parts_of = [real](const at::Tensor& t) {
        torchvulkan::ComplexParts p = torchvulkan::complex_parts(t);
        return torchvulkan::ComplexParts{p.re.to(real), p.im.to(real)};
    };
    torchvulkan::ComplexParts a = parts_of(self), b = parts_of(other);
    torchvulkan::ComplexParts r{at::sub(at::matmul(a.re, b.re), at::matmul(a.im, b.im)), at::add(at::matmul(a.re, b.im), at::matmul(a.im, b.re))};
    if (alpha.toComplexDouble() != c10::complex<double>(1.0)) r = torchvulkan::complex_mul(r, torchvulkan::complex_scalar_parts(alpha, r.re));
    if (bias.defined() && beta.toComplexDouble() != c10::complex<double>(0.0)) {
        torchvulkan::ComplexParts c = torchvulkan::complex_mul(parts_of(bias), torchvulkan::complex_scalar_parts(beta, r.re));
        r = {at::add(r.re, c.re), at::add(r.im, c.im)};
    }
    return torchvulkan::complex_from(r, promoted);
}

at::Tensor dispatch_matmul_coop_shader(
    const at::Tensor& self_,
    const at::Tensor& other_,
    const at::Tensor& bias_,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback)
{
    auto simd_fallback = [&]() { return dispatch_matmul_simd_shader(self_, other_, bias_, alpha, beta, activation, cpu_fallback); };

    DeviceContext* device = get_device_context(self_);
    const auto& limits = device->properties.limits;
    c10::ScalarType promoted_type = at::result_type(self_, other_);
    if (at::isComplexType(promoted_type)) return complex_matmul(self_, other_, bias_, alpha, beta, promoted_type);
    if (!can_dispatch(device, torchvulkan::Kernel::MATMUL_COOP, promoted_type)) return simd_fallback();

    c10::ScalarType accumulate_type = matmul_accumulate_dtype(promoted_type);
    std::vector<uint32_t> available_block_sizes = coop_block_sizes(device, promoted_type, accumulate_type);
    if (available_block_sizes.empty()) return simd_fallback();

    uint32_t has_bias = (bias_.defined() && beta.toDouble() != 0.0) ? 1 : 0;
    MatmulShape shape = get_matmul_shape(self_, other_);
    uint32_t M = shape.M, K = shape.K, N = shape.N;
    int64_t B = shape.B;

    MatmulOperands ops = prepare_matmul_operands(shape.self, shape.other, bias_, has_bias, promoted_type, M, K, N, B, shape.batch_shape);
    at::Tensor out = at::empty({B, M, N}, ops.self_b.options());

    if (M == 0 || N == 0 || B == 0) return finish_matmul_output(out, shape);
    if (K == 0) {
        at::Tensor result = has_bias ? (ops.bias_b * beta) : out.zero_();
        return finish_matmul_output(apply_matmul_activation(result, activation), shape);
    }

    auto coop_loadable = [](const at::Tensor& t) { return t.stride(-1) == 1 || t.stride(-2) == 1; };
    if (!coop_loadable(ops.self_b) || !coop_loadable(ops.other_b) || !fits_matmul_indexing(ops, out)) return simd_fallback();

    uint32_t strides_a[4], strides_b[4], strides_out[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(ops.self_b, strides_a);
    strides_of(ops.other_b, strides_b);
    strides_of(out, strides_out);
    if (has_bias) strides_of(ops.bias_b, strides_bias);

    uint32_t self_transposed = coop_transposed(ops.self_b) ? 1 : 0;
    uint32_t other_transposed = coop_transposed(ops.other_b) ? 1 : 0;
    uint32_t out_aligned = coop_aligned(out, false) ? 1 : 0;

    const uint32_t vecSize = get_dtype_vec_size(promoted_type);
    auto vec_aligned = [&](const at::Tensor& t, uint32_t transposed, const uint32_t (&strides)[4]) {
        uint32_t lead = transposed ? strides[2] : strides[1];
        return get_tensor_address(t) % (vecSize * t.element_size()) == 0 && lead % vecSize == 0 && strides[0] % vecSize == 0;
    };
    uint32_t a_vec_aligned = vec_aligned(ops.self_b, self_transposed, strides_a) ? 1 : 0;
    uint32_t b_vec_aligned = vec_aligned(ops.other_b, other_transposed, strides_b) ? 1 : 0;

    // without shared memory whole blocks load straight from A and B, so M, N and the operands must be block aligned
    uint64_t m_align = std::min<uint64_t>(std::countr_zero(M), 5);
    uint64_t n_align = std::min<uint64_t>(std::countr_zero(N), 5);
    bool direct_aligned = coop_aligned(ops.self_b, self_transposed) && coop_aligned(ops.other_b, other_transposed);

    std::vector<at::Tensor> readTensors = {ops.self_b, ops.other_b};
    if (has_bias) readTensors.push_back(ops.bias_b);

    materialize_cow(out);
    auto make_dispatch = [&](const TuneConfig& config, int64_t b0, int64_t batch) {
        if (!matmul_coop_kernel(config)) return matmul_simd_dispatch(ops, out, has_bias, activation, alpha, beta, config[9], config[7], b0, batch);
        CoopTiling t = matmul_coop_tiling(config);
        uint32_t tile_m = coop_tile_m(t);
        uint32_t tile_n = coop_tile_n(t);
        uint32_t threads = coop_threads(t);

        TuneDispatch d;
        d.key = ShaderKey{torchvulkan::Kernel::MATMUL_COOP, promoted_type};
        d.subgroupSize = t.subgroup;
        d.spd.push(threads)
             .push(t.subgroup)
             .push(t.warps_m)
             .push(t.warps_n)
             .push(t.frags_m)
             .push(t.frags_n)
             .push(t.bk)
             .push(static_cast<uint32_t>(alpha.toDouble() != 1.0))
             .push(static_cast<uint32_t>(activation))
             .push(has_bias)
             .push(self_transposed)
             .push(other_transposed)
             .push(out_aligned)
             .push(static_cast<uint32_t>(ceil_div(tile_m * t.bk / vecSize, threads))) // LOADS_A
             .push(static_cast<uint32_t>(M % tile_m == 0))
             .push(static_cast<uint32_t>(N % tile_n == 0))
             .push(a_vec_aligned)
             .push(b_vec_aligned)
             .push(t.block)
             .push(t.shared)
             .push(static_cast<uint32_t>(ceil_div(t.bk * tile_n / vecSize, threads))) // LOADS_B
             .push(COOP_PAD)
             .push(t.block); // BLOCK_K

        d.pcs.push(get_batch_address(ops.self_b, b0))
             .push(get_batch_address(ops.other_b, b0))
             .push(get_batch_address(out, b0))
             .push(has_bias ? get_batch_address(ops.bias_b, b0) : uint64_t(0))
             .push_array(strides_a)
             .push_array(strides_b)
             .push_array(strides_out)
             .push_array(strides_bias)
             .push(M)
             .push(N)
             .push(K)
             .push(uint32_t(0)) // padding
             .push_scalar(alpha, accumulate_type)
             .push_scalar(beta, accumulate_type);

        d.read = readTensors;
        d.write = {out};
        d.groupX = static_cast<uint32_t>(ceil_div(N, tile_n));
        d.groupY = static_cast<uint32_t>(ceil_div(M, tile_m));
        d.groupZ = static_cast<uint32_t>(batch);
        return d;
    };

    uint64_t max_m = uint64_t(1) << log2_ceil(M);
    uint64_t max_n = uint64_t(1) << log2_ceil(N);
    uint64_t max_b = uint64_t(1) << log2_ceil(B);
    TuneSpace space;
    space.params = {
        {"block", available_block_sizes},
        {"warps_m", {1, 2, 4, 8}},
        {"warps_n", {1, 2, 4, 8}},
        {"frags_m", {1, 2, 4}},
        {"frags_n", {1, 2, 4}},
        {"bk", {8, 16, 32, 64}},
        {"shared", {0, 1}},
        {"subgroup", subgroup_size_options(device)},
        {"kernel", {0, 1}},
        {"simd_tile_m", {128, 64}},
    };
    space.kernel_param = 8;
    space.valid = [&](const TuneConfig& config) {
        // each kernel takes only the first option of the other's params
        for (size_t i = 0; i < 9; i++) {
            if (i != 7 && !matmul_coop_kernel(config) && config[i] != space.params[i].options.front()) return false;
        }
        if (!matmul_coop_kernel(config)) return matmul_simd_fits(device, accumulate_type, config[9], config[7], M, N);
        if (config[9] != space.params[9].options.front()) return false;

        CoopTiling t = matmul_coop_tiling(config);
        uint64_t subgroups = t.warps_m * t.warps_n;
        uint64_t tile_m = coop_tile_m(t);
        uint64_t tile_n = coop_tile_n(t);

        // must match Shared<T> and EpilogueShared in helpers/gemm_coop.slang
        uint64_t stage_a = self_transposed ? t.bk * (tile_m + COOP_PAD) : tile_m * (t.bk + COOP_PAD);
        uint64_t stage_b = other_transposed ? tile_n * (t.bk + COOP_PAD) : t.bk * (tile_n + COOP_PAD);
        uint64_t staged = t.shared ? 2 * (stage_a + stage_b) : tile_m * t.bk + t.bk * tile_n;
        uint64_t shared_bytes = c10::elementSize(promoted_type) * staged + c10::elementSize(accumulate_type) * subgroups * t.block * t.block;

        if (t.bk % t.block != 0 || shared_bytes > limits.maxComputeSharedMemorySize) return false;
        if (!t.shared && (!direct_aligned || (1u << m_align) % t.block != 0 || (1u << n_align) % t.block != 0)) return false;
        if (subgroups > 8 || !fits_workgroup_size(device, coop_threads(t), t.subgroup)) return false;
        if (tile_m > std::max<uint64_t>(2 * max_m, t.block) || tile_n > std::max<uint64_t>(2 * max_n, t.block)) return false;
        if (ceil_div(max_n, tile_n) > limits.maxComputeWorkGroupCount[0] || ceil_div(max_m, tile_m) > limits.maxComputeWorkGroupCount[1]) return false;
        return max_b * round_up(max_m, tile_m) * round_up(max_n, tile_n) <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    };

    const int64_t max_batch = limits.maxComputeWorkGroupCount[2];
    const TuneConfig& config = device->tuner->select(
        ShaderKey{torchvulkan::Kernel::MATMUL_COOP, promoted_type},
        matmul_tune_key(ops, M, N, K, B) | (m_align << 40) | (n_align << 43) | (uint64_t(direct_aligned) << 46),
        space,
        [&](const TuneConfig& c) { return make_dispatch(c, 0, std::min(max_batch, B)); }
    );
    if (config.empty()) return simd_fallback();

    CoopTiling tiling = matmul_coop_tiling(config);
    const int64_t target_grid = 512;
    int64_t grid = ceil_div(M, coop_tile_m(tiling)) * ceil_div(N, coop_tile_n(tiling)) * B;
    int64_t split = 1;
    if (matmul_coop_kernel(config) && promoted_type == accumulate_type && B == 1 && grid < target_grid && K >= 4096) {
        while (
            split * 2 * grid <= target_grid && (K % (split * 2)) == 0 &&
            ((K / (split * 2)) % 64) == 0 && (K / (split * 2)) >= 512
        ) {
            split *= 2;
        }
    }

    if (split > 1) {
        at::Tensor a2 = ops.self_b.reshape({(int64_t)M, (int64_t)K});
        at::Tensor b2 = ops.other_b.reshape({(int64_t)K, (int64_t)N});
        int64_t ks = K / split;
        at::Tensor a_chunks = a2.as_strided({split, (int64_t)M, ks}, {ks * a2.stride(1), a2.stride(0), a2.stride(1)});
        at::Tensor b_chunks = b2.as_strided({split, ks, (int64_t)N}, {ks * b2.stride(0), b2.stride(0), b2.stride(1)});

        at::Tensor partial = dispatch_matmul_coop_shader(a_chunks, b_chunks, {}, alpha, 0, MatmulActivation::NONE, cpu_fallback);
        for (int64_t s = split / 2; s >= 1; s /= 2) {
            partial = torchvulkan::add_vulkan(partial.narrow(0, 0, s), partial.narrow(0, s, s), 1);
        }
        at::Tensor result = finish_matmul_output(partial, shape);
        if (has_bias) result = torchvulkan::add_vulkan(result, bias_.to(result.scalar_type()), beta);
        return apply_matmul_activation(result, activation);
    }

    for (int64_t b0 = 0; b0 < B; b0 += max_batch)
    {
        dispatch_tuned_shader(device, make_dispatch(config, b0, std::min(max_batch, B - b0)));
    }

    return finish_matmul_output(out, shape);
}

at::Tensor dispatch_matmul_shader(
    const at::Tensor& self, 
    const at::Tensor& other,
    const at::Tensor& bias,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback)
{
    DeviceContext* device = get_device_context(self);

    if (device->support_coopmat) return dispatch_matmul_coop_shader(self, other, bias, alpha, beta, activation, cpu_fallback);
    return dispatch_matmul_simd_shader(self, other, bias, alpha, beta, activation, cpu_fallback);
}

// the CPU's mm / addmm checks (mat1 is "self" in its messages)
void check_matrix_product(const char* name, const at::Tensor& mat1, const at::Tensor& mat2)
{
    TORCH_CHECK(mat1.dim() == 2, name, ": self must be a matrix, got ", mat1.dim(), "-D tensor");
    TORCH_CHECK(mat2.dim() == 2, name, ": mat2 must be a matrix, got ", mat2.dim(), "-D tensor");
    TORCH_CHECK(mat1.size(1) == mat2.size(0), name, ": mat1 and mat2 shapes cannot be multiplied (", mat1.size(0), "x", mat1.size(1), " and ",
        mat2.size(0), "x", mat2.size(1), ")");
}

at::Tensor mm_vulkan(
    const at::Tensor& self,
    const at::Tensor& other)
{
    check_matrix_product("mm", self, other);
    return dispatch_matmul_shader(
        self, other, {}, 1, 0, MatmulActivation::NONE,
        [&]() { return at::mm(self.to(at::kCPU), other.to(at::kCPU)).to(self.device()); }
    );
}

at::Tensor bmm_vulkan(
    const at::Tensor& self, 
    const at::Tensor& other)
{
    // the structured meta function's checks
    TORCH_CHECK(self.dim() == 3, "batch1 must be a 3D tensor");
    TORCH_CHECK(other.dim() == 3, "batch2 must be a 3D tensor");
    TORCH_CHECK(self.device() == other.device(), "Expected all tensors to be on the same device, but found at least two devices, ", self.device(),
        " and ", other.device(), "!");
    TORCH_CHECK(self.scalar_type() == other.scalar_type(), "expected scalar type ", self.scalar_type(), " but found ", other.scalar_type());
    TORCH_CHECK(other.size(0) == self.size(0) && other.size(1) == self.size(2), "Expected size for first two dimensions of batch2 tensor to be: [",
        self.size(0), ", ", self.size(2), "] but got: [", other.size(0), ", ", other.size(1), "].");
    return dispatch_matmul_shader(
        self, other, {}, 1, 0, MatmulActivation::NONE,
        [&]() { return at::bmm(self.to(at::kCPU), other.to(at::kCPU)).to(self.device()); }
    );
}

at::Tensor addmm_vulkan(
    const at::Tensor& input, 
    const at::Tensor& mat1, 
    const at::Tensor& mat2, 
    const at::Scalar& beta, 
    const at::Scalar& alpha) 
{
    for (const at::Tensor* t : {&mat1, &mat2}) {
        TORCH_CHECK(t->device() == input.device(), "Expected all tensors to be on the same device, but found at least two devices, ", input.device(),
            " and ", t->device(), "!");
    }
    check_matrix_product("addmm", mat1, mat2);
    return dispatch_matmul_shader(
        mat1, mat2, input, alpha, beta, MatmulActivation::NONE,
        [&]() { return at::addmm(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha).to(mat1.device()); }
    );
}

at::Tensor baddbmm_vulkan(
    const at::Tensor& input, 
    const at::Tensor& mat1, 
    const at::Tensor& mat2, 
    const at::Scalar& beta, 
    const at::Scalar& alpha)
{
    TORCH_CHECK(input.scalar_type() == mat1.scalar_type() && mat1.scalar_type() == mat2.scalar_type(), "Input dtypes must be the same, got: input ",
        input.dtype().name(), ", batch1: ", mat1.dtype().name(), ", batch2: ", mat2.dtype().name());
    return dispatch_matmul_shader(
        mat1, mat2, input, alpha, beta, MatmulActivation::NONE,
        [&]() { return at::baddbmm(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha).to(mat1.device()); }
    );
}

at::Tensor addmm_activation_vulkan(
    const at::Tensor& input,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    bool use_gelu)
{
    MatmulActivation activation = use_gelu ? MatmulActivation::GELU : MatmulActivation::RELU;
    return dispatch_matmul_shader(
        mat1, mat2, input, alpha, beta, activation,
        [&]() { return at::_addmm_activation(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha, use_gelu).to(mat1.device()); }
    );
}

at::Tensor& bmm_out_vulkan(const at::Tensor& self, const at::Tensor& other, at::Tensor& out)
{
    check_out_device(out, self);
    return fill_out(out, bmm_vulkan(self, other));
}

at::Tensor& addmm_out_vulkan(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2, const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out)
{
    return fill_out(out, addmm_vulkan(input, mat1, mat2, beta, alpha));
}

at::Tensor& baddbmm_out_vulkan(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2, const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out)
{
    return fill_out(out, baddbmm_vulkan(input, mat1, mat2, beta, alpha));
}

at::Tensor& addmm_activation_out_vulkan(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2, const at::Scalar& beta, const at::Scalar& alpha, bool use_gelu, at::Tensor& out)
{
    return fill_out(out, addmm_activation_vulkan(input, mat1, mat2, beta, alpha, use_gelu));
}

// torch's _scaled_mm_out_cpu_emulated: float8 operands upcast and scaled (one scale each, or a row of A by a column of B),
// multiplied in float32
at::Tensor& scaled_mm_out_vulkan(const at::Tensor& mat1, const at::Tensor& mat2, const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& scale_result, std::optional<at::ScalarType> out_dtype,
    bool /* use_fast_accum */, at::Tensor& out)
{
    TORCH_CHECK_VALUE(!out_dtype || *out_dtype == out.scalar_type(), "out_dtype must match output matrix type");
    TORCH_CHECK(mat1.dim() == 2, "mat1 must be a matrix");
    TORCH_CHECK(mat2.dim() == 2, "mat2 must be a matrix");
    TORCH_CHECK(mat1.size(1) == mat2.size(0), "mat_a and mat_b shapes cannot be multiplied (", mat1.size(0), "x", mat1.size(1), " and ",
        mat2.size(0), "x", mat2.size(1), ")");
    TORCH_CHECK_VALUE(at::isFloat8Type(mat1.scalar_type()) && at::isFloat8Type(mat2.scalar_type()), "mat1 and mat2 must be fp8 types, got: ",
        mat1.scalar_type(), mat2.scalar_type());
    bool tensorwise = scale_a.numel() == 1 && scale_b.numel() == 1;
    bool rowwise = scale_a.dim() == 2 && scale_b.dim() == 2 && scale_a.size(0) == mat1.size(0) && scale_a.size(1) == 1 &&
        scale_b.size(0) == 1 && scale_b.size(1) == mat2.size(1);
    TORCH_CHECK_VALUE(tensorwise || rowwise, "Invalid scaling configuration");
    TORCH_CHECK_VALUE(scale_a.scalar_type() == at::kFloat, "scale_a must have Float elements");
    TORCH_CHECK_VALUE(scale_b.scalar_type() == at::kFloat, "scale_b must have Float elements");
    TORCH_CHECK(!scale_result || (scale_result->numel() == 1 && scale_result->scalar_type() == at::kFloat), "scale_result must be a float scalar");
    TORCH_CHECK(!bias || bias->numel() == mat2.size(1), "Bias must be size ", mat2.size(1), " but got ", bias->numel());

    at::native::resize_output(out, {mat1.size(0), mat2.size(1)});
    at::ScalarType target = out_dtype.value_or(at::kBFloat16);
    at::Tensor a = at::mul(mat1.contiguous().to(at::kFloat), tensorwise ? scale_a.reshape({}) : scale_a);
    at::Tensor b = at::mul(mat2.contiguous().to(at::kFloat), tensorwise ? scale_b.reshape({}) : scale_b);
    at::Tensor product = at::matmul(a, b);
    if (bias) product.add_(*bias);
    if (scale_result && (target == at::kFloat8_e4m3fn || target == at::kFloat8_e5m2)) {
        product = at::mul(product, at::reciprocal(scale_result->reshape({})));
    }
    out.copy_(product.to(out.scalar_type()));
    return out;
}

at::Tensor scaled_mm_vulkan(const at::Tensor& mat1, const at::Tensor& mat2, const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& scale_result, std::optional<at::ScalarType> out_dtype,
    bool use_fast_accum)
{
    at::Tensor out = at::empty({0}, mat1.options().dtype(out_dtype.value_or(mat1.scalar_type())));
    return scaled_mm_out_vulkan(mat1, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out);
}

// _scaled_mm_v2 as the CPU runs it: one scale per operand, tensorwise or rowwise, nothing swizzled, then _scaled_mm
at::Tensor& scaled_mm_v2_out_vulkan(const at::Tensor& mat_a, const at::Tensor& mat_b, const at::ITensorListRef& scale_a, at::IntArrayRef recipe_a,
    at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b, at::IntArrayRef recipe_b, at::IntArrayRef swizzle_b, const std::optional<at::Tensor>& bias,
    std::optional<at::ScalarType> out_dtype, at::IntArrayRef contraction_dim, bool use_fast_accum, at::Tensor& out)
{
    TORCH_CHECK_VALUE(contraction_dim.empty() || (contraction_dim.size() == 2 && contraction_dim[0] == 1 && contraction_dim[1] == 0),
        "torch._scaled_mm_v2 only supports contraction_dim=(1, 0)");
    TORCH_CHECK_VALUE(scale_a.size() == 1 && scale_a.front().scalar_type() == at::kFloat, "scale_a must have 1 Float element");
    TORCH_CHECK_VALUE(scale_b.size() == 1 && scale_b.front().scalar_type() == at::kFloat, "scale_b must have 1 Float element");
    auto no_swizzle = [](at::IntArrayRef s) { return std::all_of(s.begin(), s.end(), [](int64_t v) { return v == 0; }); };
    TORCH_CHECK_VALUE(no_swizzle(swizzle_a) && no_swizzle(swizzle_b), "Vulkan does not support swizzle.");
    // ScalingType: TensorWise = 0, RowWise = 1
    auto known = [](at::IntArrayRef r) { return r.size() == 1 && (r[0] == 0 || r[0] == 1); };
    TORCH_CHECK_VALUE(known(recipe_a) && known(recipe_b), "Invalid scaling configuration for _scaled_mm_v2: unsupported recipe(s). Got mat_a.dtype=",
        mat_a.scalar_type(), ", mat_b.dtype=", mat_b.scalar_type(), ", recipe_a.size()=", recipe_a.size(), ", recipe_b.size()=", recipe_b.size());
    return scaled_mm_out_vulkan(mat_a, mat_b, scale_a.front(), scale_b.front(), bias, std::nullopt, out_dtype, use_fast_accum, out);
}

at::Tensor scaled_mm_v2_vulkan(const at::Tensor& mat_a, const at::Tensor& mat_b, const at::ITensorListRef& scale_a, at::IntArrayRef recipe_a,
    at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b, at::IntArrayRef recipe_b, at::IntArrayRef swizzle_b, const std::optional<at::Tensor>& bias,
    std::optional<at::ScalarType> out_dtype, at::IntArrayRef contraction_dim, bool use_fast_accum)
{
    at::Tensor out = at::empty({0}, mat_a.options().dtype(out_dtype.value_or(mat_a.scalar_type())));
    return scaled_mm_v2_out_vulkan(mat_a, mat_b, scale_a, recipe_a, swizzle_a, scale_b, recipe_b, swizzle_b, bias, out_dtype, contraction_dim,
        use_fast_accum, out);
}

// int8 cooperative-matrix shapes with int32 accumulation, as {block (M = N), K}: NVIDIA offers 16x16x32 only
void int8_coop_shapes(DeviceContext* device, std::vector<uint32_t>& blocks, std::vector<uint32_t>& block_ks)
{
    if (!device->support_coopmat) return;
    for (const CoopMatShape& s : device->coopmat_shapes) {
        if (s.a != at::kChar || s.b != at::kChar || s.c != at::kInt || s.result != at::kInt || s.m != s.n) continue;
        bool listed = false; // drivers list each shape again with saturating accumulation
        for (size_t i = 0; i < blocks.size(); i++) listed |= blocks[i] == s.m && block_ks[i] == s.k;
        if (listed) continue;
        blocks.push_back(s.m);
        block_ks.push_back(s.k);
    }
}

// The epilogue of int_mm_scaled_coop_main: out = float(acc) * scale_a * scale_b (+ bias) as dtype. The scales are
// contiguous float32 with one value or one per row (scale_a) / column (scale_b); the bias is contiguous float32 [N].
struct Int8ScaledEpilogue
{
    at::Tensor scale_a;
    at::Tensor scale_b;
    at::Tensor bias;
    at::ScalarType dtype;
};

// self @ mat2 for int8 [M, K] x [K, N] on int8 cooperative matrices into the contiguous [M, N] result: int32 for
// _int_mm (no epilogue, tuned against the scalar kernel), or the scaled epilogue's dtype. Returns false, dispatching
// nothing, when no coop config applies.
bool int8_mm_coop(DeviceContext* device, const at::Tensor& self, const at::Tensor& mat2, const at::Tensor& result,
    const Int8ScaledEpilogue* epilogue, const std::function<TuneDispatch()>& scalar_dispatch)
{
    const int64_t M = self.size(0), K = self.size(1), N = mat2.size(1);
    std::vector<uint32_t> blocks, block_ks;
    int8_coop_shapes(device, blocks, block_ks);
    auto coop_loadable = [](const at::Tensor& t) { return t.stride(-1) == 1 || t.stride(-2) == 1; };
    if (blocks.empty() || !coop_loadable(self) || !coop_loadable(mat2) || !fits_32bit_indexing({self, mat2, result})) return false;

    const bool scaled = epilogue != nullptr;
    const bool has_bias = scaled && epilogue->bias.defined();
    const ShaderKey shader = scaled ? ShaderKey{torchvulkan::Kernel::INT_MM_SCALED_COOP, epilogue->dtype}
                                    : ShaderKey{torchvulkan::Kernel::INT_MM_COOP, at::kChar};

    // the coop kernel takes [batch, rows, cols] strides
    at::Tensor a = self.unsqueeze(0), b = mat2.unsqueeze(0), c = result.unsqueeze(0);
    uint32_t strides_a[4], strides_b[4], strides_out[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(a, strides_a);
    strides_of(b, strides_b);
    strides_of(c, strides_out);
    uint32_t a_transposed = coop_transposed(a) ? 1 : 0;
    uint32_t b_transposed = coop_transposed(b) ? 1 : 0;
    // int_mm_scaled_coop_main loads the int8 operands with this VEC as a literal 4
    const uint32_t vecSize = get_dtype_vec_size(at::kChar);
    auto vec_aligned = [&](const at::Tensor& t, uint32_t transposed, const uint32_t (&strides)[4]) {
        uint32_t lead = transposed ? strides[2] : strides[1];
        return get_tensor_address(t) % vecSize == 0 && lead % vecSize == 0;
    };
    uint32_t a_vec_aligned = vec_aligned(a, a_transposed, strides_a) ? 1 : 0;
    uint32_t b_vec_aligned = vec_aligned(b, b_transposed, strides_b) ? 1 : 0;
    uint64_t m_align = std::min<uint64_t>(std::countr_zero(static_cast<uint64_t>(M)), 5);
    uint64_t n_align = std::min<uint64_t>(std::countr_zero(static_cast<uint64_t>(N)), 5);
    bool direct_aligned = coop_aligned(a, a_transposed) && coop_aligned(b, b_transposed);

    // params: shape (index into blocks), warps_m, warps_n, frags_m, frags_n, bk, shared, subgroup, pad, kernel
    auto make_dispatch = [&](const TuneConfig& config) {
        if (config[9] == 0) return scalar_dispatch();
        CoopTiling t{blocks[config[0]], config[1], config[2], config[3], config[4], config[5], config[7], config[6]};
        uint32_t block_k = block_ks[config[0]];
        uint32_t tile_m = coop_tile_m(t);
        uint32_t tile_n = coop_tile_n(t);
        uint32_t threads = coop_threads(t);

        TuneDispatch d;
        d.key = shader;
        d.subgroupSize = t.subgroup;
        d.spd.push(threads)
             .push(t.subgroup)
             .push(t.warps_m)
             .push(t.warps_n)
             .push(t.frags_m)
             .push(t.frags_n)
             .push(t.bk)
             .push(uint32_t(0)) // HAS_ALPHA
             .push(uint32_t(0)) // ACTIVATION
             .push(uint32_t(has_bias)) // HAS_BIAS
             .push(a_transposed)
             .push(b_transposed)
             .push(coop_aligned(c, false) ? uint32_t(1) : uint32_t(0))
             .push(static_cast<uint32_t>(ceil_div(tile_m * t.bk / vecSize, threads))) // LOADS_A
             .push(static_cast<uint32_t>(M % tile_m == 0))
             .push(static_cast<uint32_t>(N % tile_n == 0))
             .push(a_vec_aligned)
             .push(b_vec_aligned)
             .push(t.block)
             .push(t.shared)
             .push(static_cast<uint32_t>(ceil_div(t.bk * tile_n / vecSize, threads))) // LOADS_B
             .push(config[8]) // PAD
             .push(block_k);
        if (scaled) {
            // IntMmScaledPushConstants in ops/matmul_coop.slang
            uint32_t scale_layout = (epilogue->scale_a.numel() == M && M != 1 ? 1u : 0u) |
                (epilogue->scale_b.numel() == N && N != 1 ? 2u : 0u);
            d.pcs.push(get_tensor_address(a))
                 .push(get_tensor_address(b))
                 .push(get_tensor_address(c))
                 .push(has_bias ? get_tensor_address(epilogue->bias) : uint64_t(0))
                 .push(get_tensor_address(epilogue->scale_a))
                 .push(get_tensor_address(epilogue->scale_b))
                 .push_array(strides_a)
                 .push_array(strides_b)
                 .push_array(strides_out)
                 .push(static_cast<uint32_t>(M))
                 .push(static_cast<uint32_t>(N))
                 .push(static_cast<uint32_t>(K))
                 .push(scale_layout);
            d.read = {a, b, epilogue->scale_a, epilogue->scale_b};
            if (has_bias) d.read.push_back(epilogue->bias);
        } else {
            d.pcs.push(get_tensor_address(a))
                 .push(get_tensor_address(b))
                 .push(get_tensor_address(c))
                 .push(uint64_t(0))
                 .push_array(strides_a)
                 .push_array(strides_b)
                 .push_array(strides_out)
                 .push_array(strides_bias)
                 .push(static_cast<uint32_t>(M))
                 .push(static_cast<uint32_t>(N))
                 .push(static_cast<uint32_t>(K))
                 .push(uint32_t(0)) // padding
                 .push(int32_t(1))  // alpha
                 .push(int32_t(0)); // beta
            d.read = {a, b};
        }
        d.write = {c};
        d.groupX = static_cast<uint32_t>(ceil_div(N, tile_n));
        d.groupY = static_cast<uint32_t>(ceil_div(M, tile_m));
        return d;
    };

    std::vector<uint32_t> shape_indices(blocks.size());
    for (uint32_t i = 0; i < blocks.size(); i++) shape_indices[i] = i;
    const auto& limits = device->properties.limits;
    uint64_t max_m = uint64_t(1) << log2_ceil(M);
    uint64_t max_n = uint64_t(1) << log2_ceil(N);
    TuneSpace space;
    space.params = {
        {"shape", shape_indices},
        {"warps_m", {1, 2, 4, 8}},
        {"warps_n", {1, 2, 4, 8}},
        {"frags_m", {1, 2, 4}},
        {"frags_n", {1, 2, 4}},
        {"bk", {16, 32, 64, 128}},
        {"shared", {0, 1}},
        {"subgroup", subgroup_size_options(device)},
        {"pad", {0, 16}}, // shared-memory rows stay 16-byte aligned, as coop loads require
        // the scaled epilogue has no scalar kernel; its callers fall back to _int_mm and elementwise scaling
        {"kernel", scaled ? std::vector<uint32_t>{1} : std::vector<uint32_t>{0, 1}},
    };
    space.kernel_param = 9;
    space.valid = [&](const TuneConfig& config) {
        // the scalar kernel takes only the first option of the coop params
        if (config[9] == 0) {
            for (size_t i = 0; i < 9; i++) if (config[i] != space.params[i].options.front()) return false;
            return true;
        }
        CoopTiling t{blocks[config[0]], config[1], config[2], config[3], config[4], config[5], config[7], config[6]};
        uint32_t block_k = block_ks[config[0]];
        uint64_t pad = config[8];
        if (!t.shared && pad != space.params[8].options.front()) return false;
        uint64_t subgroups = t.warps_m * t.warps_n;
        uint64_t tile_m = coop_tile_m(t);
        uint64_t tile_n = coop_tile_n(t);

        // must match Shared<T> and EpilogueShared in helpers/gemm_coop.slang (int8 operands, int32 epilogue)
        uint64_t stage_a = a_transposed ? t.bk * (tile_m + pad) : tile_m * (t.bk + pad);
        uint64_t stage_b = b_transposed ? tile_n * (t.bk + pad) : t.bk * (tile_n + pad);
        uint64_t staged = t.shared ? 2 * (stage_a + stage_b) : tile_m * t.bk + t.bk * tile_n;
        uint64_t shared_bytes = staged + sizeof(int32_t) * subgroups * t.block * t.block;

        if (t.bk % block_k != 0 || shared_bytes > limits.maxComputeSharedMemorySize) return false;
        // a transposed A staged one fragment step deep gives wrong results on the RX 6800 XT (AMD's Windows driver
        // emulates int8 coop on RDNA2) once tiles reach 64 rows; float types and NVIDIA are fine
        if (t.shared && a_transposed && t.bk == block_k) return false;
        if (!t.shared && (!direct_aligned || (1u << m_align) % t.block != 0 || (1u << n_align) % t.block != 0)) return false;
        if (subgroups > 8 || !fits_workgroup_size(device, coop_threads(t), t.subgroup)) return false;
        if (tile_m > std::max<uint64_t>(2 * max_m, t.block) || tile_n > std::max<uint64_t>(2 * max_n, t.block)) return false;
        if (ceil_div(max_n, tile_n) > limits.maxComputeWorkGroupCount[0] || ceil_div(max_m, tile_m) > limits.maxComputeWorkGroupCount[1]) return false;
        return round_up(max_m, tile_m) * round_up(max_n, tile_n) <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    };

    uint64_t key = a_transposed | (b_transposed << 1) | (log2_ceil(M) << 8) | (log2_ceil(N) << 16) | (log2_ceil(K) << 24) |
        (m_align << 40) | (n_align << 43) | (uint64_t(direct_aligned) << 46) | (uint64_t(has_bias) << 47);
    const TuneConfig& config = device->tuner->select(shader, key, space, make_dispatch);
    if (config.empty()) {
        if (scaled) return false;
        dispatch_tuned_shader(device, scalar_dispatch());
        return true;
    }
    dispatch_tuned_shader(device, make_dispatch(config));
    return true;
}

// torch._int_mm: int8 [M, K] x int8 [K, N] -> int32 [M, N]
at::Tensor& int_mm_out_vulkan(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out)
{
    TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2, "_int_mm: expected 2D tensors, got ", self.dim(), "D and ", mat2.dim(), "D");
    TORCH_CHECK(self.scalar_type() == at::kChar && mat2.scalar_type() == at::kChar,
        "_int_mm: expected int8 inputs, got ", self.scalar_type(), " and ", mat2.scalar_type());
    TORCH_CHECK(self.size(1) == mat2.size(0), "_int_mm: self.size(1) (", self.size(1), ") must match mat2.size(0) (", mat2.size(0), ")");
    TORCH_CHECK(out.scalar_type() == at::kInt, "_int_mm: out must be int32, got ", out.scalar_type());
    const int64_t M = self.size(0), K = self.size(1), N = mat2.size(1);
    TORCH_CHECK(M <= UINT32_MAX && N <= UINT32_MAX && K <= UINT32_MAX, "_int_mm: dimensions too large");
    at::native::resize_output(out, {M, N});
    if (M == 0 || N == 0) return out;
    if (K == 0) return out.zero_();

    // the kernels write rows of a contiguous result
    at::Tensor result = out.is_contiguous() ? out : at::empty({M, N}, out.options());
    DeviceContext* device = get_device_context(self);
    materialize_cow(result);

    std::function<TuneDispatch()> scalar_dispatch = [&]() {
        TuneDispatch d;
        d.key = ShaderKey{torchvulkan::Kernel::INT_MM, at::kChar};
        d.subgroupSize = device->default_subgroup_size;
        d.pcs.push(get_tensor_address(self))
             .push(get_tensor_address(mat2))
             .push(get_tensor_address(result))
             .push(self.stride(0))
             .push(self.stride(1))
             .push(mat2.stride(0))
             .push(mat2.stride(1))
             .push(result.stride(0))
             .push(static_cast<uint32_t>(M))
             .push(static_cast<uint32_t>(N))
             .push(static_cast<uint32_t>(K));
        d.read = {self, mat2};
        d.write = {result};
        d.groupX = static_cast<uint32_t>(ceil_div(N, 64));
        d.groupY = static_cast<uint32_t>(ceil_div(M, 64));
        return d;
    };

    if (!int8_mm_coop(device, self, mat2, result, nullptr, scalar_dispatch)) dispatch_tuned_shader(device, scalar_dispatch());
    if (!result.is_same(out)) out.copy_(result);
    return out;
}

at::Tensor int_mm_vulkan(const at::Tensor& self, const at::Tensor& mat2)
{
    at::Tensor out = at::empty({0}, self.options().dtype(at::kInt));
    int_mm_out_vulkan(self, mat2, out);
    return out;
}

// torchvulkan::int_mm_scaled: (self @ mat2) * scale_a * scale_b + bias for int8 operands, as out_dtype (float32 by
// default). scale_a has 1 or M values (e.g. [M, 1]), scale_b 1 or N (e.g. [1, N]), both float32; bias is [N]. The
// product is accumulated exactly in int32 and scaled in float32, in that order.
void check_int_mm_scaled(const at::Tensor& self, const at::Tensor& mat2, const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias, at::ScalarType dtype)
{
    TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2, "int_mm_scaled: expected 2D tensors, got ", self.dim(), "D and ", mat2.dim(), "D");
    TORCH_CHECK(self.scalar_type() == at::kChar && mat2.scalar_type() == at::kChar,
        "int_mm_scaled: expected int8 inputs, got ", self.scalar_type(), " and ", mat2.scalar_type());
    TORCH_CHECK(self.size(1) == mat2.size(0), "int_mm_scaled: self.size(1) (", self.size(1), ") must match mat2.size(0) (", mat2.size(0), ")");
    TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_b.scalar_type() == at::kFloat,
        "int_mm_scaled: expected float32 scales, got ", scale_a.scalar_type(), " and ", scale_b.scalar_type());
    TORCH_CHECK(scale_a.numel() == 1 || scale_a.numel() == self.size(0),
        "int_mm_scaled: scale_a must have 1 or M (", self.size(0), ") elements, got ", scale_a.numel());
    TORCH_CHECK(scale_b.numel() == 1 || scale_b.numel() == mat2.size(1),
        "int_mm_scaled: scale_b must have 1 or N (", mat2.size(1), ") elements, got ", scale_b.numel());
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->numel() == mat2.size(1), "int_mm_scaled: bias must have N (", mat2.size(1), ") elements, got ", bias->numel());
        TORCH_CHECK(at::isFloatingType(bias->scalar_type()), "int_mm_scaled: expected a floating-point bias, got ", bias->scalar_type());
    }
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "int_mm_scaled: out_dtype must be float32, float16 or bfloat16, got ", dtype);
}

at::Tensor int_mm_scaled_reference(const at::Tensor& self, const at::Tensor& mat2, const at::Tensor& scale_a,
    const at::Tensor& scale_b, const std::optional<at::Tensor>& bias, std::optional<at::ScalarType> out_dtype)
{
    const at::ScalarType dtype = out_dtype.value_or(at::kFloat);
    check_int_mm_scaled(self, mat2, scale_a, scale_b, bias, dtype);
    const int64_t M = self.size(0), N = mat2.size(1);
    at::Tensor acc = at::_int_mm(self, mat2).to(at::kFloat);
    acc.mul_(scale_a.reshape({scale_a.numel() == 1 ? 1 : M, 1})).mul_(scale_b.reshape({1, scale_b.numel() == 1 ? 1 : N}));
    if (bias.has_value() && bias->defined()) acc.add_(bias->to(at::kFloat).reshape({1, N}));
    return acc.to(dtype);
}

at::Tensor int_mm_scaled_vulkan(const at::Tensor& self, const at::Tensor& mat2, const at::Tensor& scale_a,
    const at::Tensor& scale_b, const std::optional<at::Tensor>& bias, std::optional<at::ScalarType> out_dtype)
{
    const at::ScalarType dtype = out_dtype.value_or(at::kFloat);
    check_int_mm_scaled(self, mat2, scale_a, scale_b, bias, dtype);
    const int64_t M = self.size(0), K = self.size(1), N = mat2.size(1);
    TORCH_CHECK(M <= UINT32_MAX && N <= UINT32_MAX && K <= UINT32_MAX, "int_mm_scaled: dimensions too large");
    const bool has_bias = bias.has_value() && bias->defined();
    for (const at::Tensor& t : {mat2, scale_a, scale_b}) {
        TORCH_CHECK(t.device() == self.device(), "int_mm_scaled: expected all tensors on ", self.device(), ", got ", t.device());
    }
    if (has_bias) TORCH_CHECK(bias->device() == self.device(), "int_mm_scaled: expected the bias on ", self.device(), ", got ", bias->device());

    DeviceContext* device = get_device_context(self);
    // a 16-bit result the epilogue isn't built for here (bfloat16 emulated on RDNA3): the float32 epilogue and one cast,
    // rather than _int_mm and the elementwise chain
    if (M > 0 && N > 0 && K > 0 && dtype != at::kFloat && !can_dispatch(device, torchvulkan::Kernel::INT_MM_SCALED_COOP, dtype) &&
        can_dispatch(device, torchvulkan::Kernel::INT_MM_SCALED_COOP, at::kFloat)) {
        return int_mm_scaled_vulkan(self, mat2, scale_a, scale_b, bias, at::kFloat).to(dtype);
    }
    if (M == 0 || N == 0 || K == 0 || !can_dispatch(device, torchvulkan::Kernel::INT_MM_SCALED_COOP, dtype)) {
        return int_mm_scaled_reference(self, mat2, scale_a, scale_b, bias, out_dtype);
    }
    at::Tensor out = at::empty({M, N}, self.options().dtype(dtype));
    materialize_cow(out);
    Int8ScaledEpilogue epilogue{
        scale_a.reshape({-1}).contiguous(),
        scale_b.reshape({-1}).contiguous(),
        has_bias ? bias->to(at::kFloat).reshape({-1}).contiguous() : at::Tensor(),
        dtype,
    };
    std::function<TuneDispatch()> no_scalar = []() -> TuneDispatch {
        TORCH_CHECK(false, "int_mm_scaled: the scaled epilogue has no scalar kernel");
        return TuneDispatch{};
    };
    if (!int8_mm_coop(device, self, mat2, out, &epilogue, no_scalar)) {
        // no int8 cooperative matrices here: _int_mm (scalar kernel) and elementwise scaling
        return int_mm_scaled_reference(self, mat2, scale_a, scale_b, bias, out_dtype);
    }
    return out;
}


// torchvulkan::quantize_per_row: symmetric per-row quantization of a [rows, cols] float tensor to int8 codes in
// [-qmax, qmax] (127 for int8, 7 for int4 codes held in int8) and a float32 [rows, 1] scale, the activation side of
// int_mm_scaled: scale = max(amax(|x|), 1e-10) / qmax, q = clamp(round(x * (qmax / max(amax(|x|), 1e-10))), -qmax, qmax),
// rounding half to even like torch.round, and qmax / amax as torch evaluates it (reciprocal(amax) * qmax)
void check_quantize_per_row(const at::Tensor& x, double qmax)
{
    TORCH_CHECK(x.dim() == 2, "quantize_per_row: expected a 2D tensor, got ", x.dim(), "D");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
        "quantize_per_row: expected a float32, float16 or bfloat16 tensor, got ", x.scalar_type());
    TORCH_CHECK(qmax >= 1.0 && qmax <= 127.0, "quantize_per_row: qmax must be in [1, 127], got ", qmax);
}

std::tuple<at::Tensor, at::Tensor> quantize_per_row_reference(const at::Tensor& x, double qmax)
{
    check_quantize_per_row(x, qmax);
    at::Tensor xf = x.to(at::kFloat);
    at::Tensor amax = xf.abs().amax(-1, /*keepdim=*/true).clamp_min_(1e-10);
    at::Tensor q = (xf * (static_cast<float>(qmax) / amax)).round_().clamp_(-qmax, qmax).to(at::kChar);
    return {q, amax.div_(static_cast<float>(qmax))};
}

std::tuple<at::Tensor, at::Tensor> quantize_per_row_vulkan(const at::Tensor& x, double qmax)
{
    check_quantize_per_row(x, qmax);
    const int64_t rows = x.size(0), cols = x.size(1);
    DeviceContext* device = get_device_context(x);
    const auto& limits = device->properties.limits;
    // a 16-bit input the kernel isn't built for here (bfloat16 emulated): one cast to float32 rather than the six passes
    if (rows > 0 && cols > 0 && x.scalar_type() != at::kFloat && !can_dispatch(device, torchvulkan::Kernel::QUANTIZE_ROWS, x.scalar_type()) &&
        can_dispatch(device, torchvulkan::Kernel::QUANTIZE_ROWS, at::kFloat)) {
        return quantize_per_row_vulkan(x.to(at::kFloat), qmax);
    }
    if (rows == 0 || cols == 0 || !can_dispatch(device, torchvulkan::Kernel::QUANTIZE_ROWS, x.scalar_type()) ||
        !can_dispatch(device, torchvulkan::Kernel::INT_MM, at::kChar) ||
        cols > UINT32_MAX || rows > int64_t(limits.maxComputeWorkGroupCount[1]) * 32768) {
        return quantize_per_row_reference(x, qmax);
    }
    at::Tensor input = x.stride(1) == 1 ? x : x.contiguous();
    TORCH_CHECK(input.stride(0) <= UINT32_MAX, "quantize_per_row: row stride too large");
    if (!fits_32bit_indexing({input})) return quantize_per_row_reference(x, qmax);
    at::Tensor q = at::empty({rows, cols}, x.options().dtype(at::kChar));
    at::Tensor scale = at::empty({rows, 1}, x.options().dtype(at::kFloat));

    // core/indexing's flat_group: rows of 32768 workgroups
    const uint32_t group_x = static_cast<uint32_t>(std::min<int64_t>(rows, 32768));
    const uint32_t group_y = static_cast<uint32_t>(ceil_div(rows, 32768));
    const uint32_t wg = std::min<uint32_t>(256, limits.maxComputeWorkGroupSize[0]);
    SpecializationBuilder spd{};
    spd.push(uint32_t(1) << (31 - std::countl_zero(wg))); // WG_x, a power of two for the tree reduction
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(input))
       .push(get_tensor_address(q))
       .push(get_tensor_address(scale))
       .push(static_cast<uint32_t>(rows))
       .push(static_cast<uint32_t>(cols))
       .push(static_cast<uint32_t>(input.stride(0)))
       .push(static_cast<float>(qmax));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::QUANTIZE_ROWS, x.scalar_type()},
        device->default_subgroup_size,
        spd.build(),
        pcs.build(),
        /* read = */ {input},
        /* write = */ {q, scale},
        group_x, group_y, 1);
    return {q, scale};
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("mm", &mm_vulkan);
    m.impl("_scaled_mm_v2", &scaled_mm_v2_vulkan);
    m.impl("_scaled_mm_v2.out", &scaled_mm_v2_out_vulkan);
    m.impl("_scaled_mm", &scaled_mm_vulkan);
    m.impl("_scaled_mm.out", &scaled_mm_out_vulkan);
    m.impl("bmm", &bmm_vulkan);
    m.impl("addmm", &addmm_vulkan);
    m.impl("baddbmm", &baddbmm_vulkan);
    m.impl("_addmm_activation", &addmm_activation_vulkan);
    m.impl("bmm.out", &bmm_out_vulkan);
    m.impl("addmm.out", &addmm_out_vulkan);
    m.impl("baddbmm.out", &baddbmm_out_vulkan);
    m.impl("_addmm_activation.out", &addmm_activation_out_vulkan);
    m.impl("_int_mm", &int_mm_vulkan);
    m.impl("_int_mm.out", &int_mm_out_vulkan);
}

TORCH_LIBRARY(torchvulkan, m) {
    m.def("int_mm_scaled(Tensor self, Tensor mat2, Tensor scale_a, Tensor scale_b, Tensor? bias=None, "
          "ScalarType? out_dtype=None) -> Tensor");
    m.def("quantize_per_row(Tensor x, float qmax=127.0) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(torchvulkan, CompositeExplicitAutograd, m) {
    m.impl("int_mm_scaled", &int_mm_scaled_reference);
    m.impl("quantize_per_row", &quantize_per_row_reference);
}

TORCH_LIBRARY_IMPL(torchvulkan, PrivateUse1, m) {
    m.impl("int_mm_scaled", &int_mm_scaled_vulkan);
    m.impl("quantize_per_row", &quantize_per_row_vulkan);
}
