#include <torch/extension.h>
#include <ATen/ExpandUtils.h>
#include <ATen/SDPBackend.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/transformers/attention.h>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>
#include "vulkan/generator.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace torchvulkan {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// q [B, Hq, L, D], k [B, Hk, S, D], v [B, Hk, S, Dv], bias broadcast to [B, Hq, L, S]
struct Attention {
    at::Tensor q;
    at::Tensor k;
    at::Tensor v;
    at::Tensor bias;
    int64_t B = 0;
    int64_t Hq = 0;
    int64_t Hk = 0;
    int64_t L = 0;
    int64_t S = 0;
    int64_t D = 0;
    int64_t Dv = 0;
    int64_t group = 1;
    bool causal = false;
    double scale = 1.0;
    double dropout = 0.0;
    uint64_t seed = 0;
    uint64_t offset = 0;
    at::ScalarType dtype = at::kFloat;
    at::ScalarType accumulate = at::kFloat;
};

Attention prepare_attention(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& bias,
    bool causal,
    std::optional<double> scale)
{
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
        "torchvulkan [ERROR]: fused attention takes 4D query, key and value, got ", q.sizes(), ", ", k.sizes(), " and ", v.sizes(), "."
    );
    Attention a;
    a.q = q;
    a.k = k;
    a.v = v;
    a.B = q.size(0);
    a.Hq = q.size(1);
    a.Hk = k.size(1);
    a.L = q.size(2);
    a.S = k.size(2);
    a.D = q.size(3);
    a.Dv = v.size(3);
    TORCH_CHECK(k.size(0) == a.B && v.size(0) == a.B && v.size(1) == a.Hk && v.size(2) == a.S && k.size(3) == a.D,
        "torchvulkan [ERROR]: attention shapes don't match: query ", q.sizes(), ", key ", k.sizes(), ", value ", v.sizes(), "."
    );
    TORCH_CHECK(a.Hk > 0 && a.Hq % a.Hk == 0,
        "torchvulkan [ERROR]: the number of query heads (", a.Hq, ") must be a multiple of the key/value heads (", a.Hk, ")."
    );
    a.group = a.Hq / a.Hk;
    a.causal = causal;
    a.scale = scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(a.D));
    a.dtype = q.scalar_type();
    a.accumulate = reduce_accumulate_dtype(a.dtype);
    if (bias.defined()) a.bias = bias.scalar_type() == a.dtype ? bias : bias.to(a.dtype);
    return a;
}

at::Tensor expanded_bias(const Attention& a) { return a.bias.defined() ? a.bias.expand({a.B, a.Hq, a.L, a.S}) : at::Tensor(); }

// a score is kept when its 16 random bits are under keep
uint32_t dropout_keep(const Attention& a) { return static_cast<uint32_t>(std::llround((1.0 - a.dropout) * (1 << 16))); }

float dropout_scale(const Attention& a) { return a.dropout < 1.0 ? static_cast<float>(1.0 / (1.0 - a.dropout)) : 0.0f; }

// the fused kernels' dropout for rows [r0, r0 + rows), as [B, Hq, rows, S]
at::Tensor dropout_mask(const Attention& a, int64_t r0, int64_t rows)
{
    DeviceContext* device = get_device_context(a.q);
    at::Tensor mask = at::empty({a.B, a.Hq, rows, a.S}, a.q.options().dtype(a.accumulate));
    const uint32_t threads = 64;

    kernels::AttentionDropoutMask::Spec spec{.WG = threads};
    Bindings io;
    kernels::AttentionDropoutMask::Push push{
        .mask = io.write(mask),
        .seed = a.seed,
        .offset = a.offset,
        .batch_heads = a.B * a.Hq,
        .L = a.L,
        .S = a.S,
        .r0 = r0,
        .rows = rows,
        .keep = dropout_keep(a),
        .keep_scale = dropout_scale(a),
    };
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::ATTENTION_DROPOUT_MASK, a.accumulate}, device->default_subgroup_size, spec, push, io,
        static_cast<uint32_t>(ceil_div(a.B * a.Hq * rows * ceil_div(a.S, 8), threads)));
    return mask;
}

at::Tensor attention_output(const Attention& a)
{
    if (a.q.stride(1) < a.q.stride(2)) return at::empty({a.B, a.L, a.Hq, a.Dv}, a.q.options()).transpose(1, 2);
    return at::empty({a.B, a.Hq, a.L, a.Dv}, a.q.options());
}

int64_t chunk_rows(const Attention& a)
{
    DeviceContext* device = get_device_context(a.q);
    int64_t row_elements = a.B * a.Hq * std::max({a.S, a.D, a.Dv});
    // scores, probabilities and two temporaries
    int64_t row_bytes = row_elements * static_cast<int64_t>(c10::elementSize(a.accumulate)) * 4;
    // the allocator's cached blocks count as free: else each call's chunks, cached after it, shrink the next call's,
    // until the device is paging
    size_t available = device->memoryFree() + device->cache.cachedDeviceBytes();
    int64_t budget = static_cast<int64_t>(std::max<size_t>(available / 2, size_t(64) << 20));
    int64_t rows = std::max<int64_t>(1, budget / std::max<int64_t>(row_bytes, 1));
    rows = std::min<int64_t>(rows, std::numeric_limits<int32_t>::max() / std::max<int64_t>(row_elements, 1));
    rows = std::clamp<int64_t>(rows, 1, std::max<int64_t>(a.L, 1));
    // a power of two, so small changes in free memory keep the same chunks (and their cached blocks and tunings)
    return int64_t(1) << (log2_ceil(rows + 1) - 1);
}

// [B, Hq, rows, X] as [B, Hk, group * rows, X]
at::Tensor by_kv_head(const at::Tensor& t, const Attention& a) { return t.reshape({a.B, a.Hk, a.group * t.size(2), t.size(3)}); }

at::Tensor chunk_scores(const Attention& a, const at::Tensor& q, const at::Tensor& k, const at::Tensor& bias, int64_t r0, int64_t rows)
{
    at::Tensor scores = at::matmul(by_kv_head(q.narrow(2, r0, rows), a), k.transpose(-2, -1));
    scores = at::mul(scores.reshape({a.B, a.Hq, rows, a.S}), a.scale);
    if (bias.defined()) scores = at::add(scores, bias.narrow(2, r0, rows));
    if (a.causal) {
        at::TensorOptions index = scores.options().dtype(at::kLong);
        at::Tensor row = at::arange(r0, r0 + rows, index).unsqueeze(1);
        at::Tensor col = at::arange(0, a.S, index).unsqueeze(0);
        scores = at::where(at::gt(col, row), at::scalar_tensor(-INF, scores.options()), scores);
    }
    return scores;
}

std::tuple<at::Tensor, at::Tensor> chunked_forward(const Attention& a, const at::Tensor& out, int64_t step = 0)
{
    at::Tensor q = a.q.to(a.accumulate);
    at::Tensor k = a.k.to(a.accumulate);
    at::Tensor v = a.v.to(a.accumulate);
    at::Tensor bias = expanded_bias(a);
    at::Tensor lse = at::empty({a.B, a.Hq, a.L}, q.options());
    at::Tensor zero = at::scalar_tensor(0.0, q.options());

    if (step == 0) step = chunk_rows(a);
    for (int64_t r0 = 0; r0 < a.L; r0 += step) {
        int64_t rows = std::min(step, a.L - r0);
        at::Tensor scores = chunk_scores(a, q, k, bias, r0, rows);
        at::Tensor max = at::amax(scores, {-1}, true);
        // a row with every key masked attends to nothing
        at::Tensor safe_max = at::where(at::eq(max, -INF), zero, max);
        at::Tensor p = at::exp(at::sub(scores, safe_max));
        at::Tensor sum = at::sum(p, {-1}, true);
        at::Tensor empty = at::eq(sum, 0.0);
        at::Tensor kept = a.dropout > 0.0 ? at::mul(p, dropout_mask(a, r0, rows)) : p;
        at::Tensor o = at::matmul(by_kv_head(kept, a), v).reshape({a.B, a.Hq, rows, a.Dv});
        o = at::div(o, at::where(empty, at::scalar_tensor(1.0, q.options()), sum));
        out.narrow(2, r0, rows).copy_(o);
        lse.narrow(2, r0, rows).copy_(at::where(empty, at::scalar_tensor(INF, q.options()), at::add(safe_max, at::log(sum))).squeeze(-1));
    }
    return {out, lse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> chunked_backward(
    const Attention& a, const at::Tensor& grad_out, const at::Tensor& out, const at::Tensor& lse, std::array<bool, 4> mask)
{
    at::Tensor q = a.q.to(a.accumulate);
    at::Tensor k = a.k.to(a.accumulate);
    at::Tensor v = a.v.to(a.accumulate);
    at::Tensor dout = grad_out.to(a.accumulate);
    at::Tensor bias = expanded_bias(a);
    at::Tensor delta = at::sum(at::mul(dout, out.to(a.accumulate)), {-1}, true);
    at::Tensor log_sum = lse.to(a.accumulate).unsqueeze(-1);

    auto [want_q, want_k, want_v, want_bias] = mask;
    at::Tensor grad_q, grad_k, grad_v, grad_bias;
    if (want_q) grad_q = at::empty({a.B, a.Hq, a.L, a.D}, q.options());
    if (want_k) grad_k = at::zeros({a.B, a.Hk, a.S, a.D}, q.options());
    if (want_v) grad_v = at::zeros({a.B, a.Hk, a.S, a.Dv}, q.options());
    bool bias_rows = false;
    if (want_bias) {
        grad_bias = at::zeros(a.bias.sizes(), q.options());
        bias_rows = a.bias.dim() >= 2 && a.bias.size(-2) == a.L && a.L != 1;
    }

    int64_t step = chunk_rows(a);
    for (int64_t r0 = 0; r0 < a.L; r0 += step) {
        int64_t rows = std::min(step, a.L - r0);
        at::Tensor scores = chunk_scores(a, q, k, bias, r0, rows);
        // masked keys and rows that attend to nothing (lse = +inf) get p = 0
        at::Tensor p = at::exp(at::sub(scores, log_sum.narrow(2, r0, rows)));
        at::Tensor dout_rows = by_kv_head(dout.narrow(2, r0, rows), a);

        at::Tensor dropout = a.dropout > 0.0 ? dropout_mask(a, r0, rows) : at::Tensor();

        if (want_v) grad_v.add_(at::matmul(by_kv_head(dropout.defined() ? at::mul(p, dropout) : p, a).transpose(-2, -1), dout_rows));
        if (!want_q && !want_k && !want_bias) continue;
        at::Tensor dp = at::matmul(dout_rows, v.transpose(-2, -1)).reshape({a.B, a.Hq, rows, a.S});
        if (dropout.defined()) dp = at::mul(dp, dropout);
        at::Tensor ds = at::mul(p, at::sub(dp, delta.narrow(2, r0, rows)));
        at::Tensor dsg = by_kv_head(ds, a);

        if (want_q) grad_q.narrow(2, r0, rows).copy_(at::mul(at::matmul(dsg, k).reshape({a.B, a.Hq, rows, a.D}), a.scale));
        if (want_k) grad_k.add_(at::mul(at::matmul(dsg.transpose(-2, -1), by_kv_head(q.narrow(2, r0, rows), a)), a.scale));

        if (want_bias) {
            std::vector<int64_t> shape(a.bias.sizes().begin(), a.bias.sizes().end());
            if (bias_rows) {
                shape[shape.size() - 2] = rows;
                grad_bias.narrow(-2, r0, rows).copy_(at::sum_to(ds, shape));
            } else {
                grad_bias.add_(at::sum_to(ds, shape));
            }
        }
    }
    auto finish = [&](const at::Tensor& grad) { return grad.defined() ? grad.to(a.dtype) : grad; };
    return {finish(grad_q), finish(grad_k), finish(grad_v), finish(grad_bias)};
}

enum class AttentionMode : uint32_t {
    FORWARD = 0,
    BACKWARD_KV = 1,
    BACKWARD_Q = 2
};

bool owns_keys(AttentionMode mode) { return mode == AttentionMode::BACKWARD_KV; }

// the backward passes write dK and dV, or dQ alone, to grad_a and grad_b
struct Pass {
    AttentionMode mode;
    at::Tensor out;
    at::Tensor lse;
    at::Tensor dout;
    at::Tensor delta;
    at::Tensor grad_a;
    at::Tensor grad_b;
};

struct AttentionTiling {
    uint32_t kernel;
    uint32_t wg;
    uint32_t br;
    uint32_t bc;
    uint32_t block;
    uint32_t subgroup;
    uint32_t lanes;
    uint32_t splits = 1;
    uint32_t vg = 1;
};

AttentionTiling attention_tiling(const TuneConfig& c, AttentionMode mode)
{
    AttentionTiling t{c["kernel"], c["wg"], c["br"], c["bc"], c["block"], c["subgroup"], c["lanes"]};
    t.vg = c["vg"];
    if (mode == AttentionMode::FORWARD) t.splits = c["splits"];
    if (t.kernel == VECTOR_KERNEL) t.br = 1;
    // the cooperative-matrix kernel tunes the rows one row group owns, so wg and vg can change without br: the workgroup
    // covers them once per group
    if (t.kernel == COOP_KERNEL) t.br *= std::max(t.wg / t.subgroup / t.vg, 1u);
    return t;
}

// the rows (keys in the dK and dV pass) a workgroup covers
uint32_t owned_rows(AttentionMode mode, const AttentionTiling& t) { return owns_keys(mode) && t.kernel != COOP_KERNEL ? t.bc : t.br; }

int64_t split_keys(const Attention& a, const AttentionTiling& t) { return t.splits > 1 ? round_up(ceil_div(a.S, t.splits), t.bc) : 0; }

kernels::AttentionShape attention_shape_spec(const Attention& a, const AttentionTiling& t)
{
    return kernels::AttentionShape{
        .WG = t.wg,
        .BR = t.br,
        .BC = t.bc,
        .D = a.D,
        .DV = a.Dv,
        .GROUP = a.group,
        .HAS_BIAS = a.bias.defined(),
        .CAUSAL = a.causal,
    };
}

uint32_t stride(const at::Tensor& t, int i) { return t.defined() ? static_cast<uint32_t>(t.stride(i)) : 0; }

// must match forwardExtras in helpers/attention.slang; none without a bias or dropout
std::shared_ptr<TuneMetadata> forward_metadata(const Attention& a)
{
    if (!a.bias.defined() && a.dropout == 0.0) return nullptr;
    at::Tensor bias = expanded_bias(a);
    const std::array<uint64_t, 2> random{a.seed, a.offset};
    const std::array<uint32_t, 6> settings{
        stride(bias, 0), stride(bias, 1), stride(bias, 2), stride(bias, 3), dropout_keep(a), std::bit_cast<uint32_t>(dropout_scale(a))};

    auto metadata = std::make_shared<TuneMetadata>();
    metadata->builder.push_array(random.data(), static_cast<uint32_t>(random.size())).push_array(settings.data(), static_cast<uint32_t>(settings.size()));
    metadata->block = metadata->builder.build();
    return metadata;
}

// must match backwardStrides in helpers/attention.slang
std::shared_ptr<TuneMetadata> backward_metadata(const Attention& a, const Pass& pass)
{
    at::Tensor bias = expanded_bias(a);
    std::vector<uint32_t> strides;
    for (const at::Tensor& t : {a.q, a.k, a.v, pass.dout, pass.out, pass.grad_a, pass.grad_b}) {
        for (int i = 0; i < 3; i++) strides.push_back(stride(t, i));
    }
    for (int i = 0; i < 4; i++) strides.push_back(stride(bias, i));

    auto metadata = std::make_shared<TuneMetadata>();
    metadata->builder.push_array(strides.data(), static_cast<uint32_t>(strides.size()));
    metadata->block = metadata->builder.build();
    return metadata;
}

TuneDispatch with_metadata(TuneDispatch d, std::shared_ptr<TuneMetadata> metadata)
{
    d.metadata = std::move(metadata);
    return d;
}

bool rows_aligned(std::initializer_list<at::Tensor> tensors)
{
    return std::all_of(tensors.begin(), tensors.end(), [](const at::Tensor& t) {
        if (!t.defined()) return true;
        auto aligned = [&](int64_t elements) { return elements * t.element_size() % 16 == 0; };
        return get_tensor_address(t) % 16 == 0 && aligned(t.size(3)) && aligned(t.stride(0)) && aligned(t.stride(1)) && aligned(t.stride(2));
    });
}

template <typename Push>
Push forward_push(Bindings& io, const Attention& a, const Pass& pass, const TuneMetadata* metadata, int64_t b0, int64_t splits)
{
    at::Tensor bias = expanded_bias(a);
    return Push{
        .q = io.read(a.q, batch_offset(a.q, b0)),
        .k = io.read(a.k, batch_offset(a.k, b0)),
        .v = io.read(a.v, batch_offset(a.v, b0)),
        .bias = io.read(bias, bias.defined() ? batch_offset(bias, b0) : 0),
        .out = io.write(pass.out, batch_offset(pass.out, b0 * splits)),
        .lse = io.write(pass.lse, batch_offset(pass.lse, b0 * splits)),
        .metadata = metadata ? &metadata->block : nullptr,
        .q_batch = stride(a.q, 0),
        .q_head = stride(a.q, 1),
        .q_row = stride(a.q, 2),
        .k_batch = stride(a.k, 0),
        .k_head = stride(a.k, 1),
        .k_row = stride(a.k, 2),
        .v_batch = stride(a.v, 0),
        .v_head = stride(a.v, 1),
        .v_row = stride(a.v, 2),
        .out_batch = stride(pass.out, 0),
        .out_head = stride(pass.out, 1),
        .out_row = stride(pass.out, 2),
        .L = a.L,
        .S = a.S,
        .heads = a.Hq,
        .scale = static_cast<float>(a.scale),
    };
}

// the cooperative-matrix Q pass writes delta for the KV pass after it
bool writes_delta(AttentionMode mode, uint32_t kernel) { return mode == AttentionMode::BACKWARD_Q && kernel == COOP_KERNEL; }

uint64_t delta_binding(Bindings& io, const Pass& pass, uint32_t kernel, int64_t b0)
{
    uint64_t offset = batch_offset(pass.delta, b0);
    return writes_delta(pass.mode, kernel) ? io.write(pass.delta, offset) : io.read(pass.delta, offset);
}

template <typename Push>
Push backward_push(Bindings& io, const Attention& a, const Pass& pass, const Metadata& metadata, uint32_t kernel, int64_t b0)
{
    at::Tensor bias = expanded_bias(a);
    auto offset = [&](const at::Tensor& t) { return t.defined() ? batch_offset(t, b0) : 0; };
    return Push{
        .q = io.read(a.q, offset(a.q)),
        .k = io.read(a.k, offset(a.k)),
        .v = io.read(a.v, offset(a.v)),
        .bias = io.read(bias, offset(bias)),
        .grad_out = io.read(pass.dout, offset(pass.dout)),
        .out = io.read(pass.out, offset(pass.out)),
        .lse = io.read(pass.lse, offset(pass.lse)),
        .delta = delta_binding(io, pass, kernel, b0),
        .grad_a = io.write(pass.grad_a, offset(pass.grad_a)),
        .grad_b = io.write(pass.grad_b, offset(pass.grad_b)),
        .metadata = &metadata,
        .seed = a.seed,
        .offset = a.offset,
        .L = a.L,
        .S = a.S,
        .heads = a.Hq,
        .scale = static_cast<float>(a.scale),
        .keep = dropout_keep(a),
        .keep_scale = dropout_scale(a),
    };
}

std::array<uint32_t, 3> attention_grid(AttentionMode mode, const Attention& a, const AttentionTiling& t, int64_t batch)
{
    bool kv = owns_keys(mode);
    return {
        static_cast<uint32_t>(ceil_div(kv ? a.S : a.L, owned_rows(mode, t))),
        static_cast<uint32_t>(kv ? a.Hk : a.Hq),
        static_cast<uint32_t>(batch * t.splits),
    };
}

// attention_dot2.slang: float16, head size 64 or 128, no bias (causal or not), workgroups of 128 threads (subgroups of 32 or
// 64) over 64 query rows and 32-key blocks. Its pair dot products are OpFDot2MixAcc32VALVE where the device exposes
// VK_VALVE_shader_mixed_float_dot_product, else plain float math, which AMD's Windows compiler turns into
// v_dot2_f32_f16 where the GPU has it. Elsewhere it's an ordinary candidate: the tuner keeps it only where it's faster.
// The backward has the same conditions; its workgroups of 128 threads own 32 keys (dK, dV) or 32 query rows (dQ)
// and stream the other side 16 at a time.
const uint32_t ATTENTION_DOT2_ROWS = 64;
const uint32_t ATTENTION_DOT2_THREADS = 128;
const uint64_t ATTENTION_DOT2_SHARED = 4 * (64 * 68 + 64 * 36 + 16 * 68); // sQ, sKV, sP: must match attention_dot2.slang
const uint32_t ATTENTION_DOT2_BACKWARD_OWN = 32;
const uint64_t ATTENTION_DOT2_BACKWARD_SHARED = 4 * (2 * 32 * 68 + 2 * 16 * 68 + 2 * 8 * 36); // sOwnA, sOwnB, sBlkA, sBlkB, sBlkP, sBlkDS

torchvulkan::Kernel dot2_kernel(AttentionMode mode, const DeviceContext* device)
{
    if (mode == AttentionMode::FORWARD) {
        return device->support_dot2_f16_f32 ? torchvulkan::Kernel::ATTENTION_DOT2 : torchvulkan::Kernel::ATTENTION_DOT2_PLAIN;
    }
    return device->support_dot2_f16_f32 ? torchvulkan::Kernel::ATTENTION_DOT2_BACKWARD : torchvulkan::Kernel::ATTENTION_DOT2_PLAIN_BACKWARD;
}

bool dot2_offered(AttentionMode mode, const Attention& a, const at::Tensor& dout, const DeviceContext* device)
{
    if (a.dtype != at::kHalf || !device->support_float16 || a.dropout > 0.0) return false;
    if ((a.D != 64 && a.D != 128) || a.Dv != a.D || a.bias.defined()) return false;
    // keys past S are masked before scaling, which takes a positive scale; and a block of keys is read before the loop
    if (!(a.scale > 0) || a.L == 0 || a.S == 0) return false;
    // a row's 8 lanes share a subgroup at 32 or 64 lanes; where both run, the tuner picks
    if (device->max_subgroup_size < 32 || device->min_subgroup_size > 64) return false;
    if (ATTENTION_DOT2_SHARED > device->properties.limits.maxComputeSharedMemorySize) return false;
    // rows load 16 bytes at a time
    for (const at::Tensor& t : {a.q, a.k, a.v, dout}) {
        if (!t.defined()) continue;
        if (get_tensor_address(t) % 16 != 0 || t.stride(3) != 1) return false;
        for (int i = 0; i < 3; i++) if (t.stride(i) % 8 != 0) return false;
    }
    if (mode == AttentionMode::FORWARD) {
        // rows reduce through subgroup xor shuffles and the rescale skip votes
        return device->support_subgroup_shuffle_vote && can_dispatch(device, dot2_kernel(mode, device), a.dtype);
    }
    if (ATTENTION_DOT2_BACKWARD_SHARED > device->properties.limits.maxComputeSharedMemorySize) return false;
    return can_dispatch(device, dot2_kernel(mode, device), a.dtype);
}

// its tiling is fixed (in backward, br and bc both the 32 owned items, so the grid is right)
bool dot2_valid(AttentionMode mode, const Attention& a, const AttentionTiling& t, const DeviceContext* device)
{
    bool forward = mode == AttentionMode::FORWARD;
    uint32_t br = forward ? ATTENTION_DOT2_ROWS : ATTENTION_DOT2_BACKWARD_OWN;
    uint32_t bc = forward ? 32 : ATTENTION_DOT2_BACKWARD_OWN;
    int64_t length = mode == AttentionMode::BACKWARD_KV ? a.S : a.L;
    return t.wg == ATTENTION_DOT2_THREADS && t.br == br && t.bc == bc && (t.subgroup == 32 || t.subgroup == 64) &&
        fits_workgroup_size(device, ATTENTION_DOT2_THREADS, t.subgroup) &&
        ceil_div(length, forward ? br : ATTENTION_DOT2_BACKWARD_OWN) <= device->properties.limits.maxComputeWorkGroupCount[0];
}

TuneDispatch dot2_dispatch(const Attention& a, const AttentionTiling& t, const Pass& pass, int64_t b0, int64_t batch)
{
    ShaderKey key{dot2_kernel(pass.mode, get_device_context(a.q)), a.dtype};
    auto [gx, gy, gz] = attention_grid(pass.mode, a, t, batch);
    Bindings io;
    if (pass.mode == AttentionMode::FORWARD) {
        kernels::AttentionDot2::Spec spec{
            .GROUP = a.group,
            .HEAD = a.D,
            .CAUSAL = a.causal,
        };
        std::shared_ptr<TuneMetadata> metadata = forward_metadata(a);
        auto push = forward_push<kernels::AttentionDot2::Push>(io, a, pass, metadata.get(), b0, t.splits);
        return with_metadata(kernel_dispatch(key, t.subgroup, spec, push, io, gx, gy, gz), metadata);
    }
    kernels::AttentionDot2Backward::Spec spec{
        .GROUP = a.group,
        .HEAD = a.D,
        .CAUSAL = a.causal,
        .MODE = pass.mode,
    };
    std::shared_ptr<TuneMetadata> metadata = backward_metadata(a, pass);
    auto push = backward_push<kernels::AttentionDot2Backward::Push>(io, a, pass, metadata->block, t.kernel, b0);
    return with_metadata(kernel_dispatch(key, t.subgroup, spec, push, io, gx, gy, gz), metadata);
}

const uint32_t ATTENTION_SIMD_PAD = 1; // must match PAD in attention_simd.slang

// must match how attention_simd.slang's forward splits rows and columns over threads
struct SimdForwardLayout {
    uint32_t dp, s_rows, s_cols, o_threads, o_rows, o_cols;
};

SimdForwardLayout simd_forward_layout(const AttentionTiling& t, uint64_t d, uint64_t dv)
{
    SimdForwardLayout s{};
    s.dp = static_cast<uint32_t>(round_up(d, 4));
    s.s_rows = t.br * t.lanes / t.wg;
    s.s_cols = t.bc / t.lanes;
    uint64_t dv4 = ceil_div(dv, 4);
    s.o_threads = static_cast<uint32_t>(std::min<uint64_t>(t.wg, uint64_t(1) << (log2_ceil(dv4 + 1) - 1)));
    s.o_rows = t.br * s.o_threads / t.wg;
    s.o_cols = static_cast<uint32_t>(ceil_div(dv4, s.o_threads));
    return s;
}

// in groups of 4 elements
uint64_t simd_forward_shared_t(uint64_t br, uint64_t bc, uint64_t dp, uint64_t dv)
{
    return br * (dp / 4 + ATTENTION_SIMD_PAD) + bc * (std::max<uint64_t>(dp / 4, ceil_div(dv, 4)) + ATTENTION_SIMD_PAD);
}

uint64_t simd_forward_shared_p(uint64_t br, uint64_t bc)
{
    return br * (bc / 4 + ATTENTION_SIMD_PAD);
}

uint64_t simd_forward_shared_a(uint64_t br, uint64_t lanes)
{
    return br * lanes + br;
}

// must match how attention_simd.slang's backward splits the rows it owns and those it streams over threads, and its
// shared arrays, in groups of 4 elements
struct SimdBackwardLayout {
    uint32_t own, stream, s_rows, s_cols, o_threads, o_rows, acc_a, acc_b;
    uint64_t shared_t, shared_p;
};

SimdBackwardLayout simd_backward_layout(AttentionMode mode, const AttentionTiling& t, uint64_t d, uint64_t dv)
{
    bool kv = owns_keys(mode);
    uint64_t d4 = ceil_div(d, 4);
    uint64_t dv4 = ceil_div(dv, 4);
    SimdBackwardLayout s{};
    s.own = kv ? t.bc : t.br;
    s.stream = kv ? t.br : t.bc;
    s.s_rows = s.own * t.lanes / t.wg;
    s.s_cols = s.stream / t.lanes;
    s.o_threads = static_cast<uint32_t>(std::min<uint64_t>(t.wg, uint64_t(1) << (log2_ceil((kv ? std::min(d4, dv4) : d4) + 1) - 1)));
    s.o_rows = s.own * s.o_threads / t.wg;
    s.acc_a = static_cast<uint32_t>(ceil_div(d4, s.o_threads));
    s.acc_b = kv ? static_cast<uint32_t>(ceil_div(dv4, s.o_threads)) : 1;
    s.shared_t = uint64_t(s.own + s.stream) * (d4 + dv4 + 2 * ATTENTION_SIMD_PAD);
    s.shared_p = 2 * uint64_t(s.own) * (s.stream / 4 + ATTENTION_SIMD_PAD);
    return s;
}

bool simd_valid(AttentionMode mode, const Attention& a, const AttentionTiling& t, const DeviceContext* device)
{
    uint64_t max_shared = device->properties.limits.maxComputeSharedMemorySize;
    size_t t_bytes = c10::elementSize(a.dtype);
    size_t a_bytes = c10::elementSize(a.accumulate);
    if (t.wg % t.lanes != 0) return false;
    if (mode != AttentionMode::FORWARD) {
        SimdBackwardLayout s = simd_backward_layout(mode, t, a.D, a.Dv);
        if (s.own % (t.wg / t.lanes) != 0 || s.stream % t.lanes != 0 || s.stream % 4 != 0 || s.own % (t.wg / s.o_threads) != 0) return false;
        // past these, the score and gradient registers spill
        if (s.s_rows * s.s_cols > 16 || s.o_rows * (s.acc_a + s.acc_b) * 4 > 64) return false;
        return 4 * (t_bytes * s.shared_t + a_bytes * s.shared_p) <= max_shared;
    }

    if (t.bc > t.wg) return false;
    SimdForwardLayout s = simd_forward_layout(t, a.D, a.Dv);
    if (t.br % (t.wg / t.lanes) != 0 || t.bc % t.lanes != 0) return false;
    if (t.br % (t.wg / s.o_threads) != 0) return false;
    // past these, the score and output registers spill
    if (s.s_rows * s.s_cols > 32 || s.o_rows * s.o_cols * 4 > 64) return false;
    uint64_t a_elements = 4 * simd_forward_shared_p(t.br, t.bc) + simd_forward_shared_a(t.br, t.lanes);
    return 4 * t_bytes * simd_forward_shared_t(t.br, t.bc, s.dp, a.Dv) + a_bytes * a_elements <= max_shared;
}

TuneDispatch simd_dispatch(const Attention& a, const AttentionTiling& t, const Pass& pass, int64_t b0, int64_t batch)
{
    uint32_t subgroup = get_device_context(a.q)->default_subgroup_size;
    auto [gx, gy, gz] = attention_grid(pass.mode, a, t, batch);
    Bindings io;
    if (pass.mode == AttentionMode::FORWARD) {
        SimdForwardLayout s = simd_forward_layout(t, a.D, a.Dv);
        kernels::AttentionSimd::Spec spec{
            .shape = attention_shape_spec(a, t),
            .SMEM_SIZE = simd_forward_shared_a(t.br, t.lanes),
            .SPLITS = t.splits,
            .SPLIT_KEYS = split_keys(a, t),
            .DP = s.dp,
            .LANES = t.lanes,
            .S_ROWS = s.s_rows,
            .S_COLS = s.s_cols,
            .O_THREADS = s.o_threads,
            .O_ROWS = s.o_rows,
            .O_COLS = s.o_cols,
            .SMEM_T = simd_forward_shared_t(t.br, t.bc, s.dp, a.Dv),
            .SMEM_P = simd_forward_shared_p(t.br, t.bc),
            .DROPOUT = a.dropout > 0.0,
        };
        std::shared_ptr<TuneMetadata> metadata = forward_metadata(a);
        auto push = forward_push<kernels::AttentionSimd::Push>(io, a, pass, metadata.get(), b0, t.splits);
        return with_metadata(kernel_dispatch(ShaderKey{torchvulkan::Kernel::ATTENTION_SIMD, a.dtype}, subgroup, spec, push, io, gx, gy, gz), metadata);
    }
    SimdBackwardLayout s = simd_backward_layout(pass.mode, t, a.D, a.Dv);
    kernels::AttentionSimdBackward::Spec spec{
        .shape = attention_shape_spec(a, t),
        .MODE = pass.mode,
        .ACC_A = s.acc_a,
        .ACC_B = s.acc_b,
        .LANES = t.lanes,
        .S_ROWS = s.s_rows,
        .S_COLS = s.s_cols,
        .O_THREADS = s.o_threads,
        .O_ROWS = s.o_rows,
        .SMEM_T = s.shared_t,
        .SMEM_P = s.shared_p,
        .DROPOUT = a.dropout > 0.0,
    };
    std::shared_ptr<TuneMetadata> metadata = backward_metadata(a, pass);
    auto push = backward_push<kernels::AttentionSimdBackward::Push>(io, a, pass, metadata->block, t.kernel, b0);
    return with_metadata(kernel_dispatch(ShaderKey{torchvulkan::Kernel::ATTENTION_SIMD_BACKWARD, a.dtype}, subgroup, spec, push, io, gx, gy, gz), metadata);
}

// must match attention_coop.slang's forward: sizes of its shared arrays (16-byte words of k and v, vectors of four scores
// and of four probabilities), the row blocks each subgroup owns and the words each thread loads of a key block
struct CoopForwardLayout {
    uint32_t rb, kv, s, p, loads;
};

CoopForwardLayout coop_forward_layout(const AttentionTiling& t, uint32_t width, uint32_t t_bytes)
{
    uint32_t word = 16 / t_bytes;
    uint32_t warps = t.wg / t.subgroup;
    CoopForwardLayout c;
    c.rb = t.br / (warps / t.vg * t.block);
    c.kv = std::max(t.br, 2 * t.bc) * (width / word + 1);
    c.s = warps * c.rb * t.block * (t.bc / 4 + 1) + (t.vg == 1 ? 0 : warps * c.rb * t.block * t.block / 4);
    c.p = warps * c.rb * t.block * (t.bc / 4 + std::max(word / 4, 1u));
    c.loads = static_cast<uint32_t>(ceil_div(t.bc * (width / word), t.wg));
    return c;
}

bool coop_blocks_valid(const AttentionTiling& t)
{
    uint32_t lanes = t.subgroup / t.block;
    if (t.wg % t.subgroup != 0 || t.subgroup % t.block != 0 || lanes > 8 || t.bc % t.block != 0 || t.bc % (4 * lanes) != 0) return false;
    uint32_t warps = t.wg / t.subgroup;
    return warps % t.vg == 0 && t.br % (warps / t.vg * t.block) == 0;
}

bool coop_forward_valid(const AttentionTiling& t, uint32_t dp, uint32_t dvp, uint64_t t_bytes, uint64_t a_bytes, uint64_t shared_limit)
{
    if (!coop_blocks_valid(t)) return false;
    if ((dp / t.block) % t.vg != 0 || (dvp / t.block) % t.vg != 0) return false;
    CoopForwardLayout c = coop_forward_layout(t, std::max(dp, dvp), static_cast<uint32_t>(t_bytes));
    // past this the query's fragments, the scores and the output don't fit in registers
    uint64_t bytes = t_bytes * c.rb * (dp / t.block / t.vg) + a_bytes * c.rb * (dvp / t.block / t.vg + t.bc / t.block);
    if (bytes * t.block * t.block / t.subgroup > 512) return false;
    return 16 * uint64_t(c.kv) + 4 * a_bytes * c.s + 4 * t_bytes * c.p <= shared_limit;
}

// must match attention_coop.slang's backward: br is the rows the workgroup owns and bc the block it streams
struct CoopBackwardLayout {
    uint32_t rb, kv, s, p, loads, kept;
};

CoopBackwardLayout coop_backward_layout(AttentionMode mode, const AttentionTiling& t, uint32_t width, uint32_t t_bytes, bool dropout)
{
    uint32_t word = 16 / t_bytes;
    uint32_t warps = t.wg / t.subgroup;
    CoopBackwardLayout c;
    c.rb = t.br / (warps / t.vg * t.block);
    c.kv = std::max(t.br, t.bc) * (width / word + 1);
    c.s = warps * (t.vg == 1 ? 2 : 1) * c.rb * t.block * (t.bc / 4 + 1) + (owns_keys(mode) ? t.bc / 2 : 0);
    c.p = warps * (owns_keys(mode) ? 2 : 1) * c.rb * t.block * (t.bc / 4 + std::max(word / 4, 1u));
    c.loads = static_cast<uint32_t>(ceil_div(t.bc * (width / word), t.wg));
    c.kept = dropout && owns_keys(mode) ? t.bc * t.br / 8 : 1;
    return c;
}

bool coop_backward_valid(
    AttentionMode mode, const AttentionTiling& t, uint32_t dp, uint32_t dvp, uint64_t t_bytes, uint64_t a_bytes, bool dropout, uint64_t shared_limit)
{
    if (!coop_blocks_valid(t)) return false;
    // a group's subgroups each hold columns of one side only
    uint32_t pair = (dp + dvp) / t.block;
    if (pair % t.vg != 0 || (t.vg > 1 && (dp / t.block) % (pair / t.vg) != 0)) return false;
    if (mode == AttentionMode::BACKWARD_Q && (dp / t.block) % t.vg != 0) return false;
    CoopBackwardLayout c = coop_backward_layout(mode, t, dp + dvp, static_cast<uint32_t>(t_bytes), dropout);
    uint64_t grads = owns_keys(mode) ? pair / t.vg : dp / t.block / t.vg;
    uint64_t sums = (t.vg == 1 ? 2 : 1) * (t.bc / t.block);
    // past this the owned rows, the scores and the gradients don't fit in registers
    uint64_t bytes = t_bytes * c.rb * (pair / t.vg) + a_bytes * c.rb * (grads + sums);
    if (bytes * t.block * t.block / t.subgroup > 640) return false;
    return 16 * uint64_t(c.kv) + 4 * a_bytes * c.s + 4 * t_bytes * c.p + 4 * c.kept <= shared_limit;
}

bool coop_valid(AttentionMode mode, const Attention& a, const AttentionTiling& t, const DeviceContext* device)
{
    if (!fits_workgroup_size(device, t.wg, t.subgroup)) return false;
    bool dropout = a.dropout > 0.0;
    if (dropout && (t.br % 8 != 0 || t.bc % 8 != 0)) return false; // it's drawn 8 keys at a time
    uint32_t Dp = static_cast<uint32_t>(round_up(a.D, t.block));
    uint32_t Dvp = static_cast<uint32_t>(round_up(a.Dv, t.block));
    uint64_t t_bytes = c10::elementSize(a.dtype), a_bytes = c10::elementSize(a.accumulate);
    uint64_t max_shared = device->properties.limits.maxComputeSharedMemorySize;
    if (mode == AttentionMode::FORWARD) return coop_forward_valid(t, Dp, Dvp, t_bytes, a_bytes, max_shared);
    return coop_backward_valid(mode, t, Dp, Dvp, t_bytes, a_bytes, dropout, max_shared);
}

TuneDispatch coop_dispatch(const Attention& a, const AttentionTiling& t, const Pass& pass, int64_t b0, int64_t batch)
{
    uint32_t Dp = static_cast<uint32_t>(round_up(a.D, t.block));
    uint32_t Dvp = static_cast<uint32_t>(round_up(a.Dv, t.block));
    uint32_t t_bytes = static_cast<uint32_t>(c10::elementSize(a.dtype));
    auto [gx, gy, gz] = attention_grid(pass.mode, a, t, batch);
    Bindings io;
    if (pass.mode == AttentionMode::FORWARD) {
        CoopForwardLayout c = coop_forward_layout(t, std::max(Dp, Dvp), t_bytes);
        kernels::AttentionCoop::Spec spec{
            .shape = attention_shape_spec(a, t),
            .SUBGROUP_SIZE = t.subgroup,
            .DP = Dp,
            .DVP = Dvp,
            .BLOCK_SIZE = t.block,
            .VG = t.vg,
            .RB = c.rb,
            .SPLITS = t.splits,
            .SPLIT_KEYS = split_keys(a, t),
            .SMEM_KV = c.kv,
            .SMEM_S = c.s,
            .SMEM_P = c.p,
            .LOADS = c.loads,
            .ALIGNED = rows_aligned({a.q, a.k, a.v, pass.out}),
            .DROPOUT = a.dropout > 0.0,
        };
        std::shared_ptr<TuneMetadata> metadata = forward_metadata(a);
        auto push = forward_push<kernels::AttentionCoop::Push>(io, a, pass, metadata.get(), b0, t.splits);
        return with_metadata(kernel_dispatch(ShaderKey{torchvulkan::Kernel::ATTENTION_COOP, a.dtype}, t.subgroup, spec, push, io, gx, gy, gz), metadata);
    }
    CoopBackwardLayout c = coop_backward_layout(pass.mode, t, Dp + Dvp, t_bytes, a.dropout > 0.0);
    kernels::AttentionCoopBackward::Spec spec{
        .shape = attention_shape_spec(a, t),
        .SUBGROUP_SIZE = t.subgroup,
        .DP = Dp,
        .DVP = Dvp,
        .BLOCK_SIZE = t.block,
        .VG = t.vg,
        .RB = c.rb,
        .MODE = pass.mode,
        .SMEM_KV = c.kv,
        .SMEM_S = c.s,
        .SMEM_P = c.p,
        .LOADS = c.loads,
        .ALIGNED = rows_aligned({a.q, a.k, a.v, pass.dout, pass.out, pass.grad_a, pass.grad_b}),
        .DROPOUT = a.dropout > 0.0,
        .SMEM_KEPT = c.kept,
    };
    std::shared_ptr<TuneMetadata> metadata = backward_metadata(a, pass);
    auto push = backward_push<kernels::AttentionCoopBackward::Push>(io, a, pass, metadata->block, t.kernel, b0);
    return with_metadata(kernel_dispatch(ShaderKey{torchvulkan::Kernel::ATTENTION_COOP_BACKWARD, a.dtype}, t.subgroup, spec, push, io, gx, gy, gz), metadata);
}

// attention_vector.slang: a workgroup per query row, for decoding a few tokens at a time against a long cache
const int64_t ATTENTION_VECTOR_ROWS = 8;
const uint32_t ATTENTION_VECTOR_KEYS = 8; // must match KEYS in attention_vector.slang

// must match how attention_vector.slang splits the output's columns, 16 bytes at a time, over threads, and its shared arrays
struct VectorLayout {
    uint32_t vec, o_threads, o_cols, shared_p, shared_r;
};

VectorLayout vector_layout(const Attention& a, uint32_t wg)
{
    VectorLayout s{};
    s.vec = static_cast<uint32_t>(16 / c10::elementSize(a.dtype));
    uint64_t groups = ceil_div(a.Dv, s.vec);
    s.o_threads = static_cast<uint32_t>(std::min<uint64_t>(wg, uint64_t(1) << (log2_ceil(groups + 1) - 1)));
    s.o_cols = static_cast<uint32_t>(ceil_div(groups, s.o_threads));
    s.shared_p = wg * std::max(ATTENTION_VECTOR_KEYS, s.o_cols * s.vec);
    s.shared_r = wg + wg / 16;
    return s;
}

bool vector_valid(const Attention& a, uint32_t wg, const DeviceContext* device)
{
    VectorLayout s = vector_layout(a, wg);
    if (a.L > ATTENTION_VECTOR_ROWS || a.D % s.vec != 0 || a.Dv % s.vec != 0 || a.dropout > 0.0 || s.o_cols > 2) return false;
    uint64_t bytes = a.D * c10::elementSize(a.dtype) + uint64_t(s.shared_p + s.shared_r) * c10::elementSize(a.accumulate);
    return bytes <= device->properties.limits.maxComputeSharedMemorySize;
}

TuneDispatch vector_dispatch(const Attention& a, const AttentionTiling& t, const Pass& pass, int64_t b0, int64_t batch)
{
    VectorLayout s = vector_layout(a, t.wg);
    kernels::AttentionVector::Spec spec{
        .WG = t.wg,
        .D = a.D,
        .DV = a.Dv,
        .GROUP = a.group,
        .HAS_BIAS = a.bias.defined(),
        .CAUSAL = a.causal,
        .O_THREADS = s.o_threads,
        .O_COLS = s.o_cols,
        .SMEM_P = s.shared_p,
        .SMEM_R = s.shared_r,
        .ALIGNED = rows_aligned({a.k, a.v}),
    };
    auto [gx, gy, gz] = attention_grid(pass.mode, a, t, batch);
    Bindings io;
    std::shared_ptr<TuneMetadata> metadata = forward_metadata(a);
    auto push = forward_push<kernels::AttentionVector::Push>(io, a, pass, metadata.get(), b0, t.splits);
    uint32_t subgroup = get_device_context(a.q)->default_subgroup_size;
    return with_metadata(kernel_dispatch(ShaderKey{torchvulkan::Kernel::ATTENTION_VECTOR, a.dtype}, subgroup, spec, push, io, gx, gy, gz), metadata);
}

torchvulkan::Kernel kernel_of(uint32_t kernel, AttentionMode mode, const DeviceContext* device)
{
    bool forward = mode == AttentionMode::FORWARD;
    switch (kernel) {
        case DOT2_KERNEL: return dot2_kernel(mode, device);
        case VECTOR_KERNEL: return torchvulkan::Kernel::ATTENTION_VECTOR;
        case COOP_KERNEL: return forward ? torchvulkan::Kernel::ATTENTION_COOP : torchvulkan::Kernel::ATTENTION_COOP_BACKWARD;
        default: return forward ? torchvulkan::Kernel::ATTENTION_SIMD : torchvulkan::Kernel::ATTENTION_SIMD_BACKWARD;
    }
}

TuneDispatch attention_dispatch(const Attention& a, const AttentionTiling& t, const Pass& pass, int64_t b0, int64_t batch)
{
    switch (t.kernel) {
        case DOT2_KERNEL: return dot2_dispatch(a, t, pass, b0, batch);
        case COOP_KERNEL: return coop_dispatch(a, t, pass, b0, batch);
        case VECTOR_KERNEL: return vector_dispatch(a, t, pass, b0, batch);
        default: return simd_dispatch(a, t, pass, b0, batch);
    }
}

bool fused_shapes_fit(const Attention& a, const DeviceContext* device)
{
    const auto& limits = device->properties.limits;
    if (!fits_32bit_indexing({a.q, a.k, a.v, a.bias})) return false;
    // outputs and statistics are indexed from each batch's base
    uint64_t per_batch = static_cast<uint64_t>(std::max(a.Hq, a.Hk)) * std::max(a.L, a.S) * std::max(a.D, a.Dv);
    if (per_batch > std::numeric_limits<int32_t>::max()) return false;
    return a.Hq <= limits.maxComputeWorkGroupCount[1] && a.D > 0 && a.Dv > 0;
}

bool grid_valid(AttentionMode mode, const Attention& a, const AttentionTiling& t, DeviceContext* device)
{
    const auto& limits = device->properties.limits;
    if (t.wg > std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0])) return false;
    if (mode == AttentionMode::FORWARD) {
        if (t.kernel != COOP_KERNEL && t.br > t.wg) return false;
        if (t.splits > 1 && ((t.splits - 1) * split_keys(a, t) >= a.S || t.splits > limits.maxComputeWorkGroupCount[2])) return false;
        // a search caches every split count's partial outputs, and splits only pay off where those are small
        uint64_t split_bytes = uint64_t(t.splits) * a.B * a.Hq * a.L * (a.Dv + 1) * c10::elementSize(a.accumulate);
        if (t.splits > 1 && split_bytes > device->memoryTotal() / 16) return false;
    }
    int64_t length = owns_keys(mode) ? a.S : a.L;
    uint64_t owned = owned_rows(mode, t);
    return owned <= std::max<uint64_t>(2 * (uint64_t(1) << log2_ceil(length)), 8) && ceil_div(length, owned) <= limits.maxComputeWorkGroupCount[0];
}

TuneKey attention_tune_key(const Attention& a, AttentionMode mode)
{
    return TuneKey()
        .add("mode", static_cast<uint64_t>(mode))
        .add("D", a.D)
        .add("Dv", a.Dv)
        .add_log2("L", a.L)
        .add_log2("S", a.S)
        .add_log2("heads", a.B * a.Hq)
        .add_log2("group", a.group)
        .add("bias", a.bias.defined())
        .add("causal", a.causal)
        .add("dropout", a.dropout > 0.0);
}

const std::vector<uint32_t> ATTENTION_SPLITS = {1, 2, 4, 8, 16, 32};

// least specific first
std::vector<uint32_t> offered_kernels(const Attention& a, AttentionMode mode, const at::Tensor& dout, const DeviceContext* device)
{
    std::vector<uint32_t> offered;
    // the Philox streams count batches from the dispatch's first, so dropout takes the whole batch in one
    if (a.dropout > 0.0 && a.B * ATTENTION_SPLITS.back() > device->properties.limits.maxComputeWorkGroupCount[2]) return offered;
    offered.push_back(SIMD_KERNEL);
    // its rows reduce through subgroup xor shuffles and the rescale skip votes
    if (device->support_subgroup_shuffle_vote && !coop_block_sizes(device, a.dtype, a.accumulate).empty()) offered.push_back(COOP_KERNEL);
    if (dot2_offered(mode, a, dout, device)) offered.push_back(DOT2_KERNEL);
    if (mode == AttentionMode::FORWARD && vector_valid(a, 64, device) && can_dispatch(device, torchvulkan::Kernel::ATTENTION_VECTOR, a.dtype)) {
        offered.push_back(VECTOR_KERNEL);
    }
    return offered;
}

const TuneConfig& choose(const Attention& a, AttentionMode mode, const at::Tensor& dout, Autotuner::BuildDispatch build)
{
    DeviceContext* device = get_device_context(a.q);
    bool forward = mode == AttentionMode::FORWARD;
    std::vector<uint32_t> blocks = coop_block_sizes(device, a.dtype, a.accumulate);
    if (blocks.empty()) blocks = {0};
    std::vector<uint32_t> offered = offered_kernels(a, mode, dout, device);
    static const TuneConfig none;
    if (offered.empty()) return none;

    const std::vector<uint32_t> tiled{SIMD_KERNEL, COOP_KERNEL, DOT2_KERNEL};
    auto make_space = [&]() {
        TuneSpace space;
        space.params = {
            {"kernel", offered},
            {"wg", {64, 128, 256}},
            {"br", forward ? std::vector<uint32_t>{8, 16, 32, 64, 128} : std::vector<uint32_t>{4, 8, 16, 32, 64, 128}, tiled},
            {"bc", forward ? std::vector<uint32_t>{16, 32, 64, 128} : std::vector<uint32_t>{8, 16, 32, 64, 128}, tiled},
            {"block", blocks, {COOP_KERNEL}},
            {"subgroup", subgroup_size_options(device), {COOP_KERNEL, DOT2_KERNEL}},
            {"vg", {1, 2, 4, 8}, {COOP_KERNEL}},
        };
        if (forward) space.params.push_back({"splits", ATTENTION_SPLITS, {SIMD_KERNEL, COOP_KERNEL}});
        space.params.push_back({"lanes", {2, 4, 8, 16}, {SIMD_KERNEL}});
        space.valid = [&](const TuneConfig& config) {
            AttentionTiling t = attention_tiling(config, mode);
            if (t.kernel == DOT2_KERNEL) return dot2_valid(mode, a, t, device);
            if (!grid_valid(mode, a, t, device)) return false;
            if (t.kernel == VECTOR_KERNEL) return vector_valid(a, t.wg, device);
            return t.kernel == COOP_KERNEL ? coop_valid(mode, a, t, device) : simd_valid(mode, a, t, device);
        };
        return space;
    };

    // some kernels need an alignment, which the rest of the key leaves out
    uint64_t kernels = 0;
    for (uint32_t kernel : offered) kernels |= uint64_t(1) << kernel;
    ShaderKey key{kernel_of(offered.back(), mode, device), a.dtype};
    return device->tuner->select(key, attention_tune_key(a, mode).add("kernels", kernels), make_space, build);
}

void run(const Attention& a, const TuneConfig& config, const Pass& pass)
{
    DeviceContext* device = get_device_context(a.q);
    AttentionTiling t = attention_tiling(config, pass.mode);
    int64_t max_batch = device->properties.limits.maxComputeWorkGroupCount[2] / t.splits;
    for (int64_t b0 = 0; b0 < a.B; b0 += max_batch) {
        TuneDispatch d = attention_dispatch(a, t, pass, b0, std::min(max_batch, a.B - b0));
        int64_t blocks = d.groupX;
        int64_t slices = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(config.ns / MAX_DISPATCH_NS)), 1, blocks);
        int64_t per_slice = ceil_div(blocks, slices);
        for (int64_t x0 = 0; x0 < blocks; x0 += per_slice) {
            TuneDispatch slice = d;
            slice.baseX = static_cast<uint32_t>(x0);
            slice.groupX = static_cast<uint32_t>(std::min(per_slice, blocks - x0));
            dispatch_tuned_shader(device, slice);
            if (slices > 1) device->flush();
        }
    }
}

// out is the splits' outputs weighted by exp(lse_split - lse); a split that saw no unmasked key (lse +inf) drops out
void merge_splits(
    const Attention& a,
    int64_t splits,
    const at::Tensor& partial_out,
    const at::Tensor& partial_lse,
    const at::Tensor& out,
    const at::Tensor& lse)
{
    at::Tensor part = partial_lse.view({a.B, splits, a.Hq, a.L});
    at::Tensor attended = at::ne(part, INF);
    at::Tensor split_lse = at::where(attended, part, at::scalar_tensor(-INF, part.options()));
    at::Tensor total = at::logsumexp(split_lse, {1});
    at::Tensor weight = at::where(attended, at::exp(at::sub(split_lse, total.unsqueeze(1))), at::scalar_tensor(0.0, part.options()));
    out.copy_(at::sum(at::mul(partial_out.view({a.B, splits, a.Hq, a.L, a.Dv}), weight.unsqueeze(-1)), {1}));
    lse.copy_(at::where(at::eq(total, -INF), at::scalar_tensor(INF, total.options()), total));
}

// GPU time of merging `splits` partial outputs for this shape, timed once on scratch tensors: the tuner
// adds it to a split config's kernel time, which alone would make splitting look free
double merge_ns(const Attention& a, int64_t splits)
{
    static std::mutex mutex;
    static std::map<std::vector<int64_t>, double> cache;
    DeviceContext* device = get_device_context(a.q);
    const std::vector<int64_t> key{reinterpret_cast<int64_t>(device), static_cast<int64_t>(a.accumulate), a.B, a.Hq, a.L, a.Dv, splits};
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    at::TensorOptions options = a.q.options().dtype(a.accumulate);
    at::Tensor partial_out = at::zeros({a.B * splits, a.Hq, a.L, a.Dv}, options);
    at::Tensor partial_lse = at::zeros({a.B * splits, a.Hq, a.L}, options);
    at::Tensor out = attention_output(a);
    at::Tensor lse = at::empty({a.B, a.Hq, a.L}, options);
    merge_splits(a, splits, partial_out, partial_lse, out, lse);
    const int runs = 3;
    const double ns = device->shader_manager->timeSpan([&]() {
        for (int i = 0; i < runs; i++) merge_splits(a, splits, partial_out, partial_lse, out, lse);
    });
    return cache.emplace(key, ns / runs).first->second;
}

at::Tensor unit_columns(const at::Tensor& t) { return t.stride(3) == 1 ? t : t.contiguous(); }

std::optional<std::tuple<at::Tensor, at::Tensor>> fused_forward(Attention a)
{
    DeviceContext* device = get_device_context(a.q);
    if (!can_dispatch(device, torchvulkan::Kernel::ATTENTION_SIMD, a.dtype)) return std::nullopt;

    a.q = unit_columns(a.q);
    a.k = unit_columns(a.k);
    a.v = unit_columns(a.v);
    if (!fused_shapes_fit(a, device)) return std::nullopt;

    at::Tensor out = attention_output(a);
    at::Tensor lse = at::empty({a.B, a.Hq, a.L}, a.q.options().dtype(a.accumulate));

    // split keys write each split's output and logsumexp in the accumulate dtype, merged after
    auto pass_for = [&](const AttentionTiling& t) {
        if (t.splits == 1) return Pass{AttentionMode::FORWARD, out, lse};
        at::TensorOptions options = a.q.options().dtype(a.accumulate);
        return Pass{AttentionMode::FORWARD, at::empty({a.B * t.splits, a.Hq, a.L, a.Dv}, options), at::empty({a.B * t.splits, a.Hq, a.L}, options)};
    };

    int64_t max_z = device->properties.limits.maxComputeWorkGroupCount[2];
    at::Tensor no_dout;
    const TuneConfig& config = choose(a, AttentionMode::FORWARD, no_dout, [&](const TuneConfig& c) {
        AttentionTiling t = attention_tiling(c, AttentionMode::FORWARD);
        TuneDispatch d = attention_dispatch(a, t, pass_for(t), 0, std::min<int64_t>(a.B, max_z / t.splits));
        if (t.splits > 1) d.extra_ns = merge_ns(a, t.splits);
        return d;
    });
    if (config.empty()) return std::nullopt;

    AttentionTiling t = attention_tiling(config, AttentionMode::FORWARD);
    Pass pass = pass_for(t);
    auto fused = [&]() {
        run(a, config, pass);
        if (t.splits > 1) merge_splits(a, t.splits, pass.out, pass.lse, out, lse);
        return true;
    };
    // with matmuls fast enough the chunked path beats a fused kernel whose tiles are small (a large head dim in little
    // shared memory). Its chunks follow free memory, so every timing takes the same ones
    int64_t step = 0;
    auto chunked = [&]() {
        if (step == 0) step = chunk_rows(a);
        chunked_forward(a, attention_output(a), step);
        return true;
    };
    TuneKey route = attention_tune_key(a, AttentionMode::FORWARD).add("fused or chunked", static_cast<uint64_t>(a.dtype));
    if (device->tuner->choose(route, {fused, chunked}) != 0) return std::nullopt;
    fused();
    return std::make_tuple(out, lse);
}

void fill_delta(const Attention& a, const Pass& pass) { pass.delta.copy_(at::sum(at::mul(pass.dout.to(a.accumulate), pass.out.to(a.accumulate)), {-1})); }

bool fused_backward_pass(const Attention& a, const Pass& pass)
{
    int64_t max_z = get_device_context(a.q)->properties.limits.maxComputeWorkGroupCount[2];
    const TuneConfig& config = choose(
        a, pass.mode, pass.dout, [&](const TuneConfig& c) { return attention_dispatch(a, attention_tiling(c, pass.mode), pass, 0, std::min(max_z, a.B)); });
    if (config.empty()) return false;
    if (pass.mode == AttentionMode::BACKWARD_Q && !writes_delta(pass.mode, config["kernel"])) fill_delta(a, pass);
    run(a, config, pass);
    return true;
}

// laid out as t, so that the backward of splitting the heads stays a view
at::Tensor attention_gradient(const at::Tensor& t)
{
    if (t.stride(1) < t.stride(2)) return at::empty({t.size(0), t.size(2), t.size(1), t.size(3)}, t.options()).transpose(1, 2);
    return at::empty(t.sizes(), t.options());
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> fused_backward(
    Attention a, const at::Tensor& grad_out, const at::Tensor& out, const at::Tensor& lse, bool want_q, bool want_kv)
{
    DeviceContext* device = get_device_context(a.q);
    if (!can_dispatch(device, torchvulkan::Kernel::ATTENTION_SIMD_BACKWARD, a.dtype)) return std::nullopt;

    at::Tensor dout = unit_columns(grad_out.to(a.dtype));
    a.q = unit_columns(a.q);
    a.k = unit_columns(a.k);
    a.v = unit_columns(a.v);
    at::Tensor output = unit_columns(out.to(a.dtype));
    if (!fused_shapes_fit(a, device) || !fits_32bit_indexing({dout, output})) return std::nullopt;

    at::Tensor stats = lse.to(a.accumulate).contiguous();
    at::Tensor delta = at::empty({a.B, a.Hq, a.L}, stats.options());
    at::Tensor grad_q = want_q ? attention_gradient(a.q) : at::Tensor();
    at::Tensor grad_k = want_kv ? attention_gradient(a.k) : at::Tensor();
    at::Tensor grad_v = want_kv ? attention_gradient(a.v) : at::Tensor();
    Pass q_pass{AttentionMode::BACKWARD_Q, output, stats, dout, delta, grad_q, {}};
    Pass kv_pass{AttentionMode::BACKWARD_KV, output, stats, dout, delta, grad_k, grad_v};

    if (want_q && !fused_backward_pass(a, q_pass)) return std::nullopt;
    if (!want_q) fill_delta(a, kv_pass);
    if (want_kv && !fused_backward_pass(a, kv_pass)) return std::nullopt;
    return std::make_tuple(grad_q, grad_k, grad_v);
}

int64_t fused_sdp_choice_vulkan(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, const std::optional<at::Tensor>& attn_mask,
    double /* dropout_p */, bool /* is_causal */, std::optional<double> /* scale */, bool enable_gqa)
{
    int64_t math = static_cast<int64_t>(at::SDPBackend::math);
    if (!at::globalContext().userEnabledOverrideableSDP()) return math;
    if (query.is_nested() || key.is_nested() || value.is_nested()) return math;
    if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return math;
    at::ScalarType dtype = query.scalar_type();
    if (!is_dtype_float(dtype) || key.scalar_type() != dtype || value.scalar_type() != dtype) return math;
    if (!can_dispatch(get_device_context(query), torchvulkan::Kernel::ATTENTION_SIMD, dtype)) return math;
    if (attn_mask.has_value() && attn_mask->defined() && attn_mask->scalar_type() != at::kBool && attn_mask->scalar_type() != dtype) return math;

    int64_t heads = query.size(1);
    int64_t kv_heads = key.size(1);
    if (key.size(0) != query.size(0) || value.size(0) != query.size(0) || value.size(1) != kv_heads) return math;
    if (key.size(2) != value.size(2) || key.size(3) != query.size(3)) return math;
    if (heads != kv_heads && !(enable_gqa && kv_heads > 0 && heads % kv_heads == 0)) return math;
    return static_cast<int64_t>(at::SDPBackend::overrideable);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::SymInt, c10::SymInt, at::Tensor, at::Tensor, at::Tensor> sdpa_forward_vulkan(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_bias,
    double dropout_p,
    bool is_causal,
    bool /* return_debug_mask */,
    std::optional<double> scale)
{
    at::Tensor bias = attn_bias.has_value() ? *attn_bias : at::Tensor();
    Attention a = prepare_attention(query, key, value, bias, is_causal, scale);
    if (dropout_p > 0.0) {
        a.dropout = dropout_p;
        std::tie(a.seed, a.offset) = VulkanGeneratorImpl::reserve(std::nullopt, query.device().index());
    }

    at::Tensor out, lse;
    std::optional<std::tuple<at::Tensor, at::Tensor>> fused = fused_forward(a);
    if (fused) {
        std::tie(out, lse) = *fused;
    } else {
        std::tie(out, lse) = chunked_forward(a, attention_output(a));
    }

    at::Tensor seed = at::scalar_tensor(static_cast<int64_t>(a.seed), at::kLong);
    at::Tensor offset = at::scalar_tensor(static_cast<int64_t>(a.offset), at::kLong);
    return {out, lse, at::Tensor(), at::Tensor(), c10::SymInt(a.L), c10::SymInt(a.S), seed, offset, at::empty({0}, query.options())};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sdpa_backward_vulkan(const at::Tensor& grad_out, const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const at::Tensor& attn_bias, std::array<bool, 4> grad_input_mask, const at::Tensor& out, const at::Tensor& logsumexp,
    const at::Tensor& /* cum_seq_q */, const at::Tensor& /* cum_seq_k */, int64_t /* max_q */, int64_t /* max_k */, double dropout_p, bool is_causal,
    const at::Tensor& philox_seed, const at::Tensor& philox_offset, std::optional<double> scale)
{
    Attention a = prepare_attention(query, key, value, attn_bias, is_causal, scale);
    if (dropout_p > 0.0) {
        a.dropout = dropout_p;
        a.seed = static_cast<uint64_t>(philox_seed.item<int64_t>());
        a.offset = static_cast<uint64_t>(philox_offset.item<int64_t>());
    }
    std::array<bool, 4> mask = grad_input_mask;
    mask[3] = mask[3] && attn_bias.defined();
    if (std::none_of(mask.begin(), mask.end(), [](bool want) { return want; })) return {};

    if (!mask[3]) {
        std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> fused = fused_backward(a, grad_out, out, logsumexp, mask[0], mask[1] || mask[2]);
        if (fused) {
            auto& [grad_q, grad_k, grad_v] = *fused;
            return {grad_q, mask[1] ? grad_k : at::Tensor(), mask[2] ? grad_v : at::Tensor(), at::Tensor()};
        }
    }
    return chunked_backward(a, grad_out, out, logsumexp, mask);
}

} // namespace
} // namespace torchvulkan

// scaled_dot_product_attention asks this stub which backend to run, not the _fused_sdp_choice op
namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &::torchvulkan::fused_sdp_choice_vulkan);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_fused_sdp_choice", &torchvulkan::fused_sdp_choice_vulkan);
    m.impl("_scaled_dot_product_fused_attention_overrideable", &torchvulkan::sdpa_forward_vulkan);
    m.impl("_scaled_dot_product_fused_attention_overrideable_backward", &torchvulkan::sdpa_backward_vulkan);
}
