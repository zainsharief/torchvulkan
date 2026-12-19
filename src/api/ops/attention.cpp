#include <torch/extension.h>
#include <ATen/ExpandUtils.h>
#include <ATen/SDPBackend.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/transformers/attention.h>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

enum class AttentionMode : uint32_t {
    FORWARD = 0,
    BACKWARD_KV = 1,
    BACKWARD_Q = 2
};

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

double neg_inf() { return -std::numeric_limits<double>::infinity(); }
double pos_inf() { return std::numeric_limits<double>::infinity(); }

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
at::Tensor by_kv_head(const at::Tensor& t, const Attention& a)
{
    return t.reshape({a.B, a.Hk, a.group * t.size(2), t.size(3)});
}

at::Tensor chunk_scores(const Attention& a, const at::Tensor& q, const at::Tensor& k, const at::Tensor& bias, int64_t r0, int64_t rows)
{
    at::Tensor scores = at::matmul(by_kv_head(q.narrow(2, r0, rows), a), k.transpose(-2, -1));
    scores = at::mul(scores.reshape({a.B, a.Hq, rows, a.S}), a.scale);
    if (bias.defined()) scores = at::add(scores, bias.narrow(2, r0, rows));
    if (a.causal) {
        at::TensorOptions index = scores.options().dtype(at::kLong);
        at::Tensor row = at::arange(r0, r0 + rows, index).unsqueeze(1);
        at::Tensor col = at::arange(0, a.S, index).unsqueeze(0);
        scores = at::where(at::gt(col, row), at::scalar_tensor(neg_inf(), scores.options()), scores);
    }
    return scores;
}

at::Tensor expanded_bias(const Attention& a)
{
    return a.bias.defined() ? a.bias.expand({a.B, a.Hq, a.L, a.S}) : at::Tensor();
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
        at::Tensor safe_max = at::where(at::eq(max, neg_inf()), zero, max);
        at::Tensor p = at::exp(at::sub(scores, safe_max));
        at::Tensor sum = at::sum(p, {-1}, true);
        at::Tensor empty = at::eq(sum, 0.0);
        at::Tensor o = at::matmul(by_kv_head(p, a), v).reshape({a.B, a.Hq, rows, a.Dv});
        o = at::div(o, at::where(empty, at::scalar_tensor(1.0, q.options()), sum));
        out.narrow(2, r0, rows).copy_(o);
        lse.narrow(2, r0, rows).copy_(at::where(empty, at::scalar_tensor(pos_inf(), q.options()), at::add(safe_max, at::log(sum))).squeeze(-1));
    }
    return {out, lse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> chunked_backward(
    const Attention& a,
    const at::Tensor& grad_out,
    const at::Tensor& out,
    const at::Tensor& lse,
    bool want_bias)
{
    at::Tensor q = a.q.to(a.accumulate);
    at::Tensor k = a.k.to(a.accumulate);
    at::Tensor v = a.v.to(a.accumulate);
    at::Tensor dout = grad_out.to(a.accumulate);
    at::Tensor bias = expanded_bias(a);
    at::Tensor delta = at::sum(at::mul(dout, out.to(a.accumulate)), {-1}, true);
    at::Tensor log_sum = lse.to(a.accumulate).unsqueeze(-1);

    at::Tensor grad_q = at::empty({a.B, a.Hq, a.L, a.D}, q.options());
    at::Tensor grad_k = at::zeros({a.B, a.Hk, a.S, a.D}, q.options());
    at::Tensor grad_v = at::zeros({a.B, a.Hk, a.S, a.Dv}, q.options());
    at::Tensor grad_bias;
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

        grad_v.add_(at::matmul(by_kv_head(p, a).transpose(-2, -1), dout_rows));
        at::Tensor dp = at::matmul(dout_rows, v.transpose(-2, -1)).reshape({a.B, a.Hq, rows, a.S});
        at::Tensor ds = at::mul(p, at::sub(dp, delta.narrow(2, r0, rows)));
        at::Tensor dsg = by_kv_head(ds, a);

        grad_q.narrow(2, r0, rows).copy_(at::mul(at::matmul(dsg, k).reshape({a.B, a.Hq, rows, a.D}), a.scale));
        grad_k.add_(at::mul(at::matmul(dsg.transpose(-2, -1), by_kv_head(q.narrow(2, r0, rows), a)), a.scale));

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
    return {grad_q.to(a.dtype), grad_k.to(a.dtype), grad_v.to(a.dtype), want_bias ? grad_bias.to(a.bias.scalar_type()) : at::Tensor()};
}

struct AttentionTiling {
    bool coop;
    uint32_t wg;
    uint32_t br;
    uint32_t bc;
    uint32_t block;
    uint32_t subgroup;
    uint32_t splits = 1;
    uint32_t lanes = 2;
    uint32_t vg = 1;
    bool dot2 = false;
};

AttentionTiling attention_tiling(const TuneConfig& config)
{
    AttentionTiling t{config[0] == 1, config[1], config[2], config[3], config[4], config[5]};
    if (config.values.size() > 6) t.splits = config[6];
    if (config.values.size() > 7) t.lanes = config[7];
    if (config.values.size() > 8) t.vg = config[8];
    t.dot2 = config[0] == 2;
    return t;
}

// attention_dot2.slang: float16, head size 64 or 128, no bias (causal or not), workgroups of 128 threads (subgroups of 32 or
// 64) over 64 query rows and 32-key blocks. Its pair dot products are OpFDot2MixAcc32VALVE where the device exposes
// VK_VALVE_shader_mixed_float_dot_product, else plain float math, which AMD's Windows compiler turns into
// v_dot2_f32_f16 where the GPU has it. Elsewhere it's an ordinary candidate: the tuner keeps it only where it's faster.
const uint32_t ATTENTION_DOT2_ROWS = 64;
const uint32_t ATTENTION_DOT2_THREADS = 128;
const uint64_t ATTENTION_DOT2_SHARED = 4 * (64 * 68 + 64 * 36 + 16 * 68); // sQ, sKV, sP: must match attention_dot2.slang

torchvulkan::Kernel attention_dot2_kernel(const DeviceContext* device)
{
    return device->support_dot2_f16_f32 ? torchvulkan::Kernel::ATTENTION_DOT2 : torchvulkan::Kernel::ATTENTION_DOT2_PLAIN;
}

bool attention_dot2_fits(const Attention& a, const DeviceContext* device)
{
    if (a.dtype != at::kHalf || !device->support_float16) return false;
    if ((a.D != 64 && a.D != 128) || a.Dv != a.D || a.bias.defined()) return false;
    // keys past S are masked before scaling, which takes a positive scale; and a block of keys is read before the loop
    if (!(a.scale > 0) || a.L == 0 || a.S == 0) return false;
    // a row's 8 lanes share a subgroup at 32 or 64 lanes; where both run, the tuner picks
    if (device->max_subgroup_size < 32 || device->min_subgroup_size > 64) return false;
    if (ATTENTION_DOT2_SHARED > device->properties.limits.maxComputeSharedMemorySize) return false;
    // rows load 16 bytes at a time
    for (const at::Tensor& t : {a.q, a.k, a.v}) {
        if (get_tensor_address(t) % 16 != 0 || t.stride(3) != 1) return false;
        for (int i = 0; i < 3; i++) if (t.stride(i) % 8 != 0) return false;
    }
    return true;
}

// attention_dot2_backward.slang: the same conditions, on contiguous q, k, v and dout; workgroups of 128 threads own 32
// keys (dK, dV) or 32 query rows (dQ) and stream the other side 16 at a time
const uint32_t ATTENTION_DOT2_BACKWARD_OWN = 32;
const uint64_t ATTENTION_DOT2_BACKWARD_SHARED = 4 * (2 * 32 * 68 + 2 * 16 * 68 + 2 * 8 * 36); // must match the shader

torchvulkan::Kernel attention_dot2_backward_kernel(const DeviceContext* device)
{
    return device->support_dot2_f16_f32 ? torchvulkan::Kernel::ATTENTION_DOT2_BACKWARD
                                        : torchvulkan::Kernel::ATTENTION_DOT2_PLAIN_BACKWARD;
}

bool attention_dot2_backward_fits(const Attention& a, const at::Tensor& dout, const DeviceContext* device)
{
    if (!attention_dot2_fits(a, device)) return false;
    if (ATTENTION_DOT2_BACKWARD_SHARED > device->properties.limits.maxComputeSharedMemorySize) return false;
    for (const at::Tensor& t : {a.q, a.k, a.v, dout}) {
        if (!t.is_contiguous() || get_tensor_address(t) % 16 != 0) return false;
    }
    return can_dispatch(device, attention_dot2_backward_kernel(device), a.dtype);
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

bool simd_forward_valid(const AttentionTiling& t, const SimdForwardLayout& s)
{
    if (t.wg % t.lanes != 0 || t.br % (t.wg / t.lanes) != 0 || t.bc % t.lanes != 0) return false;
    if (t.br % (t.wg / s.o_threads) != 0) return false;
    // past these, the score and output registers spill
    return s.s_rows * s.s_cols <= 32 && s.o_rows * s.o_cols * 4 <= 64;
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

// must match the shared offsets in attention_simd.slang
uint64_t simd_shared(AttentionMode mode, uint64_t br, uint64_t bc, uint64_t d, uint64_t dv)
{
    switch (mode) {
        case AttentionMode::FORWARD: break;
        case AttentionMode::BACKWARD_KV: return bc * (d + 1) + bc * (dv + 1) + br * (d + 1) + br * (dv + 1) + 2 * br * (bc + 1) + 2 * br;
        case AttentionMode::BACKWARD_Q: return br * (d + 1) + br * (dv + 1) + bc * (d + 1) + bc * (dv + 1) + br * (bc + 1) + 2 * br;
    }
    return 0;
}

// the cooperative-matrix forward tunes the query rows of one row group, so wg and vg can change without br: the
// workgroup covers them once per group
AttentionTiling forward_tiling(const TuneConfig& config)
{
    AttentionTiling t = attention_tiling(config);
    if (t.coop) t.br *= std::max(t.wg / t.subgroup / t.vg, 1u);
    return t;
}

// a backward config ends with vg; the cooperative-matrix kernel's br is one row group's owned rows, as in the forward
AttentionTiling backward_tiling(const TuneConfig& config)
{
    AttentionTiling t{config[0] == 1, config[1], config[2], config[3], config[4], config[5]};
    t.vg = config[6];
    t.dot2 = config[0] == 2;
    if (t.coop) t.br *= std::max(t.wg / t.subgroup / t.vg, 1u);
    return t;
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
    c.s = warps * c.rb * t.block * (t.bc / 4 + 1) + (t.vg == 1 ? 0 : warps * t.block * t.block / 4);
    c.p = warps * c.rb * t.block * (t.bc / 4 + std::max(word / 4, 1u));
    c.loads = static_cast<uint32_t>(ceil_div(t.bc * (width / word), t.wg));
    return c;
}

bool coop_forward_valid(const AttentionTiling& t, uint32_t dp, uint32_t dvp, uint64_t t_bytes, uint64_t a_bytes, uint64_t shared_limit)
{
    uint32_t lanes = t.subgroup / t.block;
    if (t.wg % t.subgroup != 0 || t.subgroup % t.block != 0 || lanes > 8 || t.bc % t.block != 0 || t.bc % (4 * lanes) != 0) return false;
    uint32_t warps = t.wg / t.subgroup;
    if (warps % t.vg != 0 || t.br % (warps / t.vg * t.block) != 0) return false;
    if ((dp / t.block) % t.vg != 0 || (dvp / t.block) % t.vg != 0) return false;
    CoopForwardLayout c = coop_forward_layout(t, std::max(dp, dvp), static_cast<uint32_t>(t_bytes));
    // past this the query's fragments, the scores and the output don't fit in registers
    uint64_t bytes = t_bytes * c.rb * (dp / t.block / t.vg) + a_bytes * c.rb * (dvp / t.block / t.vg + t.bc / t.block);
    if (bytes * t.block * t.block / t.subgroup > 512) return false;
    return 16 * uint64_t(c.kv) + 4 * a_bytes * c.s + 4 * t_bytes * c.p <= shared_limit;
}

// whether the rows of q, k, v (and the output's gradient) start and end on 16 bytes
bool coop_word_rows(const Attention& a, const at::Tensor& dout = at::Tensor())
{
    int64_t word = 16 / static_cast<int64_t>(c10::elementSize(a.dtype));
    if (a.D % word != 0 || a.Dv % word != 0) return false;
    for (const at::Tensor& t : {a.q, a.k, a.v}) {
        if (get_batch_address(t, 0) % 16 != 0) return false;
        for (int i = 0; i < 3; i++) {
            if (t.stride(i) % word != 0) return false;
        }
    }
    return !dout.defined() || get_batch_address(dout, 0) % 16 == 0;
}

// must match attention_coop.slang's backward: br is the rows the workgroup owns and bc the block it streams
struct CoopBackwardLayout {
    uint32_t rb, kv, s, p, loads;
};

CoopBackwardLayout coop_backward_layout(AttentionMode mode, const AttentionTiling& t, uint32_t width, uint32_t t_bytes)
{
    uint32_t word = 16 / t_bytes;
    uint32_t warps = t.wg / t.subgroup;
    CoopBackwardLayout c;
    c.rb = t.br / (warps / t.vg * t.block);
    c.kv = std::max(t.br, t.bc) * (width / word + 1);
    c.s = warps * (t.vg == 1 ? 2 : 1) * c.rb * t.block * (t.bc / 4 + 1) + (mode == AttentionMode::BACKWARD_KV ? t.bc / 2 : 0);
    c.p = warps * (mode == AttentionMode::BACKWARD_KV ? 2 : 1) * c.rb * t.block * (t.bc / 4 + std::max(word / 4, 1u));
    c.loads = static_cast<uint32_t>(ceil_div(t.bc * (width / word), t.wg));
    return c;
}

bool coop_backward_valid(AttentionMode mode, const AttentionTiling& t, uint32_t dp, uint32_t dvp, uint64_t t_bytes, uint64_t a_bytes, uint64_t shared_limit)
{
    uint32_t lanes = t.subgroup / t.block;
    if (t.wg % t.subgroup != 0 || t.subgroup % t.block != 0 || lanes > 8 || t.bc % t.block != 0 || t.bc % (4 * lanes) != 0) return false;
    uint32_t warps = t.wg / t.subgroup;
    if (warps % t.vg != 0 || t.br % (warps / t.vg * t.block) != 0) return false;
    // a group's subgroups each hold columns of one side only
    uint32_t pair = (dp + dvp) / t.block;
    if (pair % t.vg != 0 || (t.vg > 1 && (dp / t.block) % (pair / t.vg) != 0)) return false;
    if (mode == AttentionMode::BACKWARD_Q && (dp / t.block) % t.vg != 0) return false;
    CoopBackwardLayout c = coop_backward_layout(mode, t, dp + dvp, static_cast<uint32_t>(t_bytes));
    uint64_t grads = mode == AttentionMode::BACKWARD_KV ? pair / t.vg : dp / t.block / t.vg;
    uint64_t sums = (t.vg == 1 ? 2 : 1) * (t.bc / t.block);
    // past this the owned rows, the scores and the gradients don't fit in registers
    uint64_t bytes = t_bytes * c.rb * (pair / t.vg) + a_bytes * c.rb * (grads + sums);
    if (bytes * t.block * t.block / t.subgroup > 640) return false;
    return 16 * uint64_t(c.kv) + 4 * a_bytes * c.s + 4 * t_bytes * c.p <= shared_limit;
}

int64_t split_keys(const Attention& a, const AttentionTiling& t)
{
    return round_up(ceil_div(a.S, t.splits), t.bc);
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

uint64_t attention_tune_key(const Attention& a)
{
    uint64_t key = static_cast<uint64_t>(a.D) | (static_cast<uint64_t>(a.Dv) << 10) | (log2_ceil(a.L) << 20) | (log2_ceil(a.S) << 26) | (log2_ceil(a.B * a.Hq) << 32);
    return key | (log2_ceil(a.group) << 38) | (uint64_t(a.bias.defined()) << 44) | (uint64_t(a.causal) << 45);
}

void push_forward_constants(
    PushConstantBuilder& pcs,
    const Attention& a,
    const at::Tensor& out,
    const at::Tensor& lse,
    int64_t b0,
    int64_t splits)
{
    at::Tensor bias = expanded_bias(a);
    pcs.push(get_batch_address(a.q, b0))
       .push(get_batch_address(a.k, b0))
       .push(get_batch_address(a.v, b0))
       .push(bias.defined() ? get_batch_address(bias, b0) : uint64_t(0))
       .push(get_batch_address(out, b0 * splits))
       .push(get_batch_address(lse, b0 * splits));
    for (const at::Tensor& t : {a.q, a.k, a.v, out}) {
        for (int i = 0; i < 3; i++) pcs.push(static_cast<uint32_t>(t.stride(i)));
    }
    for (int i = 0; i < 4; i++) pcs.push(bias.defined() ? static_cast<uint32_t>(bias.stride(i)) : uint32_t(0));
    pcs.push(static_cast<uint32_t>(a.L))
       .push(static_cast<uint32_t>(a.S))
       .push(static_cast<uint32_t>(a.Hq))
       .push(static_cast<float>(a.scale));
}

TuneDispatch attention_forward_dispatch(
    const Attention& a,
    const TuneConfig& config,
    const at::Tensor& out,
    const at::Tensor& lse,
    int64_t b0,
    int64_t batch)
{
    AttentionTiling t = forward_tiling(config);
    uint32_t D = static_cast<uint32_t>(a.D);
    uint32_t Dv = static_cast<uint32_t>(a.Dv);
    uint32_t keys = t.splits > 1 ? static_cast<uint32_t>(split_keys(a, t)) : 0;

    TuneDispatch d;
    if (t.dot2) {
        d.key = ShaderKey{attention_dot2_kernel(get_device_context(a.q)), a.dtype};
        d.subgroupSize = t.subgroup;
        d.spd.push(static_cast<uint32_t>(a.group))
             .push(D)
             .push(static_cast<uint32_t>(a.causal));
    } else if (t.coop) {
        uint32_t Dp = static_cast<uint32_t>(round_up(D, t.block));
        uint32_t Dvp = static_cast<uint32_t>(round_up(Dv, t.block));
        CoopForwardLayout c = coop_forward_layout(t, std::max(Dp, Dvp), static_cast<uint32_t>(c10::elementSize(a.dtype)));
        d.key = ShaderKey{torchvulkan::Kernel::ATTENTION_COOP, a.dtype};
        d.subgroupSize = t.subgroup;
        d.spd.push(t.wg)
             .push(t.subgroup)
             .push(t.br)
             .push(t.bc)
             .push(D)
             .push(Dv)
             .push(Dp)
             .push(Dvp)
             .push(static_cast<uint32_t>(a.group))
             .push(static_cast<uint32_t>(a.bias.defined()))
             .push(static_cast<uint32_t>(a.causal))
             .push(t.block)
             .at(14)
             .push(t.vg)
             .push(c.rb)
             .push(t.splits)
             .push(keys);
        d.spd.at(24)
             .push(c.kv)
             .push(c.s)
             .push(c.p)
             .push(c.loads)
             .push(static_cast<uint32_t>(coop_word_rows(a)));
    } else {
        SimdForwardLayout s = simd_forward_layout(t, D, Dv);
        d.key = ShaderKey{torchvulkan::Kernel::ATTENTION_SIMD, a.dtype};
        d.subgroupSize = get_device_context(a.q)->default_subgroup_size;
        d.spd.push(static_cast<uint32_t>(AttentionMode::FORWARD))
             .push(t.wg)
             .push(t.br)
             .push(t.bc)
             .push(D)
             .push(Dv)
             .push(static_cast<uint32_t>(a.group))
             .push(static_cast<uint32_t>(a.bias.defined()))
             .push(static_cast<uint32_t>(a.causal))
             .push(static_cast<uint32_t>(simd_forward_shared_a(t.br, t.lanes)))
             .push(uint32_t(1)) // ACC_A
             .push(uint32_t(1)) // ACC_B
             .push(t.splits)
             .push(keys)
             .push(s.dp)
             .push(t.lanes)
             .push(s.s_rows)
             .push(s.s_cols)
             .push(s.o_threads)
             .push(s.o_rows)
             .push(s.o_cols)
             .push(static_cast<uint32_t>(simd_forward_shared_t(t.br, t.bc, s.dp, Dv)))
             .push(static_cast<uint32_t>(simd_forward_shared_p(t.br, t.bc)));
    }

    push_forward_constants(d.pcs, a, out, lse, b0, t.splits);

    d.read = {a.q, a.k, a.v};
    if (a.bias.defined()) d.read.push_back(a.bias);
    d.write = {out, lse};
    d.groupX = static_cast<uint32_t>(ceil_div(a.L, t.br));
    d.groupY = static_cast<uint32_t>(a.Hq);
    d.groupZ = static_cast<uint32_t>(batch * t.splits);
    return d;
}

// as [B, L, Hq, Dv] underneath when the query is [B, L, Hq, D], so merging the heads back is a view
at::Tensor attention_output(const Attention& a)
{
    if (a.q.stride(1) < a.q.stride(2)) return at::empty({a.B, a.L, a.Hq, a.Dv}, a.q.options()).transpose(1, 2);
    return at::empty({a.B, a.Hq, a.L, a.Dv}, a.q.options());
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
    at::Tensor attended = at::ne(part, pos_inf());
    at::Tensor split_lse = at::where(attended, part, at::scalar_tensor(neg_inf(), part.options()));
    at::Tensor total = at::logsumexp(split_lse, {1});
    at::Tensor weight = at::where(attended, at::exp(at::sub(split_lse, total.unsqueeze(1))), at::scalar_tensor(0.0, part.options()));
    out.copy_(at::sum(at::mul(partial_out.view({a.B, splits, a.Hq, a.L, a.Dv}), weight.unsqueeze(-1)), {1}));
    lse.copy_(at::where(at::eq(total, neg_inf()), at::scalar_tensor(pos_inf(), total.options()), total));
}

// wall time of merging `splits` partial outputs for this shape, timed once on scratch tensors: the tuner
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
    device->flush();
    const int runs = 3;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; i++) merge_splits(a, splits, partial_out, partial_lse, out, lse);
    device->flush();
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / runs;
    return cache.emplace(key, ns).first->second;
}

// wall time of the chunked path, timed once per tuning bucket: with matmuls fast enough it beats a fused kernel whose
// tiles are small (a large head dim in little shared memory)
double chunked_ns(const Attention& a)
{
    static std::mutex mutex;
    static std::map<std::vector<int64_t>, double> cache;
    DeviceContext* device = get_device_context(a.q);
    const std::vector<int64_t> key{reinterpret_cast<int64_t>(device), static_cast<int64_t>(a.dtype), static_cast<int64_t>(attention_tune_key(a))};
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    // both runs take the same chunks (they follow free memory), so the first tunes every matmul the second times
    TuningScratch scratch(device);
    at::Tensor out = attention_output(a);
    int64_t step = chunk_rows(a);
    chunked_forward(a, out, step);
    device->flush();
    const auto start = std::chrono::steady_clock::now();
    chunked_forward(a, out, step);
    device->flush();
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
    return cache.emplace(key, ns).first->second;
}

std::optional<std::tuple<at::Tensor, at::Tensor>> fused_forward(Attention a)
{
    DeviceContext* device = get_device_context(a.q);
    const auto& limits = device->properties.limits;
    if (!can_dispatch(device, torchvulkan::Kernel::ATTENTION_SIMD, a.dtype)) return std::nullopt;

    if (a.q.stride(3) != 1) a.q = a.q.contiguous();
    if (a.k.stride(3) != 1) a.k = a.k.contiguous();
    if (a.v.stride(3) != 1) a.v = a.v.contiguous();
    if (!fused_shapes_fit(a, device)) return std::nullopt;

    at::Tensor out = attention_output(a);
    at::Tensor lse = at::empty({a.B, a.Hq, a.L}, a.q.options().dtype(a.accumulate));

    // rows reduce through subgroup xor shuffles and the rescale skip votes
    std::vector<uint32_t> blocks = device->support_subgroup_shuffle_vote ? coop_block_sizes(device, a.dtype, a.accumulate) : std::vector<uint32_t>();
    std::vector<uint32_t> kernels = {0};
    if (blocks.empty()) {
        blocks = {0};
    } else {
        kernels.push_back(1);
    }
    if (attention_dot2_fits(a, device) && device->support_subgroup_shuffle_vote && can_dispatch(device, attention_dot2_kernel(device), a.dtype)) kernels.push_back(2);

    uint64_t max_threads = std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
    uint64_t max_l = uint64_t(1) << log2_ceil(a.L);
    size_t t_bytes = c10::elementSize(a.dtype);
    size_t a_bytes = c10::elementSize(a.accumulate);

    // a search caches every split count's partial outputs, and splits only pay off where those are small
    const uint64_t split_budget = device->memoryTotal() / 16;
    auto split_bytes = [&](uint64_t splits) { return splits * a.B * a.Hq * a.L * (a.Dv + 1) * a_bytes; };

    TuneSpace space;
    space.params = {
        {"kernel", kernels},
        {"wg", {64, 128, 256}},
        {"br", {8, 16, 32, 64, 128}},
        {"bc", {16, 32, 64, 128}},
        {"block", blocks},
        {"subgroup", subgroup_size_options(device)},
        {"splits", {1, 2, 4, 8, 16, 32}},
        {"lanes", {2, 4, 8, 16}},
        {"vg", {1, 2, 4, 8}},
    };
    space.kernel_param = 0;
    space.valid = [&](const TuneConfig& config) {
        AttentionTiling t = forward_tiling(config);
        if (t.dot2) {
            // its tiling is fixed: the other params take one value
            return t.wg == ATTENTION_DOT2_THREADS && t.br == ATTENTION_DOT2_ROWS && t.bc == 32 && t.block == blocks.front() &&
                   (t.subgroup == 32 || t.subgroup == 64) && t.splits == 1 && t.lanes == 2 && t.vg == 1 &&
                   fits_workgroup_size(device, ATTENTION_DOT2_THREADS, t.subgroup) &&
                   ceil_div(a.L, t.br) <= limits.maxComputeWorkGroupCount[0];
        }
        if (t.wg > max_threads || (!t.coop && (t.bc > t.wg || t.br > t.wg))) return false;
        if (t.splits > 1 && ((t.splits - 1) * split_keys(a, t) >= a.S || t.splits > limits.maxComputeWorkGroupCount[2])) return false;
        if (t.splits > 1 && split_bytes(t.splits) > split_budget) return false;
        if (t.br > std::max<uint64_t>(2 * max_l, 8) || ceil_div(a.L, t.br) > limits.maxComputeWorkGroupCount[0]) return false;
        if (!t.coop) {
            // the SIMD kernel takes only the first option of the cooperative-matrix params
            if (t.block != blocks.front() || t.subgroup != device->min_subgroup_size || t.vg != 1) return false;
            SimdForwardLayout s = simd_forward_layout(t, a.D, a.Dv);
            if (!simd_forward_valid(t, s)) return false;
            uint64_t a_elements = 4 * simd_forward_shared_p(t.br, t.bc) + simd_forward_shared_a(t.br, t.lanes);
            return 4 * t_bytes * simd_forward_shared_t(t.br, t.bc, s.dp, a.Dv) + a_bytes * a_elements <= limits.maxComputeSharedMemorySize;
        }
        if (t.lanes != 2) return false;
        if (!fits_workgroup_size(device, t.wg, t.subgroup)) return false;
        return coop_forward_valid(t, static_cast<uint32_t>(round_up(a.D, t.block)), static_cast<uint32_t>(round_up(a.Dv, t.block)),
                                  t_bytes, a_bytes, limits.maxComputeSharedMemorySize);
    };

    // split keys write each split's output and logsumexp in the accumulate dtype, merged after
    auto targets = [&](const AttentionTiling& t) {
        if (t.splits == 1) return std::make_tuple(out, lse);
        at::TensorOptions options = a.q.options().dtype(a.accumulate);
        return std::make_tuple(at::empty({a.B * t.splits, a.Hq, a.L, a.Dv}, options), at::empty({a.B * t.splits, a.Hq, a.L}, options));
    };

    const TuneConfig& config = device->tuner->select(
        ShaderKey{kernels.back() == 2 ? attention_dot2_kernel(device)
                  : kernels.size() > 1 ? torchvulkan::Kernel::ATTENTION_COOP : torchvulkan::Kernel::ATTENTION_SIMD, a.dtype},
        attention_tune_key(a),
        space,
        [&](const TuneConfig& c) {
            AttentionTiling t = forward_tiling(c);
            auto [o, l] = targets(t);
            TuneDispatch d = attention_forward_dispatch(a, c, o, l, 0, std::min<int64_t>(a.B, limits.maxComputeWorkGroupCount[2] / t.splits));
            if (t.splits > 1) d.extra_ns = merge_ns(a, t.splits);
            return d;
        }
    );
    if (config.empty() || (config.ns > 0 && chunked_ns(a) < config.ns)) return std::nullopt;

    AttentionTiling tiling = forward_tiling(config);
    auto [partial_out, partial_lse] = targets(tiling);

    // the batch (times the splits) is the grid's z dimension, so it goes in chunks of the device's limit
    int64_t max_batch = limits.maxComputeWorkGroupCount[2] / tiling.splits;
    // a dispatch too slow for one submission runs as slices of its query-row blocks, each submitted alone
    int64_t row_blocks = ceil_div(a.L, tiling.br);
    int64_t slices = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(config.ns / MAX_DISPATCH_NS)), 1, row_blocks);
    int64_t per_slice = ceil_div(row_blocks, slices);
    for (int64_t b0 = 0; b0 < a.B; b0 += max_batch) {
        for (int64_t x0 = 0; x0 < row_blocks; x0 += per_slice) {
            TuneDispatch d = attention_forward_dispatch(a, config, partial_out, partial_lse, b0, std::min(max_batch, a.B - b0));
            d.baseX = static_cast<uint32_t>(x0);
            d.groupX = static_cast<uint32_t>(std::min(per_slice, row_blocks - x0));
            dispatch_tuned_shader(device, d);
            if (slices > 1) device->flush();
        }
    }
    if (tiling.splits > 1) merge_splits(a, tiling.splits, partial_out, partial_lse, out, lse);
    return std::make_tuple(out, lse);
}

TuneDispatch attention_backward_dispatch(
    AttentionMode mode,
    const Attention& a,
    const TuneConfig& config,
    const at::Tensor& dout,
    const at::Tensor& lse,
    const at::Tensor& delta,
    const at::Tensor& grad_a,
    const at::Tensor& grad_b,
    int64_t b0,
    int64_t batch)
{
    AttentionTiling t = backward_tiling(config);
    uint32_t D = static_cast<uint32_t>(a.D);
    uint32_t Dv = static_cast<uint32_t>(a.Dv);
    at::Tensor bias = expanded_bias(a);

    TuneDispatch d;
    if (t.dot2) {
        d.key = ShaderKey{attention_dot2_backward_kernel(get_device_context(a.q)), a.dtype};
        d.subgroupSize = t.subgroup;
        d.spd.push(static_cast<uint32_t>(a.group))
             .push(D)
             .push(static_cast<uint32_t>(mode))
             .push(static_cast<uint32_t>(a.causal));
    } else if (t.coop) {
        uint32_t Dp = static_cast<uint32_t>(round_up(D, t.block));
        uint32_t Dvp = static_cast<uint32_t>(round_up(Dv, t.block));
        CoopBackwardLayout c = coop_backward_layout(mode, t, Dp + Dvp, static_cast<uint32_t>(c10::elementSize(a.dtype)));
        d.key = ShaderKey{torchvulkan::Kernel::ATTENTION_COOP_BACKWARD, a.dtype};
        d.subgroupSize = t.subgroup;
        d.spd.push(t.wg)
             .push(t.subgroup)
             .push(t.br)
             .push(t.bc)
             .push(D)
             .push(Dv)
             .push(Dp)
             .push(Dvp)
             .push(static_cast<uint32_t>(a.group))
             .push(static_cast<uint32_t>(a.bias.defined()))
             .push(static_cast<uint32_t>(a.causal))
             .push(t.block)
             .at(14)
             .push(t.vg)
             .push(c.rb);
        d.spd.at(18).push(static_cast<uint32_t>(mode));
        d.spd.at(24)
             .push(c.kv)
             .push(c.s)
             .push(c.p)
             .push(c.loads)
             .push(static_cast<uint32_t>(coop_word_rows(a, dout)));
    } else {
        uint32_t rows = mode == AttentionMode::BACKWARD_KV ? t.bc : t.br;
        d.key = ShaderKey{torchvulkan::Kernel::ATTENTION_SIMD_BACKWARD, a.dtype};
        d.subgroupSize = get_device_context(a.q)->default_subgroup_size;
        d.spd.push(static_cast<uint32_t>(mode))
             .push(t.wg)
             .push(t.br)
             .push(t.bc)
             .push(D)
             .push(Dv)
             .push(static_cast<uint32_t>(a.group))
             .push(static_cast<uint32_t>(a.bias.defined()))
             .push(static_cast<uint32_t>(a.causal))
             .push(static_cast<uint32_t>(simd_shared(mode, t.br, t.bc, D, Dv)))
             .push(static_cast<uint32_t>(ceil_div(rows * D, t.wg))) // ACC_A
             .push(static_cast<uint32_t>(mode == AttentionMode::BACKWARD_KV ? ceil_div(rows * Dv, t.wg) : 1)) // ACC_B
             .push(uint32_t(1)) // SPLITS
             .push(uint32_t(0)); // SPLIT_KEYS
    }

    d.pcs.push(get_batch_address(a.q, b0))
         .push(get_batch_address(a.k, b0))
         .push(get_batch_address(a.v, b0))
         .push(bias.defined() ? get_batch_address(bias, b0) : uint64_t(0))
         .push(get_batch_address(dout, b0))
         .push(get_batch_address(lse, b0))
         .push(get_batch_address(delta, b0))
         .push(get_batch_address(grad_a, b0))
         .push(grad_b.defined() ? get_batch_address(grad_b, b0) : uint64_t(0));
    for (int i = 0; i < 4; i++) d.pcs.push(bias.defined() ? static_cast<uint32_t>(bias.stride(i)) : uint32_t(0));
    d.pcs.push(static_cast<uint32_t>(a.L))
         .push(static_cast<uint32_t>(a.S))
         .push(static_cast<uint32_t>(a.Hq))
         .push(static_cast<float>(a.scale));

    d.read = {a.q, a.k, a.v, dout, lse, delta};
    if (a.bias.defined()) d.read.push_back(a.bias);
    d.write = {grad_a};
    if (grad_b.defined()) d.write.push_back(grad_b);
    d.groupX = static_cast<uint32_t>(mode == AttentionMode::BACKWARD_KV ? ceil_div(a.S, t.coop ? t.br : t.bc) : ceil_div(a.L, t.br));
    d.groupY = static_cast<uint32_t>(mode == AttentionMode::BACKWARD_KV ? a.Hk : a.Hq);
    d.groupZ = static_cast<uint32_t>(batch);
    return d;
}

bool run_backward(
    AttentionMode mode,
    const Attention& a,
    const at::Tensor& dout,
    const at::Tensor& lse,
    const at::Tensor& delta,
    const at::Tensor& grad_a,
    const at::Tensor& grad_b)
{
    DeviceContext* device = get_device_context(a.q);
    const auto& limits = device->properties.limits;
    uint64_t max_threads = std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
    size_t t_bytes = c10::elementSize(a.dtype);
    size_t a_bytes = c10::elementSize(a.accumulate);
    int64_t length = mode == AttentionMode::BACKWARD_KV ? a.S : a.L;
    uint64_t max_length = uint64_t(1) << log2_ceil(length);

    const std::vector<uint32_t> subgroups = subgroup_size_options(device);
    std::vector<uint32_t> blocks = coop_block_sizes(device, a.dtype, a.accumulate);
    std::vector<uint32_t> kernels = {0};
    if (blocks.empty()) {
        blocks = {0};
    } else {
        kernels.push_back(1);
    }
    if (attention_dot2_backward_fits(a, dout, device)) kernels.push_back(2);

    TuneSpace space;
    space.params = {
        {"kernel", kernels},
        {"wg", {64, 128, 256}},
        {"br", {4, 8, 16, 32, 64}},
        {"bc", {8, 16, 32, 64, 128}},
        {"block", blocks},
        {"subgroup", subgroups},
        {"vg", {1, 2, 4, 8}},
    };
    space.kernel_param = 0;
    space.valid = [&](const TuneConfig& config) {
        AttentionTiling t = backward_tiling(config);
        if (t.dot2) {
            // its tiling is fixed (br and bc both the 32 owned items, so the grid below is right): the other params
            // take one value
            return t.wg == ATTENTION_DOT2_THREADS && t.br == ATTENTION_DOT2_BACKWARD_OWN && t.bc == ATTENTION_DOT2_BACKWARD_OWN &&
                   t.block == blocks.front() && (t.subgroup == 32 || t.subgroup == 64) && t.vg == 1 &&
                   fits_workgroup_size(device, ATTENTION_DOT2_THREADS, t.subgroup) &&
                   ceil_div(length, ATTENTION_DOT2_BACKWARD_OWN) <= limits.maxComputeWorkGroupCount[0];
        }
        if (t.wg > max_threads) return false;
        uint64_t owned = mode == AttentionMode::BACKWARD_KV && !t.coop ? t.bc : t.br;
        if (owned > std::max<uint64_t>(2 * max_length, 8) || ceil_div(length, owned) > limits.maxComputeWorkGroupCount[0]) return false;
        if (!t.coop) {
            if (t.block != blocks.front() || t.subgroup != device->min_subgroup_size || t.vg != 1) return false;
            if (t.bc > t.wg || t.wg % t.bc != 0) return false;
            return a_bytes * simd_shared(mode, t.br, t.bc, a.D, a.Dv) <= limits.maxComputeSharedMemorySize;
        }
        if (!fits_workgroup_size(device, t.wg, t.subgroup)) return false;
        return coop_backward_valid(mode, t, static_cast<uint32_t>(round_up(a.D, t.block)), static_cast<uint32_t>(round_up(a.Dv, t.block)),
                                   t_bytes, a_bytes, limits.maxComputeSharedMemorySize);
    };

    int64_t max_batch = limits.maxComputeWorkGroupCount[2];
    // keyed on the dot2 kernel where it's offered, as in fused_forward: the tune key leaves out the alignment it needs
    const TuneConfig& config = device->tuner->select(
        ShaderKey{kernels.back() == 2 ? attention_dot2_backward_kernel(device)
                  : kernels.size() > 1 ? torchvulkan::Kernel::ATTENTION_COOP_BACKWARD : torchvulkan::Kernel::ATTENTION_SIMD_BACKWARD, a.dtype},
        attention_tune_key(a) | (static_cast<uint64_t>(mode) << 46),
        space,
        [&](const TuneConfig& c) { return attention_backward_dispatch(mode, a, c, dout, lse, delta, grad_a, grad_b, 0, std::min(max_batch, a.B)); }
    );
    if (config.empty()) return false;

    for (int64_t b0 = 0; b0 < a.B; b0 += max_batch) {
        dispatch_tuned_shader(device, attention_backward_dispatch(mode, a, config, dout, lse, delta, grad_a, grad_b, b0, std::min(max_batch, a.B - b0)));
    }
    return true;
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> fused_backward(
    Attention a,
    const at::Tensor& grad_out,
    const at::Tensor& out,
    const at::Tensor& lse)
{
    DeviceContext* device = get_device_context(a.q);
    if (!can_dispatch(device, torchvulkan::Kernel::ATTENTION_SIMD_BACKWARD, a.dtype)) return std::nullopt;

    a.q = a.q.contiguous();
    a.k = a.k.contiguous();
    a.v = a.v.contiguous();
    if (!fused_shapes_fit(a, device)) return std::nullopt;

    at::Tensor dout = grad_out.to(a.dtype).contiguous();
    at::Tensor stats = lse.to(a.accumulate).contiguous();
    at::Tensor delta = at::sum(at::mul(dout.to(a.accumulate), out.to(a.accumulate)), {-1}).contiguous();

    at::Tensor grad_q = at::empty({a.B, a.Hq, a.L, a.D}, a.q.options());
    at::Tensor grad_k = at::empty({a.B, a.Hk, a.S, a.D}, a.q.options());
    at::Tensor grad_v = at::empty({a.B, a.Hk, a.S, a.Dv}, a.q.options());
    if (!run_backward(AttentionMode::BACKWARD_KV, a, dout, stats, delta, grad_k, grad_v)) return std::nullopt;
    if (!run_backward(AttentionMode::BACKWARD_Q, a, dout, stats, delta, grad_q, at::Tensor())) return std::nullopt;
    return std::make_tuple(grad_q, grad_k, grad_v);
}

int64_t fused_sdp_choice_vulkan(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask,
    double dropout_p,
    bool /* is_causal */,
    std::optional<double> /* scale */,
    bool enable_gqa)
{
    int64_t math = static_cast<int64_t>(at::SDPBackend::math);
    if (!at::globalContext().userEnabledOverrideableSDP() || dropout_p > 0.0) return math;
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
    TORCH_CHECK(dropout_p == 0.0, "torchvulkan [ERROR]: fused attention doesn't support dropout; it runs on the math backend.");
    at::Tensor bias = attn_bias.has_value() ? *attn_bias : at::Tensor();
    Attention a = prepare_attention(query, key, value, bias, is_causal, scale);

    at::Tensor out, lse;
    std::optional<std::tuple<at::Tensor, at::Tensor>> fused = fused_forward(a);
    if (fused) {
        std::tie(out, lse) = *fused;
    } else {
        std::tie(out, lse) = chunked_forward(a, attention_output(a));
    }

    at::Tensor philox = at::empty({}, at::TensorOptions().dtype(at::kLong));
    return {out, lse, at::Tensor(), at::Tensor(), c10::SymInt(a.L), c10::SymInt(a.S), philox, philox.clone(), at::empty({0}, query.options())};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sdpa_backward_vulkan(
    const at::Tensor& grad_out,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& attn_bias,
    std::array<bool, 4> grad_input_mask,
    const at::Tensor& out,
    const at::Tensor& logsumexp,
    const at::Tensor& /* cum_seq_q */,
    const at::Tensor& /* cum_seq_k */,
    int64_t /* max_q */,
    int64_t /* max_k */,
    double dropout_p,
    bool is_causal,
    const at::Tensor& /* philox_seed */,
    const at::Tensor& /* philox_offset */,
    std::optional<double> scale)
{
    TORCH_CHECK(dropout_p == 0.0, "torchvulkan [ERROR]: fused attention doesn't support dropout; it runs on the math backend.");
    Attention a = prepare_attention(query, key, value, attn_bias, is_causal, scale);
    if (!grad_input_mask[0] && !grad_input_mask[1] && !grad_input_mask[2] && !grad_input_mask[3]) return {};

    bool want_bias = grad_input_mask[3] && attn_bias.defined();
    if (!want_bias) {
        std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> fused = fused_backward(a, grad_out, out, logsumexp);
        if (fused) return {std::get<0>(*fused), std::get<1>(*fused), std::get<2>(*fused), at::Tensor()};
    }
    return chunked_backward(a, grad_out, out, logsumexp, want_bias);
}

} // namespace

// scaled_dot_product_attention asks this stub which backend to run, not the _fused_sdp_choice op
namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &fused_sdp_choice_vulkan);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_fused_sdp_choice", &fused_sdp_choice_vulkan);
    m.impl("_scaled_dot_product_fused_attention_overrideable", &sdpa_forward_vulkan);
    m.impl("_scaled_dot_product_fused_attention_overrideable_backward", &sdpa_backward_vulkan);
}
