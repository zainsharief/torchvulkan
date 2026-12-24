#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "vulkan/vulkan_context.h"
#include "api/ops/attention.h"
#include "api/ops/helpers.h"

namespace torchvulkan {

namespace {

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

} // namespace

std::tuple<at::Tensor, at::Tensor> chunked_forward(const Attention& a, const at::Tensor& out, int64_t step)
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
        at::Tensor o = at::matmul(by_kv_head(p, a), v).reshape({a.B, a.Hq, rows, a.Dv});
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

        if (want_v) grad_v.add_(at::matmul(by_kv_head(p, a).transpose(-2, -1), dout_rows));
        if (!want_q && !want_k && !want_bias) continue;
        at::Tensor dp = at::matmul(dout_rows, v.transpose(-2, -1)).reshape({a.B, a.Hq, rows, a.S});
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

} // namespace torchvulkan
