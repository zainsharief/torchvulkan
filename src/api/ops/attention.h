#pragma once
#include <torch/extension.h>
#include <array>
#include <limits>
#include <optional>
#include <tuple>

namespace torchvulkan {

constexpr double INF = std::numeric_limits<double>::infinity();

// one scaled_dot_product_attention call: q [B, Hq, L, D], k [B, Hk, S, D], v [B, Hk, S, Dv], bias broadcast to [B, Hq, L, S]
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

Attention prepare_attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& bias, bool causal, std::optional<double> scale);
at::Tensor expanded_bias(const Attention& a);
at::Tensor attention_output(const Attention& a);

// ops/attention_chunked.cpp: attention as matmuls and softmax over blocks of query rows, for what the kernels don't take
int64_t chunk_rows(const Attention& a);
std::tuple<at::Tensor, at::Tensor> chunked_forward(const Attention& a, const at::Tensor& out, int64_t step = 0);
// `mask` picks the gradients to compute, of q, k, v and the bias
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> chunked_backward(
    const Attention& a, const at::Tensor& grad_out, const at::Tensor& out, const at::Tensor& lse, std::array<bool, 4> mask);

} // namespace torchvulkan
