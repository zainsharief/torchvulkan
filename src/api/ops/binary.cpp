#include <torch/extension.h>
#include <ATen/ScalarOps.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/Activation.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/Gelu.h>
#include <ATen/native/Lerp.h>
#include <ATen/native/PointwiseOps.h>
#include <ATen/native/Pow.h>
#include <ATen/native/TensorCompare.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/ops/_add_relu_native.h>
#include <ATen/ops/_foreach_add_native.h>
#include <ATen/ops/_foreach_mul_native.h>
#include <ATen/ops/add_native.h>
#include <ATen/ops/addcdiv_native.h>
#include <ATen/ops/addcmul_native.h>
#include <ATen/ops/atan2_native.h>
#include <ATen/ops/clamp_max_native.h>
#include <ATen/ops/clamp_min_native.h>
#include <ATen/ops/clamp_native.h>
#include <ATen/ops/copysign_native.h>
#include <ATen/ops/div_native.h>
#include <ATen/ops/floor_divide_native.h>
#include <ATen/ops/fmax_native.h>
#include <ATen/ops/fmin_native.h>
#include <ATen/ops/fmod_native.h>
#include <ATen/ops/frexp_native.h>
#include <ATen/ops/gelu_backward_native.h>
#include <ATen/ops/hardsigmoid_backward_native.h>
#include <ATen/ops/hardswish_backward_native.h>
#include <ATen/ops/hardtanh_backward_native.h>
#include <ATen/ops/hypot_native.h>
#include <ATen/ops/leaky_relu_backward_native.h>
#include <ATen/ops/leaky_relu_native.h>
#include <ATen/ops/lerp_native.h>
#include <ATen/ops/logaddexp2_native.h>
#include <ATen/ops/logaddexp_native.h>
#include <ATen/ops/maximum_native.h>
#include <ATen/ops/minimum_native.h>
#include <ATen/ops/mul_native.h>
#include <ATen/ops/nextafter_native.h>
#include <ATen/ops/pow_native.h>
#include <ATen/ops/remainder_native.h>
#include <ATen/ops/round_native.h>
#include <ATen/ops/rsub_native.h>
#include <ATen/ops/sigmoid_backward_native.h>
#include <ATen/ops/signbit_native.h>
#include <ATen/ops/silu_backward_native.h>
#include <ATen/ops/sub_native.h>
#include <ATen/ops/tanh_backward_native.h>
#include <ATen/ops/threshold_backward_native.h>
#include <ATen/ops/xlogy_native.h>
#include <cmath>
#include <cstdlib>
#include <optional>
#include "api/fallback.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

// OP in binary.slang
enum class BinaryOp : uint32_t {
    ADD = 0,
    MUL = 1,
    DIV = 2,
    DIV_TRUNC = 3,
    DIV_FLOOR = 4,
    MAXIMUM = 5,
    MINIMUM = 6,
    FMAX = 7,
    FMIN = 8,
    POW = 9,
    ATAN2 = 10,
    FMOD = 11,
    REMAINDER = 12,
    HYPOT = 13,
    XLOGY = 14,
    LOGADDEXP = 15,
    LOGADDEXP2 = 16,
    THRESHOLD = 17,
    GELU_BACKWARD = 18,
    GELU_TANH_BACKWARD = 19,
    CLAMP = 20,
    ADD_CLAMP = 21,
    LERP = 22,
    ROUND_DECIMALS = 23,
    TANH_BACKWARD = 24,
    SIGMOID_BACKWARD = 25,
    SILU_BACKWARD = 26,
    LEAKY_RELU_BACKWARD = 27,
    HARDTANH_BACKWARD = 28,
    HARDSIGMOID_BACKWARD = 29,
    HARDSWISH_BACKWARD = 30,
    LEAKY_RELU = 31,
};

// OP in ternary.slang
enum class TernaryOp : uint32_t {
    ADDCMUL = 0,
    ADDCDIV = 1,
    LERP = 2,
    CLAMP = 3,
};

// p0, p1 and p2 in binary.slang
struct BinaryParams {
    at::Scalar p0 = 0;
    at::Scalar p1 = 0;
    at::Scalar p2 = 0;
};

bool is_integer_division(BinaryOp op, at::ScalarType dtype)
{
    bool divides = op == BinaryOp::DIV_TRUNC || op == BinaryOp::DIV_FLOOR || op == BinaryOp::FMOD || op == BinaryOp::REMAINDER;
    return divides && at::isIntegralType(dtype, /*includeBool=*/false);
}

// an integer divided by zero gives all bits set, as on CUDA (its int64 only the low 32 for a non-negative dividend)
BinaryParams division_by_zero(at::ScalarType dtype) { return {dtype == at::kLong ? at::Scalar(int64_t(4294967295LL)) : at::Scalar(-1), -1, 0}; }

// whether each thread can take `vec` elements along the innermost dimension; -1 for an operand not read element by element
bool fits_inner_vec(const at::TensorIteratorBase& iter, std::initializer_list<int> inputs, uint32_t vec)
{
    if (vec == 1 || iter.ndim() == 0 || iter.shape()[0] % vec != 0 || iter.strides(0)[0] != iter.element_size(0)) return false;
    return std::all_of(
        inputs.begin(), inputs.end(), [&](int arg) { return arg < 0 || iter.strides(arg)[0] == 0 || iter.strides(arg)[0] == iter.element_size(arg); });
}

void dispatch_binary_shader(at::TensorIteratorBase& iter, BinaryOp op, const std::optional<at::Scalar>& scalar, const BinaryParams& params)
{
    at::ScalarType dtype = iter.common_dtype();
    at::ScalarType accum = reduce_accumulate_dtype(dtype);
    DeviceContext* device = get_device_context(iter.output());

    OperandSource a_source = operand_source(iter, 1);
    OperandSource b_source = scalar.has_value() ? OperandSource::SCALAR : operand_source(iter, 2);
    int a_arg = a_source == OperandSource::TENSOR ? 1 : -1;
    int b_arg = b_source == OperandSource::TENSOR ? 2 : -1;
    bool int_div = is_integer_division(op, dtype);

    uint32_t vec = get_dtype_vec_size(dtype);
    IterLayout layout(iter, {a_arg, b_arg, 0}, dtype, vec);
    bool inner_vec = !layout.contiguous && fits_inner_vec(iter, {a_arg, b_arg}, vec);

    kernels::Binary::Spec spec{
        .OP = op,
        .IS_CONTIG = layout.contiguous,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
        .A_SOURCE = a_source,
        .B_SOURCE = b_source,
        .IS_BOOL = dtype == at::kBool,
        .INT_DIV = int_div,
        .INNER_VEC = inner_vec,
    };

    at::Scalar a_scalar = a_source == OperandSource::SCALAR ? iter.tensor(1).item() : at::Scalar(0);
    at::Scalar b_scalar = scalar.has_value() ? *scalar : b_source == OperandSource::SCALAR ? iter.tensor(2).item() : at::Scalar(0);
    BinaryParams p = int_div ? division_by_zero(dtype) : params;

    Bindings io;
    kernels::Binary::Push push{
        .tensor_a = a_source == OperandSource::SCALAR ? 0 : bind_iter_operand(io, iter, 1),
        .tensor_b = b_source == OperandSource::SCALAR ? 0 : bind_iter_operand(io, iter, 2),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
        .scalar_a = PushScalar{a_scalar, accum, true},
        .scalar_b = PushScalar{b_scalar, accum, true},
        .p0 = PushScalar{p.p0, accum},
        .p1 = PushScalar{p.p1, accum},
        .p2 = PushScalar{p.p2, accum},
    };

    uint32_t groups = inner_vec ? get_group_count(layout.numel / vec, layout.workgroup_size) : layout.groups;
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::BINARY, dtype}, device->default_subgroup_size, spec, push, io, groups);
}

void dispatch_ternary_shader(at::TensorIteratorBase& iter, TernaryOp op, const at::Scalar& value)
{
    at::ScalarType dtype = iter.common_dtype();
    at::ScalarType accum = reduce_accumulate_dtype(dtype);
    DeviceContext* device = get_device_context(iter.output());

    OperandSource sources[3];
    int args[3];
    for (int i = 0; i < 3; i++) {
        sources[i] = operand_source(iter, i + 1);
        args[i] = sources[i] == OperandSource::TENSOR ? i + 1 : -1;
    }
    IterLayout layout(iter, {args[0], args[1], args[2], 0}, dtype);

    kernels::Ternary::Spec spec{
        .OP = op,
        .IS_CONTIG = layout.contiguous,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
        .A_SOURCE = sources[0],
        .B_SOURCE = sources[1],
        .C_SOURCE = sources[2],
    };

    Bindings io;
    auto operand = [&](int i) { return sources[i] == OperandSource::SCALAR ? 0 : bind_iter_operand(io, iter, i + 1); };
    auto scalar = [&](int i) { return PushScalar{sources[i] == OperandSource::SCALAR ? iter.tensor(i + 1).item() : at::Scalar(0), accum, true}; };
    kernels::Ternary::Push push{
        .tensor_a = operand(0),
        .tensor_b = operand(1),
        .tensor_c = operand(2),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
        .scalar_a = scalar(0),
        .scalar_b = scalar(1),
        .scalar_c = scalar(2),
        .value = PushScalar{value, accum},
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::TERNARY, dtype}, device->default_subgroup_size, spec, push, io, layout.groups);
}

torchvulkan::ComplexParts complex_pow(const torchvulkan::ComplexParts& base, const torchvulkan::ComplexParts& exponent)
{
    return torchvulkan::complex_exp(torchvulkan::complex_mul(torchvulkan::complex_log(base), exponent));
}

std::optional<torchvulkan::ComplexParts> complex_pow_scalar(const torchvulkan::ComplexParts& z, const at::Scalar& exponent)
{
    if (exponent.isComplex() && exponent.toComplexDouble().imag() != 0) return std::nullopt;
    double e = exponent.isComplex() ? exponent.toComplexDouble().real() : exponent.toDouble();
    torchvulkan::ComplexParts one{at::ones_like(z.re), at::zeros_like(z.im)};
    if (e == 0.5) return torchvulkan::complex_sqrt(z);
    if (e == 2.0) return torchvulkan::complex_mul(z, z);
    if (e == 3.0) return torchvulkan::complex_mul(torchvulkan::complex_mul(z, z), z);
    if (e == -0.5) return torchvulkan::complex_div(one, torchvulkan::complex_sqrt(z));
    if (e == -1.0) return torchvulkan::complex_div(one, z);
    if (e == -2.0) return torchvulkan::complex_div(one, torchvulkan::complex_mul(z, z));
    return std::nullopt;
}

torchvulkan::ComplexParts complex_operand(const at::TensorIteratorBase& iter, int arg, at::ScalarType real)
{
    if (iter.is_cpu_scalar(arg)) {
        return torchvulkan::complex_scalar_parts(iter.tensor(arg).item(), at::empty({}, iter.output().options().dtype(real)));
    }
    torchvulkan::ComplexParts p = torchvulkan::complex_parts(iter.tensor(arg));
    return {p.re.to(real), p.im.to(real)};
}

bool has_complex(BinaryOp op)
{
    return op == BinaryOp::ADD || op == BinaryOp::MUL || op == BinaryOp::DIV || op == BinaryOp::POW || op == BinaryOp::LOGADDEXP || op == BinaryOp::LERP ||
        op == BinaryOp::TANH_BACKWARD || op == BinaryOp::SIGMOID_BACKWARD;
}

void complex_binary(at::TensorIteratorBase& iter, BinaryOp op, const std::optional<at::Scalar>& scalar, const at::Scalar& p0)
{
    if (iter.numel() == 0) return;
    at::ScalarType dtype = iter.common_dtype();
    if (op == BinaryOp::LERP) {
        at::Tensor start = iter.tensor(1).to(dtype);
        at::Tensor end = iter.tensor(2).to(dtype);
        at::Tensor diff = at::sub(end, start);
        c10::complex<double> w = p0.toComplexDouble();
        iter_output(iter).copy_(std::abs(w) < 0.5 ? at::add(start, diff, p0) : at::sub(end, diff, c10::complex<double>(1.0) - w));
        return;
    }

    // grad * conj(derivative), as the CPU
    if (op == BinaryOp::TANH_BACKWARD || op == BinaryOp::SIGMOID_BACKWARD) {
        const at::Tensor& y = iter.tensor(2);
        at::Tensor derivative = op == BinaryOp::TANH_BACKWARD ? at::rsub(at::mul(y, y), 1) : at::mul(at::rsub(y, 1), y);
        iter_output(iter).copy_(at::mul(iter.tensor(1), derivative.conj().resolve_conj()));
        return;
    }

    at::ScalarType real = c10::toRealValueType(dtype == at::kComplexHalf ? at::kComplexFloat : dtype);
    torchvulkan::ComplexParts a = complex_operand(iter, 1, real);
    torchvulkan::ComplexParts b = scalar.has_value() ? torchvulkan::complex_scalar_parts(*scalar, a.re) : complex_operand(iter, 2, real);
    torchvulkan::ComplexParts r;
    switch (op) {
        case BinaryOp::ADD:
            if (p0.toComplexDouble() != c10::complex<double>(1.0)) b = torchvulkan::complex_mul(b, torchvulkan::complex_scalar_parts(p0, a.re));
            r = {at::add(a.re, b.re), at::add(a.im, b.im)};
            break;
        case BinaryOp::MUL: r = torchvulkan::complex_mul(a, b); break;
        case BinaryOp::DIV: r = torchvulkan::complex_div(a, b); break;
        case BinaryOp::POW: {
            std::optional<at::Scalar> exponent = scalar;
            if (!exponent.has_value() && iter.is_cpu_scalar(2)) exponent = iter.tensor(2).item();
            std::optional<torchvulkan::ComplexParts> shortcut = exponent.has_value() ? complex_pow_scalar(a, *exponent) : std::nullopt;
            r = shortcut.has_value() ? *shortcut : complex_pow(a, b);
            break;
        }
        default: r = torchvulkan::complex_logaddexp(a, b); break;
    }
    iter_output(iter).copy_(torchvulkan::complex_from(r, dtype));
}

bool has_complex(TernaryOp op) { return op != TernaryOp::CLAMP; }

void complex_ternary(at::TensorIteratorBase& iter, TernaryOp op, const at::Scalar& value)
{
    if (iter.numel() == 0) return;
    const at::Tensor& a = iter.tensor(1);
    const at::Tensor& b = iter.tensor(2);
    const at::Tensor& c = iter.tensor(3);
    at::Tensor r;
    if (op == TernaryOp::ADDCMUL) r = at::add(a, at::mul(b, c), value);
    else if (op == TernaryOp::ADDCDIV) r = at::add(a, at::div(b, c), value);
    else {
        at::Tensor diff = at::sub(b, a);
        r = at::where(at::lt(at::abs(c), 0.5), at::add(a, at::mul(c, diff)), at::sub(b, at::mul(diff, at::rsub(c, 1))));
    }
    iter_output(iter).copy_(r);
}

template <typename Stub, typename... Args>
void binary_kernel(at::TensorIteratorBase& iter, BinaryOp op, Dtypes dtypes, const std::optional<at::Scalar>& scalar, const BinaryParams& params, Stub& stub,
    const Args&... args)
{
    if (at::isComplexType(iter.common_dtype()) && has_complex(op)) return complex_binary(iter, op, scalar, params.p0);
    auto dispatch = [&](at::TensorIteratorBase& sub) { dispatch_binary_shader(sub, op, scalar, params); };
    run_elementwise(iter, torchvulkan::Kernel::BINARY, dtypes, ScalarOperands::ANY, dispatch, stub, args...);
}

template <typename Stub, typename... Args>
void ternary_kernel(at::TensorIteratorBase& iter, TernaryOp op, Dtypes dtypes, const at::Scalar& value, Stub& stub, const Args&... args)
{
    if (at::isComplexType(iter.common_dtype()) && has_complex(op)) return complex_ternary(iter, op, value);
    auto dispatch = [&](at::TensorIteratorBase& sub) { dispatch_ternary_shader(sub, op, value); };
    run_elementwise(iter, torchvulkan::Kernel::TERNARY, dtypes, ScalarOperands::ANY, dispatch, stub, args...);
}

void add_kernel(at::TensorIteratorBase& iter, const at::Scalar& alpha)
{
    binary_kernel(iter, BinaryOp::ADD, Dtypes::ALL, std::nullopt, {alpha}, at::native::add_stub, alpha);
}

void mul_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::MUL, Dtypes::ALL, std::nullopt, {}, at::native::mul_stub); }

void div_true_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::DIV, Dtypes::FLOATING, std::nullopt, {}, at::native::div_true_stub); }

void div_trunc_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::DIV_TRUNC, Dtypes::NO_BOOL, std::nullopt, {}, at::native::div_trunc_stub); }

void div_floor_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::DIV_FLOOR, Dtypes::NO_BOOL, std::nullopt, {}, at::native::div_floor_stub); }

void maximum_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::MAXIMUM, Dtypes::ALL, std::nullopt, {}, at::native::maximum_stub); }

void minimum_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::MINIMUM, Dtypes::ALL, std::nullopt, {}, at::native::minimum_stub); }

void fmax_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::FMAX, Dtypes::ALL, std::nullopt, {}, at::native::fmax_stub); }

void fmin_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::FMIN, Dtypes::ALL, std::nullopt, {}, at::native::fmin_stub); }

void pow_tensor_tensor_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::POW, Dtypes::NO_BOOL, std::nullopt, {}, at::native::pow_tensor_tensor_stub);
}

void pow_tensor_scalar_kernel(at::TensorIteratorBase& iter, const at::Scalar& exponent)
{
    binary_kernel(iter, BinaryOp::POW, Dtypes::NO_BOOL, exponent, {}, at::native::pow_tensor_scalar_stub, exponent);
}

void atan2_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::ATAN2, Dtypes::FLOATING, std::nullopt, {}, at::native::atan2_stub); }

void fmod_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::FMOD, Dtypes::NO_BOOL, std::nullopt, {}, at::native::fmod_stub); }

void remainder_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::REMAINDER, Dtypes::NO_BOOL, std::nullopt, {}, at::native::remainder_stub); }

void hypot_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::HYPOT, Dtypes::FLOATING, std::nullopt, {}, at::native::hypot_stub); }

void xlogy_kernel(at::TensorIteratorBase& iter) { binary_kernel(iter, BinaryOp::XLOGY, Dtypes::FLOATING, std::nullopt, {}, at::native::xlogy_stub); }

void logaddexp_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::LOGADDEXP, Dtypes::FLOATING, std::nullopt, {}, at::native::logaddexp_stub);
}

void logaddexp2_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::LOGADDEXP2, Dtypes::FLOATING, std::nullopt, {}, at::native::logaddexp2_stub);
}

void threshold_kernel(at::TensorIteratorBase& iter, const at::Scalar& threshold, const at::Scalar& value)
{
    binary_kernel(iter, BinaryOp::THRESHOLD, Dtypes::NO_BOOL, std::nullopt, {threshold, value}, at::native::threshold_stub, threshold, value);
}

void gelu_backward_kernel(at::TensorIteratorBase& iter, at::native::GeluType approximate)
{
    BinaryOp op = approximate == at::native::GeluType::Tanh ? BinaryOp::GELU_TANH_BACKWARD : BinaryOp::GELU_BACKWARD;
    binary_kernel(iter, op, Dtypes::FLOATING, std::nullopt, {}, at::native::GeluBackwardKernel, approximate);
}

void tanh_backward_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::TANH_BACKWARD, Dtypes::FLOATING, std::nullopt, {}, at::native::tanh_backward_stub);
}

void sigmoid_backward_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::SIGMOID_BACKWARD, Dtypes::FLOATING, std::nullopt, {}, at::native::sigmoid_backward_stub);
}

void silu_backward_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::SILU_BACKWARD, Dtypes::FLOATING, std::nullopt, {}, at::native::silu_backward_stub);
}

void leaky_relu_kernel(at::TensorIteratorBase& iter, const at::Scalar& slope)
{
    binary_kernel(iter, BinaryOp::LEAKY_RELU, Dtypes::FLOATING, at::Scalar(0), {slope}, at::native::leaky_relu_stub, slope);
}

void leaky_relu_backward_kernel(at::TensorIteratorBase& iter, const at::Scalar& slope)
{
    binary_kernel(iter, BinaryOp::LEAKY_RELU_BACKWARD, Dtypes::FLOATING, std::nullopt, {slope}, at::native::leaky_relu_backward_stub, slope);
}

void hardtanh_backward_kernel(at::TensorIterator& iter, const at::Scalar& min, const at::Scalar& max)
{
    binary_kernel(iter, BinaryOp::HARDTANH_BACKWARD, Dtypes::FLOATING, std::nullopt, {min, max}, at::native::hardtanh_backward_stub, min, max);
}

void hardsigmoid_backward_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::HARDSIGMOID_BACKWARD, Dtypes::FLOATING, std::nullopt, {}, at::native::hardsigmoid_backward_stub);
}

void hardswish_backward_kernel(at::TensorIterator& iter)
{
    binary_kernel(iter, BinaryOp::HARDSWISH_BACKWARD, Dtypes::FLOATING, std::nullopt, {}, at::native::hardswish_backward_stub);
}

void clamp_scalar_kernel(at::TensorIteratorBase& iter, const at::Scalar& min, const at::Scalar& max)
{
    binary_kernel(iter, BinaryOp::CLAMP, Dtypes::NO_BOOL, at::Scalar(0), {min, max}, at::native::clamp_scalar_stub, min, max);
}

void clamp_min_scalar_kernel(at::TensorIteratorBase& iter, at::Scalar min)
{
    binary_kernel(iter, BinaryOp::MAXIMUM, Dtypes::NO_BOOL, min, {}, at::native::clamp_min_scalar_stub, min);
}

void clamp_max_scalar_kernel(at::TensorIteratorBase& iter, at::Scalar max)
{
    binary_kernel(iter, BinaryOp::MINIMUM, Dtypes::NO_BOOL, max, {}, at::native::clamp_max_scalar_stub, max);
}

void add_clamp_kernel(at::TensorIterator& iter, const at::Scalar& alpha, const at::Scalar& min, const at::Scalar& max)
{
    binary_kernel(iter, BinaryOp::ADD_CLAMP, Dtypes::NO_BOOL, std::nullopt, {alpha, min, max}, at::native::add_clamp_stub, alpha, min, max);
}

void lerp_scalar_kernel(at::TensorIteratorBase& iter, const at::Scalar& weight)
{
    binary_kernel(iter, BinaryOp::LERP, Dtypes::FLOATING, std::nullopt, {weight}, at::native::lerp_kernel_scalar_weight, weight);
}

void round_decimals_kernel(at::TensorIteratorBase& iter, int64_t decimals)
{
    BinaryParams params{std::pow(10.0, static_cast<double>(std::abs(decimals))), decimals < 0 ? 1 : 0};
    binary_kernel(iter, BinaryOp::ROUND_DECIMALS, Dtypes::FLOATING, at::Scalar(0), params, at::native::round_decimals_stub, decimals);
}

void round_kernel(at::TensorIteratorBase& iter)
{
    binary_kernel(iter, BinaryOp::ROUND_DECIMALS, Dtypes::FLOATING, at::Scalar(0), {1, 0}, at::native::round_stub);
}

void lerp_tensor_kernel(at::TensorIteratorBase& iter) { ternary_kernel(iter, TernaryOp::LERP, Dtypes::FLOATING, 0, at::native::lerp_kernel_tensor_weight); }

void addcmul_kernel(at::TensorIteratorBase& iter, const at::Scalar& value)
{
    ternary_kernel(iter, TernaryOp::ADDCMUL, Dtypes::NO_BOOL, value, at::native::addcmul_stub, value);
}

void addcdiv_kernel(at::TensorIteratorBase& iter, const at::Scalar& value)
{
    ternary_kernel(iter, TernaryOp::ADDCDIV, Dtypes::NO_BOOL, value, at::native::addcdiv_stub, value);
}

void clamp_tensor_kernel(at::TensorIteratorBase& iter) { ternary_kernel(iter, TernaryOp::CLAMP, Dtypes::NO_BOOL, 0, at::native::clamp_stub); }

at::ScalarType bits_dtype(at::ScalarType dtype)
{
    switch (c10::elementSize(dtype)) {
        case 1: return at::kChar;
        case 2: return at::kShort;
        case 4: return at::kInt;
        default: return at::kLong;
    }
}

// sign bits read through an integer view, so -0.0 and negative NaNs count as negative
at::Tensor sign_bits(const at::Tensor& self)
{
    if (!at::isFloatingType(self.scalar_type())) return at::lt(self, 0);
    return at::lt(self.contiguous().view(bits_dtype(self.scalar_type())), 0);
}

void signbit_kernel(at::TensorIteratorBase& iter) { iter_output(iter).copy_(sign_bits(iter.tensor(1))); }

void copysign_kernel(at::TensorIteratorBase& iter)
{
    at::Tensor magnitude = at::abs(iter.tensor(1).to(iter.output().device(), iter.common_dtype()));
    at::Tensor negative = sign_bits(iter.tensor(2).to(iter.output().device(), iter.common_dtype()));
    iter_output(iter).copy_(at::where(negative, at::neg(magnitude), magnitude));
}

// from zero, the first step is the smallest subnormal with b's sign
void nextafter_kernel(at::TensorIteratorBase& iter)
{
    at::ScalarType dtype = iter.common_dtype();
    TORCH_CHECK_NOT_IMPLEMENTED(at::isFloatingType(dtype), "\"nextafter_cpu\" not implemented for '", dtype, "'");
    at::IntArrayRef shape = iter.output().sizes();
    at::Tensor a = iter.tensor(1).to(iter.output().device(), dtype).expand(shape).contiguous();
    at::Tensor b = iter.tensor(2).to(iter.output().device(), dtype).expand(shape).contiguous();
    at::ScalarType bits = bits_dtype(dtype);

    at::Tensor a_bits = a.view(bits);
    at::Tensor toward_zero = at::ne(at::lt(a, b), at::gt(a, 0));
    at::Tensor stepped = at::where(toward_zero, at::sub(a_bits, 1), at::add(a_bits, 1)).view(dtype);
    int64_t sign_bit = std::numeric_limits<int64_t>::min() >> (64 - 8 * c10::elementSize(dtype));
    at::Tensor smallest = at::where(sign_bits(b), at::full_like(a_bits, sign_bit | 1), at::full_like(a_bits, 1)).view(dtype);

    at::Tensor r = at::where(at::eq(a, 0), smallest, stepped);
    r = at::where(at::eq(a, b), b, r);
    iter_output(iter).copy_(at::where(at::logical_or(at::isnan(a), at::isnan(b)), at::add(a, b), r));
}

// works on the bit pattern alone: Metal flushes subnormals to zero in float arithmetic and comparisons
void frexp_kernel(at::TensorIteratorBase& iter)
{
    const at::Tensor& self = iter.tensor(2);
    at::ScalarType dtype = self.scalar_type();

    int64_t mantissa_bits = 0, exponent_mask = 0, bias = 0;
    switch (dtype) {
        case at::kHalf: mantissa_bits = 10; exponent_mask = 0x1f; bias = 15; break;
        case at::kBFloat16: mantissa_bits = 7; exponent_mask = 0xff; bias = 127; break;
        case at::kFloat: mantissa_bits = 23; exponent_mask = 0xff; bias = 127; break;
        default: mantissa_bits = 52; exponent_mask = 0x7ff; bias = 1023; break;
    }
    int64_t mantissa_mask = (int64_t(1) << mantissa_bits) - 1;
    int64_t half_exponent = (bias - 1) << mantissa_bits;

    at::Tensor bits = self.contiguous().view(bits_dtype(dtype)).to(at::kLong);
    at::Tensor field = at::bitwise_and(at::bitwise_right_shift(bits, mantissa_bits), exponent_mask);
    at::Tensor fraction = at::bitwise_and(bits, mantissa_mask);
    at::Tensor sign = at::bitwise_and(bits, ~(exponent_mask << mantissa_bits | mantissa_mask));

    // a subnormal's leading bit, from the exponent of float(fraction); rounding up can overshoot by one
    at::Tensor lead = at::sub(at::bitwise_and(at::bitwise_right_shift(fraction.to(at::kFloat).view(at::kInt).to(at::kLong), 23), 0xff), 127);
    lead = at::where(at::gt(at::bitwise_left_shift(at::ones_like(lead), lead), fraction), at::sub(lead, 1), lead);

    at::Tensor normal_exponent = at::sub(field, bias - 1);
    at::Tensor normal_bits = at::bitwise_or(at::bitwise_or(sign, half_exponent), fraction);
    at::Tensor subnormal_exponent = at::add(lead, 2 - bias - mantissa_bits);
    at::Tensor subnormal_fraction = at::bitwise_and(at::bitwise_left_shift(fraction, at::rsub(lead, mantissa_bits)), mantissa_mask);
    at::Tensor subnormal_bits = at::bitwise_or(at::bitwise_or(sign, half_exponent), subnormal_fraction);

    at::Tensor is_subnormal = at::logical_and(at::eq(field, 0), at::ne(fraction, 0));
    at::Tensor is_special = at::logical_or(at::logical_and(at::eq(field, 0), at::eq(fraction, 0)), at::eq(field, exponent_mask));

    at::Tensor m_bits = at::where(is_subnormal, subnormal_bits, normal_bits);
    m_bits = at::where(is_special, bits, m_bits);
    at::Tensor e = at::where(is_subnormal, subnormal_exponent, normal_exponent);
    e = at::where(is_special, at::zeros_like(e), e);

    iter_output(iter, 0).copy_(m_bits.to(bits_dtype(dtype)).view(dtype).view(self.sizes()));
    iter_output(iter, 1).copy_(e.to(at::kInt).view(self.sizes()));
}

void ldexp_kernel(at::TensorIteratorBase& iter)
{
    const at::Tensor& self = iter.tensor(1);
    bool wide = self.scalar_type() == at::kDouble;
    int64_t limit = wide ? 2200 : 300;
    at::Tensor x = self.to(wide ? at::kDouble : at::kFloat);
    at::Tensor e = at::clamp(iter.tensor(2).to(at::kLong), -limit, limit);
    at::Tensor first = at::div(e, 3, "trunc");
    at::Tensor second = at::div(at::sub(e, first), 2, "trunc");
    at::Tensor third = at::sub(at::sub(e, first), second);
    at::Tensor two = at::scalar_tensor(2.0, x.options());
    at::Tensor result = at::mul(at::mul(at::mul(x, at::pow(two, first)), at::pow(two, second)), at::pow(two, third));
    iter_output(iter).copy_(result);
}

// torch's foreach ops with a scalar tensor run its slow kernels here, so make the checks its accelerator kernels make
// (mul and div also take a CPU scalar tensor)
void check_foreach_scalar_tensor(at::TensorList tensors, const at::Tensor& scalar, bool cpu_ok)
{
    TORCH_CHECK(scalar.dim() == 0 && scalar.numel() == 1, "scalar tensor expected to be 0 dim but it has ", scalar.dim(), " dimensions and ",
        scalar.numel(), " elements.");
    bool one_device = std::all_of(tensors.begin(), tensors.end(), [&](const at::Tensor& t) { return t.device() == tensors[0].device(); });
    if (!tensors.empty() && one_device && tensors[0].is_privateuseone() && !(cpu_ok && scalar.is_cpu())) {
        TORCH_CHECK(scalar.device() == tensors[0].device(), "scalar tensor expected to be on ", tensors[0].device(), " but is on ", scalar.device());
    }
}

std::vector<at::Tensor> foreach_add_tensor_vulkan(at::TensorList tensors, const at::Tensor& scalar, const at::Scalar& alpha)
{
    check_foreach_scalar_tensor(tensors, scalar, /*cpu_ok=*/false);
    return at::native::foreach_tensor_add_tensor_kernel_slow(tensors, scalar, alpha);
}

void foreach_add_tensor_vulkan_(at::TensorList tensors, const at::Tensor& scalar, const at::Scalar& alpha)
{
    check_foreach_scalar_tensor(tensors, scalar, /*cpu_ok=*/false);
    at::native::foreach_tensor_add_tensor_kernel_slow_(tensors, scalar, alpha);
}

std::vector<at::Tensor> foreach_mul_tensor_vulkan(at::TensorList tensors, const at::Tensor& scalar)
{
    check_foreach_scalar_tensor(tensors, scalar, /*cpu_ok=*/true);
    return at::native::foreach_tensor_mul_tensor_kernel_slow(tensors, scalar);
}

void foreach_mul_tensor_vulkan_(at::TensorList tensors, const at::Tensor& scalar)
{
    check_foreach_scalar_tensor(tensors, scalar, /*cpu_ok=*/true);
    at::native::foreach_tensor_mul_tensor_kernel_slow_(tensors, scalar);
}

// torch generates add per backend (a ufunc), so this structured class is ours
struct AddOut : at::meta::structured_add_Tensor {
    void impl(const at::Tensor&, const at::Tensor&, const at::Scalar& alpha, const at::Tensor&) { ::add_kernel(*this, alpha); }
};

// torch's is per backend
struct GeluBackwardOut : at::meta::structured_gelu_backward {
    void impl(const at::Tensor&, const at::Tensor&, std::string_view approximate, const at::Tensor&)
    {
        ::gelu_backward_kernel(*this, at::native::get_gelutype_enum(approximate));
    }
};

// torch's redispatches with the base as a scalar tensor on the exponent's device; a CPU scalar saves filling one
struct PowScalarOut : at::meta::structured_pow_Scalar {
    void impl(const at::Scalar& base, const at::Tensor& exponent, const at::Tensor& out)
    {
        if (base.equal(1.0)) const_cast<at::Tensor&>(out).fill_(1);
        else at::pow_out(const_cast<at::Tensor&>(out), at::native::wrapped_scalar_tensor(base), exponent);
    }
};

using AddOp = Structured<AddOut>;
using SubOp = Structured<at::native::structured_sub_out>;
using MulOp = Structured<at::native::structured_mul_out>;
using DivOp = Structured<at::native::structured_div_out>;
using DivModeOp = Structured<at::native::structured_div_out_mode>;
using MaximumOp = Structured<at::native::structured_maximum_out>;
using MinimumOp = Structured<at::native::structured_minimum_out>;
using FmaxOp = Structured<at::native::structured_fmax_out>;
using FminOp = Structured<at::native::structured_fmin_out>;
using PowOp = Structured<at::native::structured_pow_Tensor_Tensor_out>;
using PowTensorScalarOp = Structured<at::native::structured_pow_Tensor_Scalar_out>;
using PowScalarOp = Structured<PowScalarOut>;
using Atan2Op = Structured<at::native::structured_atan2_out>;
using FmodOp = Structured<at::native::structured_fmod_out>;
using RemainderOp = Structured<at::native::structured_remainder_out>;
using HypotOp = Structured<at::native::structured_hypot_out>;
using XlogyOp = Structured<at::native::structured_xlogy_out>;
using LogaddexpOp = Structured<at::native::structured_logaddexp_out>;
using Logaddexp2Op = Structured<at::native::structured_logaddexp2_out>;
using ThresholdBackwardOp = Structured<at::native::structured_threshold_backward_out>;
using GeluBackwardOp = Structured<GeluBackwardOut>;
using TanhBackwardOp = Structured<at::native::structured_tanh_backward_out>;
using SigmoidBackwardOp = Structured<at::native::structured_sigmoid_backward_out>;
using SiluBackwardOp = Structured<at::native::structured_silu_backward_out>;
using LeakyReluOp = Structured<at::native::structured_leaky_relu_out>;
using LeakyReluBackwardOp = Structured<at::native::structured_leaky_relu_backward_out>;
using HardsigmoidBackwardOp = Structured<at::native::structured_hardsigmoid_backward_out>;
using ClampOp = Structured<at::native::structured_clamp_out>;
using ClampTensorOp = Structured<at::native::structured_clamp_Tensor_out>;
using ClampMinOp = Structured<at::native::structured_clamp_min_out>;
using ClampMinTensorOp = Structured<at::native::structured_clamp_min_Tensor_out>;
using ClampMaxOp = Structured<at::native::structured_clamp_max_out>;
using ClampMaxTensorOp = Structured<at::native::structured_clamp_max_Tensor_out>;
using AddcmulOp = Structured<at::native::structured_addcmul_out>;
using AddcdivOp = Structured<at::native::structured_addcdiv_out>;
using LerpScalarOp = Structured<at::native::structured_lerp_Scalar>;
using LerpTensorOp = Structured<at::native::structured_lerp_Tensor>;
using SignbitOp = Structured<at::native::structured_signbit_out>;
using CopysignOp = Structured<at::native::structured_copysign_out>;
using NextafterOp = Structured<at::native::structured_nextafter_out>;
using RoundDecimalsOp = Structured<at::native::structured_round_decimals_out>;

} // namespace

namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(add_stub, &::add_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(add_clamp_stub, &::add_clamp_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(mul_stub, &::mul_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(div_true_stub, &::div_true_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(div_trunc_stub, &::div_trunc_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(div_floor_stub, &::div_floor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(maximum_stub, &::maximum_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(minimum_stub, &::minimum_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(fmax_stub, &::fmax_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(fmin_stub, &::fmin_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(pow_tensor_tensor_stub, &::pow_tensor_tensor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(pow_tensor_scalar_stub, &::pow_tensor_scalar_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(atan2_stub, &::atan2_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(fmod_stub, &::fmod_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(remainder_stub, &::remainder_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hypot_stub, &::hypot_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(xlogy_stub, &::xlogy_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(logaddexp_stub, &::logaddexp_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(logaddexp2_stub, &::logaddexp2_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(threshold_stub, &::threshold_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(GeluBackwardKernel, &::gelu_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(tanh_backward_stub, &::tanh_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sigmoid_backward_stub, &::sigmoid_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(silu_backward_stub, &::silu_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(leaky_relu_stub, &::leaky_relu_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(leaky_relu_backward_stub, &::leaky_relu_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hardtanh_backward_stub, &::hardtanh_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hardsigmoid_backward_stub, &::hardsigmoid_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hardswish_backward_stub, &::hardswish_backward_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(clamp_scalar_stub, &::clamp_scalar_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(clamp_min_scalar_stub, &::clamp_min_scalar_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(clamp_max_scalar_stub, &::clamp_max_scalar_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(clamp_stub, &::clamp_tensor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(lerp_kernel_scalar_weight, &::lerp_scalar_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(lerp_kernel_tensor_weight, &::lerp_tensor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(addcmul_stub, &::addcmul_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(addcdiv_stub, &::addcdiv_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(round_decimals_stub, &::round_decimals_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(round_stub, &::round_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(signbit_stub, &::signbit_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(copysign_stub, &::copysign_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(nextafter_stub, &::nextafter_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(frexp_stub, &::frexp_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(ldexp_stub, &::ldexp_kernel)
} // namespace at::native

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_foreach_add.Tensor", &foreach_add_tensor_vulkan);
    m.impl("_foreach_add_.Tensor", &foreach_add_tensor_vulkan_);
    m.impl("_foreach_mul.Tensor", &foreach_mul_tensor_vulkan);
    m.impl("_foreach_mul_.Tensor", &foreach_mul_tensor_vulkan_);
    m.impl("add.Tensor", &AddOp::functional);
    m.impl("add.out", &AddOp::out);
    m.impl("add_.Tensor", &AddOp::inplace);
    m.impl("sub.Tensor", &SubOp::functional);
    m.impl("sub.out", &SubOp::out);
    m.impl("sub_.Tensor", &SubOp::inplace);
    m.impl("rsub.Tensor", static_cast<at::Tensor (*)(const at::Tensor&, const at::Tensor&, const at::Scalar&)>(&at::native::rsub));
    m.impl("mul.Tensor", &MulOp::functional);
    m.impl("mul.out", &MulOp::out);
    m.impl("mul_.Tensor", &MulOp::inplace);
    m.impl("div.Tensor", &DivOp::functional);
    m.impl("div.out", &DivOp::out);
    m.impl("div_.Tensor", &DivOp::inplace);
    m.impl("div.Tensor_mode", &DivModeOp::functional);
    m.impl("div.out_mode", &DivModeOp::out);
    m.impl("div_.Tensor_mode", &DivModeOp::inplace);
    m.impl("floor_divide", static_cast<at::Tensor (*)(const at::Tensor&, const at::Tensor&)>(&at::native::floor_divide));
    m.impl("floor_divide.out", &at::native::floor_divide_out);
    m.impl("floor_divide_.Tensor", static_cast<at::Tensor& (*)(at::Tensor&, const at::Tensor&)>(&at::native::floor_divide_));
    m.impl("maximum", &MaximumOp::functional);
    m.impl("maximum.out", &MaximumOp::out);
    m.impl("minimum", &MinimumOp::functional);
    m.impl("minimum.out", &MinimumOp::out);
    m.impl("fmax", &FmaxOp::functional);
    m.impl("fmax.out", &FmaxOp::out);
    m.impl("fmin", &FminOp::functional);
    m.impl("fmin.out", &FminOp::out);
    m.impl("pow.Tensor_Tensor", &PowOp::functional);
    m.impl("pow.Tensor_Tensor_out", &PowOp::out);
    m.impl("pow_.Tensor", &PowOp::inplace);
    m.impl("pow.Tensor_Scalar", &PowTensorScalarOp::functional);
    m.impl("pow.Tensor_Scalar_out", &PowTensorScalarOp::out);
    m.impl("pow_.Scalar", &PowTensorScalarOp::inplace);
    m.impl("pow.Scalar", &PowScalarOp::functional);
    m.impl("pow.Scalar_out", &PowScalarOp::out);
    m.impl("atan2", &Atan2Op::functional);
    m.impl("atan2.out", &Atan2Op::out);
    m.impl("atan2_", &Atan2Op::inplace);
    m.impl("fmod.Tensor", &FmodOp::functional);
    m.impl("fmod.Tensor_out", &FmodOp::out);
    m.impl("fmod_.Tensor", &FmodOp::inplace);
    m.impl("remainder.Tensor", &RemainderOp::functional);
    m.impl("remainder.Tensor_out", &RemainderOp::out);
    m.impl("remainder_.Tensor", &RemainderOp::inplace);
    m.impl("remainder.Scalar_Tensor", static_cast<at::Tensor (*)(const at::Scalar&, const at::Tensor&)>(&at::native::remainder));
    m.impl("hypot", &HypotOp::functional);
    m.impl("hypot.out", &HypotOp::out);
    m.impl("hypot_", &HypotOp::inplace);
    m.impl("xlogy.Tensor", &XlogyOp::functional);
    m.impl("xlogy.OutTensor", &XlogyOp::out);
    m.impl("xlogy_.Tensor", &XlogyOp::inplace);
    m.impl("logaddexp", &LogaddexpOp::functional);
    m.impl("logaddexp.out", &LogaddexpOp::out);
    m.impl("logaddexp2", &Logaddexp2Op::functional);
    m.impl("logaddexp2.out", &Logaddexp2Op::out);
    m.impl("threshold_backward", &ThresholdBackwardOp::functional);
    m.impl("threshold_backward.grad_input", &ThresholdBackwardOp::out);
    m.impl("gelu_backward", &GeluBackwardOp::functional);
    m.impl("gelu_backward.grad_input", &GeluBackwardOp::out);
    m.impl("tanh_backward", &TanhBackwardOp::functional);
    m.impl("tanh_backward.grad_input", &TanhBackwardOp::out);
    m.impl("sigmoid_backward", &SigmoidBackwardOp::functional);
    m.impl("sigmoid_backward.grad_input", &SigmoidBackwardOp::out);
    m.impl("silu_backward", &SiluBackwardOp::functional);
    m.impl("silu_backward.grad_input", &SiluBackwardOp::out);
    m.impl("leaky_relu", &LeakyReluOp::functional);
    m.impl("leaky_relu.out", &LeakyReluOp::out);
    m.impl("leaky_relu_", &LeakyReluOp::inplace);
    m.impl("leaky_relu_backward", &LeakyReluBackwardOp::functional);
    m.impl("leaky_relu_backward.grad_input", &LeakyReluBackwardOp::out);
    m.impl("hardtanh_backward", &at::native::hardtanh_backward);
    m.impl("hardtanh_backward.grad_input", &at::native::hardtanh_backward_out);
    m.impl("hardsigmoid_backward", &HardsigmoidBackwardOp::functional);
    m.impl("hardsigmoid_backward.grad_input", &HardsigmoidBackwardOp::out);
    m.impl("hardswish_backward", &at::native::hardswish_backward);
    m.impl("_add_relu.Tensor", static_cast<at::Tensor (*)(const at::Tensor&, const at::Tensor&, const at::Scalar&)>(&at::native::add_relu));
    m.impl("_add_relu.Scalar", static_cast<at::Tensor (*)(const at::Tensor&, const at::Scalar&, const at::Scalar&)>(&at::native::add_relu));
    m.impl("_add_relu.out", &at::native::add_relu_out);
    m.impl("_add_relu_.Tensor", static_cast<at::Tensor& (*)(at::Tensor&, const at::Tensor&, const at::Scalar&)>(&at::native::add_relu_));
    m.impl("_add_relu_.Scalar", static_cast<at::Tensor& (*)(at::Tensor&, const at::Scalar&, const at::Scalar&)>(&at::native::add_relu_));
    m.impl("clamp", &ClampOp::functional);
    m.impl("clamp.out", &ClampOp::out);
    m.impl("clamp_", &ClampOp::inplace);
    m.impl("clamp.Tensor", &ClampTensorOp::functional);
    m.impl("clamp.Tensor_out", &ClampTensorOp::out);
    m.impl("clamp_.Tensor", &ClampTensorOp::inplace);
    m.impl("clamp_min", &ClampMinOp::functional);
    m.impl("clamp_min.out", &ClampMinOp::out);
    m.impl("clamp_min_", &ClampMinOp::inplace);
    m.impl("clamp_min.Tensor", &ClampMinTensorOp::functional);
    m.impl("clamp_min.Tensor_out", &ClampMinTensorOp::out);
    m.impl("clamp_min_.Tensor", &ClampMinTensorOp::inplace);
    m.impl("clamp_max", &ClampMaxOp::functional);
    m.impl("clamp_max.out", &ClampMaxOp::out);
    m.impl("clamp_max_", &ClampMaxOp::inplace);
    m.impl("clamp_max.Tensor", &ClampMaxTensorOp::functional);
    m.impl("clamp_max.Tensor_out", &ClampMaxTensorOp::out);
    m.impl("clamp_max_.Tensor", &ClampMaxTensorOp::inplace);
    m.impl("addcmul", &AddcmulOp::functional);
    m.impl("addcmul.out", &AddcmulOp::out);
    m.impl("addcmul_", &AddcmulOp::inplace);
    m.impl("addcdiv", &AddcdivOp::functional);
    m.impl("addcdiv.out", &AddcdivOp::out);
    m.impl("addcdiv_", &AddcdivOp::inplace);
    m.impl("lerp.Scalar", &LerpScalarOp::functional);
    m.impl("lerp.Scalar_out", &LerpScalarOp::out);
    m.impl("lerp_.Scalar", &LerpScalarOp::inplace);
    m.impl("lerp.Tensor", &LerpTensorOp::functional);
    m.impl("lerp.Tensor_out", &LerpTensorOp::out);
    m.impl("lerp_.Tensor", &LerpTensorOp::inplace);
    m.impl("signbit", &SignbitOp::functional);
    m.impl("signbit.out", &SignbitOp::out);
    m.impl("copysign.Tensor", &CopysignOp::functional);
    m.impl("copysign.out", &CopysignOp::out);
    m.impl("copysign_.Tensor", &CopysignOp::inplace);
    m.impl("nextafter", &NextafterOp::functional);
    m.impl("nextafter.out", &NextafterOp::out);
    m.impl("nextafter_", &NextafterOp::inplace);
    m.impl("round.decimals", &RoundDecimalsOp::functional);
    m.impl("round.decimals_out", &RoundDecimalsOp::out);
    m.impl("round_.decimals", &RoundDecimalsOp::inplace);
    m.impl("frexp.Tensor_out", &at::native::frexp_out);
}
