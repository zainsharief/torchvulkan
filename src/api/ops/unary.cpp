#include <torch/extension.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/Activation.h>
#include <ATen/native/Gelu.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/ops/abs_native.h>
#include <ATen/ops/acos_native.h>
#include <ATen/ops/acosh_native.h>
#include <ATen/ops/asin_native.h>
#include <ATen/ops/asinh_native.h>
#include <ATen/ops/atan_native.h>
#include <ATen/ops/atanh_native.h>
#include <ATen/ops/ceil_native.h>
#include <ATen/ops/cos_native.h>
#include <ATen/ops/cosh_native.h>
#include <ATen/ops/digamma_native.h>
#include <ATen/ops/erf_native.h>
#include <ATen/ops/erfc_native.h>
#include <ATen/ops/erfinv_native.h>
#include <ATen/ops/exp2_native.h>
#include <ATen/ops/exp_native.h>
#include <ATen/ops/expm1_native.h>
#include <ATen/ops/floor_native.h>
#include <ATen/ops/frac_native.h>
#include <ATen/ops/gelu_native.h>
#include <ATen/ops/hardsigmoid_native.h>
#include <ATen/ops/hardswish_native.h>
#include <ATen/ops/i0_native.h>
#include <ATen/ops/lgamma_native.h>
#include <ATen/ops/log10_native.h>
#include <ATen/ops/log1p_native.h>
#include <ATen/ops/log2_native.h>
#include <ATen/ops/log_native.h>
#include <ATen/ops/mish_native.h>
#include <ATen/ops/neg_native.h>
#include <ATen/ops/reciprocal_native.h>
#include <ATen/ops/relu_native.h>
#include <ATen/ops/round_native.h>
#include <ATen/ops/rsqrt_native.h>
#include <ATen/ops/sgn_native.h>
#include <ATen/ops/sigmoid_native.h>
#include <ATen/ops/sign_native.h>
#include <ATen/ops/silu_native.h>
#include <ATen/ops/sin_native.h>
#include <ATen/ops/sinc_native.h>
#include <ATen/ops/sinh_native.h>
#include <ATen/ops/special_entr_native.h>
#include <ATen/ops/special_erfcx_native.h>
#include <ATen/ops/special_i0e_native.h>
#include <ATen/ops/special_i1_native.h>
#include <ATen/ops/special_i1e_native.h>
#include <ATen/ops/special_log_ndtr_native.h>
#include <ATen/ops/sqrt_native.h>
#include <ATen/ops/tan_native.h>
#include <ATen/ops/tanh_native.h>
#include <ATen/ops/trunc_native.h>
#include <limits>
#include "api/fallback.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

// OP_TYPE in unary.slang
enum class UnaryOp : uint32_t {
    RELU = 0,
    EXP = 1,
    LOG = 2,
    SQRT = 3,
    NEG = 4,
    RECIPROCAL = 5,
    SIN = 6,
    COS = 7,
    TAN = 8,
    ASIN = 9,
    ACOS = 10,
    ATAN = 11,
    SINH = 12,
    COSH = 13,
    TANH = 14,
    EXP2 = 15,
    LOG2 = 16,
    LOG10 = 17,
    EXPM1 = 18,
    LOG1P = 19,
    RSQRT = 20,
    SIGMOID = 21,
    ASINH = 22,
    ACOSH = 23,
    ATANH = 24,
    DEG2RAD = 25,
    RAD2DEG = 26,
    FLOOR = 27,
    CEIL = 28,
    TRUNC = 29,
    ROUND = 30,
    FRAC = 31,
    ABS = 32,
    SIGN = 33,
    ERF = 34,
    ERFINV = 35,
    SINC = 36,
    ENTR = 37,
    LGAMMA = 38,
    DIGAMMA = 39,
    I0 = 40,
    I1 = 41,
    ERFC = 42,
    ERFCX = 43,
    LOG_NDTR = 44,
    I0E = 45,
    I1E = 46,
    GELU = 47,
    GELU_TANH = 48,
    SILU = 49,
    HARDSIGMOID = 50,
    HARDSWISH = 51,
    MISH = 52
};

// OP in complex_arc.slang
enum class ComplexArcOp : uint32_t {
    ASINH = 0,
    ASIN = 1,
    ACOS = 2,
    ACOSH = 3,
    ATANH = 4,
    ATAN = 5
};

using ComplexFn = torchvulkan::ComplexParts (*)(const torchvulkan::ComplexParts&);

void dispatch_unary_shader(at::TensorIteratorBase& iter, UnaryOp op)
{
    at::ScalarType dtype = iter.common_dtype();
    DeviceContext* device = get_device_context(iter.output());
    IterLayout layout(iter, {1, 0}, dtype, get_dtype_vec_size(dtype));

    kernels::Unary::Spec spec{
        .OP_TYPE = op,
        .IS_CONTIG = layout.contiguous,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
    };

    Bindings io;
    kernels::Unary::Push push{
        .tensor_in = bind_iter_operand(io, iter, 1),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
    };
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::UNARY, dtype}, device->default_subgroup_size, spec, push, io, layout.groups);
}

void complex_unary(at::TensorIteratorBase& iter, ComplexFn fn)
{
    at::ScalarType dtype = iter.common_dtype();
    iter_output(iter).copy_(torchvulkan::complex_from(fn(torchvulkan::complex_parts(iter.tensor(1).to(dtype))), dtype));
}

template <typename Stub, typename... Args>
void unary_kernel(at::TensorIteratorBase& iter, UnaryOp op, Dtypes dtypes, ComplexFn complex, Stub& stub, const Args&... args)
{
    if (complex && at::isComplexType(iter.common_dtype())) return complex_unary(iter, complex);
    run_elementwise(
        iter, torchvulkan::Kernel::UNARY, dtypes, ScalarOperands::NONE, [op](at::TensorIteratorBase& sub) { dispatch_unary_shader(sub, op); }, stub, args...);
}

void complex_arc(at::TensorIteratorBase& iter, ComplexArcOp op, ComplexFn fn)
{
    if (iter.numel() == 0) return;
    if (iter.common_dtype() != at::kComplexFloat) return complex_unary(iter, fn);
    at::Tensor input = iter.tensor(1).to(at::kComplexFloat).resolve_conj().contiguous();
    at::Tensor& out = iter_output(iter);
    bool direct = out.scalar_type() == at::kComplexFloat && out.is_contiguous() && !out.is_conj();
    at::Tensor result = direct ? out : at::empty(input.sizes(), input.options());

    DeviceContext* device = get_device_context(input);
    uint32_t workgroupSizeX = get_dtype_workgroup_size(at::kFloat, 1, device);
    uint64_t numel = static_cast<uint64_t>(input.numel());

    kernels::ComplexArc::Spec spec{
        .OP = op,
        .WG_x = workgroupSizeX,
    };

    Bindings io;
    kernels::ComplexArc::Push push{
        .input = io.read(input),
        .output = io.write(result),
        .numel = numel,
    };

    dispatch_kernel(
        device, ShaderKey{torchvulkan::Kernel::COMPLEX_ARC, at::kFloat}, device->default_subgroup_size, spec, push, io, get_group_count(numel, workgroupSizeX));
    if (!direct) out.copy_(result);
}

torchvulkan::ComplexParts complex_neg(const torchvulkan::ComplexParts& z) { return {at::neg(z.re), at::neg(z.im)}; }

torchvulkan::ComplexParts complex_reciprocal(const torchvulkan::ComplexParts& z)
{
    torchvulkan::ComplexParts r = torchvulkan::complex_div({at::ones_like(z.re), at::zeros_like(z.im)}, z);
    at::Tensor zero = at::logical_and(at::eq(z.re, 0), at::eq(z.im, 0));
    return {at::where(zero, at::reciprocal(z.re), r.re), at::where(zero, at::full_like(r.im, std::numeric_limits<double>::quiet_NaN()), r.im)};
}

torchvulkan::ComplexParts complex_rsqrt(const torchvulkan::ComplexParts& z)
{
    torchvulkan::ComplexParts root = torchvulkan::complex_sqrt(z);
    return torchvulkan::complex_div({at::ones_like(root.re), at::zeros_like(root.im)}, root);
}

torchvulkan::ComplexParts complex_exp2(const torchvulkan::ComplexParts& z) { return torchvulkan::complex_exp({at::mul(z.re, M_LN2), at::mul(z.im, M_LN2)}); }

torchvulkan::ComplexParts complex_log2(const torchvulkan::ComplexParts& z)
{
    torchvulkan::ComplexParts l = torchvulkan::complex_log(z);
    return torchvulkan::complex_div(l, {at::full_like(l.re, M_LN2), at::zeros_like(l.im)});
}

torchvulkan::ComplexParts complex_log10(const torchvulkan::ComplexParts& z)
{
    torchvulkan::ComplexParts l = torchvulkan::complex_log(z);
    return {at::div(l.re, M_LN10), at::div(l.im, M_LN10)};
}

torchvulkan::ComplexParts complex_sigmoid(const torchvulkan::ComplexParts& z)
{
    torchvulkan::ComplexParts e = torchvulkan::complex_exp(complex_neg(z));
    return complex_reciprocal({at::add(e.re, 1), e.im});
}

torchvulkan::ComplexParts complex_sgn(const torchvulkan::ComplexParts& z)
{
    at::Tensor a = torchvulkan::complex_abs(z);
    torchvulkan::ComplexParts q = torchvulkan::complex_div(z, {a, at::zeros_like(a)});
    at::Tensor zero = at::eq(a, 0);
    return {at::where(zero, at::zeros_like(z.re), q.re), at::where(zero, at::zeros_like(z.im), q.im)};
}

torchvulkan::ComplexParts complex_sinc(const torchvulkan::ComplexParts& z)
{
    torchvulkan::ComplexParts pz{at::mul(z.re, M_PI), at::mul(z.im, M_PI)};
    torchvulkan::ComplexParts r = torchvulkan::complex_div(torchvulkan::complex_sin(pz), pz);
    at::Tensor zero = at::logical_and(at::eq(z.re, 0), at::eq(z.im, 0));
    return {at::where(zero, at::ones_like(r.re), r.re), at::where(zero, at::zeros_like(r.im), r.im)};
}

torchvulkan::ComplexParts complex_abs(const torchvulkan::ComplexParts& z) { return {torchvulkan::complex_abs(z), at::zeros_like(z.im)}; }

void exp_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::EXP, Dtypes::FLOATING, torchvulkan::complex_exp, at::native::exp_stub); }
void log_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::LOG, Dtypes::FLOATING, torchvulkan::complex_log, at::native::log_stub); }
void sqrt_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SQRT, Dtypes::FLOATING, torchvulkan::complex_sqrt, at::native::sqrt_stub); }
void neg_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::NEG, Dtypes::NO_BOOL, complex_neg, at::native::neg_stub); }
void reciprocal_kernel(at::TensorIteratorBase& iter)
{
    unary_kernel(iter, UnaryOp::RECIPROCAL, Dtypes::FLOATING, complex_reciprocal, at::native::reciprocal_stub);
}
void sin_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SIN, Dtypes::FLOATING, torchvulkan::complex_sin, at::native::sin_stub); }
void cos_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::COS, Dtypes::FLOATING, torchvulkan::complex_cos, at::native::cos_stub); }
void tan_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::TAN, Dtypes::FLOATING, torchvulkan::complex_tan, at::native::tan_stub); }
void sinh_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SINH, Dtypes::FLOATING, torchvulkan::complex_sinh, at::native::sinh_stub); }
void cosh_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::COSH, Dtypes::FLOATING, torchvulkan::complex_cosh, at::native::cosh_stub); }
void tanh_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::TANH, Dtypes::FLOATING, torchvulkan::complex_tanh, at::native::tanh_stub); }
void exp2_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::EXP2, Dtypes::FLOATING, complex_exp2, at::native::exp2_stub); }
void log2_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::LOG2, Dtypes::FLOATING, complex_log2, at::native::log2_stub); }
void log10_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::LOG10, Dtypes::FLOATING, complex_log10, at::native::log10_stub); }
void expm1_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::EXPM1, Dtypes::FLOATING, torchvulkan::complex_expm1, at::native::expm1_stub); }
void log1p_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::LOG1P, Dtypes::FLOATING, torchvulkan::complex_log1p, at::native::log1p_stub); }
void rsqrt_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::RSQRT, Dtypes::FLOATING, complex_rsqrt, at::native::rsqrt_stub); }
void sigmoid_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SIGMOID, Dtypes::FLOATING, complex_sigmoid, at::native::sigmoid_stub); }
void floor_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::FLOOR, Dtypes::NO_BOOL, nullptr, at::native::floor_stub); }
void ceil_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::CEIL, Dtypes::NO_BOOL, nullptr, at::native::ceil_stub); }
void trunc_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::TRUNC, Dtypes::NO_BOOL, nullptr, at::native::trunc_stub); }
void abs_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::ABS, Dtypes::NO_BOOL, complex_abs, at::native::abs_stub); }
void sign_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SIGN, Dtypes::ALL, nullptr, at::native::sign_stub); }
void sgn_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SIGN, Dtypes::ALL, complex_sgn, at::native::sgn_stub); }
void erf_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::ERF, Dtypes::FLOATING, nullptr, at::native::erf_stub); }
void erfc_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::ERFC, Dtypes::FLOATING, nullptr, at::native::erfc_stub); }
void erfinv_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::ERFINV, Dtypes::FLOATING, nullptr, at::native::erfinv_stub); }
void sinc_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SINC, Dtypes::FLOATING, complex_sinc, at::native::sinc_stub); }
void entr_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::ENTR, Dtypes::FLOATING, nullptr, at::native::special_entr_stub); }
void lgamma_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::LGAMMA, Dtypes::FLOATING, nullptr, at::native::lgamma_stub); }
void digamma_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::DIGAMMA, Dtypes::FLOATING, nullptr, at::native::digamma_stub); }
void i0_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::I0, Dtypes::FLOATING, nullptr, at::native::i0_stub); }
void i1_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::I1, Dtypes::FLOATING, nullptr, at::native::special_i1_stub); }
void erfcx_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::ERFCX, Dtypes::FLOATING, nullptr, at::native::special_erfcx_stub); }
void log_ndtr_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::LOG_NDTR, Dtypes::FLOATING, nullptr, at::native::special_log_ndtr_stub); }
void i0e_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::I0E, Dtypes::FLOATING, nullptr, at::native::special_i0e_stub); }
void i1e_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::I1E, Dtypes::FLOATING, nullptr, at::native::special_i1e_stub); }

void asin_kernel(at::TensorIteratorBase& iter)
{
    if (at::isComplexType(iter.common_dtype())) return complex_arc(iter, ComplexArcOp::ASIN, torchvulkan::complex_asin);
    unary_kernel(iter, UnaryOp::ASIN, Dtypes::FLOATING, nullptr, at::native::asin_stub);
}

void acos_kernel(at::TensorIteratorBase& iter)
{
    if (at::isComplexType(iter.common_dtype())) return complex_arc(iter, ComplexArcOp::ACOS, torchvulkan::complex_acos);
    unary_kernel(iter, UnaryOp::ACOS, Dtypes::FLOATING, nullptr, at::native::acos_stub);
}

void atan_kernel(at::TensorIteratorBase& iter)
{
    if (at::isComplexType(iter.common_dtype())) return complex_arc(iter, ComplexArcOp::ATAN, torchvulkan::complex_atan);
    unary_kernel(iter, UnaryOp::ATAN, Dtypes::FLOATING, nullptr, at::native::atan_stub);
}

void asinh_kernel(at::TensorIteratorBase& iter)
{
    if (at::isComplexType(iter.common_dtype())) return complex_arc(iter, ComplexArcOp::ASINH, torchvulkan::complex_asinh);
    unary_kernel(iter, UnaryOp::ASINH, Dtypes::FLOATING, nullptr, at::native::asinh_stub);
}

void acosh_kernel(at::TensorIteratorBase& iter)
{
    if (at::isComplexType(iter.common_dtype())) return complex_arc(iter, ComplexArcOp::ACOSH, torchvulkan::complex_acosh);
    unary_kernel(iter, UnaryOp::ACOSH, Dtypes::FLOATING, nullptr, at::native::acosh_stub);
}

void atanh_kernel(at::TensorIteratorBase& iter)
{
    if (at::isComplexType(iter.common_dtype())) return complex_arc(iter, ComplexArcOp::ATANH, torchvulkan::complex_atanh);
    unary_kernel(iter, UnaryOp::ATANH, Dtypes::FLOATING, nullptr, at::native::atanh_stub);
}

void frac_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::FRAC, Dtypes::FLOATING, nullptr, at::native::frac_stub); }

void gelu_kernel(at::TensorIteratorBase& iter, at::native::GeluType approximate)
{
    UnaryOp op = approximate == at::native::GeluType::Tanh ? UnaryOp::GELU_TANH : UnaryOp::GELU;
    unary_kernel(iter, op, Dtypes::FLOATING, nullptr, at::native::GeluKernel, approximate);
}

torchvulkan::ComplexParts complex_silu(const torchvulkan::ComplexParts& z) { return torchvulkan::complex_mul(z, complex_sigmoid(z)); }

void silu_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::SILU, Dtypes::FLOATING, complex_silu, at::native::silu_stub); }
void hardsigmoid_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::HARDSIGMOID, Dtypes::FLOATING, nullptr, at::native::hardsigmoid_stub); }
void hardswish_kernel(at::TensorIterator& iter) { unary_kernel(iter, UnaryOp::HARDSWISH, Dtypes::FLOATING, nullptr, at::native::hardswish_stub); }
void mish_kernel(at::TensorIteratorBase& iter) { unary_kernel(iter, UnaryOp::MISH, Dtypes::FLOATING, nullptr, at::native::mish_stub); }

// torch's is per backend
struct GeluOut : at::meta::structured_gelu {
    void impl(const at::Tensor&, std::string_view approximate, const at::Tensor&) { ::gelu_kernel(*this, at::native::get_gelutype_enum(approximate)); }
};

using ExpOp = Structured<at::native::structured_exp_out>;
using LogOp = Structured<at::native::structured_log_out>;
using SqrtOp = Structured<at::native::structured_sqrt_out>;
using NegOp = Structured<at::native::structured_neg_out>;
using ReciprocalOp = Structured<at::native::structured_reciprocal_out>;
using SinOp = Structured<at::native::structured_sin_out>;
using CosOp = Structured<at::native::structured_cos_out>;
using TanOp = Structured<at::native::structured_tan_out>;
using AsinOp = Structured<at::native::structured_asin_out>;
using AcosOp = Structured<at::native::structured_acos_out>;
using AtanOp = Structured<at::native::structured_atan_out>;
using SinhOp = Structured<at::native::structured_sinh_out>;
using CoshOp = Structured<at::native::structured_cosh_out>;
using TanhOp = Structured<at::native::structured_tanh_out>;
using AsinhOp = Structured<at::native::structured_asinh_out>;
using AcoshOp = Structured<at::native::structured_acosh_out>;
using AtanhOp = Structured<at::native::structured_atanh_out>;
using Exp2Op = Structured<at::native::structured_exp2_out>;
using Log2Op = Structured<at::native::structured_log2_out>;
using Log10Op = Structured<at::native::structured_log10_out>;
using Expm1Op = Structured<at::native::structured_expm1_out>;
using Log1pOp = Structured<at::native::structured_log1p_out>;
using RsqrtOp = Structured<at::native::structured_rsqrt_out>;
using SigmoidOp = Structured<at::native::structured_sigmoid_out>;
using FloorOp = Structured<at::native::structured_floor_out>;
using CeilOp = Structured<at::native::structured_ceil_out>;
using TruncOp = Structured<at::native::structured_trunc_out>;
using RoundOp = Structured<at::native::structured_round_out>;
using FracOp = Structured<at::native::structured_frac_out>;
using SignOp = Structured<at::native::structured_sign_out>;
using SgnOp = Structured<at::native::structured_sgn_out>;
using ErfOp = Structured<at::native::structured_erf_out>;
using ErfcOp = Structured<at::native::structured_erfc_out>;
using ErfinvOp = Structured<at::native::structured_erfinv_out>;
using SincOp = Structured<at::native::structured_sinc_out>;
using EntrOp = Structured<at::native::structured_special_entr_out>;
using LgammaOp = Structured<at::native::structured_lgamma_out>;
using DigammaOp = Structured<at::native::structured_digamma_out>;
using I0Op = Structured<at::native::structured_i0_out>;
using I1Op = Structured<at::native::structured_special_i1_out>;
using ErfcxOp = Structured<at::native::structured_special_erfcx_out>;
using LogNdtrOp = Structured<at::native::structured_special_log_ndtr_out>;
using I0eOp = Structured<at::native::structured_special_i0e_out>;
using I1eOp = Structured<at::native::structured_special_i1e_out>;
using GeluOp = Structured<GeluOut>;
using SiluOp = Structured<at::native::structured_silu_out>;
using HardsigmoidOp = Structured<at::native::structured_hardsigmoid_out>;
using MishOp = Structured<at::native::structured_mish_out>;

} // namespace

namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(exp_stub, &::exp_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(log_stub, &::log_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sqrt_stub, &::sqrt_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(neg_stub, &::neg_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(reciprocal_stub, &::reciprocal_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sin_stub, &::sin_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(cos_stub, &::cos_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(tan_stub, &::tan_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(asin_stub, &::asin_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(acos_stub, &::acos_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(atan_stub, &::atan_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sinh_stub, &::sinh_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(cosh_stub, &::cosh_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(tanh_stub, &::tanh_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(asinh_stub, &::asinh_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(acosh_stub, &::acosh_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(atanh_stub, &::atanh_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(exp2_stub, &::exp2_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(log2_stub, &::log2_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(log10_stub, &::log10_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(expm1_stub, &::expm1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(log1p_stub, &::log1p_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(rsqrt_stub, &::rsqrt_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sigmoid_stub, &::sigmoid_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(floor_stub, &::floor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(ceil_stub, &::ceil_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(trunc_stub, &::trunc_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(frac_stub, &::frac_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(abs_stub, &::abs_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sign_stub, &::sign_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sgn_stub, &::sgn_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(erf_stub, &::erf_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(erfc_stub, &::erfc_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(erfinv_stub, &::erfinv_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(sinc_stub, &::sinc_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_entr_stub, &::entr_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(lgamma_stub, &::lgamma_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(digamma_stub, &::digamma_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(i0_stub, &::i0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_i1_stub, &::i1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_erfcx_stub, &::erfcx_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_log_ndtr_stub, &::log_ndtr_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_i0e_stub, &::i0e_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_i1e_stub, &::i1e_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(GeluKernel, &::gelu_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(silu_stub, &::silu_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hardsigmoid_stub, &::hardsigmoid_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hardswish_stub, &::hardswish_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(mish_stub, &::mish_kernel)
} // namespace at::native

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("relu", &at::native::relu);
    m.impl("relu_", &at::native::relu_);
    m.impl("abs.out", &at::native::abs_out);
    m.impl("gelu", &GeluOp::functional);
    m.impl("gelu.out", &GeluOp::out);
    m.impl("gelu_", &GeluOp::inplace);
    m.impl("silu", &SiluOp::functional);
    m.impl("silu.out", &SiluOp::out);
    m.impl("silu_", &SiluOp::inplace);
    m.impl("hardsigmoid", &HardsigmoidOp::functional);
    m.impl("hardsigmoid.out", &HardsigmoidOp::out);
    m.impl("hardsigmoid_", &HardsigmoidOp::inplace);
    m.impl("hardswish", &at::native::hardswish);
    m.impl("hardswish.out", &at::native::hardswish_out);
    m.impl("hardswish_", &at::native::hardswish_);
    m.impl("mish", &MishOp::functional);
    m.impl("mish.out", &MishOp::out);
    m.impl("mish_", &MishOp::inplace);
    m.impl("exp", &ExpOp::functional);
    m.impl("exp.out", &ExpOp::out);
    m.impl("exp_", &ExpOp::inplace);
    m.impl("log", &LogOp::functional);
    m.impl("log.out", &LogOp::out);
    m.impl("log_", &LogOp::inplace);
    m.impl("sqrt", &SqrtOp::functional);
    m.impl("sqrt.out", &SqrtOp::out);
    m.impl("sqrt_", &SqrtOp::inplace);
    m.impl("neg", &NegOp::functional);
    m.impl("neg.out", &NegOp::out);
    m.impl("neg_", &NegOp::inplace);
    m.impl("reciprocal", &ReciprocalOp::functional);
    m.impl("reciprocal.out", &ReciprocalOp::out);
    m.impl("reciprocal_", &ReciprocalOp::inplace);
    m.impl("sin", &SinOp::functional);
    m.impl("sin.out", &SinOp::out);
    m.impl("sin_", &SinOp::inplace);
    m.impl("cos", &CosOp::functional);
    m.impl("cos.out", &CosOp::out);
    m.impl("cos_", &CosOp::inplace);
    m.impl("tan", &TanOp::functional);
    m.impl("tan.out", &TanOp::out);
    m.impl("tan_", &TanOp::inplace);
    m.impl("asin", &AsinOp::functional);
    m.impl("asin.out", &AsinOp::out);
    m.impl("asin_", &AsinOp::inplace);
    m.impl("acos", &AcosOp::functional);
    m.impl("acos.out", &AcosOp::out);
    m.impl("acos_", &AcosOp::inplace);
    m.impl("atan", &AtanOp::functional);
    m.impl("atan.out", &AtanOp::out);
    m.impl("atan_", &AtanOp::inplace);
    m.impl("sinh", &SinhOp::functional);
    m.impl("sinh.out", &SinhOp::out);
    m.impl("sinh_", &SinhOp::inplace);
    m.impl("cosh", &CoshOp::functional);
    m.impl("cosh.out", &CoshOp::out);
    m.impl("cosh_", &CoshOp::inplace);
    m.impl("tanh", &TanhOp::functional);
    m.impl("tanh.out", &TanhOp::out);
    m.impl("tanh_", &TanhOp::inplace);
    m.impl("asinh", &AsinhOp::functional);
    m.impl("asinh.out", &AsinhOp::out);
    m.impl("asinh_", &AsinhOp::inplace);
    m.impl("acosh", &AcoshOp::functional);
    m.impl("acosh.out", &AcoshOp::out);
    m.impl("acosh_", &AcoshOp::inplace);
    m.impl("atanh", &AtanhOp::functional);
    m.impl("atanh.out", &AtanhOp::out);
    m.impl("atanh_", &AtanhOp::inplace);
    m.impl("exp2", &Exp2Op::functional);
    m.impl("exp2.out", &Exp2Op::out);
    m.impl("exp2_", &Exp2Op::inplace);
    m.impl("log2", &Log2Op::functional);
    m.impl("log2.out", &Log2Op::out);
    m.impl("log2_", &Log2Op::inplace);
    m.impl("log10", &Log10Op::functional);
    m.impl("log10.out", &Log10Op::out);
    m.impl("log10_", &Log10Op::inplace);
    m.impl("expm1", &Expm1Op::functional);
    m.impl("expm1.out", &Expm1Op::out);
    m.impl("expm1_", &Expm1Op::inplace);
    m.impl("log1p", &Log1pOp::functional);
    m.impl("log1p.out", &Log1pOp::out);
    m.impl("log1p_", &Log1pOp::inplace);
    m.impl("rsqrt", &RsqrtOp::functional);
    m.impl("rsqrt.out", &RsqrtOp::out);
    m.impl("rsqrt_", &RsqrtOp::inplace);
    m.impl("sigmoid", &SigmoidOp::functional);
    m.impl("sigmoid.out", &SigmoidOp::out);
    m.impl("sigmoid_", &SigmoidOp::inplace);
    m.impl("floor", &FloorOp::functional);
    m.impl("floor.out", &FloorOp::out);
    m.impl("floor_", &FloorOp::inplace);
    m.impl("ceil", &CeilOp::functional);
    m.impl("ceil.out", &CeilOp::out);
    m.impl("ceil_", &CeilOp::inplace);
    m.impl("trunc", &TruncOp::functional);
    m.impl("trunc.out", &TruncOp::out);
    m.impl("trunc_", &TruncOp::inplace);
    m.impl("round", &RoundOp::functional);
    m.impl("round.out", &RoundOp::out);
    m.impl("round_", &RoundOp::inplace);
    m.impl("frac", &FracOp::functional);
    m.impl("frac.out", &FracOp::out);
    m.impl("frac_", &FracOp::inplace);
    m.impl("sign", &SignOp::functional);
    m.impl("sign.out", &SignOp::out);
    m.impl("sign_", &SignOp::inplace);
    m.impl("sgn", &SgnOp::functional);
    m.impl("sgn.out", &SgnOp::out);
    m.impl("sgn_", &SgnOp::inplace);
    m.impl("erf", &ErfOp::functional);
    m.impl("erf.out", &ErfOp::out);
    m.impl("erf_", &ErfOp::inplace);
    m.impl("erfc", &ErfcOp::functional);
    m.impl("erfc.out", &ErfcOp::out);
    m.impl("erfc_", &ErfcOp::inplace);
    m.impl("erfinv", &ErfinvOp::functional);
    m.impl("erfinv.out", &ErfinvOp::out);
    m.impl("erfinv_", &ErfinvOp::inplace);
    m.impl("sinc", &SincOp::functional);
    m.impl("sinc.out", &SincOp::out);
    m.impl("sinc_", &SincOp::inplace);
    m.impl("lgamma", &LgammaOp::functional);
    m.impl("lgamma.out", &LgammaOp::out);
    m.impl("lgamma_", &LgammaOp::inplace);
    m.impl("digamma", &DigammaOp::functional);
    m.impl("digamma.out", &DigammaOp::out);
    m.impl("digamma_", &DigammaOp::inplace);
    m.impl("i0", &I0Op::functional);
    m.impl("i0.out", &I0Op::out);
    m.impl("i0_", &I0Op::inplace);
    m.impl("special_entr", &EntrOp::functional);
    m.impl("special_entr.out", &EntrOp::out);
    m.impl("special_i1", &I1Op::functional);
    m.impl("special_i1.out", &I1Op::out);
    m.impl("special_erfcx", &ErfcxOp::functional);
    m.impl("special_erfcx.out", &ErfcxOp::out);
    m.impl("special_log_ndtr", &LogNdtrOp::functional);
    m.impl("special_log_ndtr.out", &LogNdtrOp::out);
    m.impl("special_i0e", &I0eOp::functional);
    m.impl("special_i0e.out", &I0eOp::out);
    m.impl("special_i1e", &I1eOp::functional);
    m.impl("special_i1e.out", &I1eOp::out);
}
