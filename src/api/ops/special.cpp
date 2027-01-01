#include <torch/extension.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/ops/igamma_native.h>
#include <ATen/ops/igammac_native.h>
#include <ATen/ops/polygamma_native.h>
#include <ATen/ops/special_airy_ai_native.h>
#include <ATen/ops/special_bessel_j0_native.h>
#include <ATen/ops/special_bessel_j1_native.h>
#include <ATen/ops/special_bessel_y0_native.h>
#include <ATen/ops/special_bessel_y1_native.h>
#include <ATen/ops/special_chebyshev_polynomial_t_native.h>
#include <ATen/ops/special_chebyshev_polynomial_u_native.h>
#include <ATen/ops/special_chebyshev_polynomial_v_native.h>
#include <ATen/ops/special_chebyshev_polynomial_w_native.h>
#include <ATen/ops/special_hermite_polynomial_h_native.h>
#include <ATen/ops/special_hermite_polynomial_he_native.h>
#include <ATen/ops/special_laguerre_polynomial_l_native.h>
#include <ATen/ops/special_legendre_polynomial_p_native.h>
#include <ATen/ops/special_modified_bessel_i0_native.h>
#include <ATen/ops/special_modified_bessel_i1_native.h>
#include <ATen/ops/special_modified_bessel_k0_native.h>
#include <ATen/ops/special_modified_bessel_k1_native.h>
#include <ATen/ops/special_ndtri_native.h>
#include <ATen/ops/special_scaled_modified_bessel_k0_native.h>
#include <ATen/ops/special_scaled_modified_bessel_k1_native.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_t_native.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_u_native.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_v_native.h>
#include <ATen/ops/special_shifted_chebyshev_polynomial_w_native.h>
#include <ATen/ops/special_spherical_bessel_j0_native.h>
#include <ATen/ops/special_zeta_native.h>
#include <optional>
#include "api/fallback.h"
#include "api/ops/helpers.h"

namespace {

// OP_TYPE in special.slang
enum class SpecialOp : uint32_t {
    AIRY_AI = 0,
    BESSEL_J0 = 1,
    BESSEL_J1 = 2,
    BESSEL_Y0 = 3,
    BESSEL_Y1 = 4,
    MODIFIED_BESSEL_I0 = 5,
    MODIFIED_BESSEL_I1 = 6,
    MODIFIED_BESSEL_K0 = 7,
    MODIFIED_BESSEL_K1 = 8,
    SCALED_MODIFIED_BESSEL_K0 = 9,
    SCALED_MODIFIED_BESSEL_K1 = 10,
    SPHERICAL_BESSEL_J0 = 11,
    NDTRI = 12,
    IGAMMA = 13,
    IGAMMAC = 14,
    ZETA = 15,
    POLYGAMMA = 16,
    CHEBYSHEV_T = 17,
    CHEBYSHEV_U = 18,
    CHEBYSHEV_V = 19,
    CHEBYSHEV_W = 20,
    SHIFTED_CHEBYSHEV_T = 21,
    SHIFTED_CHEBYSHEV_U = 22,
    SHIFTED_CHEBYSHEV_V = 23,
    SHIFTED_CHEBYSHEV_W = 24,
    HERMITE_H = 25,
    HERMITE_HE = 26,
    LAGUERRE_L = 27,
    LEGENDRE_P = 28
};

// computes in float32 whatever the floating dtype
void dispatch_special_shader(at::TensorIteratorBase& iter, SpecialOp op, std::optional<double> scalar)
{
    at::ScalarType dtype = iter.common_dtype();
    DeviceContext* device = get_device_context(iter.output());
    bool b_scalar = iter.ninputs() == 2 && iter.is_cpu_scalar(2);
    bool use_scalar = iter.ninputs() == 1 || b_scalar;
    int b_arg = use_scalar ? -1 : 2;
    IterLayout layout(iter, {1, b_arg, 0}, dtype);

    kernels::Special::Spec spec{
        .OP_TYPE = op,
        .IS_CONTIG = layout.contiguous,
        .USE_SCALAR = use_scalar,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
    };

    double value = scalar.has_value() ? *scalar : b_scalar ? iter.tensor(2).item().toDouble() : 0.0;
    Bindings io;
    kernels::Special::Push push{
        .tensor_a = bind_iter_operand(io, iter, 1),
        .tensor_b = use_scalar ? 0 : bind_iter_operand(io, iter, 2),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
        .scalar_value = static_cast<float>(value),
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::SPECIAL, dtype}, device->default_subgroup_size, spec, push, io, layout.groups);
}

template <typename Stub, typename... Args>
void special_kernel(at::TensorIteratorBase& iter, SpecialOp op, std::optional<double> scalar, Stub& stub, const Args&... args)
{
    auto dispatch = [&](at::TensorIteratorBase& sub) { dispatch_special_shader(sub, op, scalar); };
    run_elementwise(iter, torchvulkan::Kernel::SPECIAL, Dtypes::FLOATING, ScalarOperands::SECOND, dispatch, stub, args...);
}

// clang-format off
void airy_ai_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::AIRY_AI, std::nullopt, at::native::special_airy_ai_stub); }
void bessel_j0_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::BESSEL_J0, std::nullopt, at::native::special_bessel_j0_stub); }
void bessel_j1_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::BESSEL_J1, std::nullopt, at::native::special_bessel_j1_stub); }
void bessel_y0_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::BESSEL_Y0, std::nullopt, at::native::special_bessel_y0_stub); }
void bessel_y1_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::BESSEL_Y1, std::nullopt, at::native::special_bessel_y1_stub); }
void modified_bessel_i0_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::MODIFIED_BESSEL_I0, std::nullopt, at::native::special_modified_bessel_i0_stub); }
void modified_bessel_i1_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::MODIFIED_BESSEL_I1, std::nullopt, at::native::special_modified_bessel_i1_stub); }
void modified_bessel_k0_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::MODIFIED_BESSEL_K0, std::nullopt, at::native::special_modified_bessel_k0_stub); }
void modified_bessel_k1_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::MODIFIED_BESSEL_K1, std::nullopt, at::native::special_modified_bessel_k1_stub); }
void scaled_modified_bessel_k0_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SCALED_MODIFIED_BESSEL_K0, std::nullopt, at::native::special_scaled_modified_bessel_k0_stub); }
void scaled_modified_bessel_k1_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SCALED_MODIFIED_BESSEL_K1, std::nullopt, at::native::special_scaled_modified_bessel_k1_stub); }
void spherical_bessel_j0_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SPHERICAL_BESSEL_J0, std::nullopt, at::native::special_spherical_bessel_j0_stub); }
void ndtri_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::NDTRI, std::nullopt, at::native::special_ndtri_stub); }
void igamma_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::IGAMMA, std::nullopt, at::native::igamma_stub); }
void igammac_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::IGAMMAC, std::nullopt, at::native::igammac_stub); }
void zeta_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::ZETA, std::nullopt, at::native::zeta_stub); }
void polygamma_kernel(at::TensorIteratorBase& iter, int64_t n) { special_kernel(iter, SpecialOp::POLYGAMMA, static_cast<double>(n), at::native::polygamma_stub, n); }
void chebyshev_t_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::CHEBYSHEV_T, std::nullopt, at::native::chebyshev_polynomial_t_stub); }
void chebyshev_u_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::CHEBYSHEV_U, std::nullopt, at::native::chebyshev_polynomial_u_stub); }
void chebyshev_v_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::CHEBYSHEV_V, std::nullopt, at::native::chebyshev_polynomial_v_stub); }
void chebyshev_w_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::CHEBYSHEV_W, std::nullopt, at::native::chebyshev_polynomial_w_stub); }
void shifted_chebyshev_t_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SHIFTED_CHEBYSHEV_T, std::nullopt, at::native::shifted_chebyshev_polynomial_t_stub); }
void shifted_chebyshev_u_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SHIFTED_CHEBYSHEV_U, std::nullopt, at::native::shifted_chebyshev_polynomial_u_stub); }
void shifted_chebyshev_v_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SHIFTED_CHEBYSHEV_V, std::nullopt, at::native::shifted_chebyshev_polynomial_v_stub); }
void shifted_chebyshev_w_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::SHIFTED_CHEBYSHEV_W, std::nullopt, at::native::shifted_chebyshev_polynomial_w_stub); }
void hermite_h_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::HERMITE_H, std::nullopt, at::native::hermite_polynomial_h_stub); }
void hermite_he_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::HERMITE_HE, std::nullopt, at::native::hermite_polynomial_he_stub); }
void laguerre_l_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::LAGUERRE_L, std::nullopt, at::native::laguerre_polynomial_l_stub); }
void legendre_p_kernel(at::TensorIteratorBase& iter) { special_kernel(iter, SpecialOp::LEGENDRE_P, std::nullopt, at::native::legendre_polynomial_p_stub); }
// clang-format on

using AiryAiOp = Structured<at::native::structured_special_airy_ai_out>;
using BesselJ0Op = Structured<at::native::structured_special_bessel_j0_out>;
using BesselJ1Op = Structured<at::native::structured_special_bessel_j1_out>;
using BesselY0Op = Structured<at::native::structured_special_bessel_y0_out>;
using BesselY1Op = Structured<at::native::structured_special_bessel_y1_out>;
using ModifiedBesselI0Op = Structured<at::native::structured_special_modified_bessel_i0_out>;
using ModifiedBesselI1Op = Structured<at::native::structured_special_modified_bessel_i1_out>;
using ModifiedBesselK0Op = Structured<at::native::structured_special_modified_bessel_k0_out>;
using ModifiedBesselK1Op = Structured<at::native::structured_special_modified_bessel_k1_out>;
using ScaledModifiedBesselK0Op = Structured<at::native::structured_special_scaled_modified_bessel_k0_out>;
using ScaledModifiedBesselK1Op = Structured<at::native::structured_special_scaled_modified_bessel_k1_out>;
using SphericalBesselJ0Op = Structured<at::native::structured_special_spherical_bessel_j0_out>;
using NdtriOp = Structured<at::native::structured_special_ndtri_out>;
using IgammaOp = Structured<at::native::structured_igamma_out>;
using IgammacOp = Structured<at::native::structured_igammac_out>;
using ZetaOp = Structured<at::native::structured_special_zeta_out>;
using PolygammaOp = Structured<at::native::structured_polygamma_out>;
using ChebyshevTOp = Structured<at::native::structured_special_chebyshev_polynomial_t_out>;
using ChebyshevUOp = Structured<at::native::structured_special_chebyshev_polynomial_u_out>;
using ChebyshevVOp = Structured<at::native::structured_special_chebyshev_polynomial_v_out>;
using ChebyshevWOp = Structured<at::native::structured_special_chebyshev_polynomial_w_out>;
using ShiftedChebyshevTOp = Structured<at::native::structured_special_shifted_chebyshev_polynomial_t_out>;
using ShiftedChebyshevUOp = Structured<at::native::structured_special_shifted_chebyshev_polynomial_u_out>;
using ShiftedChebyshevVOp = Structured<at::native::structured_special_shifted_chebyshev_polynomial_v_out>;
using ShiftedChebyshevWOp = Structured<at::native::structured_special_shifted_chebyshev_polynomial_w_out>;
using HermiteHOp = Structured<at::native::structured_special_hermite_polynomial_h_out>;
using HermiteHeOp = Structured<at::native::structured_special_hermite_polynomial_he_out>;
using LaguerreLOp = Structured<at::native::structured_special_laguerre_polynomial_l_out>;
using LegendrePOp = Structured<at::native::structured_special_legendre_polynomial_p_out>;

} // namespace

namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(special_airy_ai_stub, &::airy_ai_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_bessel_j0_stub, &::bessel_j0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_bessel_j1_stub, &::bessel_j1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_bessel_y0_stub, &::bessel_y0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_bessel_y1_stub, &::bessel_y1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_modified_bessel_i0_stub, &::modified_bessel_i0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_modified_bessel_i1_stub, &::modified_bessel_i1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_modified_bessel_k0_stub, &::modified_bessel_k0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_modified_bessel_k1_stub, &::modified_bessel_k1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_scaled_modified_bessel_k0_stub, &::scaled_modified_bessel_k0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_scaled_modified_bessel_k1_stub, &::scaled_modified_bessel_k1_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_spherical_bessel_j0_stub, &::spherical_bessel_j0_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(special_ndtri_stub, &::ndtri_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(igamma_stub, &::igamma_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(igammac_stub, &::igammac_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(zeta_stub, &::zeta_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(polygamma_stub, &::polygamma_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(chebyshev_polynomial_t_stub, &::chebyshev_t_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(chebyshev_polynomial_u_stub, &::chebyshev_u_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(chebyshev_polynomial_v_stub, &::chebyshev_v_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(chebyshev_polynomial_w_stub, &::chebyshev_w_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(shifted_chebyshev_polynomial_t_stub, &::shifted_chebyshev_t_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(shifted_chebyshev_polynomial_u_stub, &::shifted_chebyshev_u_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(shifted_chebyshev_polynomial_v_stub, &::shifted_chebyshev_v_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(shifted_chebyshev_polynomial_w_stub, &::shifted_chebyshev_w_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hermite_polynomial_h_stub, &::hermite_h_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(hermite_polynomial_he_stub, &::hermite_he_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(laguerre_polynomial_l_stub, &::laguerre_l_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(legendre_polynomial_p_stub, &::legendre_p_kernel)
} // namespace at::native

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("special_airy_ai", &AiryAiOp::functional);
    m.impl("special_airy_ai.out", &AiryAiOp::out);
    m.impl("special_bessel_j0", &BesselJ0Op::functional);
    m.impl("special_bessel_j0.out", &BesselJ0Op::out);
    m.impl("special_bessel_j1", &BesselJ1Op::functional);
    m.impl("special_bessel_j1.out", &BesselJ1Op::out);
    m.impl("special_bessel_y0", &BesselY0Op::functional);
    m.impl("special_bessel_y0.out", &BesselY0Op::out);
    m.impl("special_bessel_y1", &BesselY1Op::functional);
    m.impl("special_bessel_y1.out", &BesselY1Op::out);
    m.impl("special_modified_bessel_i0", &ModifiedBesselI0Op::functional);
    m.impl("special_modified_bessel_i0.out", &ModifiedBesselI0Op::out);
    m.impl("special_modified_bessel_i1", &ModifiedBesselI1Op::functional);
    m.impl("special_modified_bessel_i1.out", &ModifiedBesselI1Op::out);
    m.impl("special_modified_bessel_k0", &ModifiedBesselK0Op::functional);
    m.impl("special_modified_bessel_k0.out", &ModifiedBesselK0Op::out);
    m.impl("special_modified_bessel_k1", &ModifiedBesselK1Op::functional);
    m.impl("special_modified_bessel_k1.out", &ModifiedBesselK1Op::out);
    m.impl("special_scaled_modified_bessel_k0", &ScaledModifiedBesselK0Op::functional);
    m.impl("special_scaled_modified_bessel_k0.out", &ScaledModifiedBesselK0Op::out);
    m.impl("special_scaled_modified_bessel_k1", &ScaledModifiedBesselK1Op::functional);
    m.impl("special_scaled_modified_bessel_k1.out", &ScaledModifiedBesselK1Op::out);
    m.impl("special_spherical_bessel_j0", &SphericalBesselJ0Op::functional);
    m.impl("special_spherical_bessel_j0.out", &SphericalBesselJ0Op::out);
    m.impl("special_ndtri", &NdtriOp::functional);
    m.impl("special_ndtri.out", &NdtriOp::out);
    m.impl("igamma", &IgammaOp::functional);
    m.impl("igamma.out", &IgammaOp::out);
    m.impl("igamma_", &IgammaOp::inplace);
    m.impl("igammac", &IgammacOp::functional);
    m.impl("igammac.out", &IgammacOp::out);
    m.impl("igammac_", &IgammacOp::inplace);
    m.impl("special_zeta", &ZetaOp::functional);
    m.impl("special_zeta.out", &ZetaOp::out);
    m.impl("polygamma", &PolygammaOp::functional);
    m.impl("polygamma.out", &PolygammaOp::out);
    m.impl("special_chebyshev_polynomial_t", &ChebyshevTOp::functional);
    m.impl("special_chebyshev_polynomial_t.out", &ChebyshevTOp::out);
    m.impl("special_chebyshev_polynomial_u", &ChebyshevUOp::functional);
    m.impl("special_chebyshev_polynomial_u.out", &ChebyshevUOp::out);
    m.impl("special_chebyshev_polynomial_v", &ChebyshevVOp::functional);
    m.impl("special_chebyshev_polynomial_v.out", &ChebyshevVOp::out);
    m.impl("special_chebyshev_polynomial_w", &ChebyshevWOp::functional);
    m.impl("special_chebyshev_polynomial_w.out", &ChebyshevWOp::out);
    m.impl("special_shifted_chebyshev_polynomial_t", &ShiftedChebyshevTOp::functional);
    m.impl("special_shifted_chebyshev_polynomial_t.out", &ShiftedChebyshevTOp::out);
    m.impl("special_shifted_chebyshev_polynomial_u", &ShiftedChebyshevUOp::functional);
    m.impl("special_shifted_chebyshev_polynomial_u.out", &ShiftedChebyshevUOp::out);
    m.impl("special_shifted_chebyshev_polynomial_v", &ShiftedChebyshevVOp::functional);
    m.impl("special_shifted_chebyshev_polynomial_v.out", &ShiftedChebyshevVOp::out);
    m.impl("special_shifted_chebyshev_polynomial_w", &ShiftedChebyshevWOp::functional);
    m.impl("special_shifted_chebyshev_polynomial_w.out", &ShiftedChebyshevWOp::out);
    m.impl("special_hermite_polynomial_h", &HermiteHOp::functional);
    m.impl("special_hermite_polynomial_h.out", &HermiteHOp::out);
    m.impl("special_hermite_polynomial_he", &HermiteHeOp::functional);
    m.impl("special_hermite_polynomial_he.out", &HermiteHeOp::out);
    m.impl("special_laguerre_polynomial_l", &LaguerreLOp::functional);
    m.impl("special_laguerre_polynomial_l.out", &LaguerreLOp::out);
    m.impl("special_legendre_polynomial_p", &LegendrePOp::functional);
    m.impl("special_legendre_polynomial_p.out", &LegendrePOp::out);
}
