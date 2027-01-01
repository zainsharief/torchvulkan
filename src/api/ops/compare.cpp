#include <torch/extension.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/TensorCompare.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/ops/eq_native.h>
#include <ATen/ops/ge_native.h>
#include <ATen/ops/gt_native.h>
#include <ATen/ops/isneginf_native.h>
#include <ATen/ops/isposinf_native.h>
#include <ATen/ops/le_native.h>
#include <ATen/ops/logical_and_native.h>
#include <ATen/ops/logical_not_native.h>
#include <ATen/ops/logical_or_native.h>
#include <ATen/ops/logical_xor_native.h>
#include <ATen/ops/lt_native.h>
#include <ATen/ops/ne_native.h>
#include <ATen/ops/where_native.h>
#include <functional>
#include <limits>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/fallback.h"

namespace {

enum class CompareOp {
    EQ = 0,
    NE = 1,
    LT = 2,
    LE = 3,
    GT = 4,
    GE = 5,
    LAND = 6,
    LOR = 7,
    LXOR = 8
};

bool is_logical(CompareOp op) { return op == CompareOp::LAND || op == CompareOp::LOR || op == CompareOp::LXOR; }

at::Tensor cpu_compare(const at::Tensor& a, const at::Tensor& b, CompareOp op)
{
    switch (op) {
        case CompareOp::EQ:   return at::eq(a, b);
        case CompareOp::NE:   return at::ne(a, b);
        case CompareOp::LT:   return at::lt(a, b);
        case CompareOp::LE:   return at::le(a, b);
        case CompareOp::GT:   return at::gt(a, b);
        case CompareOp::GE:   return at::ge(a, b);
        case CompareOp::LAND: return at::logical_and(a, b);
        case CompareOp::LOR:  return at::logical_or(a, b);
        case CompareOp::LXOR: return at::logical_xor(a, b);
    }
    return at::eq(a, b);
}

void compare_on_cpu(at::TensorIteratorBase& iter, CompareOp op, const std::optional<at::Scalar>& scalar)
{
    at::Tensor a = iter.tensor(1).cpu();
    at::Tensor b = scalar.has_value() ? at::scalar_tensor(*scalar, a.options()) : iter.tensor(2).cpu();
    iter_output(iter).copy_(cpu_compare(a, b, op));
}

void compare_complex(at::TensorIteratorBase& iter, CompareOp op, const std::optional<at::Scalar>& scalar)
{
    at::ScalarType dtype = iter.common_dtype();
    at::ScalarType real = c10::toRealValueType(dtype == at::kComplexHalf ? at::kComplexFloat : dtype);
    c10::Device device = iter.output().device();
    auto parts_of = [&](const at::Tensor& t) {
        torchvulkan::ComplexParts p = torchvulkan::complex_parts(t.to(device, dtype));
        return torchvulkan::ComplexParts{p.re.to(real), p.im.to(real)};
    };
    torchvulkan::ComplexParts a = parts_of(iter.tensor(1));
    torchvulkan::ComplexParts b = scalar.has_value() ? torchvulkan::complex_scalar_parts(*scalar, a.re) : parts_of(iter.tensor(2));
    auto truthy = [](const torchvulkan::ComplexParts& z) { return at::logical_or(at::ne(z.re, 0), at::ne(z.im, 0)); };
    at::Tensor result;
    switch (op) {
        case CompareOp::EQ: result = at::logical_and(at::eq(a.re, b.re), at::eq(a.im, b.im)); break;
        case CompareOp::NE: result = at::logical_or(at::ne(a.re, b.re), at::ne(a.im, b.im)); break;
        case CompareOp::LAND: result = at::logical_and(truthy(a), truthy(b)); break;
        case CompareOp::LOR: result = at::logical_or(truthy(a), truthy(b)); break;
        case CompareOp::LXOR: result = at::logical_xor(truthy(a), truthy(b)); break;
        default: TORCH_INTERNAL_ASSERT(false, "complex numbers have no order");
    }
    iter_output(iter).copy_(result);
}

void dispatch_compare_shader(at::TensorIteratorBase& iter, CompareOp op, at::ScalarType dtype, const std::optional<at::Scalar>& scalar)
{
    DeviceContext* device = get_device_context(iter.output());
    bool use_scalar = scalar.has_value() || iter.is_cpu_scalar(2);
    int b_arg = use_scalar ? -1 : 2;
    IterLayout layout(iter, {1, b_arg, 0}, dtype, get_dtype_vec_size(dtype));

    kernels::Compare::Spec spec{
        .OP_TYPE = op,
        .IS_CONTIG = layout.contiguous,
        .USE_SCALAR = use_scalar,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
    };

    at::Scalar b_scalar = scalar.has_value() ? *scalar : use_scalar ? iter.tensor(2).item() : at::Scalar(0);

    Bindings io;
    kernels::Compare::Push push{
        .tensor_a = bind_iter_operand(io, iter, 1),
        .tensor_b = use_scalar ? 0 : bind_iter_operand(io, iter, 2),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
        .scalar_value = PushScalar{b_scalar, dtype, true},
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::COMPARE, dtype, at::kBool}, device->default_subgroup_size, spec, push, io, layout.groups);
}

void compare_kernel(at::TensorIteratorBase& iter, CompareOp op, const std::optional<at::Scalar>& scalar = std::nullopt)
{
    at::ScalarType dtype = iter.ninputs() == 1 ? iter.dtype(1) : iter.common_dtype();
    bool ordered = op == CompareOp::LT || op == CompareOp::LE || op == CompareOp::GT || op == CompareOp::GE;
    if (at::isComplexType(dtype) && ordered) return compare_on_cpu(iter, op, scalar); // raises, for an empty tensor too
    if (iter.numel() == 0) return;
    if (at::isComplexType(dtype)) return compare_complex(iter, op, scalar);

    at::ScalarType kernel_dtype = dtype;
    std::function<at::Tensor(const at::Tensor&)> prepare = [dtype](const at::Tensor& t) { return t.to(dtype); };
    // bools compare as 0/1 whatever their bytes (the logical ops already test for nonzero)
    if (dtype == at::kBool && !is_logical(op)) {
        kernel_dtype = at::kByte;
        prepare = [](const at::Tensor& t) { return t.scalar_type() == at::kBool ? normalize_bool(t).view(at::kByte) : t.to(at::kByte); };
    }
    // packed float4 pairs have no arithmetic; like the CPU, eq/ne compare the bytes
    bool float4 = dtype == at::kFloat4_e2m1fn_x2;
    if (float4) {
        kernel_dtype = at::kByte;
        prepare = [](const at::Tensor& t) { return t.view(at::kByte); };
    }

    bool float4_supported = !float4 || ((op == CompareOp::EQ || op == CompareOp::NE) && !scalar.has_value() && iter.dtype(2) == dtype);
    if (!float4_supported || !can_dispatch(get_device_context(iter.output()), torchvulkan::Kernel::COMPARE, kernel_dtype, at::kBool)) {
        TORCHVULKAN_FALLBACK("A comparison on ", dtype, " can't run on the Vulkan device. Falling back to CPU.");
        return compare_on_cpu(iter, op, scalar);
    }

    with_prepared_inputs(iter, at::kBool, prepare, [&](at::TensorIteratorBase& prepared) {
        for_each_32bit_iter(prepared, [&](at::TensorIteratorBase& sub) { dispatch_compare_shader(sub, op, kernel_dtype, scalar); });
    });
}

void eq_kernel(at::TensorIteratorBase& iter) { compare_kernel(iter, CompareOp::EQ); }
void ne_kernel(at::TensorIteratorBase& iter) { compare_kernel(iter, CompareOp::NE); }
void lt_kernel(at::TensorIteratorBase& iter) { compare_kernel(iter, CompareOp::LT); }
void le_kernel(at::TensorIteratorBase& iter) { compare_kernel(iter, CompareOp::LE); }
void gt_kernel(at::TensorIteratorBase& iter) { compare_kernel(iter, CompareOp::GT); }
void ge_kernel(at::TensorIteratorBase& iter) { compare_kernel(iter, CompareOp::GE); }
void logical_and_kernel(at::TensorIterator& iter) { compare_kernel(iter, CompareOp::LAND); }
void logical_or_kernel(at::TensorIterator& iter) { compare_kernel(iter, CompareOp::LOR); }
void logical_xor_kernel(at::TensorIterator& iter) { compare_kernel(iter, CompareOp::LXOR); }

void logical_not_kernel(at::TensorIteratorBase& iter)
{
    if (at::isFloatingType(iter.dtype(1))) {
        iter_output(iter).copy_(at::logical_not(nonzero_mask(iter.tensor(1))));
        return;
    }
    compare_kernel(iter, CompareOp::EQ, at::Scalar(0));
}

// float8 formats other than e5m2 have no inf: a scalar inf rounds to their max or nan, which isinf mustn't match
bool has_infinity(at::ScalarType dtype)
{
    return at::isFloatingType(dtype) && (!c10::isFloat8Type(dtype) || dtype == at::ScalarType::Float8_e5m2);
}

void is_infinity_kernel(at::TensorIteratorBase& iter, double inf)
{
    if (has_infinity(iter.dtype(1))) return compare_kernel(iter, CompareOp::EQ, at::Scalar(inf));
    iter_output(iter).fill_(false);
}

void isposinf_kernel(at::TensorIteratorBase& iter) { is_infinity_kernel(iter, std::numeric_limits<double>::infinity()); }
void isneginf_kernel(at::TensorIteratorBase& iter) { is_infinity_kernel(iter, -std::numeric_limits<double>::infinity()); }

at::Tensor& isinf_out_vulkan(const at::Tensor& self, at::Tensor& out)
{
    if (self.is_complex()) {
        at::native::resize_output(out, self.sizes());
        return out.copy_(at::isinf(self));
    }
    if (!has_infinity(self.scalar_type())) {
        at::native::resize_output(out, self.sizes());
        return out.fill_(false);
    }
    return at::eq_out(out, at::abs(self), std::numeric_limits<double>::infinity());
}

void dispatch_where_shader(at::TensorIteratorBase& iter, at::ScalarType dtype)
{
    DeviceContext* device = get_device_context(iter.output());
    IterLayout layout(iter, {1, 2, 3, 0}, dtype);

    kernels::Where::Spec spec{
        .IS_CONTIG = layout.contiguous,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
    };

    Bindings io;
    kernels::Where::Push push{
        .tensor_cond = bind_iter_operand(io, iter, 1),
        .tensor_a = bind_iter_operand(io, iter, 2),
        .tensor_b = bind_iter_operand(io, iter, 3),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::WHERE, dtype, at::kBool}, device->default_subgroup_size, spec, push, io, layout.groups);
}

// torch's where_self_out has cast self and other to the output's dtype and the condition to bool
void where_kernel(at::TensorIterator& iter)
{
    if (iter.numel() == 0) return;
    at::ScalarType dtype = iter.dtype();
    // complex values are moved as integer pairs of their width
    if (at::isComplexType(dtype)) {
        at::ScalarType real = c10::toRealValueType(dtype);
        at::ScalarType bits = real == at::kHalf ? at::kShort : real == at::kFloat ? at::kInt : at::kLong;
        auto as_bits = [&](const at::Tensor& t) { return at::view_as_real(t.resolve_conj().resolve_neg()).view(bits); };
        at::Tensor picked = at::where(iter.tensor(1).unsqueeze(-1), as_bits(iter.tensor(2)), as_bits(iter.tensor(3)));
        iter_output(iter).copy_(at::view_as_complex(picked.view(real)));
        return;
    }
    if (!can_dispatch(get_device_context(iter.output()), torchvulkan::Kernel::WHERE, dtype, at::kBool)) {
        TORCHVULKAN_FALLBACK("A where on ", dtype, " can't run on the Vulkan device. Falling back to CPU.");
        iter_output(iter).copy_(at::where(iter.tensor(1).cpu(), iter.tensor(2).cpu(), iter.tensor(3).cpu()));
        return;
    }
    for_each_32bit_iter(iter, [&](at::TensorIteratorBase& sub) { dispatch_where_shader(sub, dtype); });
}

using EqOp = Structured<at::native::structured_eq_Tensor_out>;
using EqScalarOp = Structured<at::native::structured_eq_Scalar_out>;
using NeOp = Structured<at::native::structured_ne_Tensor_out>;
using NeScalarOp = Structured<at::native::structured_ne_Scalar_out>;
using LtOp = Structured<at::native::structured_lt_Tensor_out>;
using LtScalarOp = Structured<at::native::structured_lt_Scalar_out>;
using LeOp = Structured<at::native::structured_le_Tensor_out>;
using LeScalarOp = Structured<at::native::structured_le_Scalar_out>;
using GtOp = Structured<at::native::structured_gt_Tensor_out>;
using GtScalarOp = Structured<at::native::structured_gt_Scalar_out>;
using GeOp = Structured<at::native::structured_ge_Tensor_out>;
using GeScalarOp = Structured<at::native::structured_ge_Scalar_out>;
using IsposinfOp = Structured<at::native::structured_isposinf_out>;
using IsneginfOp = Structured<at::native::structured_isneginf_out>;

} // namespace

namespace at::native {

REGISTER_PRIVATEUSE1_DISPATCH(eq_stub, &::eq_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(ne_stub, &::ne_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(lt_stub, &::lt_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(le_stub, &::le_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(gt_stub, &::gt_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(ge_stub, &::ge_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(logical_and_stub, &::logical_and_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(logical_or_stub, &::logical_or_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(logical_xor_stub, &::logical_xor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(logical_not_stub, &::logical_not_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(isposinf_stub, &::isposinf_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(isneginf_stub, &::isneginf_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(where_kernel, &::where_kernel)

} // namespace at::native

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("eq.Tensor", &EqOp::functional);
    m.impl("eq.Tensor_out", &EqOp::out);
    m.impl("eq_.Tensor", &EqOp::inplace);
    m.impl("eq.Scalar", &EqScalarOp::functional);
    m.impl("eq.Scalar_out", &EqScalarOp::out);
    m.impl("eq_.Scalar", &EqScalarOp::inplace);
    m.impl("ne.Tensor", &NeOp::functional);
    m.impl("ne.Tensor_out", &NeOp::out);
    m.impl("ne_.Tensor", &NeOp::inplace);
    m.impl("ne.Scalar", &NeScalarOp::functional);
    m.impl("ne.Scalar_out", &NeScalarOp::out);
    m.impl("ne_.Scalar", &NeScalarOp::inplace);
    m.impl("lt.Tensor", &LtOp::functional);
    m.impl("lt.Tensor_out", &LtOp::out);
    m.impl("lt_.Tensor", &LtOp::inplace);
    m.impl("lt.Scalar", &LtScalarOp::functional);
    m.impl("lt.Scalar_out", &LtScalarOp::out);
    m.impl("lt_.Scalar", &LtScalarOp::inplace);
    m.impl("le.Tensor", &LeOp::functional);
    m.impl("le.Tensor_out", &LeOp::out);
    m.impl("le_.Tensor", &LeOp::inplace);
    m.impl("le.Scalar", &LeScalarOp::functional);
    m.impl("le.Scalar_out", &LeScalarOp::out);
    m.impl("le_.Scalar", &LeScalarOp::inplace);
    m.impl("gt.Tensor", &GtOp::functional);
    m.impl("gt.Tensor_out", &GtOp::out);
    m.impl("gt_.Tensor", &GtOp::inplace);
    m.impl("gt.Scalar", &GtScalarOp::functional);
    m.impl("gt.Scalar_out", &GtScalarOp::out);
    m.impl("gt_.Scalar", &GtScalarOp::inplace);
    m.impl("ge.Tensor", &GeOp::functional);
    m.impl("ge.Tensor_out", &GeOp::out);
    m.impl("ge_.Tensor", &GeOp::inplace);
    m.impl("ge.Scalar", &GeScalarOp::functional);
    m.impl("ge.Scalar_out", &GeScalarOp::out);
    m.impl("ge_.Scalar", &GeScalarOp::inplace);
    m.impl("logical_and.out", &at::native::logical_and_out);
    m.impl("logical_or.out", &at::native::logical_or_out);
    m.impl("logical_xor.out", &at::native::logical_xor_out);
    m.impl("logical_not.out", &at::native::logical_not_out);
    m.impl("isinf.out", &isinf_out_vulkan);
    m.impl("isposinf", &IsposinfOp::functional);
    m.impl("isposinf.out", &IsposinfOp::out);
    m.impl("isneginf", &IsneginfOp::functional);
    m.impl("isneginf.out", &IsneginfOp::out);
    m.impl("where.self", static_cast<at::Tensor (*)(const at::Tensor&, const at::Tensor&, const at::Tensor&)>(&at::native::where));
    m.impl("where.self_out", &at::native::where_self_out);
}
