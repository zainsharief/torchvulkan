#include <torch/extension.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/ops/bitwise_and_native.h>
#include <ATen/ops/bitwise_left_shift_native.h>
#include <ATen/ops/bitwise_not_native.h>
#include <ATen/ops/bitwise_or_native.h>
#include <ATen/ops/bitwise_right_shift_native.h>
#include <ATen/ops/bitwise_xor_native.h>
#include <ATen/ops/gcd_native.h>
#include <ATen/ops/lcm_native.h>
#include <ATen/ops/lshift_native.h>
#include <ATen/ops/rshift_native.h>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/fallback.h"

namespace {

enum class IntegerBinaryOp {
    AND = 0,
    OR = 1,
    XOR = 2,
    LSHIFT = 3,
    RSHIFT = 4,
    GCD = 5,
    LCM = 6
};

void dispatch_integer_binary_shader(at::TensorIteratorBase& iter, IntegerBinaryOp op, at::ScalarType dtype, const std::optional<at::Scalar>& scalar)
{
    DeviceContext* device = get_device_context(iter.output());
    bool use_scalar = scalar.has_value() || iter.is_cpu_scalar(2);
    int b_arg = use_scalar ? -1 : 2;
    IterLayout layout(iter, {1, b_arg, 0}, dtype);

    kernels::IntegerBinary::Spec spec{
        .OP_TYPE = op,
        .IS_CONTIG = layout.contiguous,
        .USE_SCALAR = use_scalar,
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
    };

    at::Scalar b_scalar = scalar.has_value() ? *scalar : use_scalar ? iter.tensor(2).item() : at::Scalar(0);

    Bindings io;
    kernels::IntegerBinary::Push push{
        .tensor_a = bind_iter_operand(io, iter, 1),
        .tensor_b = use_scalar ? 0 : bind_iter_operand(io, iter, 2),
        .tensor_out = bind_iter_operand(io, iter, 0),
        .metadata = layout.metadata(),
        .numel = layout.numel,
        .scalar_value = PushScalar{b_scalar, dtype, true},
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::INTEGER_BINARY, dtype}, device->default_subgroup_size, spec, push, io, layout.groups);
}

template <typename Stub>
void integer_binary_kernel(
    at::TensorIteratorBase& iter, IntegerBinaryOp op, bool allow_bool, const char* name, Stub& stub, const std::optional<at::Scalar>& scalar = std::nullopt)
{
    at::ScalarType dtype = iter.common_dtype();
    TORCH_CHECK_NOT_IMPLEMENTED(at::isIntegralType(dtype, allow_bool), "\"", name, "\" not implemented for '", dtype, "'");
    if (iter.numel() == 0) return;

    // bools are 0/1 whatever their bytes: they run as bytes
    at::ScalarType kernel_dtype = dtype == at::kBool ? at::kByte : dtype;
    if (!can_dispatch(get_device_context(iter.output()), torchvulkan::Kernel::INTEGER_BINARY, kernel_dtype)) return run_on_cpu(iter, stub);
    auto prepare = [&](const at::Tensor& t) {
        if (dtype != at::kBool) return t.to(dtype);
        return t.scalar_type() == at::kBool ? normalize_bool(t).view(at::kByte) : t.to(at::kByte);
    };
    with_prepared_inputs(iter, kernel_dtype, prepare, [&](at::TensorIteratorBase& prepared) {
        for_each_32bit_iter(prepared, [&](at::TensorIteratorBase& sub) { dispatch_integer_binary_shader(sub, op, kernel_dtype, scalar); });
    });
}

void bitwise_and_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::AND, true, "bitwise_and", at::native::bitwise_and_stub); }
void bitwise_or_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::OR, true, "bitwise_or", at::native::bitwise_or_stub); }
void bitwise_xor_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::XOR, true, "bitwise_xor", at::native::bitwise_xor_stub); }
void lshift_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::LSHIFT, false, "lshift", at::native::lshift_stub); }
void rshift_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::RSHIFT, false, "rshift", at::native::rshift_stub); }
void gcd_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::GCD, false, "gcd", at::native::gcd_stub); }
void lcm_kernel(at::TensorIteratorBase& iter) { integer_binary_kernel(iter, IntegerBinaryOp::LCM, false, "lcm", at::native::lcm_stub); }

void bitwise_not_kernel(at::TensorIteratorBase& iter)
{
    at::Scalar ones = iter.common_dtype() == at::kBool ? at::Scalar(true) : at::Scalar(-1);
    integer_binary_kernel(iter, IntegerBinaryOp::XOR, true, "bitwise_not", at::native::bitwise_not_stub, ones);
}

using BitwiseAndOp = Structured<at::native::structured_bitwise_and_out>;
using BitwiseOrOp = Structured<at::native::structured_bitwise_or_out>;
using BitwiseXorOp = Structured<at::native::structured_bitwise_xor_out>;
using BitwiseNotOp = Structured<at::native::structured_bitwise_not_out>;
using LeftShiftOp = Structured<at::native::structured_bitwise_left_shift_out>;
using RightShiftOp = Structured<at::native::structured_bitwise_right_shift_out>;
using GcdOp = Structured<at::native::structured_gcd_out>;
using LcmOp = Structured<at::native::structured_lcm_out>;

} // namespace

namespace at::native {

REGISTER_PRIVATEUSE1_DISPATCH(bitwise_and_stub, &::bitwise_and_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(bitwise_or_stub, &::bitwise_or_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(bitwise_xor_stub, &::bitwise_xor_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(bitwise_not_stub, &::bitwise_not_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(lshift_stub, &::lshift_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(rshift_stub, &::rshift_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(gcd_stub, &::gcd_kernel)
REGISTER_PRIVATEUSE1_DISPATCH(lcm_stub, &::lcm_kernel)

} // namespace at::native

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    using TensorTensor = at::Tensor (*)(const at::Tensor&, const at::Tensor&);
    using TensorScalar = at::Tensor (*)(const at::Tensor&, const at::Scalar&);
    using InplaceTensor = at::Tensor& (*)(at::Tensor&, const at::Tensor&);
    using InplaceScalar = at::Tensor& (*)(at::Tensor&, const at::Scalar&);
    m.impl("bitwise_and.Tensor", &BitwiseAndOp::functional);
    m.impl("bitwise_and.Tensor_out", &BitwiseAndOp::out);
    m.impl("bitwise_and_.Tensor", &BitwiseAndOp::inplace);
    m.impl("bitwise_or.Tensor", &BitwiseOrOp::functional);
    m.impl("bitwise_or.Tensor_out", &BitwiseOrOp::out);
    m.impl("bitwise_or_.Tensor", &BitwiseOrOp::inplace);
    m.impl("bitwise_xor.Tensor", &BitwiseXorOp::functional);
    m.impl("bitwise_xor.Tensor_out", &BitwiseXorOp::out);
    m.impl("bitwise_xor_.Tensor", &BitwiseXorOp::inplace);
    m.impl("bitwise_not", &BitwiseNotOp::functional);
    m.impl("bitwise_not.out", &BitwiseNotOp::out);
    m.impl("bitwise_not_", &BitwiseNotOp::inplace);
    m.impl("bitwise_left_shift.Tensor", &LeftShiftOp::functional);
    m.impl("bitwise_left_shift.Tensor_out", &LeftShiftOp::out);
    m.impl("bitwise_left_shift_.Tensor", &LeftShiftOp::inplace);
    m.impl("bitwise_right_shift.Tensor", &RightShiftOp::functional);
    m.impl("bitwise_right_shift.Tensor_out", &RightShiftOp::out);
    m.impl("bitwise_right_shift_.Tensor", &RightShiftOp::inplace);
    m.impl("gcd", &GcdOp::functional);
    m.impl("gcd.out", &GcdOp::out);
    m.impl("gcd_", &GcdOp::inplace);
    m.impl("lcm", &LcmOp::functional);
    m.impl("lcm.out", &LcmOp::out);
    m.impl("lcm_", &LcmOp::inplace);
    m.impl("__lshift__.Tensor", static_cast<TensorTensor>(&at::native::__lshift__));
    m.impl("__lshift__.Scalar", static_cast<TensorScalar>(&at::native::__lshift__));
    m.impl("__rshift__.Tensor", static_cast<TensorTensor>(&at::native::__rshift__));
    m.impl("__rshift__.Scalar", static_cast<TensorScalar>(&at::native::__rshift__));
    m.impl("__ilshift__.Tensor", static_cast<InplaceTensor>(&at::native::__ilshift__));
    m.impl("__ilshift__.Scalar", static_cast<InplaceScalar>(&at::native::__ilshift__));
    m.impl("__irshift__.Tensor", static_cast<InplaceTensor>(&at::native::__irshift__));
    m.impl("__irshift__.Scalar", static_cast<InplaceScalar>(&at::native::__irshift__));
}
