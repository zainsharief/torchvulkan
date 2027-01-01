#include <torch/extension.h>
#include <ATen/ops/_foreach_add_native.h>
#include <ATen/ops/_foreach_addcdiv_native.h>
#include <ATen/ops/_foreach_addcmul_native.h>
#include <ATen/ops/_foreach_div_native.h>
#include <ATen/ops/_foreach_lerp_native.h>
#include <ATen/ops/_foreach_mul_native.h>
#include <ATen/ops/_foreach_sqrt_native.h>
#include <c10/util/bit_cast.h>
#include <limits>
#include <vector>
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

// OP in foreach.slang
enum class ForeachOp : uint32_t {
    ADD = 0,
    MUL = 1,
    DIV = 2,
    SQRT = 3,
    LERP = 4,
    ADDCMUL = 5,
    ADDCDIV = 6,
    UNSCALE = 7,
};

// SCALARS in foreach.slang
enum class ForeachScalar : uint32_t {
    PUSHED = 0,
    PER_TENSOR = 1,
    TENSOR = 2,
};

constexpr uint32_t FOREACH_ELEMS = 4; // ELEMS in foreach.slang
constexpr size_t FOREACH_METADATA_BYTES = 2048 - 128; // MetadataBuilder's size, less its section table and padding

// as at::native::can_use_fast_route
bool can_use_multi_tensor(std::initializer_list<at::TensorList> lists, at::ArrayRef<at::Scalar> scalars = {})
{
    at::TensorList self = *lists.begin();
    if (self.empty()) return false;
    const at::Tensor& first = self[0];
    if (!first.is_privateuseone() || !at::isFloatingType(first.scalar_type())) return false;
    if (!can_dispatch(get_device_context(first), torchvulkan::Kernel::FOREACH, first.scalar_type())) return false;
    for (const at::Scalar& s : scalars) {
        if (s.isComplex()) return false;
    }
    for (at::TensorList list : lists) {
        if (list.size() != self.size()) return false;
        for (size_t i = 0; i < list.size(); i++) {
            const at::Tensor& t = list[i];
            if (t.layout() != at::kStrided || t.device() != first.device() || t.scalar_type() != first.scalar_type()) return false;
            if (t.sizes() != self[i].sizes() || t.strides() != self[i].strides() || !t.is_non_overlapping_and_dense()) return false;
            if (t.numel() > std::numeric_limits<uint32_t>::max()) return false;
        }
    }
    return true;
}

std::vector<at::Tensor> empty_like_list(at::TensorList self)
{
    std::vector<at::Tensor> out;
    out.reserve(self.size());
    for (const at::Tensor& t : self) out.push_back(at::empty_like(t));
    return out;
}

// in place when `out` is empty; one dispatch for as many tensors as a metadata block holds
void dispatch_foreach_shader(ForeachOp op, std::initializer_list<at::TensorList> inputs, at::TensorList out, ForeachScalar mode, const at::Scalar& scalar,
    at::ArrayRef<at::Scalar> scalars = {}, const at::Tensor& scalar_tensor = at::Tensor(), const at::Tensor& found_inf = at::Tensor())
{
    std::vector<at::TensorList> lists(inputs);
    const bool inplace = out.empty();
    if (!inplace) lists.push_back(out);

    at::TensorList self = lists[0];
    const at::ScalarType dtype = self[0].scalar_type();
    const at::ScalarType accum = reduce_accumulate_dtype(dtype);
    DeviceContext* device = get_device_context(self[0]);
    const uint32_t workgroupSizeX = get_dtype_workgroup_size(dtype, 1, device);
    const int64_t per_group = int64_t(workgroupSizeX) * FOREACH_ELEMS;

    at::Tensor scale;
    if (mode == ForeachScalar::TENSOR) scale = scalar_tensor.to(self[0].device(), accum).reshape({});

    kernels::Foreach::Spec spec{
        .WG_x = workgroupSizeX,
        .OP = op,
        .INPUTS = inputs.size(),
        .INPLACE = inplace,
        .SCALARS = mode,
    };

    const size_t scalar_bytes = mode == ForeachScalar::PER_TENSOR ? c10::elementSize(accum) : 0;
    const size_t bytes_per_tensor = lists.size() * sizeof(uint64_t) + scalar_bytes + 2 * sizeof(uint32_t);
    const size_t max_count = FOREACH_METADATA_BYTES / bytes_per_tensor;

    size_t next = 0;
    while (next < self.size()) {
        std::vector<std::vector<uint64_t>> addresses(lists.size());
        std::vector<uint64_t> scalars64;
        std::vector<uint32_t> scalars32, starts{0}, numels;
        Bindings io;
        uint64_t groups = 0;

        for (; next < self.size() && numels.size() < max_count; next++) {
            const int64_t numel = self[next].numel();
            if (numel == 0) continue;
            for (size_t l = 0; l < lists.size(); l++) {
                const at::Tensor& t = lists[l][next];
                const bool written = inplace ? l == 0 : l + 1 == lists.size();
                addresses[l].push_back(written ? io.write(t) : io.read(t));
                if (written && inplace) io.reads(t);
            }
            if (mode == ForeachScalar::PER_TENSOR) {
                if (accum == at::kDouble) scalars64.push_back(c10::bit_cast<uint64_t>(scalars[next].to<double>()));
                else scalars32.push_back(c10::bit_cast<uint32_t>(scalars[next].to<float>()));
            }
            groups += ceil_div(numel, per_group);
            TORCH_CHECK(groups <= std::numeric_limits<uint32_t>::max(), "torchvulkan [ERROR]: too many workgroups for one foreach dispatch.");
            starts.push_back(static_cast<uint32_t>(groups));
            numels.push_back(static_cast<uint32_t>(numel));
        }
        if (numels.empty()) continue;
        const uint32_t count = static_cast<uint32_t>(numels.size());

        MetadataBuilder metadataBuilder{};
        for (const std::vector<uint64_t>& list : addresses) metadataBuilder.push_array(list.data(), count);
        if (accum == at::kDouble) metadataBuilder.push_array(scalars64.data(), static_cast<uint32_t>(scalars64.size()));
        else metadataBuilder.push_array(scalars32.data(), static_cast<uint32_t>(scalars32.size()));
        metadataBuilder.push_array(starts.data(), count + 1);
        metadataBuilder.push_array(numels.data(), count);
        Metadata metadata = metadataBuilder.build();

        kernels::Foreach::Push push{
            .metadata = &metadata,
            .scalar_tensor = io.read(scale),
            .found_inf = io.write(found_inf),
            .scalar = PushScalar{scalar, accum},
            .count = count,
        };

        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::FOREACH, dtype}, device->default_subgroup_size, spec, push, io, static_cast<uint32_t>(groups));
    }
}

std::vector<at::Tensor> foreach_add_scalar_vulkan(at::TensorList self, const at::Scalar& scalar)
{
    if (!can_use_multi_tensor({self}, {scalar})) return at::native::foreach_tensor_add_scalar_kernel_slow(self, scalar);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADD, {self}, out, ForeachScalar::PUSHED, scalar);
    return out;
}

void foreach_add_scalar_vulkan_(at::TensorList self, const at::Scalar& scalar)
{
    if (!can_use_multi_tensor({self}, {scalar})) return at::native::foreach_tensor_add_scalar_kernel_slow_(self, scalar);
    dispatch_foreach_shader(ForeachOp::ADD, {self}, {}, ForeachScalar::PUSHED, scalar);
}

std::vector<at::Tensor> foreach_add_scalarlist_vulkan(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self}, scalars)) return at::native::foreach_tensor_add_scalarlist_kernel_slow(self, scalars);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADD, {self}, out, ForeachScalar::PER_TENSOR, 0, scalars);
    return out;
}

void foreach_add_scalarlist_vulkan_(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self}, scalars)) return at::native::foreach_tensor_add_scalarlist_kernel_slow_(self, scalars);
    dispatch_foreach_shader(ForeachOp::ADD, {self}, {}, ForeachScalar::PER_TENSOR, 0, scalars);
}

std::vector<at::Tensor> foreach_add_list_vulkan(at::TensorList self, at::TensorList other, const at::Scalar& alpha)
{
    if (!can_use_multi_tensor({self, other}, {alpha})) return at::native::foreach_tensor_add_list_kernel_slow(self, other, alpha);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADD, {self, other}, out, ForeachScalar::PUSHED, alpha);
    return out;
}

void foreach_add_list_vulkan_(at::TensorList self, at::TensorList other, const at::Scalar& alpha)
{
    if (!can_use_multi_tensor({self, other}, {alpha})) return at::native::foreach_tensor_add_list_kernel_slow_(self, other, alpha);
    dispatch_foreach_shader(ForeachOp::ADD, {self, other}, {}, ForeachScalar::PUSHED, alpha);
}

std::vector<at::Tensor> foreach_mul_scalar_vulkan(at::TensorList self, const at::Scalar& scalar)
{
    if (!can_use_multi_tensor({self}, {scalar})) return at::native::foreach_tensor_mul_scalar_kernel_slow(self, scalar);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::MUL, {self}, out, ForeachScalar::PUSHED, scalar);
    return out;
}

void foreach_mul_scalar_vulkan_(at::TensorList self, const at::Scalar& scalar)
{
    if (!can_use_multi_tensor({self}, {scalar})) return at::native::foreach_tensor_mul_scalar_kernel_slow_(self, scalar);
    dispatch_foreach_shader(ForeachOp::MUL, {self}, {}, ForeachScalar::PUSHED, scalar);
}

std::vector<at::Tensor> foreach_mul_scalarlist_vulkan(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self}, scalars)) return at::native::foreach_tensor_mul_scalarlist_kernel_slow(self, scalars);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::MUL, {self}, out, ForeachScalar::PER_TENSOR, 0, scalars);
    return out;
}

void foreach_mul_scalarlist_vulkan_(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self}, scalars)) return at::native::foreach_tensor_mul_scalarlist_kernel_slow_(self, scalars);
    dispatch_foreach_shader(ForeachOp::MUL, {self}, {}, ForeachScalar::PER_TENSOR, 0, scalars);
}

std::vector<at::Tensor> foreach_mul_list_vulkan(at::TensorList self, at::TensorList other)
{
    if (!can_use_multi_tensor({self, other})) return at::native::foreach_tensor_mul_list_kernel_slow(self, other);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::MUL, {self, other}, out, ForeachScalar::PUSHED, 1);
    return out;
}

void foreach_mul_list_vulkan_(at::TensorList self, at::TensorList other)
{
    if (!can_use_multi_tensor({self, other})) return at::native::foreach_tensor_mul_list_kernel_slow_(self, other);
    dispatch_foreach_shader(ForeachOp::MUL, {self, other}, {}, ForeachScalar::PUSHED, 1);
}

std::vector<at::Tensor> foreach_div_scalar_vulkan(at::TensorList self, const at::Scalar& scalar)
{
    if (!can_use_multi_tensor({self}, {scalar})) return at::native::foreach_tensor_div_scalar_kernel_slow(self, scalar);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::DIV, {self}, out, ForeachScalar::PUSHED, scalar);
    return out;
}

void foreach_div_scalar_vulkan_(at::TensorList self, const at::Scalar& scalar)
{
    if (!can_use_multi_tensor({self}, {scalar})) return at::native::foreach_tensor_div_scalar_kernel_slow_(self, scalar);
    dispatch_foreach_shader(ForeachOp::DIV, {self}, {}, ForeachScalar::PUSHED, scalar);
}

std::vector<at::Tensor> foreach_div_scalarlist_vulkan(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self}, scalars)) return at::native::foreach_tensor_div_scalarlist_kernel_slow(self, scalars);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::DIV, {self}, out, ForeachScalar::PER_TENSOR, 0, scalars);
    return out;
}

void foreach_div_scalarlist_vulkan_(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self}, scalars)) return at::native::foreach_tensor_div_scalarlist_kernel_slow_(self, scalars);
    dispatch_foreach_shader(ForeachOp::DIV, {self}, {}, ForeachScalar::PER_TENSOR, 0, scalars);
}

std::vector<at::Tensor> foreach_div_list_vulkan(at::TensorList self, at::TensorList other)
{
    if (!can_use_multi_tensor({self, other})) return at::native::foreach_tensor_div_list_kernel_slow(self, other);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::DIV, {self, other}, out, ForeachScalar::PUSHED, 1);
    return out;
}

void foreach_div_list_vulkan_(at::TensorList self, at::TensorList other)
{
    if (!can_use_multi_tensor({self, other})) return at::native::foreach_tensor_div_list_kernel_slow_(self, other);
    dispatch_foreach_shader(ForeachOp::DIV, {self, other}, {}, ForeachScalar::PUSHED, 1);
}

std::vector<at::Tensor> foreach_sqrt_vulkan(at::TensorList self)
{
    if (!can_use_multi_tensor({self})) return at::native::foreach_tensor_sqrt_slow(self);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::SQRT, {self}, out, ForeachScalar::PUSHED, 1);
    return out;
}

void foreach_sqrt_vulkan_(at::TensorList self)
{
    if (!can_use_multi_tensor({self})) return at::native::foreach_tensor_sqrt_slow_(self);
    dispatch_foreach_shader(ForeachOp::SQRT, {self}, {}, ForeachScalar::PUSHED, 1);
}

std::vector<at::Tensor> foreach_lerp_scalar_vulkan(at::TensorList self, at::TensorList end, const at::Scalar& weight)
{
    if (!can_use_multi_tensor({self, end}, {weight})) return at::native::foreach_tensor_lerp_list_kernel_slow(self, end, weight);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::LERP, {self, end}, out, ForeachScalar::PUSHED, weight);
    return out;
}

void foreach_lerp_scalar_vulkan_(at::TensorList self, at::TensorList end, const at::Scalar& weight)
{
    if (!can_use_multi_tensor({self, end}, {weight})) return at::native::foreach_tensor_lerp_list_kernel_slow_(self, end, weight);
    dispatch_foreach_shader(ForeachOp::LERP, {self, end}, {}, ForeachScalar::PUSHED, weight);
}

std::vector<at::Tensor> foreach_addcmul_scalar_vulkan(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, const at::Scalar& value)
{
    if (!can_use_multi_tensor({self, tensor1, tensor2}, {value})) return at::native::foreach_tensor_addcmul_scalar_slow(self, tensor1, tensor2, value);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADDCMUL, {self, tensor1, tensor2}, out, ForeachScalar::PUSHED, value);
    return out;
}

void foreach_addcmul_scalar_vulkan_(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, const at::Scalar& value)
{
    if (!can_use_multi_tensor({self, tensor1, tensor2}, {value})) return at::native::foreach_tensor_addcmul_scalar_slow_(self, tensor1, tensor2, value);
    dispatch_foreach_shader(ForeachOp::ADDCMUL, {self, tensor1, tensor2}, {}, ForeachScalar::PUSHED, value);
}

std::vector<at::Tensor> foreach_addcmul_scalarlist_vulkan(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self, tensor1, tensor2}, scalars)) {
        return at::native::foreach_tensor_addcmul_scalarlist_slow(self, tensor1, tensor2, scalars);
    }
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADDCMUL, {self, tensor1, tensor2}, out, ForeachScalar::PER_TENSOR, 0, scalars);
    return out;
}

void foreach_addcmul_scalarlist_vulkan_(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self, tensor1, tensor2}, scalars)) {
        return at::native::foreach_tensor_addcmul_scalarlist_slow_(self, tensor1, tensor2, scalars);
    }
    dispatch_foreach_shader(ForeachOp::ADDCMUL, {self, tensor1, tensor2}, {}, ForeachScalar::PER_TENSOR, 0, scalars);
}

std::vector<at::Tensor> foreach_addcdiv_scalar_vulkan(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, const at::Scalar& value)
{
    if (!can_use_multi_tensor({self, tensor1, tensor2}, {value})) return at::native::foreach_tensor_addcdiv_scalar_slow(self, tensor1, tensor2, value);
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADDCDIV, {self, tensor1, tensor2}, out, ForeachScalar::PUSHED, value);
    return out;
}

void foreach_addcdiv_scalar_vulkan_(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, const at::Scalar& value)
{
    if (!can_use_multi_tensor({self, tensor1, tensor2}, {value})) return at::native::foreach_tensor_addcdiv_scalar_slow_(self, tensor1, tensor2, value);
    dispatch_foreach_shader(ForeachOp::ADDCDIV, {self, tensor1, tensor2}, {}, ForeachScalar::PUSHED, value);
}

std::vector<at::Tensor> foreach_addcdiv_scalarlist_vulkan(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self, tensor1, tensor2}, scalars)) {
        return at::native::foreach_tensor_addcdiv_scalarlist_slow(self, tensor1, tensor2, scalars);
    }
    std::vector<at::Tensor> out = empty_like_list(self);
    dispatch_foreach_shader(ForeachOp::ADDCDIV, {self, tensor1, tensor2}, out, ForeachScalar::PER_TENSOR, 0, scalars);
    return out;
}

void foreach_addcdiv_scalarlist_vulkan_(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, at::ArrayRef<at::Scalar> scalars)
{
    if (scalars.size() != self.size() || !can_use_multi_tensor({self, tensor1, tensor2}, scalars)) {
        return at::native::foreach_tensor_addcdiv_scalarlist_slow_(self, tensor1, tensor2, scalars);
    }
    dispatch_foreach_shader(ForeachOp::ADDCDIV, {self, tensor1, tensor2}, {}, ForeachScalar::PER_TENSOR, 0, scalars);
}

} // namespace

namespace torchvulkan {

// false when the list can't run it
bool foreach_unscale_vulkan_(at::TensorList self, at::Tensor& found_inf, const at::Tensor& inv_scale)
{
    if (!can_use_multi_tensor({self}) || !found_inf.is_privateuseone() || found_inf.device() != self[0].device()) return false;
    dispatch_foreach_shader(ForeachOp::UNSCALE, {self}, {}, ForeachScalar::TENSOR, std::numeric_limits<double>::infinity(), {}, inv_scale, found_inf);
    return true;
}

} // namespace torchvulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
{
    m.impl("_foreach_add.Scalar", &foreach_add_scalar_vulkan);
    m.impl("_foreach_add_.Scalar", &foreach_add_scalar_vulkan_);
    m.impl("_foreach_add.ScalarList", &foreach_add_scalarlist_vulkan);
    m.impl("_foreach_add_.ScalarList", &foreach_add_scalarlist_vulkan_);
    m.impl("_foreach_add.List", &foreach_add_list_vulkan);
    m.impl("_foreach_add_.List", &foreach_add_list_vulkan_);
    m.impl("_foreach_mul.Scalar", &foreach_mul_scalar_vulkan);
    m.impl("_foreach_mul_.Scalar", &foreach_mul_scalar_vulkan_);
    m.impl("_foreach_mul.ScalarList", &foreach_mul_scalarlist_vulkan);
    m.impl("_foreach_mul_.ScalarList", &foreach_mul_scalarlist_vulkan_);
    m.impl("_foreach_mul.List", &foreach_mul_list_vulkan);
    m.impl("_foreach_mul_.List", &foreach_mul_list_vulkan_);
    m.impl("_foreach_div.Scalar", &foreach_div_scalar_vulkan);
    m.impl("_foreach_div_.Scalar", &foreach_div_scalar_vulkan_);
    m.impl("_foreach_div.ScalarList", &foreach_div_scalarlist_vulkan);
    m.impl("_foreach_div_.ScalarList", &foreach_div_scalarlist_vulkan_);
    m.impl("_foreach_div.List", &foreach_div_list_vulkan);
    m.impl("_foreach_div_.List", &foreach_div_list_vulkan_);
    m.impl("_foreach_sqrt", &foreach_sqrt_vulkan);
    m.impl("_foreach_sqrt_", &foreach_sqrt_vulkan_);
    m.impl("_foreach_lerp.Scalar", &foreach_lerp_scalar_vulkan);
    m.impl("_foreach_lerp_.Scalar", &foreach_lerp_scalar_vulkan_);
    m.impl("_foreach_addcmul.Scalar", &foreach_addcmul_scalar_vulkan);
    m.impl("_foreach_addcmul_.Scalar", &foreach_addcmul_scalar_vulkan_);
    m.impl("_foreach_addcmul.ScalarList", &foreach_addcmul_scalarlist_vulkan);
    m.impl("_foreach_addcmul_.ScalarList", &foreach_addcmul_scalarlist_vulkan_);
    m.impl("_foreach_addcdiv.Scalar", &foreach_addcdiv_scalar_vulkan);
    m.impl("_foreach_addcdiv_.Scalar", &foreach_addcdiv_scalar_vulkan_);
    m.impl("_foreach_addcdiv.ScalarList", &foreach_addcdiv_scalarlist_vulkan);
    m.impl("_foreach_addcdiv_.ScalarList", &foreach_addcdiv_scalarlist_vulkan_);
}
