#include <torch/extension.h>
#include <algorithm>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/fallback.h"

namespace {

at::Tensor& fill_scalar_vulkan(
    at::Tensor& self, 
    const at::Scalar& value)
{
    if (self.is_complex() && self.numel() > 0) 
    {
        c10::complex<double> v = value.toComplexDouble();
        at::Tensor pairs = at::view_as_real(self.is_conj() ? self.conj() : self);  // conj() of a conjugate view is the plain one
        pairs.select(-1, 0).fill_(v.real());
        pairs.select(-1, 1).fill_(self.is_conj() ? -v.imag() : v.imag());
        return self;
    }

    for (int64_t d = 0; d < self.dim(); d++) 
    {
        if (self.stride(d) == 0 && self.size(d) > 1) 
        {
            at::Tensor distinct = self.narrow(d, 0, 1);
            fill_scalar_vulkan(distinct, value);
            return self;
        }
    }

    constexpr int64_t chunk = int64_t(1) << 30;
    if (self.is_contiguous() && self.numel() > chunk) 
    {
        at::Tensor flat = self.view({-1});
        for (int64_t start = 0; start < flat.numel(); start += chunk)
        {
            at::Tensor part = flat.narrow(0, start, std::min(chunk, flat.numel() - start));
            fill_scalar_vulkan(part, value);
        }
        return self;
    }

    if (!can_dispatch(get_device_context(self), torchvulkan::Kernel::FILL, self.scalar_type()) && value.equal(0) && !self.is_complex())
    {
        at::ScalarType bits = c10::elementSize(self.scalar_type()) == 1 ? at::kByte
                            : c10::elementSize(self.scalar_type()) == 2 ? at::kShort
                            : c10::elementSize(self.scalar_type()) == 4 ? at::kInt : at::kLong;
        at::Tensor raw = self.view(bits);
        fill_scalar_vulkan(raw, 0);
        return self;
    }

    at::TensorIterator iter = at::TensorIterator::borrowing_nullary_op(self);

    if (iter.numel() == 0) return self;

    if (!can_dispatch(get_device_context(self), torchvulkan::Kernel::FILL, iter.dtype()) || iter.ndim() > MAX_DIMS || !fits_32bit_indexing(iter)) {
        TORCHVULKAN_FALLBACK("Can't fill a ", iter.dtype(), " tensor of this shape on the Vulkan device. Falling back to CPU.");
        self.copy_(at::empty(self.sizes(), self.options().device(at::kCPU)).fill_(value));
        return self;
    }

    DeviceContext* device = get_device_context(self);
    ShaderKey shader_key{torchvulkan::Kernel::FILL, self.scalar_type()};
    IterLayout layout(iter, {0}, self.scalar_type(), get_dtype_vec_size(self.scalar_type()));

    kernels::Fill::Spec spec{
        .NDIM = layout.ndim,
        .IS_CONTIG = layout.contiguous,
        .WG_x = layout.workgroup_size,
    };

    Bindings io;
    kernels::Fill::Push push{
        .tensor = io.write(self),
        .metadata = layout.metadata(),
        .numel = layout.numel,
        .fill_value = PushScalar{value, self.scalar_type()},
    };

    dispatch_kernel(device, shader_key, device->default_subgroup_size, spec, push, io, layout.groups);

    return self;
}

at::Tensor& fill_tensor_vulkan(at::Tensor& self, const at::Tensor& value) 
{
    TORCH_CHECK(value.dim() == 0, "fill_ only supports 0-dimension value tensor but got tensor with ", value.dim(), " dimensions.");
    return fill_scalar_vulkan(self, value.item());
}

at::Tensor& zero_vulkan(at::Tensor& self)
{
    return fill_scalar_vulkan(self, 0);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("fill_.Scalar", &fill_scalar_vulkan);
    m.impl("fill_.Tensor", &fill_tensor_vulkan);
    m.impl("zero_", &zero_vulkan);
}
