#include <torch/extension.h>
#include <algorithm>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

void dispatch_cast_variant(const at::Tensor& src, const at::Tensor& dst);

} // namespace

void torchvulkan::dispatch_cast_shader(const at::Tensor& src, const at::Tensor& dst)
{
    DeviceContext* device = get_device_context(dst);
    if (device->shader_manager->canDispatch(ShaderKey{torchvulkan::Kernel::CAST, src.scalar_type(), dst.scalar_type()})) {
        dispatch_cast_variant(src, dst);
        return;
    }
    // an emulated dtype casts to and from float32 and int64 only, which hold its values exactly
    at::Tensor mid = at::empty(src.sizes(), src.options().dtype(cast_bridge_dtype(src.scalar_type(), dst.scalar_type())).memory_format(at::MemoryFormat::Contiguous));
    dispatch_cast_variant(src, mid);
    dispatch_cast_variant(mid, dst);
}

namespace {

void dispatch_cast_variant(const at::Tensor& src, const at::Tensor& dst)
{
    at::TensorIterator iter = at::TensorIteratorConfig()
        .set_check_mem_overlap(true)
        .check_all_same_dtype(false)
        .add_output(dst)
        .add_const_input(src)
        .build();

    uint64_t numel = iter.numel();
    if (numel == 0) return;
    TORCH_CHECK(
        iter.ndim() <= MAX_DIMS, "torchvulkan [ERROR]: A cast has ", iter.ndim(), " dimensions after coalescing; the cast shader supports ", MAX_DIMS, ".");
    TORCH_CHECK(fits_32bit_indexing(iter), "torchvulkan [ERROR]: A cast of ", numel, " elements is too large for the cast shader's 32-bit indexing.");

    DeviceContext* device = get_device_context(dst);
    ShaderKey shader_key{torchvulkan::Kernel::CAST, src.scalar_type(), dst.scalar_type()};
    IterLayout layout(iter, {1, 0}, dst.scalar_type(), std::min(get_dtype_vec_size(src.scalar_type()), get_dtype_vec_size(dst.scalar_type())));

    kernels::Cast::Spec spec{
        .NDIM = layout.ndim,
        .WG_x = layout.workgroup_size,
        .IS_BOOL_CAST = dst.scalar_type() == at::kBool || src.scalar_type() == at::kBool,
        .IS_CONTIG = layout.contiguous,
    };

    Bindings io;
    kernels::Cast::Push push{
        .tensor_in = io.read(src),
        .tensor_out = io.write(dst),
        .metadata = layout.metadata(),
        .numel = numel,
    };
    dispatch_kernel(device, shader_key, device->default_subgroup_size, spec, push, io, layout.groups);
}

} // namespace
