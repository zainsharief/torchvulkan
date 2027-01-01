#include <torch/extension.h>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "vulkan/generator.h"

namespace {

std::tuple<at::Tensor, at::Tensor> native_dropout_vulkan(const at::Tensor& input, double p, std::optional<bool> train)
{
    if (input.numel() == 0) {
        return std::make_tuple(input, at::empty_like(input, input.options()));
    }

    if (train.has_value() && !*train) {
        return std::make_tuple(input.clone(), at::ones_like(input, input.options().dtype(at::kBool)));
    }

    double keep_prob = 1.0 - p;
    double scale = keep_prob == 0 ? 0.0 : 1.0 / keep_prob;

    if (!at::isFloatingType(input.scalar_type()) || !can_dispatch(get_device_context(input), torchvulkan::Kernel::DROPOUT, input.scalar_type(), at::kBool) || !fits_32bit_indexing({input})) {
        at::Tensor mask = at::empty_like(input, input.options().dtype(at::kBool));
        mask.bernoulli_(keep_prob);
        return std::make_tuple(input.mul(mask).mul_(scale), mask);
    }

    DeviceContext* device = get_device_context(input);
    at::ScalarType real = random_real_dtype(input.scalar_type());

    // elementwise, so it runs over any dense layout as it is; the output and mask keep the input's (as empty_like does)
    at::Tensor src = input.is_non_overlapping_and_dense() ? input : at::empty_like(input).copy_(input);
    at::Tensor output = at::empty_like(src);
    at::Tensor mask = at::empty_like(src, src.options().dtype(at::kBool));
    uint64_t numel = src.numel();
    uint32_t vecSize = get_dtype_vec_size(src.scalar_type());
    uint32_t workgroupSizeX = get_dtype_workgroup_size(src.scalar_type(), vecSize, device);

    kernels::Dropout::Spec spec{
        .WG_x = workgroupSizeX,
    };

    auto [seed, offset] = VulkanGeneratorImpl::reserve(std::nullopt, src.device().index());

    Bindings io;
    kernels::Dropout::Push push{
        .input = io.read(src),
        .output = io.write(output),
        .mask = io.write(mask),
        .numel = numel,
        .seed = seed,
        .offset = offset,
        .keep_prob = random_real_bits(keep_prob, real),
        .scale = PushScalar{scale, reduce_accumulate_dtype(src.scalar_type())},
    };

    uint64_t threads = (numel + vecSize - 1) / vecSize;
    uint32_t groupX = static_cast<uint32_t>((threads + workgroupSizeX - 1) / workgroupSizeX);

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::DROPOUT, src.scalar_type(), at::kBool}, device->default_subgroup_size, spec, push, io, groupX, 1, 1);

    return std::make_tuple(output, mask);
}

at::Tensor native_dropout_backward_vulkan(const at::Tensor& grad_output, const at::Tensor& mask, double scale)
{
    return grad_output * mask * scale;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("native_dropout", &native_dropout_vulkan);
    m.impl("native_dropout_backward", &native_dropout_backward_vulkan);
}
