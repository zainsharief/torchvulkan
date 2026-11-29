#include <torch/extension.h>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

const int64_t SOFTMAX_MAX_STEPS = 8; // MAX_STEPS in softmax.slang

bool can_use_softmax_shader(const at::Tensor& input)
{
    const at::ScalarType dtype = input.scalar_type();
    return (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16) &&
           can_dispatch(get_device_context(input), torchvulkan::Kernel::SOFTMAX, dtype) &&
           input.numel() > 0 && input.numel() <= std::numeric_limits<int32_t>::max();
}

} // namespace

std::optional<at::Tensor> torchvulkan::softmax_shader(const at::Tensor& self, int64_t dim, bool half_to_float, bool log)
{
    if (!can_use_softmax_shader(self)) return std::nullopt;
    dim = c10::maybe_wrap_dim(dim, self.dim());
    const bool last = self.dim() == 0 || dim == self.dim() - 1;
    at::Tensor input = (last ? self : self.movedim(dim, -1)).contiguous();
    const bool out_accum = half_to_float && input.scalar_type() != at::kFloat;
    at::Tensor out = at::empty(input.sizes(), input.options().dtype(out_accum ? at::kFloat : input.scalar_type()));
    const int64_t length = input.dim() == 0 ? 1 : input.size(-1);
    const int64_t rows = input.numel() / length;

    DeviceContext* device = get_device_context(input);
    // about two steps per thread, from one subgroup (64 without subgroup arithmetic) up to 256 threads a row
    const int64_t vec = get_dtype_vec_size(input.scalar_type());
    const uint32_t subgroup = device->default_subgroup_size;
    const bool subgroup_reduce = device->support_subgroup_arithmetic && subgroup > 0 && subgroup <= 256;
    uint32_t workgroup = subgroup_reduce ? subgroup : 64;
    while (workgroup < 256 && workgroup * vec * 2 < length) workgroup *= 2;
    const int64_t steps = (length + workgroup * vec - 1) / (workgroup * vec);
    const uint64_t in_bytes = vec * input.element_size(), out_bytes = vec * out.element_size();
    const bool vec_aligned = length % vec == 0 && get_tensor_address(input) % in_bytes == 0 &&
                             get_output_address(out) % out_bytes == 0;
    SpecializationBuilder spd{};
    spd.push(workgroup)
        .push(uint32_t(log))
        .push(uint32_t(out_accum))
        .push(uint32_t(subgroup_reduce))
        .push(uint32_t(vec_aligned))
        .push(uint32_t(steps <= SOFTMAX_MAX_STEPS));
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(input))
        .push(get_output_address(out))
        .push(uint32_t(rows))
        .push(uint32_t(length));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::SOFTMAX, input.scalar_type()},
        device->default_subgroup_size,
        spd.build(),
        pcs.build(),
        /* read = */ {input},
        /* write = */ {out},
        static_cast<uint32_t>(rows), 1, 1
    );
    return last ? out : out.movedim(-1, dim).contiguous();
}
