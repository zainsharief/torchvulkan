#include <torch/extension.h>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

const int64_t SOFTMAX_MAX_STEPS = 8; // MAX_STEPS in softmax.slang
const uint32_t SOFTMAX_SMEM = 256;    // SOFTMAX_SMEM in softmax.slang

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
    // about two steps per thread, from one subgroup (64 without subgroup arithmetic) up to 256 threads a row; past that,
    // with subgroup arithmetic, up to 1024 only while the row is too long to stay in registers (MAX_STEPS steps), so
    // rows up to 1024 x 4 x MAX_STEPS elements (512 x ... on GCN) are read once
    const int64_t vec = get_dtype_vec_size(input.scalar_type());
    const auto& limits = device->properties.limits;
    const uint32_t subgroup = device->default_subgroup_size;
    const bool subgroup_reduce = device->support_subgroup_arithmetic && subgroup >= 4 && subgroup <= 256;
    uint32_t workgroup = subgroup_reduce ? subgroup : 64;
    while (workgroup < 256 && workgroup * vec * 2 < length) workgroup *= 2;
    // wave64-only GPUs (GCN) stop at 512: a 1024-thread workgroup needs four waves on each SIMD, and GFX6/7's compiler
    // (ACO, Mesa 26.2) gives this kernel more registers than four waves can have
    const uint32_t wide = device->min_subgroup_size >= 64 ? 512u : 1024u;
    const uint32_t max_workgroup = subgroup_reduce
        ? std::min({wide, limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0], subgroup * SOFTMAX_SMEM})
        : 256;
    while (workgroup < max_workgroup && length > workgroup * vec * SOFTMAX_MAX_STEPS) workgroup *= 2;
    // a row that one subgroup takes gets the smallest subgroup that covers it in one step (where the size can be
    // chosen) and shares its workgroup with others, up to 256 threads: short rows are many, and a wide subgroup or a
    // workgroup each made them, not memory, the limit
    uint32_t row_subgroup = subgroup;
    uint32_t rows_per_group = 1;
    if (subgroup_reduce && workgroup == subgroup) {
        const uint64_t chunks = (length + vec - 1) / vec;
        while (row_subgroup / 2 >= std::max<uint32_t>(device->min_subgroup_size, 4) && row_subgroup / 2 >= chunks) row_subgroup /= 2;
        workgroup = row_subgroup;
        while (workgroup * 2 <= 256 && rows_per_group * 2 <= rows) {
            workgroup *= 2;
            rows_per_group *= 2;
        }
    }
    const int64_t row_threads = workgroup / rows_per_group;
    const int64_t steps = (length + row_threads * vec - 1) / (row_threads * vec);
    const uint64_t in_bytes = vec * input.element_size(), out_bytes = vec * out.element_size();
    const bool vec_aligned = length % vec == 0 && get_tensor_address(input) % in_bytes == 0 &&
                             get_output_address(out) % out_bytes == 0;
    SpecializationBuilder spd{};
    spd.push(workgroup)
        .push(uint32_t(log))
        .push(uint32_t(out_accum))
        .push(uint32_t(subgroup_reduce))
        .push(uint32_t(vec_aligned))
        .push(uint32_t(steps <= SOFTMAX_MAX_STEPS))
        .push(rows_per_group);
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(input))
        .push(get_output_address(out))
        .push(uint32_t(rows))
        .push(uint32_t(length));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::SOFTMAX, input.scalar_type()},
        row_subgroup,
        spd.build(),
        pcs.build(),
        /* read = */ {input},
        /* write = */ {out},
        static_cast<uint32_t>((rows + rows_per_group - 1) / rows_per_group), 1, 1
    );
    return last ? out : out.movedim(-1, dim).contiguous();
}
