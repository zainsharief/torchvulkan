#include <torch/extension.h>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

const int64_t SOFTMAX_MAX_STEPS = 8; // MAX_STEPS in softmax.slang
const uint32_t SOFTMAX_SMEM = 256;    // SOFTMAX_SMEM in softmax.slang
const int64_t SOFTMAX_LONG_ROW = int64_t(1) << 20;
const int64_t SOFTMAX_MAX_ROW = int64_t(1) << 23;

bool can_use_softmax_shader(const at::Tensor& input, torchvulkan::Kernel kernel)
{
    const at::ScalarType dtype = input.scalar_type();
    return (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16) &&
           can_dispatch(get_device_context(input), kernel, dtype) &&
           input.numel() > 0 && input.numel() <= std::numeric_limits<int32_t>::max();
}

// a row takes one workgroup, so a few long rows leave most of the GPU idle, and one too long could reach the dispatch
// watchdog (which can't split a workgroup): those keep the decomposition, which spreads each row over the GPU
bool softmax_fills_gpu(int64_t length, int64_t rows)
{
    return length <= SOFTMAX_MAX_ROW && (length < SOFTMAX_LONG_ROW || rows >= 4);
}

// how softmax.slang's entry points split rows of this length over threads
struct SoftmaxLaunch
{
    uint32_t workgroup;
    uint32_t row_subgroup;
    uint32_t rows_per_group;
    bool subgroup_reduce;
    bool cached; // the row fits in MAX_STEPS steps and is kept in registers
};

SoftmaxLaunch softmax_launch(const DeviceContext* device, int64_t length, int64_t rows, int64_t vec)
{
    // about two steps per thread, from one subgroup (64 without subgroup arithmetic) up to 256 threads a row; past that,
    // with subgroup arithmetic, up to 1024 only while the row is too long to stay in registers (MAX_STEPS steps), so
    // rows up to 1024 x 4 x MAX_STEPS elements (512 x ... on GCN) are read once
    const auto& limits = device->properties.limits;
    // workgroups double, so every cap is a power of two within the device's limits
    uint32_t max_threads = 1;
    while (max_threads * 2 <= std::min({1024u, limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]})) max_threads *= 2;
    const uint32_t threads = std::min(256u, max_threads);
    const uint32_t subgroup = device->default_subgroup_size;
    const bool subgroup_reduce = device->support_subgroup_arithmetic && subgroup >= 4 && subgroup <= threads;
    uint32_t workgroup = subgroup_reduce ? subgroup : std::min(64u, threads);
    while (workgroup < threads && workgroup * vec * 2 < length) workgroup *= 2;
    // wave64-only GPUs (GCN) stop at 512: a 1024-thread workgroup needs four waves on each SIMD, and GFX6/7's compiler
    // (ACO, Mesa 26.2) gives this kernel more registers than four waves can have
    const uint32_t wide = device->min_subgroup_size >= 64 ? 512u : 1024u;
    const uint32_t max_workgroup = subgroup_reduce ? std::min({wide, max_threads, subgroup * SOFTMAX_SMEM}) : threads;
    while (workgroup < max_workgroup && length > workgroup * vec * SOFTMAX_MAX_STEPS) workgroup *= 2;
    // a row that one subgroup takes gets the smallest subgroup that covers it in one step (where the size can be
    // chosen) and shares its workgroup with others, up to 256 threads: short rows are many, and a wide subgroup or a
    // workgroup each made them, not memory, the limit. Without subgroup arithmetic, a row the workgroup takes in two
    // steps gets the fewest threads that do (down to one) and shares the same way
    uint32_t row_subgroup = subgroup;
    uint32_t rows_per_group = 1;
    if (!subgroup_reduce && workgroup * vec * 2 >= length) {
        uint32_t row_threads = 1;
        while (row_threads * vec * 2 < length) row_threads *= 2;
        workgroup = row_threads;
        while (workgroup * 2 <= threads && rows_per_group * 2 <= rows) {
            workgroup *= 2;
            rows_per_group *= 2;
        }
    }
    if (subgroup_reduce && workgroup == subgroup) {
        const uint64_t chunks = (length + vec - 1) / vec;
        while (row_subgroup / 2 >= std::max<uint32_t>(device->min_subgroup_size, 4) && row_subgroup / 2 >= chunks) row_subgroup /= 2;
        workgroup = row_subgroup;
        // a smaller required subgroup size allows fewer threads (pinned_fits only covers the largest)
        while (workgroup * 2 <= threads && rows_per_group * 2 <= rows && fits_workgroup_size(device, workgroup * 2, row_subgroup)) {
            workgroup *= 2;
            rows_per_group *= 2;
        }
    }
    const int64_t row_threads = workgroup / rows_per_group;
    const int64_t steps = (length + row_threads * vec - 1) / (row_threads * vec);
    return {workgroup, row_subgroup, rows_per_group, subgroup_reduce, steps <= SOFTMAX_MAX_STEPS};
}

} // namespace

std::optional<at::Tensor> torchvulkan::softmax_shader(const at::Tensor& self, int64_t dim, bool half_to_float, bool log)
{
    if (!can_use_softmax_shader(self, torchvulkan::Kernel::SOFTMAX)) return std::nullopt;
    dim = c10::maybe_wrap_dim(dim, self.dim());
    const int64_t length = self.dim() == 0 ? 1 : self.size(dim);
    const int64_t rows = self.numel() / length;
    if (!softmax_fills_gpu(length, rows)) return std::nullopt;
    const bool last = self.dim() == 0 || dim == self.dim() - 1;
    at::Tensor input = (last ? self : self.movedim(dim, -1)).contiguous();
    const bool out_accum = half_to_float && input.scalar_type() != at::kFloat;
    at::Tensor out = at::empty(input.sizes(), input.options().dtype(out_accum ? at::kFloat : input.scalar_type()));

    DeviceContext* device = get_device_context(input);
    const int64_t vec = get_dtype_vec_size(input.scalar_type());
    const SoftmaxLaunch l = softmax_launch(device, length, rows, vec);
    const bool emulated = device->dtype_mode[static_cast<size_t>(input.scalar_type())] == torchvulkan::DtypeMode::EMULATED;
    const uint64_t in_bytes = vec * input.element_size(), out_bytes = vec * out.element_size();
    const bool vec_aligned = !emulated && length % vec == 0 && get_tensor_address(input) % in_bytes == 0 &&
                             get_output_address(out) % out_bytes == 0;
    SpecializationBuilder spd{};
    spd.push(l.workgroup)
        .push(uint32_t(log))
        .push(uint32_t(out_accum))
        .push(uint32_t(l.subgroup_reduce))
        .push(uint32_t(vec_aligned))
        .push(uint32_t(l.cached))
        .push(l.rows_per_group)
        .push(uint32_t(emulated));
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(input))
        .push(get_output_address(out))
        .push(uint32_t(rows))
        .push(uint32_t(length));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::SOFTMAX, input.scalar_type()},
        l.row_subgroup,
        spd.build(),
        pcs.build(),
        /* read = */ {input},
        /* write = */ {out},
        static_cast<uint32_t>((rows + l.rows_per_group - 1) / l.rows_per_group), 1, 1
    );
    return last ? out : out.movedim(-1, dim).contiguous();
}

std::optional<at::Tensor> torchvulkan::softmax_backward_shader(
    const at::Tensor& grad_output, const at::Tensor& output, int64_t dim, at::ScalarType input_dtype, bool log)
{
    // grad and output in the input's dtype (half_to_float runs keep the decomposition)
    const at::ScalarType dtype = grad_output.scalar_type();
    if (output.scalar_type() != dtype || input_dtype != dtype || !grad_output.sizes().equals(output.sizes())) return std::nullopt;
    if (!can_use_softmax_shader(grad_output, torchvulkan::Kernel::SOFTMAX_BACKWARD)) return std::nullopt;
    dim = c10::maybe_wrap_dim(dim, grad_output.dim());
    const int64_t length = grad_output.dim() == 0 ? 1 : grad_output.size(dim);
    const int64_t rows = grad_output.numel() / length;
    if (!softmax_fills_gpu(length, rows)) return std::nullopt;
    const bool last = grad_output.dim() == 0 || dim == grad_output.dim() - 1;
    at::Tensor g = (last ? grad_output : grad_output.movedim(dim, -1)).contiguous();
    at::Tensor y = (last ? output : output.movedim(dim, -1)).contiguous();
    at::Tensor out = at::empty(g.sizes(), g.options());

    DeviceContext* device = get_device_context(g);
    const int64_t vec = get_dtype_vec_size(dtype);
    const SoftmaxLaunch l = softmax_launch(device, length, rows, vec);
    const bool emulated = device->dtype_mode[static_cast<size_t>(dtype)] == torchvulkan::DtypeMode::EMULATED;
    const uint64_t bytes = vec * g.element_size();
    const bool vec_aligned = !emulated && length % vec == 0 && get_tensor_address(g) % bytes == 0 &&
                             get_tensor_address(y) % bytes == 0 && get_output_address(out) % bytes == 0;
    SpecializationBuilder spd{};
    spd.push(l.workgroup)
        .push(uint32_t(log))
        .push(uint32_t(0))
        .push(uint32_t(l.subgroup_reduce))
        .push(uint32_t(vec_aligned))
        .push(uint32_t(l.cached))
        .push(l.rows_per_group)
        .push(uint32_t(emulated));
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(g))
        .push(get_tensor_address(y))
        .push(get_output_address(out))
        .push(uint32_t(rows))
        .push(uint32_t(length));
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::SOFTMAX_BACKWARD, dtype},
        l.row_subgroup,
        spd.build(),
        pcs.build(),
        /* read = */ {g, y},
        /* write = */ {out},
        static_cast<uint32_t>((rows + l.rows_per_group - 1) / l.rows_per_group), 1, 1
    );
    return last ? out : out.movedim(-1, dim).contiguous();
}
