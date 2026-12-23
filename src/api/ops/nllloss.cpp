#include <torch/extension.h>
#include <ATen/ops/nll_loss_forward_meta.h>
#include <ATen/ops/nll_loss_backward_meta.h>
#include <limits>
#include <tuple>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/fallback.h"

namespace {

enum class NllLossMode : uint32_t {
    FORWARD_GATHER = 0,
    BACKWARD_SCATTER = 1,
    WEIGHT_GATHER = 2
};

void dispatch_nllloss_shader(
    const at::Tensor& in,
    const at::Tensor& target,
    at::Tensor& out,
    NllLossMode mode,
    uint32_t N,
    uint32_t C,
    int64_t ignore_index,
    uint32_t total_threads)
{
    DeviceContext* device = get_device_context(in);
    uint32_t workgroupSizeX = get_dtype_workgroup_size(in.scalar_type(), 1, device);
    ShaderKey shader_key{torchvulkan::Kernel::NLLLOSS, in.scalar_type()};

    kernels::Nllloss::Spec spec{
        .MODE = mode,
        .WG_x = workgroupSizeX,
    };

    Bindings io;
    kernels::Nllloss::Push push{
        .tensor_in = io.read(in),
        .target = io.read(target),
        .tensor_out = io.write(out),
        .ignore_index = ignore_index,
        .N = N,
        .C = C,
    };

    uint32_t groupX = get_group_count(total_threads, workgroupSizeX);
    dispatch_kernel(device, shader_key, device->default_subgroup_size, spec, push, io, groupX, 1, 1);
}

// gathers per-class weight[target[i]] into an [N] tensor (0 where target[i] == ignore_index);
// returns all-ones (except ignored entries) if weight is absent
at::Tensor gather_weight(
    const c10::optional<at::Tensor>& weight,
    const at::Tensor& target_c,
    const at::Tensor& options_like,
    uint32_t N,
    uint32_t C,
    int64_t ignore_index)
{
    at::Tensor weight_c = weight.has_value() && weight->defined()
        ? weight->to(options_like.scalar_type()).contiguous()
        : at::ones({(int64_t)C}, options_like.options());

    at::Tensor gathered = at::empty({(int64_t)N}, options_like.options());
    if (N > 0) dispatch_nllloss_shader(weight_c, target_c, gathered, NllLossMode::WEIGHT_GATHER, N, C, ignore_index, N);
    return gathered;
}

std::tuple<at::Tensor, at::Tensor> nll_loss_forward_vulkan(
    const at::Tensor& self,
    const at::Tensor& target,
    const c10::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index)
{
    if (!can_dispatch(get_device_context(self), torchvulkan::Kernel::NLLLOSS, self.scalar_type()) || self.numel() > std::numeric_limits<int32_t>::max()) {
        TORCHVULKAN_FALLBACK("Vulkan device does not support ", self.scalar_type(), ". Falling back to CPU.");
        c10::optional<at::Tensor> cpu_weight = weight.has_value() && weight->defined() ? c10::optional<at::Tensor>(weight->cpu()) : c10::nullopt;
        auto [cpu_output, cpu_total_weight] = at::nll_loss_forward(self.cpu(), target.cpu(), cpu_weight, reduction, ignore_index);
        return {cpu_output.to(self.device()), cpu_total_weight.to(self.device())};
    }

    bool unbatched = self.dim() == 1;
    at::Tensor input = (unbatched ? self.unsqueeze(0) : self).contiguous();
    at::Tensor target_c = (unbatched ? target.unsqueeze(0) : target).to(at::kLong).contiguous();

    uint32_t N = static_cast<uint32_t>(input.size(0));
    uint32_t C = static_cast<uint32_t>(input.size(1));

    at::Tensor losses = at::empty({(int64_t)N}, input.options());
    if (N > 0) dispatch_nllloss_shader(input, target_c, losses, NllLossMode::FORWARD_GATHER, N, C, ignore_index, N);

    at::Tensor gathered_weight = gather_weight(weight, target_c, input, N, C, ignore_index);
    at::Tensor weighted_losses = at::mul(losses, gathered_weight);
    at::Tensor total_weight = torchvulkan::sum_vulkan(gathered_weight, c10::nullopt);

    at::Tensor output;
    if (reduction == 0) {
        output = unbatched ? weighted_losses.squeeze(0) : weighted_losses;
        if (!unbatched) total_weight = at::zeros({}, total_weight.options());  // unused without a reduction; torch reports 0
    } else if (reduction == 1) output = at::div(torchvulkan::sum_vulkan(weighted_losses, c10::nullopt), total_weight);
    else output = torchvulkan::sum_vulkan(weighted_losses, c10::nullopt);

    return {output, total_weight};
}

at::Tensor nll_loss_backward_vulkan(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    const c10::optional<at::Tensor>& weight,
    int64_t reduction,
    int64_t ignore_index,
    const at::Tensor& total_weight)
{
    if (!can_dispatch(get_device_context(self), torchvulkan::Kernel::NLLLOSS, self.scalar_type()) || self.numel() > std::numeric_limits<int32_t>::max()) {
        TORCHVULKAN_FALLBACK("Vulkan device does not support ", self.scalar_type(), ". Falling back to CPU.");
        c10::optional<at::Tensor> cpu_weight = weight.has_value() && weight->defined() ? c10::optional<at::Tensor>(weight->cpu()) : c10::nullopt;
        at::Tensor cpu_grad_input = at::nll_loss_backward(
            grad_output.cpu(), self.cpu(), target.cpu(), cpu_weight, reduction, ignore_index, total_weight.cpu());
        return cpu_grad_input.to(self.device());
    }

    bool unbatched = self.dim() == 1;
    at::Tensor input = (unbatched ? self.unsqueeze(0) : self).contiguous();
    at::Tensor target_c = (unbatched ? target.unsqueeze(0) : target).to(at::kLong).contiguous();

    uint32_t N = static_cast<uint32_t>(input.size(0));
    uint32_t C = static_cast<uint32_t>(input.size(1));

    at::Tensor gathered_weight = gather_weight(weight, target_c, input, N, C, ignore_index);

    // pre-scale the (possibly 0-dim/broadcast) grad_output + reduction + per-class weight into one [N] tensor,
    // so the shader only has to scatter it back into grad_input.
    at::Tensor grad_out_c = grad_output.to(input.scalar_type());
    at::Tensor per_sample_grad = reduction == 1 ? at::div(grad_out_c, total_weight.to(input.scalar_type())) : grad_out_c;
    per_sample_grad = at::mul(per_sample_grad.expand({(int64_t)N}), gathered_weight);
    per_sample_grad = per_sample_grad.contiguous();

    at::Tensor grad_input = at::empty({(int64_t)N, (int64_t)C}, input.options());
    if (N > 0) dispatch_nllloss_shader(per_sample_grad, target_c, grad_input, NllLossMode::BACKWARD_SCATTER, N, C, ignore_index, N * C);

    return unbatched ? grad_input.squeeze(0) : grad_input;
}

using NllLossForwardOp = StructuredKernel<&nll_loss_forward_vulkan, at::meta::structured_nll_loss_forward>;
using NllLossBackwardOp = StructuredKernel<&nll_loss_backward_vulkan, at::meta::structured_nll_loss_backward>;

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("nll_loss_forward", &NllLossForwardOp::functional);
    m.impl("nll_loss_backward", &NllLossBackwardOp::functional);
    m.impl("nll_loss_forward.output", &NllLossForwardOp::out);
    m.impl("nll_loss_backward.grad_input", &NllLossBackwardOp::out);
}
