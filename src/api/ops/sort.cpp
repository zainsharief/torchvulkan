#include <torch/extension.h>
#include <ATen/ops/topk_meta.h>
#include <ATen/ops/sort_meta.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <limits>
#include <tuple>
#include <vector>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/fallback.h"

namespace {

const int64_t SORT_BLOCK = 1024; // must match SORT_BLOCK in sort.slang

std::optional<std::tuple<at::Tensor, at::Tensor>> dispatch_sort_shader(const at::Tensor& lines, bool descending)
{
    DeviceContext* device = get_device_context(lines);
    int64_t L = lines.size(0);
    int64_t n = lines.size(1);
    int64_t padded = 1;
    while (padded < n) padded <<= 1;

    if (!can_dispatch(device, torchvulkan::Kernel::SORT, lines.scalar_type()) || L * padded > std::numeric_limits<int32_t>::max()) return std::nullopt;

    // two copies of the keys and positions: each step reads one and writes the other
    at::Tensor keys[2] = {at::empty({L, padded}, lines.options()), at::empty({L, padded}, lines.options())};
    at::Tensor positions[2] = {at::empty({L, padded}, lines.options().dtype(at::kLong)), at::empty({L, padded}, lines.options().dtype(at::kLong))};
    int current = 0;
    const uint64_t numel = static_cast<uint64_t>(L * padded);

    auto step = [&](int64_t block, int64_t distance) {
        int next = 1 - current;
        uint32_t workgroupSizeX = get_dtype_workgroup_size(lines.scalar_type(), 1, device);
        kernels::Sort::Spec spec{
            .WG_x = workgroupSizeX,
            .DESCENDING = descending,
        };

        Bindings io;
        kernels::Sort::Push push{
            .keys_in = io.read(keys[current]),
            .positions_in = io.read(positions[current]),
            .keys_out = io.write(keys[next]),
            .positions_out = io.write(positions[next]),
            .threads = numel / 2,
            .n = static_cast<uint32_t>(n),
            .padded = static_cast<uint32_t>(padded),
            .block = static_cast<uint32_t>(block),
            .distance = static_cast<uint32_t>(distance),
        };

        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::SORT, lines.scalar_type()}, device->default_subgroup_size, spec, push, io,
            get_group_count(numel / 2, workgroupSizeX));
        current = next;
    };

    // every step under SORT_BLOCK, a workgroup per SORT_BLOCK keys; load starts from the input
    auto sort_blocks = [&](int64_t block, bool load) {
        int next = load ? current : 1 - current;
        kernels::SortBlocks::Spec spec{
            .WG_x = std::min(256u, device->properties.limits.maxComputeWorkGroupInvocations),
            .DESCENDING = descending,
            .LOAD = load,
        };

        Bindings io;
        kernels::SortBlocks::Push push{
            .keys_in = io.read(load ? lines : keys[current]),
            .positions_in = load ? 0 : io.read(positions[current]),
            .keys_out = io.write(keys[next]),
            .positions_out = io.write(positions[next]),
            .numel = numel,
            .n = static_cast<uint32_t>(n),
            .padded = static_cast<uint32_t>(padded),
            .block = static_cast<uint32_t>(block),
        };

        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::SORT_BLOCKS, lines.scalar_type()}, device->default_subgroup_size, spec, push, io,
            get_group_count(numel, static_cast<uint32_t>(SORT_BLOCK)));
        current = next;
    };

    sort_blocks(std::min(padded, SORT_BLOCK), /*load=*/true);
    for (int64_t block = 2 * SORT_BLOCK; block <= padded; block <<= 1) {
        for (int64_t distance = block >> 1; distance >= SORT_BLOCK; distance >>= 1) step(block, distance);
        sort_blocks(block, /*load=*/false);
    }

    return std::make_tuple(keys[current].narrow(1, 0, n), positions[current].narrow(1, 0, n));
}

void check_selectable(const at::Tensor& self, const char* name)
{
    at::ScalarType dtype = self.scalar_type();
    TORCH_CHECK_NOT_IMPLEMENTED(dtype != at::kBool && !at::isComplexType(dtype), "\"", name, "\" not implemented for '", dtype, "'");
}

std::tuple<at::Tensor, at::Tensor> sort_along(const at::Tensor& self, int64_t dim, bool descending)
{
    if (self.dim() == 0) return std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong)));

    dim = c10::maybe_wrap_dim(dim, self.dim());
    int64_t n = self.size(dim);
    if (self.numel() == 0 || n == 1) {
        return std::make_tuple(self.clone(), at::zeros(self.sizes(), self.options().dtype(at::kLong)));
    }

    at::Tensor moved = self.movedim(dim, -1).contiguous();
    at::Tensor lines = moved.view({-1, n});

    auto sorted = dispatch_sort_shader(lines, descending);
    if (!sorted.has_value()) {
        TORCHVULKAN_FALLBACK("A ", self.scalar_type(), " sort of this size can't run on the Vulkan device. Falling back to CPU.");
        auto [values, indices] = at::sort(self.cpu(), /*stable=*/true, dim, descending);
        return std::make_tuple(values.to(self.device()), indices.to(self.device()));
    }

    auto [values, indices] = *sorted;
    return std::make_tuple(values.reshape(moved.sizes()).movedim(-1, dim), indices.reshape(moved.sizes()).movedim(-1, dim));
}

std::tuple<at::Tensor&, at::Tensor&> sort_stable_out_vulkan(
    const at::Tensor& self,
    std::optional<bool> /* stable */,
    int64_t dim,
    bool descending,
    at::Tensor& values,
    at::Tensor& indices)
{
    auto [sorted_values, sorted_indices] = sort_along(normalize_bool(self), dim, descending);
    values.copy_(sorted_values);
    indices.copy_(sorted_indices);
    return std::forward_as_tuple(values, indices);
}

std::tuple<at::Tensor&, at::Tensor&> topk_out_vulkan(
    const at::Tensor& self,
    c10::SymInt k_,
    int64_t dim,
    bool largest,
    bool /* sorted */,
    at::Tensor& values,
    at::Tensor& indices)
{
    int64_t k = k_.guard_int(__FILE__, __LINE__);
    int64_t d = c10::maybe_wrap_dim(dim, self.dim(), /*wrap_scalar=*/true);

    auto [sorted_values, sorted_indices] = sort_along(self, d, /*descending=*/largest);
    if (self.dim() > 0) {
        sorted_values = sorted_values.narrow(d, 0, k);
        sorted_indices = sorted_indices.narrow(d, 0, k);
    }
    values.copy_(sorted_values);
    indices.copy_(sorted_indices);
    return std::forward_as_tuple(values, indices);
}

std::tuple<at::Tensor, at::Tensor> select_sorted(const at::Tensor& sorted, const at::Tensor& order, int64_t dim, const at::Tensor& position, bool keepdim)
{
    at::Tensor values = at::gather(sorted, dim, position);
    at::Tensor indices = at::gather(order, dim, position);
    if (!keepdim) {
        values = values.squeeze(dim);
        indices = indices.squeeze(dim);
    }
    return std::make_tuple(values, indices);
}

at::Tensor nan_count(const at::Tensor& self, int64_t dim)
{
    if (!at::isFloatingType(self.scalar_type())) return at::zeros({}, self.options().dtype(at::kLong));
    return at::sum(at::isnan(self), {dim}, /*keepdim=*/true, at::kLong);
}

// the stable sort orders ties by position and NaNs last, which is the element the CPU's selection returns
std::tuple<at::Tensor, at::Tensor> median_along(const at::Tensor& self, int64_t dim, bool keepdim, bool ignore_nan, const char* name)
{
    check_selectable(self, name);
    if (self.dim() == 0) return std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong)));
    int64_t d = c10::maybe_wrap_dim(dim, self.dim());
    int64_t n = self.size(d);
    TORCH_CHECK_INDEX(n > 0, name, "(): Expected reduction dim ", d, " to have non-zero size.");

    auto [sorted, order] = sort_along(self, d, /*descending=*/false);
    at::Tensor nans = nan_count(self, d);
    std::vector<int64_t> kept_shape(self.sizes().begin(), self.sizes().end());
    kept_shape[d] = 1;

    at::Tensor position;
    if (ignore_nan) {
        at::Tensor valid = at::rsub(nans, n);
        position = at::clamp_min(at::floor_divide(at::sub(valid, 1), 2), 0);
    } else {
        position = at::where(at::gt(nans, 0), at::rsub(nans, n), at::full_like(nans, (n - 1) / 2));
    }
    return select_sorted(sorted, order, d, position.expand(kept_shape).contiguous(), keepdim);
}

std::tuple<at::Tensor&, at::Tensor&> median_dim_values_vulkan(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    return fill_outs(median_along(self, dim, keepdim, /*ignore_nan=*/false, "median"), values, indices);
}

std::tuple<at::Tensor&, at::Tensor&> nanmedian_dim_values_vulkan(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    return fill_outs(median_along(self, dim, keepdim, /*ignore_nan=*/true, "nanmedian"), values, indices);
}

at::Tensor median_all(const at::Tensor& self, bool ignore_nan, const char* name)
{
    if (self.numel() == 0) {
        TORCH_CHECK(at::isFloatingType(self.scalar_type()), name, "() is not implemented for empty integer tensors");
        return at::full({}, std::numeric_limits<double>::quiet_NaN(), self.options());
    }
    return std::get<0>(median_along(self.reshape({-1}), 0, /*keepdim=*/false, ignore_nan, name));
}

at::Tensor median_vulkan(const at::Tensor& self)
{
    return median_all(self, /*ignore_nan=*/false, "median");
}

at::Tensor nanmedian_vulkan(const at::Tensor& self)
{
    return median_all(self, /*ignore_nan=*/true, "nanmedian");
}

std::tuple<at::Tensor&, at::Tensor&> kthvalue_values_vulkan(const at::Tensor& self, int64_t k, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    int64_t d = c10::maybe_wrap_dim(dim, self.dim(), /*wrap_scalar=*/true);
    int64_t n = self.dim() == 0 ? 1 : self.size(d);
    TORCH_CHECK_INDEX(self.dim() == 0 || n > 0, "kthvalue(): Expected reduction dim ", d, " to have non-zero size.");
    TORCH_CHECK(k >= 1 && k <= n, "kthvalue(): selected number k out of range for dimension ", d);
    at::assert_no_overlap(self, values);
    check_selectable(self, "kthvalue");
    if (self.dim() == 0) return fill_outs(std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong))), values, indices);

    auto [sorted, order] = sort_along(self, d, /*descending=*/false);
    std::vector<int64_t> kept_shape(self.sizes().begin(), self.sizes().end());
    kept_shape[d] = 1;
    at::Tensor position = at::full(kept_shape, k - 1, self.options().dtype(at::kLong));
    return fill_outs(select_sorted(sorted, order, d, position, keepdim), values, indices);
}

// the most frequent value, the smallest on a tie, at the index of its last occurrence
std::tuple<at::Tensor, at::Tensor> mode_vulkan(const at::Tensor& self_, int64_t dim, bool keepdim)
{
    at::Tensor self = normalize_bool(self_);
    if (self.dim() == 0) return std::make_tuple(self.clone(), at::zeros({}, self.options().dtype(at::kLong)));
    int64_t d = c10::maybe_wrap_dim(dim, self.dim());
    int64_t n = self.size(d);
    TORCH_CHECK_INDEX(n > 0, "mode(): Expected reduction dim ", d, " to have non-zero size.");

    auto [sorted, order] = sort_along(self, d, /*descending=*/false);
    at::Tensor s = sorted.movedim(d, -1).contiguous();
    at::Tensor o = order.movedim(d, -1).contiguous();

    at::Tensor first = at::ones(s.sizes().vec(), s.options().dtype(at::kBool)).narrow(-1, 0, 1);
    at::Tensor starts = n == 1 ? first : at::cat({first, at::ne(s.narrow(-1, 1, n - 1), s.narrow(-1, 0, n - 1))}, -1);
    at::Tensor last = first.clone();
    at::Tensor ends = n == 1 ? last : at::cat({starts.narrow(-1, 1, n - 1), last}, -1);

    std::vector<int64_t> position_shape(s.dim(), 1);
    position_shape.back() = n;
    at::Tensor positions = at::arange(n, s.options().dtype(at::kLong)).view(position_shape).expand(s.sizes());
    at::Tensor run_start = std::get<0>(at::cummax(at::where(starts, positions, at::zeros_like(positions)), -1));
    at::Tensor run_length = at::where(ends, at::add(at::sub(positions, run_start), 1), at::zeros_like(positions));

    at::Tensor best = at::argmax(run_length, -1, /*keepdim=*/true);
    at::Tensor values = at::gather(s, -1, best).squeeze(-1);
    at::Tensor indices = at::gather(o, -1, best).squeeze(-1);
    if (keepdim) {
        values = values.unsqueeze(d);
        indices = indices.unsqueeze(d);
    }
    return std::make_tuple(values, indices);
}

// torch's mode.values takes only CPU, CUDA and XPU tensors
std::tuple<at::Tensor&, at::Tensor&> mode_out_vulkan(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& values, at::Tensor& indices)
{
    TORCH_CHECK(values.device() == self.device(), "expected device '", self.device(), "' but got '", values.device(), "' for values output");
    TORCH_CHECK(indices.device() == self.device(), "expected device '", self.device(), "' but got '", indices.device(), "' for indices output");
    TORCH_CHECK(values.scalar_type() == self.scalar_type(), "expected scalar type '", self.scalar_type(), "' but got '", values.scalar_type(),
        "' for values output");
    TORCH_CHECK(indices.scalar_type() == at::kLong, "expected scalar type 'Long' but got '", indices.scalar_type(), "' for indices output");
    return fill_outs(mode_vulkan(self, dim, keepdim), values, indices);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("sort.values_stable", &StructuredKernel<&sort_stable_out_vulkan, at::meta::structured_sort_stable>::out);
    m.impl("topk.values", &StructuredKernel<&topk_out_vulkan, at::meta::structured_topk>::out);
    m.impl("median", &median_vulkan);
    m.impl("median.dim_values", &median_dim_values_vulkan);
    m.impl("nanmedian", &nanmedian_vulkan);
    m.impl("nanmedian.dim_values", &nanmedian_dim_values_vulkan);
    m.impl("kthvalue.values", &kthvalue_values_vulkan);
    m.impl("mode.values", &mode_out_vulkan);
    m.impl("mode", &mode_vulkan);
}
