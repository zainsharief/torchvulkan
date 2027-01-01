#include <torch/extension.h>
#include <ATen/ops/scatter_add_meta.h>
#include <ATen/ops/index_add_meta.h>
#include <ATen/ops/index_reduce_meta.h>
#include <ATen/ops/index_copy_meta.h>
#include <ATen/ops/scatter_meta.h>
#include <ATen/ops/scatter_reduce_meta.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/ExpandUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/IndexingUtils.h>
#include <algorithm>
#include <string>
#include <tuple>
#include <vector>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/fallback.h"

namespace torchvulkan {

// whether to add into self with atomics instead of sorting `keys` keys
bool can_index_add(const at::Tensor& self, int64_t keys)
{
    DeviceContext* device = get_device_context(self);
    // atomics add in a different order every run
    if (!device->support_float32_atomic_add || !can_dispatch(device, Kernel::INDEX_ADD, self.scalar_type()) || at::globalContext().deterministicAlgorithms())
        return false;
    // a half self is summed in a float32 copy, which costs about 1/64 of the sort per element
    return self.scalar_type() == at::kFloat || self.numel() / 64 <= keys;
}

// out is a contiguous float32 [..., rows, d], src a contiguous [..., index.numel(), d]; rows outside of out and `skip` add nothing
void dispatch_index_add_shader(const at::Tensor& out, const at::Tensor& src, const at::Tensor& index, int64_t rows, int64_t d, int64_t skip)
{
    if (src.numel() == 0 || out.numel() == 0) return;

    DeviceContext* device = get_device_context(out);
    const uint32_t workgroupSizeX = get_dtype_workgroup_size(at::kFloat, 1, device);

    kernels::IndexAdd::Spec spec{
        .WG_x = workgroupSizeX,
    };

    Bindings io;
    io.reads(out);
    kernels::IndexAdd::Push push{
        .out = io.write(out),
        .src = io.read(src),
        .index = io.read(index),
        .rows = rows,
        .skip = skip,
        .count = static_cast<uint32_t>(src.numel()),
        .n = static_cast<uint32_t>(index.numel()),
        .d = static_cast<uint32_t>(d),
    };

    dispatch_kernel(
        device, ShaderKey{Kernel::INDEX_ADD, src.scalar_type()}, device->default_subgroup_size, spec, push, io, get_group_count(src.numel(), workgroupSizeX));
}

} // namespace torchvulkan

namespace {

enum class ScatterMode {
    DIRECT = 0,
    SUM = 1,
    PROD = 2,
    MEAN = 3,
    AMAX = 4,
    AMIN = 5,
    LAST = 6
};

ScatterMode scatter_mode_from_name(std::string_view reduce)
{
    if (reduce == "sum" || reduce == "add") return ScatterMode::SUM;
    if (reduce == "prod" || reduce == "multiply") return ScatterMode::PROD;
    if (reduce == "mean") return ScatterMode::MEAN;
    if (reduce == "amax") return ScatterMode::AMAX;
    if (reduce == "amin") return ScatterMode::AMIN;
    TORCH_CHECK(false, "reduce argument must be either sum, prod, mean, amax or amin, got ", reduce);
}

void dispatch_scatter_shader(
    const at::Tensor& out,
    const at::Tensor& self,
    const at::Tensor& src,
    const at::Tensor& keys,
    const at::Tensor& order,
    ScatterMode mode,
    bool include_self)
{
    // an empty output has no buffer to address
    uint64_t count = keys.numel();
    if (count == 0 || out.numel() == 0) return;

    DeviceContext* device = get_device_context(out);
    at::ScalarType dtype = out.scalar_type();
    uint32_t workgroupSizeX = get_dtype_workgroup_size(dtype, 1, device);

    kernels::Scatter::Spec spec{
        .MODE = mode,
        .INCLUDE_SELF = include_self,
        .INTEGRAL = at::isIntegralType(dtype, /*includeBool=*/true),
        .WG_x = workgroupSizeX,
    };

    Bindings io;
    kernels::Scatter::Push push{
        .out = io.write(out),
        .self = io.read(self),
        .src = io.read(src),
        .keys = io.read(keys),
        .order = io.read(order),
        .count = count,
    };

    dispatch_kernel(
        device, ShaderKey{torchvulkan::Kernel::SCATTER, dtype}, device->default_subgroup_size, spec, push, io, get_group_count(count, workgroupSizeX), 1, 1);
}

bool can_scatter(int64_t count) { return count < std::numeric_limits<int32_t>::max(); }

bool is_copy(ScatterMode mode)
{
    return mode == ScatterMode::DIRECT || mode == ScatterMode::LAST;
}

at::ScalarType scatter_kernel_dtype(const at::Tensor& self, ScatterMode mode)
{
    at::ScalarType dtype = self.scalar_type();
    if (is_copy(mode)) {
        switch (c10::elementSize(dtype)) {
            case 1: return at::kByte;
            case 2: return at::kShort;
            case 4: return at::kInt;
            default: return at::kLong;
        }
    }
    if (!can_dispatch(get_device_context(self), torchvulkan::Kernel::SCATTER, dtype)) return at::kFloat;
    return dtype;
}

at::Tensor as_kernel_dtype(const at::Tensor& t, at::ScalarType kernel, ScatterMode mode)
{
    if (t.scalar_type() == kernel) return t;
    return is_copy(mode) ? t.view(kernel) : t.to(kernel);
}

// in_place writes into a contiguous self of the kernel's dtype: the kernel touches only the keyed elements
at::Tensor scatter_into(const at::Tensor& self, const at::Tensor& keys, const at::Tensor& src, ScatterMode mode, bool include_self,
                        bool in_place = false)
{
    at::ScalarType dtype = self.scalar_type();
    // complex sums and means are linear: each of the real and imaginary planes on its own
    if (self.is_complex() && (mode == ScatterMode::SUM || mode == ScatterMode::MEAN)) {
        torchvulkan::ComplexParts a = torchvulkan::complex_parts(self), b = torchvulkan::complex_parts(src.to(dtype));
        at::Tensor re = scatter_into(a.re.contiguous(), keys, b.re.contiguous(), mode, include_self);
        at::Tensor im = scatter_into(a.im.contiguous(), keys, b.im.contiguous(), mode, include_self);
        at::Tensor result = torchvulkan::complex_from({re, im}, dtype);
        return in_place ? const_cast<at::Tensor&>(self).copy_(result) : result;
    }
    // complex products as the CPU's: each key's values multiplied in source order, in rounds of one value per key
    // (the r-th value of every key at once, so no round has a duplicate key)
    if (self.is_complex() && mode == ScatterMode::PROD) {
        at::Tensor result = self.contiguous().clone().view({-1});
        at::Tensor flat_keys = keys.reshape({-1}).to(at::kLong);
        at::Tensor values = src.to(dtype).reshape({-1});
        if (flat_keys.numel() == 0) return result.view(self.sizes());
        auto [sorted, order] = at::sort(flat_keys, /*stable=*/true, /*dim=*/0, /*descending=*/false);
        int64_t n = sorted.numel();
        at::Tensor position = at::arange(n, sorted.options());
        at::Tensor starts = at::ones({n}, sorted.options().dtype(at::kBool));
        if (n > 1) starts.narrow(0, 1, n - 1).copy_(at::ne(sorted.narrow(0, 1, n - 1), sorted.narrow(0, 0, n - 1)));
        at::Tensor rank = at::sub(position, std::get<0>(at::cummax(at::where(starts, position, at::zeros_like(position)), 0)));
        int64_t rounds = at::amax(rank).item<int64_t>() + 1;
        for (int64_t r = 0; r < rounds; r++) {
            at::Tensor pick = at::nonzero(at::eq(rank, r)).squeeze(1);
            at::Tensor round_keys = at::index_select(sorted, 0, pick);
            at::Tensor round_values = at::index_select(values, 0, at::index_select(order, 0, pick));
            at::Tensor current = at::index_select(result, 0, round_keys);
            at::Tensor next = (r == 0 && !include_self) ? round_values : at::mul(current, round_values);
            result.index_put_({round_keys}, next);
        }
        return in_place ? const_cast<at::Tensor&>(self).copy_(result.view(self.sizes())) : result.view(self.sizes());
    }
    // a 16-byte element (complex128) copies as its two 8-byte halves: keys 2k and 2k + 1
    if (is_copy(mode) && c10::elementSize(dtype) == 16) {
        at::Tensor halves = self.contiguous().reshape({-1}).view(at::kLong);
        at::Tensor k = keys.reshape({-1}).to(at::kLong);
        at::Tensor pair_keys = at::stack({at::mul(k, 2), at::add(at::mul(k, 2), 1)}, 1).reshape({-1});
        at::Tensor pair_values = src.to(dtype).contiguous().reshape({-1}).view(at::kLong);
        at::Tensor result = scatter_into(halves, pair_keys, pair_values, mode, include_self, in_place && self.is_contiguous());
        if (in_place && self.is_contiguous()) return self;
        return result.view(dtype).view(self.sizes());
    }
    const bool atomic = mode == ScatterMode::SUM && include_self && torchvulkan::can_index_add(self, keys.numel());
    at::ScalarType kernel = atomic ? at::kFloat : scatter_kernel_dtype(self, mode);
    at::Tensor base = as_kernel_dtype(self.contiguous(), kernel, mode);
    bool direct = in_place && self.is_contiguous() && (kernel == dtype || is_copy(mode));
    at::Tensor result = direct ? base : base.clone();
    at::Tensor flat_keys = keys.reshape({-1}).to(at::kLong).contiguous();
    at::Tensor values = src.to(dtype).reshape({-1}).contiguous();
    if (!atomic) values = as_kernel_dtype(values, kernel, mode);
    if (flat_keys.numel() > 0) {
        if (atomic) {
            torchvulkan::dispatch_index_add_shader(result, values, flat_keys, result.numel(), 1);
        } else if (mode == ScatterMode::DIRECT) {
            dispatch_scatter_shader(result, base, values, flat_keys, at::Tensor(), mode, include_self);
        } else {
            auto [sorted, order] = at::sort(flat_keys, /*stable=*/true, /*dim=*/0, /*descending=*/false);
            dispatch_scatter_shader(result, base, values, sorted.contiguous(), order.contiguous(), mode, include_self);
        }
    }
    if (direct) return self;
    at::Tensor typed = kernel == dtype ? result : (is_copy(mode) ? result.view(dtype) : result.to(dtype));
    return in_place ? const_cast<at::Tensor&>(self).copy_(typed.view(self.sizes())) : typed;
}

at::Tensor scatter_keys(const at::Tensor& index, int64_t dim, c10::IntArrayRef shape)
{
    auto strides = c10::contiguous_strides(shape);
    at::Tensor keys = at::mul(index.to(at::kLong), strides[dim]);
    for (int64_t d = 0; d < index.dim(); d++) {
        if (d == dim) continue;
        std::vector<int64_t> view_shape(index.dim(), 1);
        view_shape[d] = index.size(d);
        keys = at::add(keys, at::mul(at::arange(index.size(d), index.options().dtype(at::kLong)).view(view_shape), strides[d]));
    }
    return keys;
}

void check_in_range(const at::Tensor& index_in, int64_t size, const char* message)
{
    if (index_in.numel() == 0) return;
    // only the distinct elements: an expanded index (stride 0) repeats them
    at::Tensor index = index_in;
    for (int64_t d = 0; d < index.dim(); d++) {
        if (index.stride(d) == 0) index = index.narrow(d, 0, 1);
    }
    bool out_of_range = at::logical_or(at::lt(index, 0), at::ge(index, size)).any().item<bool>();
    TORCH_CHECK_INDEX(!out_of_range, message);
}

at::Tensor wrap_negative(const at::Tensor& index, int64_t size)
{
    return at::where(at::lt(index, 0), at::add(index, size), index);
}

// write_self scatters into a contiguous self in place (the in-place ops), instead of into a copy
at::Tensor scatter_along_dim(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src, ScatterMode mode, bool include_self,
                             bool write_self = false)
{
    TORCH_CHECK_INDEX(at::isIntegralType(index.scalar_type(), /*includeBool=*/false), "scatter(): Expected dtype int64 for index");
    int64_t ndim = std::max<int64_t>(self.dim(), 1);
    dim = c10::maybe_wrap_dim(dim, ndim);
    if (index.numel() == 0) return self.clone();
    TORCH_CHECK(std::max<int64_t>(index.dim(), 1) == ndim, "Index tensor must have the same number of dimensions as self tensor");

    at::Tensor s = self.dim() == 0 ? self.reshape({1}) : self;
    at::Tensor idx = index.dim() == 0 ? index.reshape({1}) : index;
    for (int64_t d = 0; d < ndim; d++) {
        if (d != dim) TORCH_CHECK(idx.size(d) <= s.size(d), "Expected index ", idx.sizes(), " to be no larger than self ", s.sizes(), " apart from dimension ", dim);
    }
    std::string message = "index is out of bounds for dimension " + std::to_string(dim) + " with size " + std::to_string(s.size(dim));
    check_in_range(idx, s.size(dim), message.c_str());

    at::Tensor values;
    if (src.dim() == 0) values = src.expand(idx.sizes());
    else {
        at::Tensor src_nd = src.dim() == 0 ? src.reshape({1}) : src;
        for (int64_t d = 0; d < ndim; d++) {
            TORCH_CHECK(idx.size(d) <= src_nd.size(d), "Expected index ", idx.sizes(), " to be no larger than src ", src_nd.sizes());
        }
        values = src_nd.as_strided(idx.sizes(), src_nd.strides(), src_nd.storage_offset());
    }

    if (!can_scatter(idx.numel())) {
        TORCHVULKAN_FALLBACK("This scatter can't run on the Vulkan device. Falling back to CPU.");
        at::Tensor cpu = s.cpu().clone();
        if (mode == ScatterMode::LAST) cpu.scatter_(dim, idx.cpu(), values.cpu());
        else cpu.scatter_reduce_(dim, idx.cpu(), values.cpu(), mode == ScatterMode::SUM ? "sum" : mode == ScatterMode::PROD ? "prod" : mode == ScatterMode::MEAN ? "mean" : mode == ScatterMode::AMAX ? "amax" : "amin", include_self);
        return cpu.to(self.device()).view(self.sizes());
    }

    // a large scatter in slices along another dim: an int64 key per element and its sort would take ~24 bytes each.
    // The slices hit disjoint outputs (an output's key holds that dim's coordinate), so every mode composes exactly
    constexpr int64_t chunk = int64_t(1) << 25;
    int64_t split = -1;
    for (int64_t d = 0; d < ndim; d++) {
        if (d != dim && idx.size(d) > 1 && (split < 0 || idx.size(d) > idx.size(split))) split = d;
    }
    if (idx.numel() > chunk && split >= 0) {
        int64_t per = std::max<int64_t>(1, chunk / (idx.numel() / idx.size(split)));
        int64_t split_stride = c10::contiguous_strides(s.sizes())[split];
        at::Tensor result = write_self ? s : s.contiguous().clone();
        for (int64_t start = 0; start < idx.size(split); start += per) {
            int64_t length = std::min(per, idx.size(split) - start);
            at::Tensor part = idx.narrow(split, start, length);
            at::Tensor keys = at::add(scatter_keys(part, dim, s.sizes()), start * split_stride);
            result = scatter_into(result, keys, values.narrow(split, start, length).contiguous(), mode, include_self, /*in_place=*/true);
            // submitted per slice: one command buffer holding every slice's keys and sort exceeds Metal's working set
            get_device_context(result)->flush();
        }
        return result.view(self.sizes());
    }

    at::Tensor result = scatter_into(s, scatter_keys(idx, dim, s.sizes()), values.contiguous(), mode, include_self, write_self);
    return result.view(self.sizes());
}

bool writes_self(const at::Tensor& self, const at::Tensor& out)
{
    return out.is_same(self) && self.is_contiguous() && self.dim() > 0 && at::has_internal_overlap(self) == at::MemOverlap::No &&
           !self.is_complex() && self.scalar_type() != at::kBool;
}

at::Tensor value_tensor(const at::Scalar& value, const at::Tensor& like)
{
    return at::scalar_tensor(value, like.options());
}

at::Tensor& scatter_src_out_vulkan(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src, at::Tensor& out)
{
    if (writes_self(self, out)) {
        at::Tensor result = scatter_along_dim(self, dim, index, src, ScatterMode::LAST, true, /*write_self=*/true);
        if (!result.storage().is_alias_of(out.storage())) out.copy_(result);
        return out;
    }
    return out.copy_(scatter_along_dim(self, dim, index, src, ScatterMode::LAST, true));
}

at::Tensor scatter_value_vulkan(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value)
{
    return scatter_along_dim(self, dim, index, value_tensor(value, self), ScatterMode::LAST, true);
}

at::Tensor& scatter_reduce_out_vulkan(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src, std::string_view reduce, at::Tensor& out)
{
    if (writes_self(self, out)) {
        at::Tensor result = scatter_along_dim(self, dim, index, src, scatter_mode_from_name(reduce), true, /*write_self=*/true);
        if (!result.storage().is_alias_of(out.storage())) out.copy_(result);
        return out;
    }
    return out.copy_(scatter_along_dim(self, dim, index, src, scatter_mode_from_name(reduce), true));
}

at::Tensor scatter_value_reduce_vulkan(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value, std::string_view reduce)
{
    return scatter_along_dim(self, dim, index, value_tensor(value, self), scatter_mode_from_name(reduce), true);
}

at::Tensor& scatter_add_out_vulkan(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src, at::Tensor& out)
{
    if (writes_self(self, out)) {
        at::Tensor result = scatter_along_dim(self, dim, index, src, ScatterMode::SUM, true, /*write_self=*/true);
        if (!result.storage().is_alias_of(out.storage())) out.copy_(result);
        return out;
    }
    return out.copy_(scatter_along_dim(self, dim, index, src, ScatterMode::SUM, true));
}

at::Tensor scatter_reduce_two_vulkan(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src, std::string_view reduce, bool include_self)
{
    return scatter_along_dim(self, dim, index, src, scatter_mode_from_name(reduce), include_self);
}

at::Tensor index_along_dim(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source, ScatterMode mode, bool include_self,
    bool wrap, bool write_self = false)
{
    TORCH_CHECK_INDEX(index.dim() <= 1, "index_add_(): Index is supposed to be a vector");
    TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt, "index_add_(): Expected dtype int32/int64 for index");
    int64_t ndim = std::max<int64_t>(self.dim(), 1);
    dim = c10::maybe_wrap_dim(dim, ndim);
    at::Tensor s = self.dim() == 0 ? self.reshape({1}) : self;
    at::Tensor idx = index.reshape({-1}).to(at::kLong);
    if (idx.numel() == 0) return self.clone();

    if (wrap) idx = wrap_negative(idx, s.size(dim));
    check_in_range(idx, s.size(dim), "index out of range in self");

    std::vector<int64_t> slice_shape(s.sizes().begin(), s.sizes().end());
    slice_shape[dim] = idx.numel();
    std::vector<int64_t> index_view(ndim, 1);
    index_view[dim] = idx.numel();
    at::Tensor expanded = idx.view(index_view).expand(slice_shape);

    at::Tensor values = source.dim() == 0 && source.numel() == 1 ? source.expand(slice_shape) : source.reshape(slice_shape);
    if (mode == ScatterMode::SUM && include_self && torchvulkan::can_index_add(s, values.numel()) && can_scatter(values.numel())) {
        at::Tensor sums =
            write_self && s.scalar_type() == at::kFloat ? s : s.to(at::kFloat, /*non_blocking=*/false, /*copy=*/true, at::MemoryFormat::Contiguous);
        torchvulkan::dispatch_index_add_shader(
            sums, values.to(s.scalar_type()).contiguous(), idx.contiguous(), s.size(dim), c10::multiply_integers(s.sizes().slice(dim + 1)));
        return sums.to(s.scalar_type()).view(self.sizes());
    }
    at::Tensor result = scatter_into(s, scatter_keys(expanded, dim, s.sizes()), values.contiguous(), mode, include_self);
    return result.view(self.sizes());
}

at::Tensor& index_add_out_vulkan(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source, const at::Scalar& alpha, at::Tensor& out)
{
    bool unit = alpha.isComplex() ? alpha.toComplexDouble() == c10::complex<double>(1.0) : alpha.toDouble() == 1.0;
    at::Tensor scaled = unit ? source : at::mul(source, alpha);
    at::Tensor result = index_along_dim(self, dim, index, scaled, ScatterMode::SUM, true, false, writes_self(self, out));
    return result.storage().is_alias_of(out.storage()) ? out : out.copy_(result);
}

at::Tensor index_copy_vulkan(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source)
{
    return index_along_dim(self, dim, index, source, ScatterMode::LAST, true, false);
}

at::Tensor index_reduce_vulkan(
    const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source, std::string_view reduce, bool include_self)
{
    TORCH_CHECK(reduce == "prod" || reduce == "mean" || reduce == "amax" || reduce == "amin",
        "index_reduce(): Expected reduce to be one of prod, mean, amax or amin but got ", reduce, "."
    );
    return index_along_dim(self, dim, index, source, scatter_mode_from_name(reduce), include_self, false);
}

at::Tensor& write_through_aliases(at::Tensor& self, const at::Tensor& result);

at::Tensor& index_fill_scalar_vulkan_(at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value)
{
    TORCH_CHECK(!value.isComplex() || self.is_complex(), "index_fill_(): Converting complex Scalar to non-complex type is not supported");
    // torch's index_fill_ checks
    bool expanded = at::has_internal_overlap(self) == at::MemOverlap::Yes;
    if (expanded) {
        TORCH_WARN("Use of index_fill_ on expanded tensors is deprecated. Please clone() the tensor before performing this operation. "
                   "This also applies to advanced indexing e.g. tensor[mask] = scalar");
    }
    at::assert_no_overlap(self, index);
    at::Tensor result = index_along_dim(self, dim, index, value_tensor(value, self), ScatterMode::LAST, true, true);
    return expanded ? write_through_aliases(self, result) : self.copy_(result);
}

at::Tensor& index_fill_tensor_vulkan_(at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& value)
{
    TORCH_CHECK(value.dim() == 0, "index_fill_ only supports a 0-dimensional value tensor, but got tensor with ", value.dim(), " dimension(s).");
    return index_fill_scalar_vulkan_(self, dim, index, value.item());
}

// the row-major offsets of a contiguous self's elements that indices select, laid out as advanced indexing lays out
// its result: indexed dims add index * stride, the others an arange at their place. Past 2^24 elements this avoids an
// offset per element of self (16 GiB for a 2^31-element tensor)
at::Tensor indexed_offsets(const at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices)
{
    at::TensorOptions options = self.options().dtype(at::kLong);
    if (self.numel() <= (int64_t(1) << 24) || !self.is_contiguous()) {
        return at::index(at::arange(self.numel(), options).view(self.sizes()), indices);
    }
    c10::List<std::optional<at::Tensor>> masks;
    for (const std::optional<at::Tensor>& index : indices) {
        bool byte = index.has_value() && index->defined() && index->scalar_type() == at::kByte;
        masks.push_back(byte ? std::optional<at::Tensor>(index->to(at::kBool)) : index);
    }
    std::vector<at::Tensor> idx = at::native::expandTensors(self, masks, /*ensure_same_device=*/true);
    idx = at::expand_outplace(idx);
    while (idx.size() < static_cast<size_t>(self.dim())) idx.emplace_back();
    at::Tensor src = self;
    if (!at::native::hasContiguousSubspace(idx)) std::tie(src, idx) = at::native::transposeToFront(self, idx);

    int64_t before = 0, after = 0, indexed = 0;
    std::vector<int64_t> replacement;
    for (size_t d = 0; d < idx.size(); d++) {
        if (idx[d].defined()) { indexed++; replacement = idx[d].sizes().vec(); }
        else if (indexed == 0) before++;
        else after++;
    }
    int64_t rank = before + static_cast<int64_t>(replacement.size()) + after;
    at::Tensor keys;
    auto add = [&keys](const at::Tensor& term) { keys = keys.defined() ? at::add(keys, term) : term; };
    int64_t position = 0;
    for (size_t d = 0; d < idx.size(); d++) {
        int64_t size = src.size(static_cast<int64_t>(d)), stride = src.stride(static_cast<int64_t>(d));
        if (idx[d].defined()) {
            std::vector<int64_t> shape(before, 1);
            shape.insert(shape.end(), replacement.begin(), replacement.end());
            shape.insert(shape.end(), after, 1);
            at::Tensor i = idx[d].to(at::kLong);
            add(at::mul(at::where(at::lt(i, 0), at::add(i, size), i), stride).reshape(shape));
            if (position == before) position += static_cast<int64_t>(replacement.size());
            continue;
        }
        std::vector<int64_t> shape(rank, 1);
        shape[position++] = size;
        add(at::mul(at::arange(size, options), stride).view(shape));
    }
    return keys;
}

// an expanded self (as the CPU's kernel writes it): the last of each set of aliased elements is what remains
at::Tensor& write_through_aliases(at::Tensor& self, const at::Tensor& result)
{
    at::Tensor dst = self, src = result;
    for (int64_t d = 0; d < self.dim(); d++) {
        if (self.stride(d) == 0 && self.size(d) > 1) {
            dst = dst.narrow(d, self.size(d) - 1, 1);
            src = src.narrow(d, self.size(d) - 1, 1);
        }
    }
    dst.copy_(src);
    return self;
}

at::Tensor& index_put_impl_vulkan_(at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices, const at::Tensor& values, bool accumulate, bool /* unsafe */)
{
    // torch's _index_put_impl_ checks
    if (at::has_internal_overlap(self) == at::MemOverlap::Yes) {
        TORCH_WARN("Use of index_put_ on expanded tensors is deprecated. Please clone() the tensor before performing this operation. "
                   "This also applies to advanced indexing e.g. tensor[indices] = tensor");
    }
    at::assert_no_overlap(self, values);
    for (const std::optional<at::Tensor>& index : indices) {
        if (index.has_value() && index->defined()) at::assert_no_overlap(self, *index);
    }
    TORCH_CHECK(values.device() == self.device() || (values.is_cpu() && values.dim() == 0), "Expected all tensors to be on the same device, but found at least two devices, ",
        self.device(), " and ", values.device(), "!");
    if (indices.size() == 0) {
        // no indices index the whole tensor
        TORCH_CHECK(at::is_expandable_to(values.sizes(), self.sizes()), "shape mismatch: value tensor of shape ", values.sizes(),
            " cannot be broadcast to indexing result of shape ", self.sizes());
        return accumulate ? self.add_(values) : self.copy_(values);
    }
    for (size_t i = 0; i < indices.size(); i++) {
        const std::optional<at::Tensor>& index = indices.get(i);
        if (!index.has_value() || !index->defined() || index->scalar_type() == at::kBool || index->scalar_type() == at::kByte) continue;
        int64_t size = self.size(static_cast<int64_t>(i));
        bool out_of_range = index->numel() > 0 && at::logical_or(at::lt(*index, -size), at::ge(*index, size)).any().item<bool>();
        TORCH_CHECK_INDEX(!out_of_range, "index out of bounds for dimension ", i, " with size ", size);
    }

    at::Tensor keys = indexed_offsets(self, indices);
    if (keys.numel() == 0) return self;
    TORCH_CHECK(at::is_expandable_to(values.sizes(), keys.sizes()), "shape mismatch: value tensor of shape ", values.sizes(),
        " cannot be broadcast to indexing result of shape ", keys.sizes()
    );
    if (accumulate && self.scalar_type() == at::kBool) {
        // bool accumulation is an or: sum as int32 and test for nonzero
        at::Tensor sums = normalize_bool(self).to(at::kInt);
        index_put_impl_vulkan_(sums, indices, normalize_bool(values.to(self.device())).to(at::kInt), true, false);
        return self.copy_(at::ne(sums, 0));
    }
    at::Tensor expanded = values.to(self.device(), self.scalar_type()).expand(keys.sizes()).contiguous();
    ScatterMode mode = accumulate ? ScatterMode::SUM : ScatterMode::LAST;
    if (self.is_contiguous() && at::has_internal_overlap(self) == at::MemOverlap::No) {
        scatter_into(self, keys, expanded, mode, true, /*in_place=*/true);
        return self;
    }
    at::Tensor result = scatter_into(self.contiguous(), keys, expanded, mode, true).view(self.sizes());
    return at::has_internal_overlap(self) == at::MemOverlap::Yes ? write_through_aliases(self, result) : self.copy_(result);
}

at::Tensor& put_vulkan_(at::Tensor& self, const at::Tensor& index, const at::Tensor& source, bool accumulate)
{
    at::assert_no_internal_overlap(self);
    at::assert_no_overlap(self, index);
    at::assert_no_overlap(self, source);
    if (!accumulate) at::globalContext().alertNotDeterministic("put_");
    TORCH_CHECK_INDEX(index.scalar_type() == at::kLong, "put_(): Expected a long tensor for index, but got ", index.scalar_type());
    TORCH_CHECK(index.numel() == source.numel(), "put_(): Expected source and index to have the same number of elements, but got source.numel() = ",
        source.numel(), ", index.numel() = ", index.numel()
    );
    if (index.numel() == 0) return self;
    int64_t n = self.numel();
    TORCH_CHECK_INDEX(n > 0, "put_(): Tried to put elements into an empty tensor");
    at::Tensor idx = wrap_negative(index.reshape({-1}), n);
    check_in_range(idx, n, "put_(): index out of range");
    return self.copy_(scatter_into(self, idx, source.reshape({-1}), accumulate ? ScatterMode::SUM : ScatterMode::LAST, true).view(self.sizes()));
}

at::Tensor take_vulkan(const at::Tensor& self, const at::Tensor& index)
{
    TORCH_CHECK_INDEX(index.scalar_type() == at::kLong, "take(): Expected a long tensor for index, but got ", index.scalar_type());
    int64_t n = self.numel();
    if (index.numel() == 0) return at::empty(index.sizes(), self.options());
    TORCH_CHECK_INDEX(n > 0, "take(): tried to take from an empty tensor");
    at::Tensor idx = wrap_negative(index, n);
    check_in_range(idx, n, "take(): index out of range");
    return at::index_select(self.reshape({-1}), 0, idx.reshape({-1})).view(index.sizes());
}

at::Tensor& take_out_vulkan(const at::Tensor& self, const at::Tensor& index, at::Tensor& out)
{
    at::assert_no_internal_overlap(out);
    at::assert_no_overlap(out, index);
    at::assert_no_overlap(out, self);
    return fill_out(out, take_vulkan(self, index));
}

std::tuple<at::Tensor, int64_t> compaction_keys(const at::Tensor& mask)
{
    at::Tensor flat = mask.reshape({-1});
    at::Tensor running = at::sub(at::cumsum(flat, 0, at::kLong), 1);
    int64_t count = flat.numel() == 0 ? 0 : (running[-1].item<int64_t>() + 1);
    return std::make_tuple(at::where(flat, running, at::full_like(running, -1)), count);
}

at::Tensor masked_select_vulkan(const at::Tensor& self, const at::Tensor& mask)
{
    TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_select: expected BoolTensor for mask");
    std::vector<int64_t> shape = at::infer_size(self.sizes(), mask.sizes());
    at::Tensor values = self.expand(shape).contiguous();
    auto [keys, count] = compaction_keys(mask.to(self.device(), at::kBool).expand(shape));
    return scatter_into(at::empty({count}, self.options()), keys, values, ScatterMode::DIRECT, false);
}

at::Tensor& masked_select_out_vulkan(const at::Tensor& self, const at::Tensor& mask, at::Tensor& out)
{
    at::assert_no_internal_overlap(out);
    at::assert_no_overlap(out, self);
    at::assert_no_overlap(out, mask);
    return fill_out(out, masked_select_vulkan(self, mask));
}

at::Tensor& masked_scatter_vulkan_(at::Tensor& self, const at::Tensor& mask, const at::Tensor& source)
{
    TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_scatter_ only supports boolean masks, but got mask with dtype ", mask.scalar_type());
    TORCH_CHECK(self.scalar_type() == source.scalar_type(), "masked_scatter: expected self and source to have same dtypes but got ", self.scalar_type(), " and ", source.scalar_type());
    at::Tensor m = mask.to(self.device()).expand(self.sizes()).reshape({-1});
    if (m.numel() == 0) return self;
    at::Tensor position = at::sub(at::cumsum(m, 0, at::kLong), 1);
    int64_t needed = position[-1].item<int64_t>() + 1;
    TORCH_CHECK(needed <= source.numel(), "Number of elements of source < number of ones in mask");
    if (needed == 0) return self;
    at::Tensor picked = at::index_select(source.reshape({-1}), 0, at::clamp_min(position, 0));
    return self.copy_(at::where(m, picked, self.reshape({-1})).view(self.sizes()));
}

at::Tensor nonzero_vulkan(const at::Tensor& self)
{
    int64_t ndim = self.dim();
    auto [keys, count] = compaction_keys(nonzero_mask(self));
    at::Tensor positions = at::arange(self.numel(), self.options().dtype(at::kLong));
    at::Tensor linear = scatter_into(at::empty({count}, positions.options()), keys, positions, ScatterMode::DIRECT, false);
    if (count == 0) return at::empty({0, ndim}, linear.options());

    std::vector<at::Tensor> coords(ndim);
    at::Tensor rest = linear;
    for (int64_t d = ndim - 1; d >= 0; d--) {
        coords[d] = at::remainder(rest, self.size(d));
        rest = at::floor_divide(rest, self.size(d));
    }
    if (ndim == 0) return at::empty({count, 0}, self.options().dtype(at::kLong));
    // column-major, as the CPU returns it: nonzero().t() (COO indices) is contiguous
    return at::stack(coords, 0).t();
}

at::Tensor& nonzero_out_vulkan(const at::Tensor& self, at::Tensor& out)
{
    TORCH_CHECK(out.scalar_type() == at::kLong, "nonzero: Expected out tensor to have scalar type Long but got scalar type", out.scalar_type());
    TORCH_CHECK(self.device() == out.device(), "nonzero: Expected out tensor to be on the same device as input, but got input on ",
        self.device(), " and out on ", out.device());
    return fill_out(out, nonzero_vulkan(self));
}

at::Tensor nonzero_static_vulkan(const at::Tensor& self, c10::SymInt size_, int64_t fill_value)
{
    int64_t size = size_.guard_int(__FILE__, __LINE__);
    TORCH_CHECK(size >= 0, "nonzero_static: 'size' must be an non-negative integer");
    at::Tensor found = nonzero_vulkan(self);
    int64_t count = std::min(found.size(0), size);
    // column-major like torch's meta function gives every device but the CPU, MPS and XPU
    at::Tensor result = at::empty_strided({size, self.dim()}, {1, size}, found.options());
    if (count > 0) result.narrow(0, 0, count).copy_(found.narrow(0, 0, count));
    if (count < size) result.narrow(0, count, size - count).fill_(fill_value);
    return result;
}

at::Tensor& nonzero_static_out_vulkan(const at::Tensor& self, c10::SymInt size, int64_t fill_value, at::Tensor& out)
{
    TORCH_CHECK(out.scalar_type() == at::kLong, "nonzero_static: Expected out tensor to have scalar type Long but got scalar type", out.scalar_type());
    return fill_out(out, nonzero_static_vulkan(self, size, fill_value));
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("scatter.src_out", &StructuredKernel<&scatter_src_out_vulkan, at::meta::structured_scatter_src>::out);
    m.impl("scatter.value_out", &StructuredKernel<&scatter_value_vulkan, at::meta::structured_scatter_value>::out);
    m.impl("scatter.reduce_out", &StructuredKernel<&scatter_reduce_out_vulkan, at::meta::structured_scatter_reduce>::out);
    m.impl("scatter.value_reduce_out", &StructuredKernel<&scatter_value_reduce_vulkan, at::meta::structured_scatter_value_reduce>::out);
    m.impl("scatter_add.out", &StructuredKernel<&scatter_add_out_vulkan, at::meta::structured_scatter_add>::out);
    m.impl("scatter_reduce.two_out", &StructuredKernel<&scatter_reduce_two_vulkan, at::meta::structured_scatter_reduce_two>::out);
    m.impl("index_add.out", &StructuredKernel<&index_add_out_vulkan, at::meta::structured_index_add>::out);
    m.impl("index_copy.out", &StructuredKernel<&index_copy_vulkan, at::meta::structured_index_copy>::out);
    m.impl("index_reduce.out", &StructuredKernel<&index_reduce_vulkan, at::meta::structured_index_reduce>::out);
    m.impl("index_fill_.int_Scalar", &index_fill_scalar_vulkan_);
    m.impl("index_fill_.int_Tensor", &index_fill_tensor_vulkan_);
    m.impl("_index_put_impl_", &index_put_impl_vulkan_);
    m.impl("put_", &put_vulkan_);
    m.impl("take", &take_vulkan);
    m.impl("take.out", &take_out_vulkan);
    m.impl("masked_select", &masked_select_vulkan);
    m.impl("masked_select.out", &masked_select_out_vulkan);
    m.impl("masked_scatter_", &masked_scatter_vulkan_);
    m.impl("nonzero", &nonzero_vulkan);
    m.impl("nonzero.out", &nonzero_out_vulkan);
    m.impl("nonzero_static", &nonzero_static_vulkan);
    m.impl("nonzero_static.out", &nonzero_static_out_vulkan);
}
