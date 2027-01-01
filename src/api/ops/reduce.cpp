#include <torch/extension.h>
#include <ATen/ops/aminmax_meta.h>
#include <ATen/ops/amin_meta.h>
#include <ATen/ops/amax_meta.h>
#include <ATen/ops/all_meta.h>
#include <ATen/ops/any_meta.h>
#include <ATen/ops/hash_tensor_meta.h>
#include <ATen/ops/argmax_meta.h>
#include <ATen/ops/argmin_meta.h>
#include <ATen/ops/mean_meta.h>
#include <ATen/ops/prod_meta.h>
#include <ATen/ops/sum_meta.h>
#include <optional>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <c10/core/MemoryFormat.h>
#include <algorithm>
#include <limits>
#include <tuple>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/fallback.h"

namespace {

enum class ReduceOp {
    SUM = 0,
    AMAX = 1,
    AMIN = 2,
    PROD = 3
};

// must match reduce.slang
constexpr uint32_t ROW_WORKGROUP = 256;

bool reduces_rows(const at::Tensor& self, int64_t dim)
{
    at::ScalarType dtype = self.scalar_type();
    DeviceContext* device = get_device_context(self);
    return (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16) && self.stride(dim) == 1 && self.size(dim) > 1 &&
        can_dispatch(device, torchvulkan::Kernel::REDUCE_ROWS, dtype) && fits_workgroup_size(device, ROW_WORKGROUP, device->default_subgroup_size);
}

void dispatch_reduce_rows_shader(const at::Tensor& self, const at::Tensor& out, int64_t dim, ReduceOp operation, bool accumulate)
{
    DeviceContext* device = get_device_context(self);
    at::ScalarType dtype = self.scalar_type();
    const uint32_t vec = get_dtype_vec_size(dtype);
    const int64_t reduce_size = self.size(dim);
    const int64_t numel_out = out.numel();

    // a few long rows are split into chunks to fill the device
    const int64_t min_chunk = 8192;
    int64_t split = 1;
    if (numel_out < ROW_WORKGROUP && reduce_size >= 2 * min_chunk) split = std::min(ceil_div(ROW_WORKGROUP, numel_out), reduce_size / min_chunk);
    const int64_t chunk = round_up(ceil_div(reduce_size, split), vec);
    split = ceil_div(reduce_size, chunk); // every chunk non-empty

    uint32_t row_threads = 1;
    while (row_threads < ROW_WORKGROUP && row_threads * vec * 4 < chunk) row_threads *= 2;

    bool aligned = get_tensor_address(self) % (vec * self.element_size()) == 0;
    for (int64_t d = 0; d < self.dim(); d++) aligned = aligned && (d == dim || self.size(d) == 1 || self.stride(d) % vec == 0);

    at::Tensor partial = split == 1 ? out : at::empty({numel_out, split}, out.options());

    kernels::ReduceRows::Spec spec{
        .OP_TYPE = operation,
        .NDIM = self.dim(),
        .ACCUM = accumulate,
        .ROW_THREADS = row_threads,
        .ROW_ALIGNED = aligned,
    };

    MetadataBuilder metadataBuilder = get_shape_metadata(out.sizes(), {self.strides()});
    Metadata metadata = metadataBuilder.build();

    Bindings io;
    kernels::ReduceRows::Push push{
        .tensor_in = io.read(self),
        .tensor_out = io.write(partial),
        .metadata = &metadata,
        .numel_out = numel_out,
        .reduce_stride = self.stride(dim),
        .reduce_size = reduce_size,
        .split = split,
        .chunk = chunk,
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::REDUCE_ROWS, dtype}, device->default_subgroup_size, spec, push, io,
        get_group_count(numel_out * split, ROW_WORKGROUP / row_threads));

    if (split > 1) dispatch_reduce_rows_shader(partial, out.view({numel_out, 1}), 1, operation, false);
}

// accumulate: sum a half or bfloat16 tensor into float32
at::Tensor dispatch_reduce_shader(
    const at::Tensor& self, int64_t dim, bool keepdim, ReduceOp operation, double empty_value, bool has_subgroup, bool accumulate = false)
{
    int64_t ndim = self.dim();
    if (ndim == 0) return accumulate ? self.to(at::kFloat) : self.clone();

    dim = c10::maybe_wrap_dim(dim, ndim);
    const bool rows = reduces_rows(self, dim);
    if (accumulate && !rows && self.stride(dim) == 1) {
        return dispatch_reduce_shader(self.to(at::kFloat), dim, keepdim, operation, empty_value, has_subgroup);
    }
    TORCH_CHECK(ndim <= MAX_DIMS, "torchvulkan [ERROR]: Tensor rank (", ndim, ") exceeds the maximum supported (", MAX_DIMS, ").");

    std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end());
    int64_t reduce_size = out_sizes[dim];
    out_sizes[dim] = 1;

    at::Tensor out = at::empty(out_sizes, self.options().dtype(accumulate ? at::kFloat : self.scalar_type()));
    uint64_t numel_out = out.numel();
    if (numel_out == 0) return keepdim ? out : out.squeeze(dim);
    if (reduce_size == 0) {
        out.fill_(empty_value);
        return keepdim ? out : out.squeeze(dim);
    }
    if (rows) {
        dispatch_reduce_rows_shader(self, out, dim, operation, accumulate);
        return keepdim ? out : out.squeeze(dim);
    }

    DeviceContext* device = get_device_context(self);
    at::ScalarType stype = self.scalar_type();
    bool dtype_needs_extended = c10::elementSize(stype) != 4;
    bool dtype_supported_subgroup =
        at::isFloatingType(stype) && stype != at::kBFloat16 && can_dispatch(device, torchvulkan::Kernel::REDUCE_SUBGROUP, stype) &&
        c10::elementSize(stype) <= 4 &&
        (!dtype_needs_extended || device->support_subgroup_extended_types);

    // the subgroup kernel's lanes walk the reduced dim, so only a contiguous one coalesces
    bool use_subgroup = !accumulate && self.stride(dim) == 1 && has_subgroup && device->support_subgroup_arithmetic && device->default_subgroup_size > 0 &&
        dtype_supported_subgroup && reduce_size >= static_cast<int64_t>(device->default_subgroup_size) &&
        numel_out <= static_cast<uint64_t>(device->properties.limits.maxComputeWorkGroupCount[0]);

    uint32_t workgroupSizeX = use_subgroup ? device->default_subgroup_size : get_dtype_workgroup_size(stype, 1, device);

    // a strided reduction's loads coalesce across threads, so each can take a shorter run
    const bool strided = !use_subgroup && self.stride(dim) != 1;
    const uint64_t TARGET_ITEMS = strided ? 1u << 16 : 1u << 14;
    const uint64_t MIN_CHUNK = strided ? 128 : 1024;

    uint64_t split = 1;
    if (numel_out < TARGET_ITEMS && static_cast<uint64_t>(reduce_size) >= 2 * MIN_CHUNK) {
        split = std::min<uint64_t>((TARGET_ITEMS + numel_out - 1) / numel_out, static_cast<uint64_t>(reduce_size) / MIN_CHUNK);
    }
    uint32_t chunk = static_cast<uint32_t>((reduce_size + split - 1) / split);
    split = (reduce_size + chunk - 1) / chunk; // every chunk non-empty

    // must match baseReduceKernel in reduce.slang
    at::Tensor partial = split == 1 ? out
        : strided                   ? at::empty({static_cast<int64_t>(split), static_cast<int64_t>(numel_out)}, out.options())
                                    : at::empty({static_cast<int64_t>(numel_out), static_cast<int64_t>(split)}, out.options());

    torchvulkan::Kernel kernel = use_subgroup ? torchvulkan::Kernel::REDUCE_SUBGROUP : torchvulkan::Kernel::REDUCE;
    int32_t ndim32 = static_cast<int32_t>(ndim);

    MetadataBuilder metadataBuilder = get_shape_metadata(out_sizes, {self.strides()});
    Metadata metadata = metadataBuilder.build();

    Bindings io;
    kernels::Reduce::Push push{
        .tensor_in = io.read(self),
        .tensor_out = io.write(partial),
        .metadata = &metadata,
        .numel_out = numel_out,
        .reduce_stride = static_cast<uint32_t>(self.stride(dim)),
        .reduce_size = static_cast<uint32_t>(reduce_size),
        .split = static_cast<uint32_t>(split),
        .chunk = chunk,
    };

    uint64_t work_items = numel_out * split;
    uint32_t groupX = use_subgroup ? static_cast<uint32_t>(work_items) : get_group_count(work_items, workgroupSizeX);

    if (use_subgroup) {
        kernels::ReduceSubgroup::Spec spec{
            .OP_TYPE = operation,
            .NDIM = ndim32,
            .WG_x = workgroupSizeX,
        };
        dispatch_kernel(device, ShaderKey{kernel, stype}, device->default_subgroup_size, spec, push, io, groupX);
    } else {
        kernels::Reduce::Spec spec{
            .OP_TYPE = operation,
            .NDIM = ndim32,
            .WG_x = workgroupSizeX,
            .ACCUM = accumulate,
        };
        dispatch_kernel(device, ShaderKey{kernel, stype}, device->default_subgroup_size, spec, push, io, groupX);
    }

    if (split > 1) {
        at::Tensor folded = dispatch_reduce_shader(partial, strided ? 0 : 1, false, operation, empty_value, has_subgroup);
        out = folded.view(out_sizes);
    }
    return keepdim ? out : out.squeeze(dim);
}

at::Tensor cpu_reduce_fallback(
    const at::Tensor& cpu_self,
    at::OptionalIntArrayRef dims,
    bool keepdim,
    ReduceOp operation)
{
    at::IntArrayRef dim_ref = dims.has_value() ? *dims : at::IntArrayRef{};
    switch (operation) {
        case ReduceOp::SUM:  return at::sum(cpu_self, dims, keepdim);
        case ReduceOp::AMAX: return at::amax(cpu_self, dim_ref, keepdim);
        case ReduceOp::AMIN: return at::amin(cpu_self, dim_ref, keepdim);
        case ReduceOp::PROD: {
            if (!dims.has_value() || dims->size() == 0) return at::prod(cpu_self);
            std::vector<int64_t> dl;
            for (int64_t d : *dims) dl.push_back(c10::maybe_wrap_dim(d, cpu_self.dim()));
            std::sort(dl.begin(), dl.end(), std::greater<int64_t>());
            at::Tensor r = cpu_self;
            for (int64_t d : dl) r = at::prod(r, d, keepdim);
            return r;
        }
    }
    return at::sum(cpu_self, dims, keepdim);
}

std::vector<int64_t> wrapped_dims(const at::Tensor& self, at::OptionalIntArrayRef dims)
{
    std::vector<int64_t> dim_list;
    if (dims.has_value() && dims->size() > 0) {
        for (int64_t d : *dims) dim_list.push_back(c10::maybe_wrap_dim(d, self.dim()));
    } else {
        for (int64_t d = 0; d < self.dim(); d++) dim_list.push_back(d);
    }
    std::sort(dim_list.begin(), dim_list.end(), std::greater<int64_t>());
    return dim_list;
}

// a complex product along one dim: pairwise halving, log2(n) rounds of complex multiplies
torchvulkan::ComplexParts complex_prod_dim(torchvulkan::ComplexParts z, int64_t dim)
{
    z.re = z.re.movedim(dim, 0);
    z.im = z.im.movedim(dim, 0);
    int64_t n = z.re.size(0);
    if (n == 0) {
        std::vector<int64_t> shape(z.re.sizes().begin() + 1, z.re.sizes().end());
        return {at::ones(shape, z.re.options()), at::zeros(shape, z.im.options())};
    }
    while (n > 1) {
        if (n % 2 == 1) {
            std::vector<int64_t> pad_shape = z.re.sizes().vec();
            pad_shape[0] = 1;
            z.re = at::cat({z.re, at::ones(pad_shape, z.re.options())});
            z.im = at::cat({z.im, at::zeros(pad_shape, z.im.options())});
            n += 1;
        }
        int64_t half = n / 2;
        z = torchvulkan::complex_mul({z.re.narrow(0, 0, half), z.im.narrow(0, 0, half)}, {z.re.narrow(0, half, half), z.im.narrow(0, half, half)});
        n = half;
    }
    return {z.re.select(0, 0), z.im.select(0, 0)};
}

// complex sums reduce the (real, imag) pairs; complex products multiply pairwise (ops/complex.cpp)
std::optional<at::Tensor> complex_reduce(const at::Tensor& self, at::OptionalIntArrayRef dims, bool keepdim, ReduceOp operation)
{
    if (!self.is_complex() || (operation != ReduceOp::SUM && operation != ReduceOp::PROD)) return std::nullopt;
    if (self.dim() == 0) return self.clone();
    std::vector<int64_t> dim_list = wrapped_dims(self, dims);
    if (dim_list.empty()) return self.clone();
    at::Tensor z = self.resolve_conj().resolve_neg();
    if (operation == ReduceOp::SUM) {
        at::Tensor pairs = at::view_as_real(z);
        return unview(at::view_as_complex(at::sum(pairs, dim_list, keepdim).contiguous()));
    }
    torchvulkan::ComplexParts parts = torchvulkan::complex_parts(z);
    for (int64_t d : dim_list) {
        parts = complex_prod_dim(parts, d);
        if (keepdim) {
            parts.re = parts.re.unsqueeze(d);
            parts.im = parts.im.unsqueeze(d);
        }
    }
    return torchvulkan::complex_from(parts, self.scalar_type());
}

at::Tensor reduce_dims_vulkan(
    const at::Tensor& self, at::OptionalIntArrayRef dims, bool keepdim, ReduceOp operation, double empty_value, bool has_subgroup, bool accumulate = false)
{
    // torch's dim checks: at most 64 dims, none repeated
    if (dims.has_value() && dims->size() > 0) at::dim_list_to_bitset(*dims, self.dim());
    std::optional<at::Tensor> complex = complex_reduce(self, dims, keepdim, operation);
    if (complex.has_value()) return *complex;
    // more dims than the kernel takes: the kept dims and the reduced ones each flattened into one, reduced, and shaped back
    bool supported = can_dispatch(get_device_context(self), torchvulkan::Kernel::REDUCE, self.scalar_type());
    if (self.dim() > MAX_DIMS && supported) {
        std::vector<bool> reduced(self.dim(), !(dims.has_value() && dims->size() > 0));
        if (dims.has_value()) for (int64_t d : *dims) reduced[c10::maybe_wrap_dim(d, self.dim())] = true;
        std::vector<int64_t> order, kept_sizes, out_sizes;
        int64_t kept = 1, folded = 1;
        for (int64_t d = 0; d < self.dim(); d++) {
            if (reduced[d]) continue;
            order.push_back(d);
            kept_sizes.push_back(self.size(d));
            kept *= self.size(d);
        }
        for (int64_t d = 0; d < self.dim(); d++) {
            if (!reduced[d]) continue;
            order.push_back(d);
            folded *= self.size(d);
        }
        for (int64_t d = 0; d < self.dim(); d++) out_sizes.push_back(reduced[d] ? 1 : self.size(d));
        at::Tensor flat = self.permute(order).reshape({kept, folded});
        at::Tensor r = reduce_dims_vulkan(flat, at::IntArrayRef{1}, /*keepdim=*/false, operation, empty_value, has_subgroup);
        return unview(r.reshape(keepdim ? out_sizes : kept_sizes));
    }
    if (!supported || self.dim() > MAX_DIMS || !fits_32bit_indexing({self})) {
        TORCHVULKAN_FALLBACK("A ", self.scalar_type(), " reduction of this shape can't run on the Vulkan device. Falling back to CPU.");
        return cpu_reduce_fallback(self.cpu(), dims, keepdim, operation).to(self.device());
    }

    std::vector<int64_t> dim_list;
    if (dims.has_value() && dims->size() > 0) {
        for (int64_t d : *dims) dim_list.push_back(c10::maybe_wrap_dim(d, self.dim()));
    } else {
        for (int64_t d = 0; d < self.dim(); d++) dim_list.push_back(d);
    }

    if (dim_list.empty()) return accumulate ? self.to(at::kFloat) : self.clone();

    // reduce highest dims first so earlier indices stay valid when keepdim=false
    std::sort(dim_list.begin(), dim_list.end(), std::greater<int64_t>());

    at::Tensor result = self;
    for (int64_t d : dim_list) {
        result = dispatch_reduce_shader(result, d, keepdim, operation, empty_value, has_subgroup, accumulate && result.scalar_type() != at::kFloat);
    }
    return unview(result);  // the shader's output reshaped (a full reduction's [1] as []) is still a new tensor
}

// in the accumulation dtype of out_dtype
at::Tensor sum_accumulated(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    bool keepdim,
    at::ScalarType out_dtype)
{
    at::ScalarType acc_dtype = reduce_accumulate_dtype(out_dtype);
    bool fused = acc_dtype == at::kFloat && (self.scalar_type() == at::kHalf || self.scalar_type() == at::kBFloat16) && self.is_privateuseone() &&
        self.dim() <= MAX_DIMS && can_dispatch(get_device_context(self), torchvulkan::Kernel::REDUCE, self.scalar_type()) && fits_32bit_indexing({self});
    at::Tensor acc = fused ? self : self.to(acc_dtype);
    return reduce_dims_vulkan(acc, dim, keepdim, ReduceOp::SUM, 0.0, true, fused);
}

at::Tensor sum_dim_vulkan(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    bool keepdim,
    c10::optional<at::ScalarType> dtype)
{
    at::ScalarType out_dtype = reduce_compute_dtype(self, dtype);
    return sum_accumulated(self, dim, keepdim, out_dtype).to(out_dtype);
}

} // namespace

at::Tensor torchvulkan::sum_vulkan(
    const at::Tensor& self,
    c10::optional<at::ScalarType> dtype)
{
    return sum_dim_vulkan(self, at::OptionalIntArrayRef(), false, dtype);
}

namespace {

at::Tensor amax_vulkan(
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool keepdim)
{
    return reduce_dims_vulkan(normalize_bool(self), dim, keepdim, ReduceOp::AMAX, -std::numeric_limits<double>::infinity(), true);
}

at::Tensor amin_vulkan(
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool keepdim)
{
    return reduce_dims_vulkan(normalize_bool(self), dim, keepdim, ReduceOp::AMIN, std::numeric_limits<double>::infinity(), true);
}

at::Tensor prod_dim_vulkan(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim,
    c10::optional<at::ScalarType> dtype)
{
    at::Tensor self_typed = self.to(reduce_compute_dtype(self, dtype));
    at::ScalarType out_dtype = self_typed.scalar_type();
    at::Tensor acc = self_typed.to(reduce_accumulate_dtype(out_dtype));

    return reduce_dims_vulkan(acc, at::IntArrayRef{dim}, keepdim, ReduceOp::PROD, 1.0, false).to(out_dtype);
}

at::Tensor prod_vulkan(
    const at::Tensor& self,
    c10::optional<at::ScalarType> dtype)
{
    at::Tensor self_typed = self.to(reduce_compute_dtype(self, dtype));
    at::ScalarType out_dtype = self_typed.scalar_type();
    at::Tensor acc = self_typed.to(reduce_accumulate_dtype(out_dtype));

    return reduce_dims_vulkan(acc, at::OptionalIntArrayRef(), false, ReduceOp::PROD, 1.0, false).to(out_dtype);
}

at::Tensor mean_dim_vulkan(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    bool keepdim,
    c10::optional<at::ScalarType> dtype)
{
    at::ScalarType out_dtype = dtype.value_or(self.scalar_type());
    TORCH_CHECK(at::isFloatingType(out_dtype) || at::isComplexType(out_dtype),
        "mean(): could not infer output dtype. ", (dtype.has_value() ? "Optional" : "Input"),
        " dtype must be either a floating point or complex dtype. Got: ", out_dtype
    );
    if (self.dim() == 0) return self.to(out_dtype, /*non_blocking=*/false, /*copy=*/true);  // a new tensor, never self

    int64_t count = 1;
    if (dim.has_value() && dim->size() > 0) {
        for (int64_t d : *dim) count *= self.size(c10::maybe_wrap_dim(d, self.dim()));
    } else {
        count = self.numel();
    }

    at::Tensor summed = sum_accumulated(self, dim, keepdim, out_dtype);
    return at::div(summed, static_cast<double>(count)).to(out_dtype);
}

at::Tensor mean_vulkan(
    const at::Tensor& self,
    c10::optional<at::ScalarType> dtype)
{
    return mean_dim_vulkan(self, at::OptionalIntArrayRef(), false, dtype);
}

enum class ArgOp 
{ 
    ARGMAX = 0, 
    ARGMIN = 1 
};

at::Tensor argreduce(const at::Tensor& self, c10::optional<int64_t> dim, bool keepdim, ArgOp op);

// past 32-bit indexing: reduce chunks of the dim and pick the winning chunk (the first on a tie), or split a kept dim
at::Tensor argreduce_chunked(const at::Tensor& x, int64_t d, ArgOp op)
{
    constexpr int64_t chunk = int64_t(1) << 30;
    int64_t n = x.size(d);
    if (n > chunk) {
        std::vector<at::Tensor> values;
        std::vector<at::Tensor> indices;
        for (int64_t start = 0; start < n; start += chunk) {
            at::Tensor part = x.narrow(d, start, std::min(chunk, n - start));
            at::Tensor i = argreduce(part, d, /*keepdim=*/true, op);
            values.push_back(at::gather(part, d, i));
            indices.push_back(at::add(i, start));
        }
        at::Tensor pick = argreduce(at::cat(values, d), d, /*keepdim=*/true, op);
        return at::gather(at::cat(indices, d), d, pick);
    }

    if (x.numel() <= chunk) return argreduce(x.contiguous(), d, /*keepdim=*/true, op);
    int64_t k = d == 0 ? 1 : 0;
    for (int64_t i = 0; i < x.dim(); i++) {
        if (i != d && x.size(i) > x.size(k)) k = i;
    }
    int64_t step = std::max<int64_t>(1, x.size(k) * chunk / x.numel());
    std::vector<at::Tensor> parts;
    for (int64_t start = 0; start < x.size(k); start += step) {
        parts.push_back(argreduce(x.narrow(k, start, std::min(step, x.size(k) - start)), d, /*keepdim=*/true, op));
    }
    return at::cat(parts, k);
}

at::Tensor argreduce(
    const at::Tensor& self,
    c10::optional<int64_t> dim,
    bool keepdim,
    ArgOp op)
{
    // no dim with keepdim: every dim kept, at size 1
    if (!dim.has_value() && keepdim && self.dim() > 0) {
        std::vector<int64_t> ones(self.dim(), 1);
        return argreduce(self, dim, false, op).reshape(ones);
    }
    at::Tensor x = self;
    bool flatten = !dim.has_value();
    int64_t d = 0;
    if (flatten) {
        x = x.reshape({-1});
        keepdim = false;
    } else {
        d = c10::maybe_wrap_dim(*dim, x.dim());
    }

    // a 0-dim or empty input: the meta kernel raises torch's error or gives the shape, and every index is 0
    if (self.dim() == 0 || self.numel() == 0) {
        at::Tensor meta = self.to(at::kMeta);
        at::Tensor shape = op == ArgOp::ARGMAX ? at::argmax(meta, dim, keepdim) : at::argmin(meta, dim, keepdim);
        return at::zeros(shape.sizes(), self.options().dtype(at::kLong));
    }

    bool supported = can_dispatch(get_device_context(x), torchvulkan::Kernel::ARG_REDUCE, x.scalar_type());
    if (supported && x.dim() <= MAX_DIMS && !fits_32bit_indexing({x})) {
        at::Tensor idx = argreduce_chunked(x, d, op);
        return keepdim ? idx : idx.squeeze(d);
    }
    if (!supported || x.dim() > MAX_DIMS) {
        TORCHVULKAN_FALLBACK("This ", op == ArgOp::ARGMAX ? "argmax" : "argmin", " on ", x.scalar_type(), " can't run on the Vulkan device. Falling back to CPU.");
        at::Tensor cpu = op == ArgOp::ARGMAX ? at::argmax(self.cpu(), dim, keepdim) : at::argmin(self.cpu(), dim, keepdim);
        return cpu.to(self.device());
    }

    int64_t ndim = x.dim();
    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end());
    int64_t reduce_size = out_sizes[d];
    out_sizes[d] = 1;
    int64_t num_lines = reduce_size > 0 ? x.numel() / reduce_size : 0;
    at::Tensor idx = at::empty(out_sizes, x.options().dtype(at::kLong));
    if (num_lines == 0) return keepdim ? idx : idx.squeeze(d);

    DeviceContext* device = get_device_context(x);
    uint32_t workgroupSizeX = get_dtype_workgroup_size(x.scalar_type(), 1, device);
    ShaderKey shader_key{torchvulkan::Kernel::ARG_REDUCE, x.scalar_type()};
    int32_t ndim32 = static_cast<int32_t>(ndim);

    MetadataBuilder metadataBuilder = get_shape_metadata(out_sizes, {x.strides()});
    Metadata metadata = metadataBuilder.build();

    auto dispatch = [&](const at::Tensor& candidates, const at::Tensor& out, int64_t size, int64_t split, int64_t chunk) {
        kernels::ArgReduce::Spec spec{
            .OP_TYPE = op,
            .NDIM = ndim32,
            .WG_x = workgroupSizeX,
            .CANDIDATES = candidates.defined(),
        };
        Bindings io;
        kernels::ArgReduce::Push push{
            .tensor_in = io.read(x),
            .tensor_out = io.write(out),
            .metadata = &metadata,
            .candidates = io.read(candidates),
            .num_lines = static_cast<uint64_t>(num_lines),
            .reduce_stride = static_cast<uint32_t>(x.stride(d)),
            .reduce_size = static_cast<uint32_t>(size),
            .split = static_cast<uint32_t>(split),
            .chunk = static_cast<uint32_t>(chunk),
        };
        dispatch_kernel(
            device, shader_key, device->default_subgroup_size, spec, push, io, get_group_count(static_cast<uint64_t>(num_lines * split), workgroupSizeX));
    };

    // too few lines to fill a GPU: long ones go in about sqrt(n) chunks, then the chunks' winners
    constexpr int64_t few_lines = 1 << 14;
    constexpr int64_t long_line = 512;
    if (num_lines < few_lines && reduce_size >= long_line) {
        int64_t chunk = int64_t(1) << (log2_ceil(reduce_size) / 2);
        int64_t split = ceil_div(reduce_size, chunk);
        at::Tensor candidates = at::empty({split, num_lines}, idx.options());
        dispatch(at::Tensor(), candidates, reduce_size, split, chunk);
        dispatch(candidates, idx, split, 1, split);
    } else {
        dispatch(at::Tensor(), idx, reduce_size, 1, reduce_size);
    }

    return keepdim ? idx : idx.squeeze(d);
}

at::Tensor argmax_vulkan(const at::Tensor& self, c10::optional<int64_t> dim, bool keepdim) { return argreduce(self, dim, keepdim, ArgOp::ARGMAX); }

at::Tensor argmin_vulkan(const at::Tensor& self, c10::optional<int64_t> dim, bool keepdim) { return argreduce(self, dim, keepdim, ArgOp::ARGMIN); }

// NaN counts as nonzero
at::Tensor count_nonzero_along(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim)
{
    return sum_dim_vulkan(nonzero_mask(self), dim, keepdim, at::kLong);
}

// the functional forms are torch's, which call these through the out= variants
at::Tensor any_dim_vulkan(const at::Tensor& self, int64_t dim, bool keepdim) { return at::gt(count_nonzero_along(self, at::IntArrayRef{dim}, keepdim), 0); }

at::Tensor any_all_vulkan(const at::Tensor& self) { return at::gt(count_nonzero_along(self, at::OptionalIntArrayRef(), false), 0); }

at::Tensor all_dim_vulkan(const at::Tensor& self, int64_t dim, bool keepdim)
{
    return at::eq(sum_dim_vulkan(at::logical_not(self), at::IntArrayRef{dim}, keepdim, at::kLong), 0);
}

at::Tensor all_all_vulkan(const at::Tensor& self) { return at::eq(sum_dim_vulkan(at::logical_not(self), at::OptionalIntArrayRef(), false, at::kLong), 0); }

at::Tensor count_nonzero_vulkan(const at::Tensor& self, at::IntArrayRef dim)
{
    return count_nonzero_along(self, dim, false);
}

at::Tensor nansum_vulkan(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim, c10::optional<at::ScalarType> dtype)
{
    at::Tensor x = at::isFloatingType(self.scalar_type()) ? at::where(at::isnan(self), at::zeros_like(self), self) : self;
    return sum_dim_vulkan(x, dim, keepdim, dtype);
}

at::Tensor& nansum_out_vulkan(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim, c10::optional<at::ScalarType> dtype, at::Tensor& out)
{
    return fill_out(out, nansum_vulkan(self, dim, keepdim, dtype));
}

at::Tensor max_vulkan(const at::Tensor& self)
{
    TORCH_CHECK(self.numel() > 0, "max(): Expected reduction dim to be specified for input.numel() == 0. Specify the reduction dim with the 'dim' argument.");
    return amax_vulkan(self, {}, false);
}

at::Tensor min_vulkan(const at::Tensor& self)
{
    TORCH_CHECK(self.numel() > 0, "min(): Expected reduction dim to be specified for input.numel() == 0. Specify the reduction dim with the 'dim' argument.");
    return amin_vulkan(self, {}, false);
}

at::Tensor& max_unary_out_vulkan(const at::Tensor& self, at::Tensor& out)
{
    return fill_out(out, max_vulkan(self));
}

at::Tensor& min_unary_out_vulkan(const at::Tensor& self, at::Tensor& out)
{
    return fill_out(out, min_vulkan(self));
}

std::tuple<at::Tensor, at::Tensor> aminmax_vulkan(const at::Tensor& self, c10::optional<int64_t> dim, bool keepdim)
{
    if (dim.has_value()) return std::make_tuple(amin_vulkan(self, {*dim}, keepdim), amax_vulkan(self, {*dim}, keepdim));
    at::Tensor lo = amin_vulkan(self, {}, false);
    at::Tensor hi = amax_vulkan(self, {}, false);
    if (keepdim) {
        std::vector<int64_t> ones(self.dim(), 1);
        lo = lo.reshape(ones);
        hi = hi.reshape(ones);
    }
    return std::make_tuple(lo, hi);
}

bool equal_vulkan(const at::Tensor& self, const at::Tensor& other)
{
    TORCH_CHECK(self.device() == other.device(), "Cannot compare two tensors on different devices. Got: ", self.device(), " and ", other.device());
    if (!self.sizes().equals(other.sizes())) return false;
    if (self.numel() == 0) return true;
    return sum_dim_vulkan(at::ne(self, other), at::OptionalIntArrayRef(), false, at::kLong).item<int64_t>() == 0;
}

// the float64 bit pattern of a float32 value, built with integer ops so no float64 arithmetic is needed
at::Tensor float32_to_float64_bits(const at::Tensor& x)
{
    at::Tensor bits = x.contiguous().view(at::kInt).to(at::kLong);
    at::Tensor sign = at::bitwise_and(bits, 0x80000000LL);
    at::Tensor exponent = at::bitwise_and(at::bitwise_right_shift(bits, 23), 0xff);
    at::Tensor mantissa = at::bitwise_and(bits, 0x7fffff);

    at::Tensor normal = at::bitwise_or(at::bitwise_left_shift(at::add(exponent, 1023 - 127), 52), at::bitwise_left_shift(mantissa, 29));
    at::Tensor special = at::bitwise_or(at::bitwise_left_shift(at::full_like(bits, 0x7ff), 52), at::bitwise_left_shift(mantissa, 29));

    // a subnormal's leading bit p comes from the exponent of float(mantissa), which is exact below 2^24
    at::Tensor lead = at::sub(at::bitwise_and(at::bitwise_right_shift(mantissa.to(at::kFloat).view(at::kInt).to(at::kLong), 23), 0xff), 127);
    at::Tensor normalized = at::bitwise_and(at::bitwise_left_shift(mantissa, at::rsub(lead, 23)), 0x7fffff);
    at::Tensor subnormal = at::bitwise_or(at::bitwise_left_shift(at::add(lead, 1023 - 149), 52), at::bitwise_left_shift(normalized, 29));

    at::Tensor magnitude = at::where(at::eq(exponent, 0xff), special, normal);
    magnitude = at::where(at::logical_and(at::eq(exponent, 0), at::ne(mantissa, 0)), subnormal, magnitude);
    magnitude = at::where(at::logical_and(at::eq(exponent, 0), at::eq(mantissa, 0)), at::zeros_like(magnitude), magnitude);
    return at::bitwise_or(magnitude, at::bitwise_left_shift(sign, 32));
}

// floats hash as their float64 pattern, integers sign-extended
at::Tensor hash_tensor_vulkan(const at::Tensor& self, at::IntArrayRef dim, bool keepdim, int64_t mode)
{
    TORCH_CHECK(mode == 0, "hash_tensor only supports mode=0 (xor_sum)");
    at::ScalarType dtype = self.scalar_type();
    at::Tensor words;
    if (dtype == at::kDouble) words = self.contiguous().view(at::kLong);
    else if (at::isFloatingType(dtype)) words = float32_to_float64_bits(self.to(at::kFloat));
    else words = self.to(at::kLong);

    std::vector<int64_t> reduce_dims;
    if (self.dim() == 0) {
        // a 0-dim tensor hashes to its own word whatever dim names
    } else if (dim.empty()) {
        for (int64_t d = 0; d < self.dim(); d++) reduce_dims.push_back(d);
    } else {
        for (int64_t d : dim) reduce_dims.push_back(c10::maybe_wrap_dim(d, self.dim()));
    }
    std::vector<int64_t> keep_dims;
    std::vector<int64_t> out_shape;
    for (int64_t d = 0; d < self.dim(); d++) {
        bool reduced = std::find(reduce_dims.begin(), reduce_dims.end(), d) != reduce_dims.end();
        if (!reduced) keep_dims.push_back(d);
        if (!reduced) out_shape.push_back(self.size(d));
        else if (keepdim) out_shape.push_back(1);
    }

    std::vector<int64_t> order = keep_dims;
    order.insert(order.end(), reduce_dims.begin(), reduce_dims.end());
    int64_t kept = 1;
    for (int64_t d : keep_dims) kept *= self.size(d);
    int64_t reduced = 1;
    for (int64_t d : reduce_dims) reduced *= self.size(d);
    at::Tensor lines = words.dim() == 0 ? words.reshape({1, 1}) : words.permute(order).reshape({kept, reduced});

    // an odd length gets a zero column, xor's identity
    while (lines.size(1) > 1) {
        int64_t n = lines.size(1);
        if (n % 2 == 1) lines = at::cat({lines, at::zeros({kept, 1}, lines.options())}, 1);
        int64_t half = lines.size(1) / 2;
        lines = at::bitwise_xor(lines.narrow(1, 0, half), lines.narrow(1, half, half));
    }
    at::Tensor hashed = lines.size(1) == 0 ? at::zeros({kept}, lines.options()) : lines.reshape({kept});
    return hashed.view(at::kUInt64).reshape(out_shape);
}

std::tuple<at::Tensor, at::Tensor> aminmax_all_deprecated_vulkan(const at::Tensor& self)
{
    return at::aminmax(self);
}

std::tuple<at::Tensor, at::Tensor> aminmax_dim_deprecated_vulkan(const at::Tensor& self, int64_t dim, bool keepdim)
{
    return at::aminmax(self, dim, keepdim);
}

using ProdDimIntOp = StructuredKernel<&prod_dim_vulkan, at::meta::structured_prod_dim_int>;
using MeanDimOp = StructuredKernel<&mean_dim_vulkan, at::meta::structured_mean_dim>;
using AmaxOp = StructuredKernel<&amax_vulkan, at::meta::structured_amax>;
using AminOp = StructuredKernel<&amin_vulkan, at::meta::structured_amin>;
using SumDimIntListOp = StructuredKernel<&sum_dim_vulkan, at::meta::structured_sum_dim_IntList>;

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("sum.dim_IntList", &SumDimIntListOp::functional);
    m.impl("sum", &torchvulkan::sum_vulkan);
    m.impl("amax", &AmaxOp::functional);
    m.impl("amin", &AminOp::functional);
    m.impl("prod", &prod_vulkan);
    m.impl("prod.dim_int", &ProdDimIntOp::functional);
    m.impl("mean.dim", &MeanDimOp::functional);
    m.impl("mean", &mean_vulkan);
    m.impl("argmax.out", &StructuredKernel<&argmax_vulkan, at::meta::structured_argmax>::out);
    m.impl("argmin.out", &StructuredKernel<&argmin_vulkan, at::meta::structured_argmin>::out);
    m.impl("any.out", &StructuredKernel<&any_dim_vulkan, at::meta::structured_any_dim>::out);
    m.impl("any.all_out", &StructuredKernel<&any_all_vulkan, at::meta::structured_any>::out);
    m.impl("all.out", &StructuredKernel<&all_dim_vulkan, at::meta::structured_all_dim>::out);
    m.impl("all.all_out", &StructuredKernel<&all_all_vulkan, at::meta::structured_all>::out);
    m.impl("count_nonzero.dim_IntList", &count_nonzero_vulkan);
    m.impl("nansum", &nansum_vulkan);
    m.impl("nansum.out", &nansum_out_vulkan);
    m.impl("max", &max_vulkan);
    m.impl("min", &min_vulkan);
    m.impl("max.unary_out", &max_unary_out_vulkan);
    m.impl("min.unary_out", &min_unary_out_vulkan);
    m.impl("aminmax.out", &StructuredKernel<&aminmax_vulkan, at::meta::structured_aminmax>::out);
    m.impl("prod.int_out", &ProdDimIntOp::out);
    m.impl("mean.out", &MeanDimOp::out);
    m.impl("_aminmax", &aminmax_all_deprecated_vulkan);
    m.impl("_aminmax.dim", &aminmax_dim_deprecated_vulkan);
    m.impl("equal", &equal_vulkan);
    m.impl("hash_tensor.out", &StructuredKernel<&hash_tensor_vulkan, at::meta::structured_hash_tensor>::out);
    m.impl("amax.out", &AmaxOp::out);
    m.impl("amin.out", &AminOp::out);
    m.impl("sum.IntList_out", &SumDimIntListOp::out);
}
