#include <torch/extension.h>
#include <ATen/ops/slow_conv_transpose2d_meta.h>
#include <c10/util/safe_numerics.h>
#include <c10/util/accumulate.h>
#include <algorithm>
#include <array>
#include <functional>
#include <tuple>
#include <vector>
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"

namespace {

struct ConvGeometry {
    std::vector<int64_t> kernel;
    std::vector<int64_t> stride;
    std::vector<int64_t> padding;
    std::vector<int64_t> dilation;
};

int64_t window_count(int64_t size, int64_t kernel, int64_t stride, int64_t padding, int64_t dilation)
{
    return (size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;
}

std::vector<int64_t> window_counts(c10::IntArrayRef spatial, const ConvGeometry& g)
{
    std::vector<int64_t> counts;
    for (size_t d = 0; d < spatial.size(); d++) counts.push_back(window_count(spatial[d], g.kernel[d], g.stride[d], g.padding[d], g.dilation[d]));
    return counts;
}

at::Tensor im2col_nd(const at::Tensor& input, const ConvGeometry& g, c10::optional<std::vector<int64_t>> window_override = c10::nullopt)
{
    int64_t dims = static_cast<int64_t>(g.kernel.size());
    std::vector<int64_t> pad;
    for (int64_t d = dims - 1; d >= 0; d--) {
        pad.push_back(g.padding[d]);
        pad.push_back(g.padding[d]);
    }
    bool unpadded = std::all_of(g.padding.begin(), g.padding.end(), [](int64_t p) { return p == 0; });
    at::Tensor x = unpadded ? input : at::constant_pad_nd(input, pad, 0);
    for (int64_t d = 0; d < dims; d++) {
        int64_t span = (g.kernel[d] - 1) * g.dilation[d] + 1;
        x = x.unfold(2 + d, span, g.stride[d]);
        if (g.dilation[d] > 1) x = x.slice(-1, 0, span, g.dilation[d]);
    }
    if (window_override.has_value()) {
        for (int64_t d = 0; d < dims; d++) x = x.narrow(2 + d, 0, (*window_override)[d]);
    }

    std::vector<int64_t> order = {0, 1};
    for (int64_t d = 0; d < dims; d++) order.push_back(2 + dims + d);
    for (int64_t d = 0; d < dims; d++) order.push_back(2 + d);
    at::Tensor cols = x.permute(order);
    int64_t windows = 1;
    for (int64_t d = 0; d < dims; d++) windows *= x.size(2 + d);
    return cols.reshape({input.size(0), input.size(1) * c10::multiply_integers(g.kernel), windows});
}

at::Tensor col2im_nd(
    const at::Tensor& cols,
    int64_t channels,
    c10::IntArrayRef output_size,
    const ConvGeometry& g,
    c10::optional<std::vector<int64_t>> window_override = c10::nullopt)
{
    int64_t dims = static_cast<int64_t>(g.kernel.size());
    int64_t n = cols.size(0);
    std::vector<int64_t> padded;
    for (int64_t d = 0; d < dims; d++) padded.push_back(output_size[d] + 2 * g.padding[d]);
    std::vector<int64_t> windows = window_override.has_value() ? *window_override : window_counts(output_size, g);
    int64_t kernel_volume = c10::multiply_integers(g.kernel);
    TORCH_CHECK(cols.size(1) == channels * kernel_volume, "Expected size of input's dimension 1 to be divisible by the product of kernel_size, but got input.size(1)=",
        cols.size(1), " and kernel_size=", g.kernel
    );
    TORCH_CHECK(cols.size(2) == c10::multiply_integers(windows), "Given output_size=", output_size, ", kernel_size=", g.kernel, ", dilation=", g.dilation, ", padding=", g.padding,
        ", stride=", g.stride, ", expected size of input's dimension 2 to match the calculated number of sliding blocks ", c10::multiply_integers(windows), ", but got input.size(2)=", cols.size(2), "."
    );

    std::vector<int64_t> shape = {n, channels};
    shape.insert(shape.end(), padded.begin(), padded.end());
    at::Tensor result = at::zeros(shape, cols.options());
    std::vector<int64_t> block_shape = {n, channels, kernel_volume};
    block_shape.insert(block_shape.end(), windows.begin(), windows.end());
    at::Tensor blocks = cols.reshape(block_shape);
    // one kernel offset's windows land on distinct pixels: a strided add per offset (index_add_ would sort), in the
    // CPU's order
    for (int64_t offset = 0; offset < kernel_volume; offset++) {
        at::Tensor target = result;
        int64_t rest = offset;
        for (int64_t d = dims - 1; d >= 0; d--) {
            int64_t start = (rest % g.kernel[d]) * g.dilation[d];
            rest /= g.kernel[d];
            target = target.slice(2 + d, start, start + (windows[d] - 1) * g.stride[d] + 1, g.stride[d]);
        }
        target.add_(blocks.select(2, offset));
    }
    for (int64_t d = 0; d < dims; d++) result = result.narrow(2 + d, g.padding[d], output_size[d]);
    return result.contiguous();
}

std::vector<int64_t> expand_param(at::IntArrayRef values, int64_t dims)
{
    std::vector<int64_t> out(dims);
    for (int64_t i = 0; i < dims; i++) out[i] = values.size() == 1 ? values[0] : values[i];
    return out;
}

ConvGeometry make_geometry(c10::IntArrayRef kernel, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation)
{
    int64_t dims = static_cast<int64_t>(kernel.size());
    return ConvGeometry{kernel.vec(), expand_param(stride, dims), expand_param(padding, dims), expand_param(dilation, dims)};
}

at::Tensor im2col_vulkan(const at::Tensor& self, at::IntArrayRef kernel_size, at::IntArrayRef dilation, at::IntArrayRef padding, at::IntArrayRef stride)
{
    TORCH_CHECK(kernel_size.size() == 2 && dilation.size() == 2 && padding.size() == 2 && stride.size() == 2, "im2col: expected 2 values each for kernel_size, dilation, padding and stride");
    bool nonzero_rest = true;
    for (int64_t d = self.dim() == 4 ? 1 : 0; d < self.dim(); d++) nonzero_rest = nonzero_rest && self.size(d) != 0;
    TORCH_CHECK((self.dim() == 3 || self.dim() == 4) && nonzero_rest,
        "Expected 3D or 4D (batch mode) tensor with possibly 0 batch size and other non-zero dimensions for input, but got: ", self.sizes());
    bool batched = self.dim() == 4;
    at::Tensor input = batched ? self : self.unsqueeze(0);
    ConvGeometry g = make_geometry(kernel_size, stride, padding, dilation);
    // im2col_shape_check's messages
    TORCH_CHECK(kernel_size[0] > 0 && kernel_size[1] > 0, "kernel size should be greater than zero, but got kernel_height: ", kernel_size[0],
        " kernel_width: ", kernel_size[1]);
    TORCH_CHECK(stride[0] > 0 && stride[1] > 0, "stride should be greater than zero, but got stride_height: ", stride[0], " stride_width: ", stride[1]);
    TORCH_CHECK(dilation[0] > 0 && dilation[1] > 0, "dilation should be greater than zero, but got dilation_height: ", dilation[0],
        " dilation_width: ", dilation[1]);
    TORCH_CHECK(padding[0] >= 0 && padding[1] >= 0, "padding should be non-negative, but got pad_height: ", padding[0], " pad_width: ", padding[1]);
    int64_t blocks_h = window_count(input.size(2), g.kernel[0], g.stride[0], g.padding[0], g.dilation[0]);
    int64_t blocks_w = window_count(input.size(3), g.kernel[1], g.stride[1], g.padding[1], g.dilation[1]);
    TORCH_CHECK(blocks_h >= 1 && blocks_w >= 1, "Given input with spatial size (", input.size(2), ", ", input.size(3), "), kernel_size=(", kernel_size[0], ", ",
        kernel_size[1], "), dilation=(", dilation[0], ", ", dilation[1], "), padding=(", padding[0], ", ", padding[1],
        "), calculated shape of the array of sliding blocks as (", blocks_h, ", ", blocks_w, "), but its components must be at least one.");
    at::Tensor cols = im2col_nd(input, g);
    if (cols.is_alias_of(self)) cols = cols.clone();  // a 1x1 kernel is only a reshape; the op returns a new tensor
    return batched ? cols : cols.squeeze(0);
}

at::Tensor& im2col_out_vulkan(const at::Tensor& self, at::IntArrayRef kernel_size, at::IntArrayRef dilation, at::IntArrayRef padding, at::IntArrayRef stride, at::Tensor& out)
{
    return fill_out(out, im2col_vulkan(self, kernel_size, dilation, padding, stride));
}

at::Tensor col2im_vulkan(
    const at::Tensor& self,
    c10::SymIntArrayRef output_size_,
    at::IntArrayRef kernel_size,
    at::IntArrayRef dilation,
    at::IntArrayRef padding,
    at::IntArrayRef stride)
{
    std::vector<int64_t> output_size;
    for (const c10::SymInt& s : output_size_) output_size.push_back(s.guard_int(__FILE__, __LINE__));
    TORCH_CHECK(output_size.size() == 2 && kernel_size.size() == 2, "col2im: expected 2 values each for output_size and kernel_size");
    int64_t kernel_product = 0;
    TORCH_CHECK(!c10::mul_overflows(kernel_size[0], kernel_size[1], &kernel_product), "the product of kernel_width and kernel_height overflowed.");
    TORCH_CHECK(self.dim() == 2 || self.dim() == 3, "Expected 2D or 3D (batch mode) tensor for input with possibly 0 batch size and non-zero dimensions, but got: ", self.sizes());
    bool batched = self.dim() == 3;
    at::Tensor cols = batched ? self : self.unsqueeze(0);
    ConvGeometry g = make_geometry(kernel_size, stride, padding, dilation);
    int64_t kernel_volume = c10::multiply_integers(g.kernel);
    TORCH_CHECK(cols.size(1) % kernel_volume == 0, "Expected size of input's dimension 1 to be divisible by the product of kernel_size, but got input.size(1)=",
        cols.size(1), " and kernel_size=", kernel_size
    );
    at::Tensor image = col2im_nd(cols, cols.size(1) / kernel_volume, output_size, g);
    if (image.storage_offset() != 0 || !image.is_contiguous()) image = image.clone(at::MemoryFormat::Contiguous);  // a new tensor, not the unpadded view
    return batched ? image : image.squeeze(0);
}

at::Tensor& col2im_out_vulkan(
    const at::Tensor& self,
    c10::SymIntArrayRef output_size,
    at::IntArrayRef kernel_size,
    at::IntArrayRef dilation,
    at::IntArrayRef padding,
    at::IntArrayRef stride,
    at::Tensor& out)
{
    return fill_out(out, col2im_vulkan(self, output_size, kernel_size, dilation, padding, stride));
}

std::vector<int64_t> spatial_kernel(const at::Tensor& weight)
{
    return std::vector<int64_t>(weight.sizes().begin() + 2, weight.sizes().end());
}

at::Tensor add_bias(const at::Tensor& output, const c10::optional<at::Tensor>& bias)
{
    if (!bias.has_value() || !bias->defined()) return output;
    std::vector<int64_t> view(output.dim(), 1);
    view[1] = bias->numel();
    return at::add(output, bias->view(view));
}

at::Tensor conv_forward(
    const at::Tensor& input,
    const at::Tensor& weight,
    const ConvGeometry& g,
    int64_t groups,
    c10::optional<std::vector<int64_t>> window_override = c10::nullopt)
{
    int64_t n = input.size(0);
    int64_t out_channels = weight.size(0);
    std::vector<int64_t> windows = window_override.has_value() ? *window_override : window_counts(input.sizes().slice(2), g);
    at::Tensor cols = im2col_nd(input, g, window_override).view({n, groups, -1, c10::multiply_integers(windows)});
    at::Tensor w = weight.reshape({groups, out_channels / groups, -1});
    at::Tensor out = at::matmul(w.unsqueeze(0), cols);
    std::vector<int64_t> shape = {n, out_channels};
    shape.insert(shape.end(), windows.begin(), windows.end());
    return out.reshape(shape);
}

at::Tensor conv_transpose_forward(const at::Tensor& input, const at::Tensor& weight, const ConvGeometry& g, int64_t groups, c10::IntArrayRef output_size)
{
    int64_t n = input.size(0);
    int64_t in_channels = input.size(1);
    int64_t out_channels = weight.size(1) * groups;
    int64_t positions = 1;
    for (int64_t d = 2; d < input.dim(); d++) positions *= input.size(d);
    at::Tensor x = input.reshape({n, groups, in_channels / groups, positions});
    at::Tensor w = weight.reshape({groups, in_channels / groups, -1}).transpose(1, 2);
    at::Tensor cols = at::matmul(w.unsqueeze(0), x).reshape({n, out_channels * c10::multiply_integers(g.kernel), positions});
    std::vector<int64_t> windows(input.sizes().begin() + 2, input.sizes().end());
    return col2im_nd(cols, out_channels, output_size, g, windows);
}

std::vector<int64_t> transposed_output_size(const at::Tensor& input, const ConvGeometry& g, const std::vector<int64_t>& output_padding)
{
    std::vector<int64_t> sizes;
    for (size_t d = 0; d < g.kernel.size(); d++) {
        sizes.push_back((input.size(2 + d) - 1) * g.stride[d] - 2 * g.padding[d] + g.dilation[d] * (g.kernel[d] - 1) + output_padding[d] + 1);
    }
    return sizes;
}

enum class ConvMode : uint32_t {
    FORWARD = 0,
    GRAD_INPUT = 1,
    GRAD_WEIGHT = 2
};

struct ConvProblem {
    ConvGeometry g;
    int64_t n;
    int64_t groups;
    int64_t cx;
    int64_t cy;
    std::vector<int64_t> in;
    std::vector<int64_t> out;
};

const uint32_t CONV_TILE_N = 128;
const uint32_t CONV_TILE_K = 16;
const uint32_t CONV_MAX_TILE_M = 128;
const uint32_t CONV_WG = 16;
const int64_t CONV_DIRECT_ROWS = 8;
const int64_t CONV_DIRECT_COLUMNS = 8;
const size_t CONV_PARAMS = 33; // PARAMS in helpers/conv.slang

uint32_t conv_tile_m(DeviceContext* device, at::ScalarType dtype)
{
    size_t accum = c10::elementSize(reduce_accumulate_dtype(dtype));
    auto fits = [&](uint32_t m) {
        return accum * (CONV_TILE_K * (m + 4) + CONV_TILE_K * CONV_TILE_N) <= device->properties.limits.maxComputeSharedMemorySize;
    };
    uint32_t tile_m = c10::elementSize(dtype) < 8 ? 128 : 64;
    if (tile_m == 128 && !fits(128)) tile_m = 64;
    return fits(tile_m) ? tile_m : 0;
}

struct ConvLaunch {
    bool direct;
    uint32_t tile_m;
};

ConvLaunch conv_launch(DeviceContext* device, at::ScalarType dtype, int64_t rows)
{
    uint32_t tile_m = rows <= 64 ? 64 : conv_tile_m(device, dtype);
    return ConvLaunch{rows <= CONV_DIRECT_ROWS, tile_m};
}

std::pair<int64_t, int64_t> conv_grid(const ConvLaunch& launch, int64_t rows, int64_t columns)
{
    if (launch.direct) return {ceil_div(columns, CONV_WG * CONV_WG * CONV_DIRECT_COLUMNS), ceil_div(rows, CONV_DIRECT_ROWS)};
    return {ceil_div(columns, CONV_TILE_N), ceil_div(rows, launch.tile_m)};
}

bool implicit_gemm_supported(const ConvProblem& p, std::initializer_list<at::Tensor> operands)
{
    const at::Tensor& first = *operands.begin();
    at::ScalarType dtype = first.scalar_type();
    bool floating = dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kDouble;
    DeviceContext* device = get_device_context(first);
    if (!floating || !can_dispatch(device, torchvulkan::Kernel::CONV_SIMD, dtype) || p.g.kernel.empty() || p.g.kernel.size() > 3) return false;
    const auto& limits = device->properties.limits;
    if (CONV_WG * CONV_WG > limits.maxComputeWorkGroupInvocations || conv_tile_m(device, dtype) == 0) return false;
    if (p.groups > limits.maxComputeWorkGroupCount[2]) return false;
    int64_t max_columns = static_cast<int64_t>(limits.maxComputeWorkGroupCount[0]) * CONV_TILE_N;
    if (c10::multiply_integers(p.in) > max_columns || c10::multiply_integers(p.out) > max_columns || p.cx * c10::multiply_integers(p.g.kernel) > max_columns) return false;
    for (const at::Tensor& t : operands) {
        if (t.defined() && t.numel() == 0) return false;
    }
    return fits_32bit_indexing(operands);
}

MetadataBuilder conv_metadata(const ConvProblem& p)
{
    int64_t dims = static_cast<int64_t>(p.g.kernel.size());
    std::vector<uint32_t> params;
    auto push_divider = [&](uint32_t value) {
        IntDivider divider;
        divider.set(0, value);
        params.push_back(divider.divisor[0]);
        params.push_back(divider.multiplier[0]);
        params.push_back(divider.shift_val[0]);
    };
    for (const std::vector<int64_t>* size : {&p.in, &p.out}) {
        std::vector<uint32_t> s(3 - dims, 1);
        for (int64_t v : *size) s.push_back(static_cast<uint32_t>(v));
        params.insert(params.end(), s.begin(), s.end());
        push_divider(s[1]);
        push_divider(s[2]);
    }
    params.push_back(static_cast<uint32_t>(p.groups));
    params.push_back(static_cast<uint32_t>(p.cx));
    params.push_back(static_cast<uint32_t>(p.cy));
    push_divider(static_cast<uint32_t>(c10::multiply_integers(p.in)));
    push_divider(static_cast<uint32_t>(c10::multiply_integers(p.out)));
    push_divider(static_cast<uint32_t>(p.groups));
    push_divider(static_cast<uint32_t>(p.cy));
    TORCH_INTERNAL_ASSERT(params.size() == CONV_PARAMS);

    MetadataBuilder metadata{};
    metadata.push_array(params.data(), static_cast<uint32_t>(params.size()));
    return metadata;
}

const int64_t CONV_MAX_PHASE_TAPS = 64; // MAX_PHASE_TAPS in helpers/conv.slang
const uint32_t CONV_GATHER_COLUMNS = 4; // GATHER_COLUMNS in conv_coop.slang

bool conv_padded(const ConvGeometry& g)
{
    return std::any_of(g.padding.begin(), g.padding.end(), [](int64_t v) { return v != 0; });
}

bool conv_unit_stride(const ConvGeometry& g)
{
    return std::all_of(g.stride.begin(), g.stride.end(), [](int64_t v) { return v == 1; });
}

struct SubpixelSplit {
    int64_t phases = 0;
    int64_t positions = 0;
    int64_t taps = 0;
};

SubpixelSplit subpixel_split(ConvMode mode, const ConvProblem& p, DeviceContext* device)
{
    if (mode != ConvMode::GRAD_INPUT || conv_unit_stride(p.g)) return {};
    SubpixelSplit split{1, 1, 1};
    for (size_t d = 0; d < p.g.kernel.size(); d++) {
        int64_t stride = p.g.stride[d];
        int64_t most = 0;
        for (int64_t phase = 0; phase < stride; phase++) {
            int64_t count = 0;
            for (int64_t k = 0; k < p.g.kernel[d]; k++) count += (phase + p.g.padding[d] - k * p.g.dilation[d]) % stride == 0;
            most = std::max(most, count);
        }
        split.phases *= stride;
        split.positions *= ceil_div(p.in[d], stride);
        split.taps *= most;
    }
    if (split.taps > CONV_MAX_PHASE_TAPS || p.groups * split.phases > device->properties.limits.maxComputeWorkGroupCount[2]) return {};
    return split;
}

struct ConvPass {
    ConvMode mode;
    const ConvProblem& p;
    const at::Tensor& x;
    const at::Tensor& weight;
    const at::Tensor& y;
    const at::Tensor& bias;
    int64_t splits;
    int64_t chunk;

    DeviceContext* device;
    at::ScalarType dtype;
    SubpixelSplit subpixel;
    int64_t taps;
    int64_t rows;
    int64_t positions;
    int64_t depth;
    int64_t planes;
    MetadataBuilder metadata_builder;
    Metadata metadata; // points into metadata_builder

    ConvPass(ConvMode mode, const ConvProblem& p, const at::Tensor& x, const at::Tensor& weight, const at::Tensor& y, const at::Tensor& bias, int64_t splits,
        int64_t chunk)
        : mode(mode), p(p), x(x), weight(weight), y(y), bias(bias), splits(splits), chunk(chunk), device(get_device_context(x)), dtype(x.scalar_type()),
          subpixel(subpixel_split(mode, p, device)), taps(c10::multiply_integers(p.g.kernel)), rows(mode == ConvMode::GRAD_INPUT ? p.cx : p.cy),
          planes(p.groups * (subpixel.phases ? subpixel.phases : splits)), metadata_builder(conv_metadata(p)), metadata(metadata_builder.build())
    {
        switch (mode) {
            case ConvMode::FORWARD:
                positions = c10::multiply_integers(p.out);
                depth = p.cx * taps;
                break;
            case ConvMode::GRAD_INPUT:
                positions = subpixel.phases ? subpixel.positions : c10::multiply_integers(p.in);
                depth = p.cy * (subpixel.phases ? subpixel.taps : taps);
                break;
            case ConvMode::GRAD_WEIGHT:
                positions = 0;
                depth = chunk;
                break;
        }
    }
    ConvPass(const ConvPass&) = delete;
    ConvPass& operator=(const ConvPass&) = delete;

    int64_t columns(int64_t items) const { return mode == ConvMode::GRAD_WEIGHT ? p.cx * taps : items * positions; }

    int64_t items_per_dispatch(int64_t columns_per_group) const
    {
        if (mode == ConvMode::GRAD_WEIGHT) return p.n;
        int64_t max_groups = device->properties.limits.maxComputeWorkGroupCount[0];
        return std::clamp<int64_t>(max_groups * columns_per_group / positions, 1, p.n);
    }
};

kernels::ConvGeometry conv_geometry_spec(const ConvPass& c)
{
    auto dim = [](const std::vector<int64_t>& values, size_t d, int64_t fill) {
        size_t lead = 3 - values.size();
        return d < lead ? fill : values[d - lead];
    };
    const ConvGeometry& g = c.p.g;
    return kernels::ConvGeometry{
        .MODE = c.mode,
        .KERNEL_D = dim(g.kernel, 0, 1),
        .KERNEL_H = dim(g.kernel, 1, 1),
        .KERNEL_W = dim(g.kernel, 2, 1),
        .STRIDE_D = dim(g.stride, 0, 1),
        .STRIDE_H = dim(g.stride, 1, 1),
        .STRIDE_W = dim(g.stride, 2, 1),
        .PAD_D = dim(g.padding, 0, 0),
        .PAD_H = dim(g.padding, 1, 0),
        .PAD_W = dim(g.padding, 2, 0),
        .DILATION_D = dim(g.dilation, 0, 1),
        .DILATION_H = dim(g.dilation, 1, 1),
        .DILATION_W = dim(g.dilation, 2, 1),
        .PADDED = conv_padded(g),
        .UNIT_STRIDE = conv_unit_stride(g),
        .SUBPIXEL = c.subpixel.phases > 0,
    };
}

template <typename Push>
Push conv_push(Bindings& io, const ConvPass& c, int64_t item0, int64_t items)
{
    auto bind = [&](const at::Tensor& t, ConvMode writer, uint64_t byte_offset) {
        return c.mode == writer ? io.write(t, byte_offset) : io.read(t, byte_offset);
    };
    return Push{
        .x = bind(c.x, ConvMode::GRAD_INPUT, item0 * c.p.groups * c.p.cx * c10::multiply_integers(c.p.in) * c.x.element_size()),
        .weight = bind(c.weight, ConvMode::GRAD_WEIGHT, 0),
        .y = bind(c.y, ConvMode::FORWARD, item0 * c.p.groups * c.p.cy * c10::multiply_integers(c.p.out) * c.y.element_size()),
        .bias = io.read(c.bias),
        .metadata = &c.metadata,
        .n = static_cast<uint32_t>(items),
        .splits = static_cast<uint32_t>(c.splits),
        .chunk = static_cast<uint32_t>(c.chunk),
    };
}

int64_t conv_simd_items(const ConvPass& c)
{
    ConvLaunch launch = conv_launch(c.device, c.dtype, c.rows);
    return c.items_per_dispatch(launch.direct ? CONV_WG * CONV_WG * CONV_DIRECT_COLUMNS : CONV_TILE_N);
}

// VEC_LOADS in helpers/gemm_simd.slang: the operands whose runs of 4 are all aligned, those of the feature maps within an item.
// The one with taps applied is only aligned in a 1x1 convolution
uint32_t conv_simd_vec_loads(const ConvPass& c)
{
    const ConvProblem& p = c.p;
    auto aligned_runs = [](const at::Tensor& t, std::initializer_list<int64_t> sizes) {
        return get_tensor_address(t) % (4 * t.element_size()) == 0 && std::all_of(sizes.begin(), sizes.end(), [](int64_t size) { return size % 4 == 0; });
    };
    int64_t inputs = c10::multiply_integers(p.in);
    int64_t outputs = c10::multiply_integers(p.out);
    bool pointwise = c.taps == 1 && conv_unit_stride(p.g) && !conv_padded(p.g);
    bool runs_a = false;
    bool runs_b = false;
    switch (c.mode) {
        case ConvMode::FORWARD:
            runs_a = aligned_runs(c.weight, {p.cx * c.taps});
            runs_b = pointwise && aligned_runs(c.x, {inputs});
            break;
        case ConvMode::GRAD_INPUT:
            runs_a = aligned_runs(c.weight, {p.cy});
            runs_b = pointwise && aligned_runs(c.y, {outputs});
            break;
        case ConvMode::GRAD_WEIGHT: // whole splits only: a short one zeroes the positions past its end one by one
            runs_a = p.n * outputs == c.splits * c.chunk && aligned_runs(c.y, {outputs, c.chunk});
            runs_b = runs_a && pointwise && aligned_runs(c.x, {inputs});
            break;
    }
    return (runs_a ? 1u : 0u) | (runs_b ? 2u : 0u);
}

// the cooperative-matrix tuner times this too: emulated cooperative matrices can lose to it by far
TuneDispatch conv_simd_dispatch(const ConvPass& c, int64_t item0, int64_t items)
{
    int64_t vec = get_dtype_vec_size(c.dtype);
    int64_t columns = c.columns(items);
    ConvLaunch launch = conv_launch(c.device, c.dtype, c.rows);
    TORCH_INTERNAL_ASSERT(launch.tile_m <= CONV_MAX_TILE_M, "SIMD conv tile_m ", launch.tile_m, " is over ", CONV_MAX_TILE_M);

    kernels::ConvSimd::Spec spec{
        .geometry = conv_geometry_spec(c),
        .WG_x = CONV_WG,
        .WG_y = CONV_WG,
        .IS_ALIGNED = !c.subpixel.phases && c.depth % vec == 0 && columns % vec == 0,
        .HAS_BIAS = c.bias.defined(),
        .TILE_M = launch.tile_m,
        .DIRECT = launch.direct,
        .B_KMAJOR = c.mode == ConvMode::GRAD_WEIGHT,
        .VEC_LOADS = conv_simd_vec_loads(c),
        .A_MMAJOR = false,
    };
    Bindings io;
    auto push = conv_push<kernels::ConvSimd::Push>(io, c, item0, items);

    auto [grid_x, grid_y] = conv_grid(launch, c.rows, columns);
    return kernel_dispatch(ShaderKey{torchvulkan::Kernel::CONV_SIMD, c.dtype}, c.device->default_subgroup_size, spec, push, io, static_cast<uint32_t>(grid_x),
        static_cast<uint32_t>(grid_y), static_cast<uint32_t>(c.planes));
}

bool dispatch_conv_coop_shader(const ConvPass& c)
{
    DeviceContext* device = c.device;
    at::ScalarType accumulate = reduce_accumulate_dtype(c.dtype);
    std::vector<uint32_t> blocks = coop_block_sizes(device, c.dtype, accumulate);
    if (blocks.empty()) return false;

    // grad weight gathers both operands along k, with B transposed
    bool k_major = c.mode == ConvMode::GRAD_WEIGHT;
    uint32_t gathered = k_major ? 1 : CONV_GATHER_COLUMNS;

    auto items_per_dispatch = [&](const TuneConfig& config) {
        return config["kernel"] == SIMD_KERNEL ? conv_simd_items(c) : c.items_per_dispatch(coop_tile_n(coop_tiling(config, config["block"])));
    };

    auto make_dispatch = [&](const TuneConfig& config, int64_t item0, int64_t items) {
        if (config["kernel"] == SIMD_KERNEL) return conv_simd_dispatch(c, item0, items);
        CoopTiling t = coop_tiling(config, config["block"]);
        uint32_t tile_m = coop_tile_m(t), tile_n = coop_tile_n(t), threads = coop_threads(t);

        kernels::ConvCoop::Spec spec{
            .tile = coop_tile_spec(t),
            .geometry = conv_geometry_spec(c),
            .HAS_BIAS = c.bias.defined(),
            .A_TRANSPOSED = false,
            .B_TRANSPOSED = k_major,
            .LOADS_A = ceil_div(tile_m * t.bk, threads),
            .LOADS_B = ceil_div(t.bk * tile_n / gathered, threads),
            .PAD = COOP_PAD,
        };
        Bindings io;
        auto push = conv_push<kernels::ConvCoop::Push>(io, c, item0, items);
        return kernel_dispatch(ShaderKey{torchvulkan::Kernel::CONV_COOP, c.dtype}, t.subgroup, spec, push, io, get_group_count(c.columns(items), tile_n),
            get_group_count(c.rows, tile_m), static_cast<uint32_t>(c.planes));
    };

    auto make_space = [&]() {
        uint64_t max_m = std::bit_ceil(static_cast<uint64_t>(c.rows));
        uint64_t max_n = std::bit_ceil(static_cast<uint64_t>(c.columns(c.p.n)));
        TuneSpace space;
        space.params = {
            {"block", blocks, {COOP_KERNEL}},
            {"warps_m", {1, 2, 4, 8}, {COOP_KERNEL}},
            {"warps_n", {1, 2, 4, 8}, {COOP_KERNEL}},
            {"frags_m", {1, 2, 4}, {COOP_KERNEL}},
            {"frags_n", {1, 2, 4}, {COOP_KERNEL}},
            {"bk", {8, 16, 32, 64}, {COOP_KERNEL}},
            {"subgroup", subgroup_size_options(device), {COOP_KERNEL}},
            {"kernel", {SIMD_KERNEL, COOP_KERNEL}},
        };
        space.valid = [&, max_m, max_n](const TuneConfig& config) {
            if (config["kernel"] == SIMD_KERNEL) return true;
            const auto& limits = device->properties.limits;
            CoopTiling t = coop_tiling(config, config["block"]);
            uint32_t tile_m = coop_tile_m(t), tile_n = coop_tile_n(t), threads = coop_threads(t);
            if (t.bk % t.block != 0 || !coop_tile_fits(device, t, max_m, max_n)) return false;

            // the params and the phase taps of helpers/conv.slang
            uint64_t conv_shared = CONV_PARAMS * sizeof(uint32_t) + CONV_MAX_PHASE_TAPS * 20 + 4;
            if (coop_shared_bytes(t, false, k_major, COOP_PAD, c.dtype, accumulate) + conv_shared > limits.maxComputeSharedMemorySize) return false;
            if (k_major ? threads % t.bk != 0 : (tile_n % gathered != 0 || threads % (tile_n / gathered) != 0)) return false;
            if (ceil_div(tile_m * t.bk, threads) > 16 || ceil_div(t.bk * tile_n / gathered, threads) * gathered > 16) return false;
            return ceil_div(max_m, tile_m) <= limits.maxComputeWorkGroupCount[1];
        };
        return space;
    };

    TuneKey problem = TuneKey()
                          .add("mode", static_cast<uint64_t>(c.mode))
                          .add_log2("rows", c.rows)
                          .add_log2("columns", c.columns(c.p.n))
                          .add_log2("depth", c.depth)
                          .add_log2("planes", c.planes)
                          .add_log2("taps", c.taps)
                          .add("padded", conv_padded(c.p.g))
                          .add("unit_stride", conv_unit_stride(c.p.g))
                          .add("subpixel", c.subpixel.phases > 0);
    const TuneConfig& config = device->tuner->select(ShaderKey{torchvulkan::Kernel::CONV_COOP, c.dtype}, problem, make_space,
        [&](const TuneConfig& candidate) { return make_dispatch(candidate, 0, items_per_dispatch(candidate)); });
    if (config.empty()) return false;

    int64_t per_dispatch = items_per_dispatch(config);
    for (int64_t item0 = 0; item0 < c.p.n; item0 += per_dispatch) {
        dispatch_tuned_shader(device, make_dispatch(config, item0, std::min(per_dispatch, c.p.n - item0)));
    }
    return true;
}

const uint32_t DEPTHWISE_WG = 256; // WG_MAX in conv_depthwise.slang
const int64_t DEPTHWISE_RUN = 8; // RUN_MAX in conv_depthwise.slang
const int64_t DEPTHWISE_SPAN = 24; // SPAN_MAX in conv_depthwise.slang

// neighbouring columns a thread computes together: as many as their taps' span allows, 1 to compute each on its own
int64_t depthwise_run(ConvMode mode, const ConvGeometry& g)
{
    int64_t stride = g.stride.back();
    int64_t reach = (g.kernel.back() - 1) * g.dilation.back();
    // at least span() in conv_depthwise.slang
    auto span = [&](int64_t run) { return mode == ConvMode::GRAD_INPUT ? reach / stride + (run + stride) / stride + 1 : (run - 1) * stride + reach + 1; };
    int64_t run = DEPTHWISE_RUN;
    while (run > 1 && (span(run) > DEPTHWISE_SPAN || (mode == ConvMode::GRAD_INPUT && run % stride != 0))) run /= 2;
    return run;
}

bool depthwise_applies(ConvMode mode, const ConvProblem& p, const at::Tensor& x)
{
    if (p.cx != 1 || p.cy != 1) return false;
    DeviceContext* device = get_device_context(x);
    const auto& limits = device->properties.limits;
    if (!can_dispatch(device, torchvulkan::Kernel::CONV_DEPTHWISE, x.scalar_type())) return false;
    if (std::min(limits.maxComputeWorkGroupSize[0], limits.maxComputeWorkGroupInvocations) < DEPTHWISE_WG) return false;
    if (mode != ConvMode::GRAD_WEIGHT) return true;
    return c10::multiply_integers(p.g.kernel) <= DEPTHWISE_WG && (p.g.kernel.back() - 1) * p.g.dilation.back() < DEPTHWISE_SPAN &&
        p.groups <= limits.maxComputeWorkGroupCount[1];
}

// the grad weight writes [splits, channels, taps] partial sums, each over `chunk` runs of the output rows
void dispatch_conv_depthwise_shader(const ConvPass& c)
{
    int64_t run = depthwise_run(c.mode, c.p.g);
    kernels::ConvDepthwise::Spec spec{
        .geometry = conv_geometry_spec(c),
        .WG_x = DEPTHWISE_WG,
        .HAS_BIAS = c.bias.defined(),
        .RUN = run,
    };
    Bindings io;
    auto push = conv_push<kernels::ConvDepthwise::Push>(io, c, 0, c.p.n);

    uint32_t groups_x = static_cast<uint32_t>(c.splits);
    uint32_t groups_y = static_cast<uint32_t>(c.p.groups);
    if (c.mode != ConvMode::GRAD_WEIGHT) {
        const std::vector<int64_t>& size = c.mode == ConvMode::FORWARD ? c.p.out : c.p.in;
        int64_t lines = c.p.n * c.p.groups * c10::multiply_integers(size) / size.back();
        groups_x = get_group_count(lines * ceil_div(size.back(), run), DEPTHWISE_WG);
        groups_y = 1;
    }
    dispatch_kernel(c.device, ShaderKey{torchvulkan::Kernel::CONV_DEPTHWISE, c.dtype}, c.device->default_subgroup_size, spec, push, io, groups_x, groups_y);
}

void dispatch_conv_shader(ConvMode mode, const ConvProblem& p, const at::Tensor& x, const at::Tensor& weight, const at::Tensor& y, const at::Tensor& bias,
    int64_t splits = 1, int64_t chunk = 0)
{
    // the grad input's taps come first along k, WeightColumns' order in helpers/conv.slang
    at::Tensor w = mode == ConvMode::GRAD_INPUT ? weight.reshape({p.groups, p.cy, p.cx, -1}).permute({0, 2, 3, 1}).contiguous() : weight;
    ConvPass c(mode, p, x, w, y, bias, splits, chunk);
    if (depthwise_applies(mode, p, x)) return dispatch_conv_depthwise_shader(c);
    if (c.device->support_coopmat && dispatch_conv_coop_shader(c)) return;

    int64_t per_dispatch = conv_simd_items(c);
    for (int64_t item0 = 0; item0 < p.n; item0 += per_dispatch) {
        dispatch_tuned_shader(c.device, conv_simd_dispatch(c, item0, std::min(per_dispatch, p.n - item0)));
    }
}

enum class WinogradMode : uint32_t {
    FILTER = 0,
    INPUT = 1,
    OUTPUT = 2,
    OUTPUT_GRAD = 3,
    FILTER_GRAD = 4
};

const uint32_t WINOGRAD_WG = 64;

struct WinogradTiles {
    uint32_t height;
    uint32_t width;
    uint32_t tiles_h;
    uint32_t tiles_w;
    uint32_t tiles;
    int32_t pad_h;
    int32_t pad_w;
    uint32_t out_height = 0;
    uint32_t out_width = 0;
};

template <typename Push>
Push winograd_push(Bindings& io, const at::Tensor& src, const at::Tensor& dst, const at::Tensor& bias, const at::Tensor& weight, uint32_t rows, uint32_t cols,
    const WinogradTiles& t)
{
    return Push{
        .src = io.read(src),
        .dst = io.write(dst),
        .bias = io.read(bias),
        .weight = io.read(weight),
        .rows = rows,
        .cols = cols,
        .height = t.height,
        .width = t.width,
        .tiles_h = t.tiles_h,
        .tiles_w = t.tiles_w,
        .tiles = t.tiles,
        .pad_h = t.pad_h,
        .pad_w = t.pad_w,
        .out_height = t.out_height,
        .out_width = t.out_width,
    };
}

void dispatch_winograd_shader(
    WinogradMode mode,
    const at::Tensor& src,
    const at::Tensor& dst,
    const at::Tensor& bias,
    bool flip,
    uint32_t rows,
    uint32_t cols,
    const WinogradTiles& t)
{
    DeviceContext* device = get_device_context(src);

    kernels::WinogradTransform::Spec spec{
        .MODE = mode,
        .WG_x = WINOGRAD_WG,
        .HAS_BIAS = bias.defined(),
        .FLIP = flip,
    };
    Bindings io;
    auto push = winograd_push<kernels::WinogradTransform::Push>(io, src, dst, bias, at::Tensor(), rows, cols, t);
    uint32_t columns = mode == WinogradMode::FILTER || mode == WinogradMode::FILTER_GRAD ? cols : t.tiles;
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::WINOGRAD_TRANSFORM, src.scalar_type()}, device->default_subgroup_size, spec, push, io,
        static_cast<uint32_t>(ceil_div(columns, WINOGRAD_WG)), rows);
}

struct FusedWinograd {
    const at::Tensor& src;
    const at::Tensor& weight;
    const at::Tensor& bias;
    const at::Tensor& dst;
    bool flip;
    uint32_t rows;
    uint32_t cols;
    const WinogradTiles& t;
};

struct WinogradSimdTiling {
    uint32_t threads;
    uint32_t row_threads;
    uint32_t thread_rows;
    uint32_t thread_cols;
    uint32_t bk;

    explicit WinogradSimdTiling(const TuneConfig& config)
        : threads(config["simd_wg"]), row_threads(config["simd_row_threads"]), thread_rows(config["simd_thread_rows"]), thread_cols(config["simd_thread_cols"]),
          bk(config["simd_bk"])
    {}
    uint32_t rows() const { return row_threads * thread_rows; }
    uint32_t cols() const { return threads / row_threads * thread_cols; }
};

// the cooperative-matrix tuner times this too: emulated cooperative matrices can lose to it by far
TuneDispatch winograd_simd_dispatch(const FusedWinograd& w, const WinogradSimdTiling& tile)
{
    kernels::WinogradSimd::Spec spec{
        .WG_x = tile.threads,
        .HAS_BIAS = w.bias.defined(),
        .ROW_THREADS = tile.row_threads,
        .THREAD_ROWS = tile.thread_rows,
        .THREAD_COLS = tile.thread_cols,
        .BK = tile.bk,
        .FLIP = w.flip,
    };
    Bindings io;
    auto push = winograd_push<kernels::WinogradSimd::Push>(io, w.src, w.dst, w.bias, w.weight, w.rows, w.cols, w.t);
    return kernel_dispatch(ShaderKey{torchvulkan::Kernel::WINOGRAD_SIMD, w.src.scalar_type()}, get_device_context(w.src)->default_subgroup_size, spec, push, io,
        get_group_count(w.t.tiles, tile.cols()), get_group_count(w.rows, tile.rows()));
}

TuneDispatch winograd_coop_dispatch(const FusedWinograd& w, const CoopTiling& tile)
{
    kernels::WinogradCoop::Spec spec{
        .tile = coop_tile_spec(tile),
        .HAS_BIAS = w.bias.defined(),
        .PAD = COOP_PAD,
        .FLIP = w.flip,
    };
    Bindings io;
    auto push = winograd_push<kernels::WinogradCoop::Push>(io, w.src, w.dst, w.bias, w.weight, w.rows, w.cols, w.t);
    return kernel_dispatch(ShaderKey{torchvulkan::Kernel::WINOGRAD_COOP, w.src.scalar_type()}, tile.subgroup, spec, push, io,
        get_group_count(w.t.tiles, coop_tile_n(tile)), get_group_count(w.rows, coop_tile_m(tile)));
}

bool dispatch_winograd_coop_shader(const FusedWinograd& w)
{
    DeviceContext* device = get_device_context(w.src);
    at::ScalarType dtype = w.src.scalar_type();
    at::ScalarType accumulate = reduce_accumulate_dtype(dtype);
    std::vector<uint32_t> blocks = coop_block_sizes(device, dtype, accumulate);
    if (blocks.empty()) return false;

    auto make_dispatch = [&](const TuneConfig& config) {
        if (config["kernel"] == SIMD_KERNEL) return winograd_simd_dispatch(w, WinogradSimdTiling(config));
        return winograd_coop_dispatch(w, coop_tiling(config, config["block"]));
    };

    auto make_space = [&]() {
        uint64_t max_rows = std::bit_ceil(w.rows), max_cols = std::bit_ceil(w.t.tiles);
        TuneSpace space;
        space.params = {
            {"block", blocks, {COOP_KERNEL}},
            {"warps_m", {1, 2, 4}, {COOP_KERNEL}},
            {"warps_n", {1, 2, 4, 8}, {COOP_KERNEL}},
            {"frags_m", {1, 2}, {COOP_KERNEL}},
            {"frags_n", {1, 2, 4}, {COOP_KERNEL}},
            {"bk", {8, 16, 32}, {COOP_KERNEL}},
            {"subgroup", subgroup_size_options(device), {COOP_KERNEL}},
            {"kernel", {SIMD_KERNEL, COOP_KERNEL}},
            {"simd_wg", {64, 128, 256}, {SIMD_KERNEL}},
            {"simd_row_threads", {1, 2, 4, 8, 16, 32}, {SIMD_KERNEL}},
            {"simd_thread_rows", {1, 2, 4}, {SIMD_KERNEL}},
            {"simd_thread_cols", {1, 2, 4}, {SIMD_KERNEL}},
            {"simd_bk", {4, 8, 16}, {SIMD_KERNEL}},
        };
        space.valid = [&, max_rows, max_cols](const TuneConfig& config) {
            const auto& limits = device->properties.limits;
            auto grid_fits = [&](uint64_t tile_rows, uint64_t tile_cols) {
                return ceil_div(w.t.tiles, tile_cols) <= limits.maxComputeWorkGroupCount[0] &&
                    ceil_div(w.rows, tile_rows) <= limits.maxComputeWorkGroupCount[1];
            };
            if (config["kernel"] == SIMD_KERNEL) {
                WinogradSimdTiling t(config);
                // must match Shared in winograd_simd.slang
                uint64_t staged = c10::elementSize(dtype) * 16 * t.bk * (t.rows() + t.cols());
                if (t.thread_rows * t.thread_cols > 4 || staged > limits.maxComputeSharedMemorySize) return false;
                if (!fits_workgroup_size(device, t.threads, device->default_subgroup_size)) return false;
                if (t.rows() > std::max<uint64_t>(2 * max_rows, t.row_threads) || t.cols() > 2 * max_cols) return false;
                return grid_fits(t.rows(), t.cols());
            }
            CoopTiling t = coop_tiling(config, config["block"]);
            uint64_t tile_rows = coop_tile_m(t), tile_cols = coop_tile_n(t);
            if (t.bk % t.block != 0 || (t.block * t.block) % t.subgroup != 0) return false;
            if (!coop_tile_fits(device, t, max_rows, max_cols)) return false;
            if (16 * t.frags_m * t.frags_n * t.block * t.block / t.subgroup > 64) return false;

            // must match FusedShared and FusedScratch in winograd_coop.slang
            uint64_t staged = c10::elementSize(dtype) * 16 * (tile_rows * (t.bk + COOP_PAD) + t.bk * (tile_cols + COOP_PAD));
            uint64_t scratch = c10::elementSize(accumulate) * tile_rows * tile_cols;
            return staged + scratch <= limits.maxComputeSharedMemorySize && grid_fits(tile_rows, tile_cols);
        };
        return space;
    };

    TuneKey problem =
        TuneKey().add("flip", w.flip).add_log2("rows", w.rows).add_log2("cols", w.cols).add_log2("tiles", w.t.tiles).add("has_bias", w.bias.defined());
    const TuneConfig& config = device->tuner->select(ShaderKey{torchvulkan::Kernel::WINOGRAD_COOP, dtype}, problem, make_space, make_dispatch);
    if (config.empty()) return false;

    dispatch_tuned_shader(device, make_dispatch(config));
    return true;
}

// Winograd F(2x2, 3x3)
bool winograd_applies(const ConvProblem& p, const at::Tensor& src, int64_t channels_in, int64_t channels_out, const std::vector<int64_t>& out)
{
    if (p.g.kernel != std::vector<int64_t>{3, 3} || p.groups != 1) return false;
    for (size_t d = 0; d < 2; d++) {
        if (p.g.stride[d] != 1 || p.g.dilation[d] != 1 || p.g.padding[d] > 2) return false;
    }
    at::ScalarType dtype = src.scalar_type();
    if (dtype != at::kHalf && dtype != at::kFloat) return false;
    if (channels_in < 16 || channels_out < 16) return false;

    int64_t tiles = p.n * ceil_div(out[0], 2) * ceil_div(out[1], 2);
    const auto& limits = get_device_context(src)->properties.limits;
    if (ceil_div(tiles, WINOGRAD_WG) > limits.maxComputeWorkGroupCount[0] || std::max(channels_in, channels_out) > limits.maxComputeWorkGroupCount[1]) return false;
    return 16 * std::max(channels_in, channels_out) * tiles <= std::numeric_limits<int32_t>::max();
}

// with flip, the input gradient: `src` is the output gradient
at::Tensor winograd_conv(const ConvProblem& p, const at::Tensor& src, const at::Tensor& weight, const at::Tensor& bias, bool flip)
{
    int64_t channels_in = flip ? p.cy : p.cx;
    int64_t channels_out = flip ? p.cx : p.cy;
    const std::vector<int64_t>& in = flip ? p.out : p.in;
    const std::vector<int64_t>& out = flip ? p.in : p.out;
    if (!winograd_applies(p, src, channels_in, channels_out, out)) return at::Tensor();
    int64_t tiles_h = ceil_div(out[0], 2);
    int64_t tiles_w = ceil_div(out[1], 2);
    int64_t tiles = p.n * tiles_h * tiles_w;

    at::TensorOptions options = src.options();
    at::Tensor y = at::empty({p.n, channels_out, out[0], out[1]}, options);

    // the input gradient pads by kernel - 1 - padding
    int32_t pad_h = static_cast<int32_t>(flip ? 2 - p.g.padding[0] : p.g.padding[0]);
    int32_t pad_w = static_cast<int32_t>(flip ? 2 - p.g.padding[1] : p.g.padding[1]);
    WinogradTiles input{uint32_t(in[0]), uint32_t(in[1]), uint32_t(tiles_h), uint32_t(tiles_w), uint32_t(tiles), pad_h, pad_w, uint32_t(out[0]), uint32_t(out[1])};
    WinogradTiles output{uint32_t(out[0]), uint32_t(out[1]), uint32_t(tiles_h), uint32_t(tiles_w), uint32_t(tiles), 0, 0};

    bool fused = std::max(channels_in, channels_out) <= 32 && get_device_context(src)->support_coopmat;
    if (fused && dispatch_winograd_coop_shader({src, weight, bias, y, flip, uint32_t(channels_out), uint32_t(channels_in), input})) return y;

    at::Tensor U = at::empty({16, channels_out, channels_in}, options);
    at::Tensor V = at::empty({16, channels_in, tiles}, options);
    dispatch_winograd_shader(WinogradMode::FILTER, weight, U, at::Tensor(), flip, uint32_t(channels_out), uint32_t(channels_in), input);
    dispatch_winograd_shader(WinogradMode::INPUT, src, V, at::Tensor(), false, uint32_t(channels_in), 0, input);
    at::Tensor M = at::bmm(U, V);
    dispatch_winograd_shader(WinogradMode::OUTPUT, M, y, bias, false, uint32_t(channels_out), 0, output);
    return y;
}

at::Tensor winograd_grad_weight(const ConvProblem& p, const at::Tensor& x, const at::Tensor& y)
{
    if (!winograd_applies(p, x, p.cx, p.cy, p.out)) return at::Tensor();
    int64_t tiles_h = ceil_div(p.out[0], 2);
    int64_t tiles_w = ceil_div(p.out[1], 2);
    int64_t tiles = p.n * tiles_h * tiles_w;

    at::TensorOptions options = x.options();
    at::Tensor V = at::empty({16, p.cx, tiles}, options);
    at::Tensor dM = at::empty({16, p.cy, tiles}, options);
    at::Tensor grad_weight = at::empty({p.cy, p.cx, 3, 3}, options);

    int32_t pad_h = static_cast<int32_t>(p.g.padding[0]);
    int32_t pad_w = static_cast<int32_t>(p.g.padding[1]);
    WinogradTiles input{uint32_t(p.in[0]), uint32_t(p.in[1]), uint32_t(tiles_h), uint32_t(tiles_w), uint32_t(tiles), pad_h, pad_w};
    WinogradTiles output{uint32_t(p.out[0]), uint32_t(p.out[1]), uint32_t(tiles_h), uint32_t(tiles_w), uint32_t(tiles), 0, 0};

    dispatch_winograd_shader(WinogradMode::INPUT, x, V, at::Tensor(), false, uint32_t(p.cx), 0, input);
    dispatch_winograd_shader(WinogradMode::OUTPUT_GRAD, y, dM, at::Tensor(), false, uint32_t(p.cy), 0, output);
    at::Tensor dU = at::bmm(dM, V.transpose(1, 2));
    dispatch_winograd_shader(WinogradMode::FILTER_GRAD, dU, grad_weight, at::Tensor(), false, uint32_t(p.cy), uint32_t(p.cx), output);
    return grad_weight;
}

at::Tensor strided_positions(const at::Tensor& x, const ConvGeometry& g)
{
    at::Tensor positions = x;
    for (size_t d = 0; d < g.stride.size(); d++) positions = positions.slice(static_cast<int64_t>(2 + d), 0, c10::nullopt, g.stride[d]);
    return positions;
}

// a 1x1 convolution is a GEMM over the strided positions. A transposed one's output padding can leave more of them than p.out
bool pointwise(const ConvProblem& p)
{
    return p.groups == 1 && c10::multiply_integers(p.g.kernel) == 1 && !conv_padded(p.g) && window_counts(p.in, p.g) == p.out;
}

std::vector<int64_t> activation_sizes(int64_t n, int64_t channels, const std::vector<int64_t>& spatial)
{
    std::vector<int64_t> sizes = {n, channels};
    sizes.insert(sizes.end(), spatial.begin(), spatial.end());
    return sizes;
}

// `positions` holds the gradient at the strided positions; the others are zero
at::Tensor scatter_positions(const at::Tensor& positions, const ConvProblem& p)
{
    if (conv_unit_stride(p.g)) return positions;
    at::Tensor grad_input = at::zeros(activation_sizes(p.n, p.cx, p.in), positions.options());
    strided_positions(grad_input, p.g).copy_(positions);
    return grad_input;
}

at::Tensor pointwise_forward(const ConvProblem& p, const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias)
{
    at::Tensor w = weight.reshape({1, p.cy, p.cx}).expand({p.n, p.cy, p.cx});
    at::Tensor columns = strided_positions(x, p.g).reshape({p.n, p.cx, -1});
    at::Tensor y = bias.defined() ? at::baddbmm(bias.view({p.cy, 1}), w, columns) : at::bmm(w, columns);
    return y.view(activation_sizes(p.n, p.cy, p.out));
}

at::Tensor pointwise_grad_input(const ConvProblem& p, const at::Tensor& y, const at::Tensor& weight)
{
    at::Tensor w = weight.reshape({1, p.cy, p.cx}).transpose(1, 2).expand({p.n, p.cx, p.cy});
    at::Tensor product = at::bmm(w, y.reshape({p.n, p.cy, -1}));
    return scatter_positions(product.view(activation_sizes(p.n, p.cx, p.out)), p);
}

using ConvRoute = std::function<at::Tensor()>;

// the faster of two ways to run a pass, timed the first time each problem is seen
at::Tensor run_faster(std::string_view pass, const ConvProblem& p, const at::Tensor& like, const ConvRoute& first, const ConvRoute& second)
{
    TuneKey key = TuneKey().add(pass, static_cast<uint64_t>(like.scalar_type())).add("n", p.n).add("groups", p.groups).add("cx", p.cx).add("cy", p.cy);
    for (size_t d = 0; d < p.in.size(); d++) {
        key.add("in", p.in[d]).add("out", p.out[d]).add("kernel", p.g.kernel[d]).add("stride", p.g.stride[d]);
        key.add("padding", p.g.padding[d]).add("dilation", p.g.dilation[d]);
    }
    size_t route = get_device_context(like)->tuner->choose(key, {[&]() { return first().defined(); }, [&]() { return second().defined(); }});
    if (route == 0) {
        if (at::Tensor out = first(); out.defined()) return out;
    }
    return second();
}

at::Tensor implicit_forward(const ConvProblem& p, const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias)
{
    if (pointwise(p)) return pointwise_forward(p, x, weight, bias);
    auto winograd = [&]() { return winograd_conv(p, x, weight, bias, false); };
    auto implicit = [&]() {
        at::Tensor y = at::empty(activation_sizes(p.n, p.groups * p.cy, p.out), x.options());
        dispatch_conv_shader(ConvMode::FORWARD, p, x, weight, y, bias);
        return y;
    };
    return winograd_applies(p, x, p.cx, p.cy, p.out) ? run_faster("winograd forward", p, x, winograd, implicit) : implicit();
}

at::Tensor implicit_grad_input(const ConvProblem& p, const at::Tensor& y, const at::Tensor& weight, const at::Tensor& bias)
{
    if (pointwise(p) && !bias.defined()) return pointwise_grad_input(p, y, weight);
    auto winograd = [&]() { return winograd_conv(p, y, weight, bias, true); };
    auto implicit = [&]() {
        at::Tensor x = at::empty(activation_sizes(p.n, p.groups * p.cx, p.in), y.options());
        dispatch_conv_shader(ConvMode::GRAD_INPUT, p, x, weight, y, bias);
        return x;
    };
    return winograd_applies(p, y, p.cy, p.cx, p.in) ? run_faster("winograd grad input", p, y, winograd, implicit) : implicit();
}

struct GradWeightSplits {
    int64_t splits;
    int64_t chunk;
};

GradWeightSplits depthwise_splits(const ConvProblem& p)
{
    int64_t rows = p.n * c10::multiply_integers(p.out) / p.out.back();
    int64_t runs = rows * ceil_div(p.out.back(), depthwise_run(ConvMode::GRAD_WEIGHT, p.g));
    int64_t lanes = DEPTHWISE_WG / (c10::multiply_integers(p.g.kernel) / p.g.kernel.back());
    int64_t splits = std::max<int64_t>(1, std::min(ceil_div(256, p.groups), runs / (8 * lanes)));
    int64_t chunk = ceil_div(runs, splits);
    return {ceil_div(runs, chunk), chunk};
}

GradWeightSplits gemm_splits(const ConvProblem& p, DeviceContext* device, at::ScalarType dtype)
{
    const int64_t target_threads = 65536;
    const int64_t min_chunk = 256;
    int64_t taps = c10::multiply_integers(p.g.kernel);
    int64_t length = p.n * c10::multiply_integers(p.out);
    ConvLaunch launch = conv_launch(device, dtype, p.cy);
    auto [grid_x, grid_y] = conv_grid(launch, p.cy, p.cx * taps);
    int64_t threads = launch.direct ? p.cx * taps * grid_y * p.groups : grid_x * grid_y * CONV_WG * CONV_WG * p.groups;
    int64_t max_splits = std::max<int64_t>(1, device->properties.limits.maxComputeWorkGroupCount[2] / p.groups);
    int64_t splits = std::clamp<int64_t>(ceil_div(target_threads, threads), 1, std::max<int64_t>(1, length / min_chunk));
    if (device->support_coopmat) {
        int64_t tiles = ceil_div(p.cy, 64) * ceil_div(p.cx * taps, 64) * p.groups;
        splits = std::clamp<int64_t>(ceil_div(128, tiles), 1, std::max<int64_t>(1, length / min_chunk));
    }
    splits = std::min(splits, max_splits);
    int64_t chunk = ceil_div(ceil_div(length, splits), CONV_TILE_K) * CONV_TILE_K;
    return {ceil_div(length, chunk), chunk};
}

at::Tensor split_grad_weight(const ConvProblem& p, const at::Tensor& x, const at::Tensor& y)
{
    bool depthwise = depthwise_applies(ConvMode::GRAD_WEIGHT, p, x);
    auto [splits, chunk] = depthwise ? depthwise_splits(p) : gemm_splits(p, get_device_context(x), x.scalar_type());
    at::Tensor partial =
        at::empty({splits, p.groups * p.cy, p.cx * c10::multiply_integers(p.g.kernel)}, x.options().dtype(reduce_accumulate_dtype(x.scalar_type())));
    if (!fits_32bit_indexing({partial})) return at::Tensor();
    dispatch_conv_shader(ConvMode::GRAD_WEIGHT, p, x, partial, y, at::Tensor(), splits, chunk);
    at::Tensor summed = splits == 1 ? partial.squeeze(0) : at::sum(partial, 0);
    return summed.to(x.scalar_type());
}

at::Tensor implicit_grad_weight(const ConvProblem& p, const at::Tensor& x, const at::Tensor& y, c10::IntArrayRef weight_sizes)
{
    auto winograd = [&]() { return winograd_grad_weight(p, x, y); };
    auto split = [&]() { return split_grad_weight(p, x, y); };
    at::Tensor grad_weight = winograd_applies(p, x, p.cx, p.cy, p.out) ? run_faster("winograd grad weight", p, x, winograd, split) : split();
    return grad_weight.defined() ? grad_weight.view(weight_sizes) : grad_weight;
}

ConvProblem forward_problem(
    const at::Tensor& x,
    const at::Tensor& weight,
    const ConvGeometry& g,
    int64_t groups,
    c10::optional<std::vector<int64_t>> window_override = c10::nullopt)
{
    std::vector<int64_t> in(x.sizes().begin() + 2, x.sizes().end());
    std::vector<int64_t> out = window_override.has_value() ? *window_override : window_counts(in, g);
    return ConvProblem{g, x.size(0), groups, x.size(1) / groups, weight.size(0) / groups, in, out};
}

ConvProblem transposed_problem(const at::Tensor& y, const at::Tensor& weight, const ConvGeometry& g, int64_t groups, std::vector<int64_t> in)
{
    std::vector<int64_t> out(y.sizes().begin() + 2, y.sizes().end());
    return ConvProblem{g, y.size(0), groups, weight.size(1), y.size(1) / groups, in, out};
}

at::MemoryFormat conv_memory_format(const at::Tensor& input, const at::Tensor& weight)
{
    for (at::MemoryFormat format : {input.suggest_memory_format(), weight.suggest_memory_format()}) {
        if (format != at::MemoryFormat::Contiguous) return format;
    }
    return at::MemoryFormat::Contiguous;
}

at::Tensor convolution_vulkan(
    const at::Tensor& input,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride_,
    c10::SymIntArrayRef padding_,
    c10::SymIntArrayRef dilation_,
    bool transposed,
    c10::SymIntArrayRef output_padding_,
    c10::SymInt groups_)
{
    for (const at::Tensor* t : {&weight, bias.has_value() ? &*bias : nullptr}) {
        TORCH_CHECK(!t || !t->defined() || t->device() == input.device(), "Expected all tensors to be on the same device, but found at least two devices, ",
            input.device(), " and ", t->device(), "!");
        TORCH_CHECK(!t || !t->defined() || t->scalar_type() == input.scalar_type(), "Input type (", input.toString(), ") and ",
            t == &weight ? "weight" : "bias", " type (", t->toString(), ") should be the same");
    }
    TORCH_CHECK_NOT_IMPLEMENTED(input.scalar_type() != at::kBool, "convolution is not implemented for '", input.scalar_type(), "'");
    int64_t groups = groups_.guard_int(__FILE__, __LINE__);
    std::vector<int64_t> kernel = spatial_kernel(weight);
    int64_t dims = static_cast<int64_t>(kernel.size());
    ConvGeometry g = make_geometry(kernel, to_ints(stride_), to_ints(padding_), to_ints(dilation_));
    std::vector<int64_t> output_size;
    if (transposed) {
        std::vector<int64_t> output_padding = expand_param(to_ints(output_padding_), dims);
        for (int64_t d = 0; d < dims; d++) {
            TORCH_CHECK(output_padding[d] < g.stride[d] || output_padding[d] < g.dilation[d],
                "output padding must be smaller than either stride or dilation, but got output_padding ", output_padding[d], ", stride ", g.stride[d],
                " and dilation ", g.dilation[d]);
        }
        output_size = transposed_output_size(input, g, output_padding);
    }

    at::Tensor b = bias.has_value() && bias->defined() ? bias->contiguous() : at::Tensor();
    at::MemoryFormat format = conv_memory_format(input, weight);
    at::Tensor xc = input.contiguous();
    at::Tensor w = weight.contiguous();
    ConvProblem p = transposed ? transposed_problem(xc, w, g, groups, output_size) : forward_problem(xc, w, g, groups);
    if (implicit_gemm_supported(p, {xc, w, b})) {
        return (transposed ? implicit_grad_input(p, xc, w, b) : implicit_forward(p, xc, w, b)).contiguous(format);
    }

    // the composites round every matmul, col2im sum and the bias, so 16-bit floats run them in float32 and round once
    at::ScalarType dtype = input.scalar_type();
    bool upcast = is_low_prec(dtype);
    at::Tensor xa = upcast ? input.to(at::kFloat) : input;
    at::Tensor wa = upcast ? weight.to(at::kFloat) : weight;
    c10::optional<at::Tensor> ba = upcast && b.defined() ? c10::optional<at::Tensor>(b.to(at::kFloat)) : bias;
    at::Tensor output = transposed ? conv_transpose_forward(xa, wa, g, groups, output_size) : conv_forward(xa, wa, g, groups);
    return add_bias(output, ba).to(dtype).contiguous(format);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> convolution_backward_vulkan(const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight,
    c10::SymIntArrayRef stride_, c10::SymIntArrayRef padding_, c10::SymIntArrayRef dilation_, bool transposed, c10::SymIntArrayRef /* output_padding */,
    c10::SymInt groups_, std::array<bool, 3> output_mask)
{
    int64_t groups = groups_.guard_int(__FILE__, __LINE__);
    std::vector<int64_t> kernel = spatial_kernel(weight);
    int64_t dims = static_cast<int64_t>(kernel.size());
    ConvGeometry g = make_geometry(kernel, to_ints(stride_), to_ints(padding_), to_ints(dilation_));
    int64_t n = input.size(0);

    at::Tensor grad_input, grad_weight, grad_bias;
    std::vector<int64_t> spatial(input.sizes().begin() + 2, input.sizes().end());

    std::vector<int64_t> grad_spatial(grad_output.sizes().begin() + 2, grad_output.sizes().end());
    ConvProblem p = transposed ? transposed_problem(input, weight, g, groups, grad_spatial) : forward_problem(input, weight, g, groups, grad_spatial);
    at::MemoryFormat format = conv_memory_format(input, weight);
    if (output_mask[0] || output_mask[1]) {
        at::Tensor go = grad_output.contiguous();
        at::Tensor in = input.contiguous();
        at::Tensor w = weight.contiguous();
        const at::Tensor& x = transposed ? go : in;
        const at::Tensor& y = transposed ? in : go;
        if (implicit_gemm_supported(p, {x, w, y})) {
            if (output_mask[0]) grad_input = transposed ? implicit_forward(p, go, w, at::Tensor()) : implicit_grad_input(p, go, w, at::Tensor());
            if (output_mask[1]) grad_weight = implicit_grad_weight(p, x, y, weight.sizes());
        }
    }

    if (output_mask[0] && !grad_input.defined()) {
        grad_input = transposed ? conv_forward(grad_output, weight, g, groups, spatial) : conv_transpose_forward(grad_output, weight, g, groups, spatial);
    }
    if (output_mask[1] && !grad_weight.defined()) {
        int64_t positions = 1;
        for (int64_t s : (transposed ? spatial : grad_spatial)) positions *= s;
        at::Tensor cols = (transposed ? im2col_nd(grad_output, g, spatial) : im2col_nd(input, g)).view({n, groups, -1, positions});
        const at::Tensor& rows = transposed ? input : grad_output;
        at::Tensor grouped = rows.reshape({n, groups, rows.size(1) / groups, positions});
        grad_weight = at::sum(at::matmul(grouped, cols.transpose(2, 3)), 0).reshape(weight.sizes());
    }
    if (output_mask[2]) {
        std::vector<int64_t> reduce = {0};
        for (int64_t d = 0; d < dims; d++) reduce.push_back(2 + d);
        grad_bias = at::sum(grad_output, reduce);
    }
    if (grad_input.defined()) grad_input = grad_input.contiguous(format);
    if (grad_weight.defined()) grad_weight = grad_weight.contiguous(format);
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

// the direct slow/depthwise convolution ops, with the CPU's kernel_size check
at::Tensor direct_convolution(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    int64_t groups)
{
    std::vector<int64_t> kernel = spatial_kernel(weight);
    std::vector<int64_t> requested = to_ints(kernel_size);
    TORCH_CHECK(requested == kernel, "kernel_size ", c10::IntArrayRef(requested), " must match weight spatial dimensions ", c10::IntArrayRef(kernel));
    std::vector<c10::SymInt> ones(kernel.size(), 1);
    std::vector<c10::SymInt> zeros(kernel.size(), 0);
    return convolution_vulkan(self, weight, bias, stride, padding, dilation.empty() ? c10::SymIntArrayRef(ones) : dilation,
                              transposed, output_padding.empty() ? c10::SymIntArrayRef(zeros) : output_padding, groups);
}

at::Tensor slow_conv_transpose_vulkan(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef output_padding,
    c10::SymIntArrayRef dilation)
{
    return direct_convolution(self, weight, kernel_size, bias, stride, padding, dilation, true, output_padding, 1);
}

at::Tensor slow_conv_dilated_vulkan(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation)
{
    return direct_convolution(self, weight, kernel_size, bias, stride, padding, dilation, false, {}, 1);
}

at::Tensor slow_conv_forward_vulkan(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding)
{
    return direct_convolution(self, weight, kernel_size, bias, stride, padding, {}, false, {}, 1);
}

at::Tensor& slow_conv_forward_out_vulkan(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    at::Tensor& out)
{
    return fill_out(out, slow_conv_forward_vulkan(self, weight, kernel_size, bias, stride, padding));
}

at::Tensor conv_depthwise_vulkan(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation)
{
    return direct_convolution(self, weight, kernel_size, bias, stride, padding, dilation, false, {}, self.size(1));
}

at::Tensor& conv_depthwise_out_vulkan(
    const at::Tensor& self,
    const at::Tensor& weight,
    c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    at::Tensor& out)
{
    return fill_out(out, conv_depthwise_vulkan(self, weight, kernel_size, bias, stride, padding, dilation));
}

at::Tensor& slow_conv_transpose3d_out_vulkan(const at::Tensor& self, const at::Tensor& weight, c10::SymIntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias, c10::SymIntArrayRef stride, c10::SymIntArrayRef padding, c10::SymIntArrayRef output_padding,
    c10::SymIntArrayRef dilation, at::Tensor& out)
{
    return fill_out(out, slow_conv_transpose_vulkan(self, weight, kernel_size, bias, stride, padding, output_padding, dilation));
}

using SlowConvTranspose2dOp = StructuredKernel<&slow_conv_transpose_vulkan, at::meta::structured_slow_conv_transpose2d>;

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("im2col", &im2col_vulkan);
    m.impl("im2col.out", &im2col_out_vulkan);
    m.impl("col2im", &col2im_vulkan);
    m.impl("col2im.out", &col2im_out_vulkan);
    m.impl("convolution_overrideable", &convolution_vulkan);
    m.impl("convolution_backward_overrideable", &convolution_backward_vulkan);
    m.impl("slow_conv_transpose2d", &SlowConvTranspose2dOp::functional);
    m.impl("slow_conv_transpose2d.out", &SlowConvTranspose2dOp::out);
    m.impl("slow_conv_transpose3d", &slow_conv_transpose_vulkan);
    m.impl("slow_conv_transpose3d.out", &slow_conv_transpose3d_out_vulkan);
    m.impl("slow_conv_dilated2d", &slow_conv_dilated_vulkan);
    m.impl("slow_conv_dilated3d", &slow_conv_dilated_vulkan);
    m.impl("_slow_conv2d_forward", &slow_conv_forward_vulkan);
    m.impl("_slow_conv2d_forward.output", &slow_conv_forward_out_vulkan);
    m.impl("slow_conv3d_forward", &slow_conv_forward_vulkan);
    m.impl("slow_conv3d_forward.output", &slow_conv_forward_out_vulkan);
    m.impl("_conv_depthwise2d", &conv_depthwise_vulkan);
    m.impl("_conv_depthwise2d.out", &conv_depthwise_out_vulkan);
    m.impl("conv_depthwise3d", &conv_depthwise_vulkan);
}
