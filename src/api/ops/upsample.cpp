#include <torch/extension.h>
#include <ATen/ops/_upsample_bicubic2d_aa_meta.h>
#include <ATen/ops/_upsample_bicubic2d_aa_backward_meta.h>
#include <ATen/ops/_upsample_bilinear2d_aa_meta.h>
#include <ATen/ops/_upsample_bilinear2d_aa_backward_meta.h>
#include <ATen/ops/_upsample_lanczos2d_aa_meta.h>
#include <ATen/ops/_upsample_lanczos2d_aa_backward_meta.h>
#include <ATen/ops/_upsample_nearest_exact1d_meta.h>
#include <ATen/ops/_upsample_nearest_exact1d_backward_meta.h>
#include <ATen/ops/_upsample_nearest_exact2d_meta.h>
#include <ATen/ops/_upsample_nearest_exact2d_backward_meta.h>
#include <ATen/ops/_upsample_nearest_exact3d_meta.h>
#include <ATen/ops/_upsample_nearest_exact3d_backward_meta.h>
#include <ATen/ops/upsample_bicubic2d_meta.h>
#include <ATen/ops/upsample_bicubic2d_backward_meta.h>
#include <ATen/ops/upsample_bilinear2d_meta.h>
#include <ATen/ops/upsample_bilinear2d_backward_meta.h>
#include <ATen/ops/upsample_linear1d_meta.h>
#include <ATen/ops/upsample_linear1d_backward_meta.h>
#include <ATen/ops/upsample_nearest1d_meta.h>
#include <ATen/ops/upsample_nearest1d_backward_meta.h>
#include <ATen/ops/upsample_nearest2d_meta.h>
#include <ATen/ops/upsample_nearest2d_backward_meta.h>
#include <ATen/ops/upsample_nearest3d_meta.h>
#include <ATen/ops/upsample_nearest3d_backward_meta.h>
#include <ATen/ops/upsample_trilinear3d_meta.h>
#include <ATen/ops/upsample_trilinear3d_backward_meta.h>
#include <ATen/native/UpSample.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "api/ops/helpers.h"

namespace {

enum class ResampleMode {
    NEAREST = 0,
    NEAREST_EXACT = 1,
    LINEAR = 2,
    CUBIC = 3,
    AA_LINEAR = 4,
    AA_CUBIC = 5,
    AA_LANCZOS = 6
};

using Scales = std::vector<c10::optional<double>>;

// in the opmath type, as the CPU
double axis_scale(int64_t input, int64_t output, bool align_corners, c10::optional<double> scale, bool double_math)
{
    if (double_math) return at::native::area_pixel_compute_scale<double>(input, output, align_corners, scale);
    return static_cast<double>(at::native::area_pixel_compute_scale<float>(input, output, align_corners, scale));
}

double aa_support(ResampleMode mode, double scale)
{
    double interp_size = mode == ResampleMode::AA_LINEAR ? 2.0 : mode == ResampleMode::AA_LANCZOS ? 6.0 : 4.0;
    return scale >= 1.0 ? interp_size * 0.5 * scale : interp_size * 0.5;
}

void dispatch_resample_shader(
    const at::Tensor& input,
    const at::Tensor& output,
    int64_t in_length,
    int64_t out_length,
    int64_t inner,
    double scale,
    double support,
    ResampleMode mode,
    bool align_corners,
    bool backward)
{
    uint64_t count = output.numel();
    if (count == 0) return;
    DeviceContext* device = get_device_context(output);
    at::ScalarType dtype = output.scalar_type();
    uint32_t workgroupSizeX = get_dtype_workgroup_size(dtype, 1, device);

    kernels::Resample::Spec spec{
        .MODE = mode,
        .BACKWARD = backward,
        .ALIGN_CORNERS = align_corners,
        .WG_x = workgroupSizeX,
    };

    Bindings io;
    kernels::Resample::Push push{
        .input = io.read(input),
        .output = io.write(output),
        .count = count,
        .in_length = static_cast<uint32_t>(in_length),
        .out_length = static_cast<uint32_t>(out_length),
        .inner = static_cast<uint32_t>(inner),
        .padding = uint32_t(0),
        .scale = PushScalar{scale, dtype},
        .support = PushScalar{support, dtype},
    };

    dispatch_kernel(
        device, ShaderKey{torchvulkan::Kernel::RESAMPLE, dtype}, device->default_subgroup_size, spec, push, io, get_group_count(count, workgroupSizeX), 1, 1);
}

bool is_nearest(ResampleMode mode) { return mode == ResampleMode::NEAREST || mode == ResampleMode::NEAREST_EXACT; }

bool is_aa(ResampleMode mode) { return mode == ResampleMode::AA_LINEAR || mode == ResampleMode::AA_CUBIC || mode == ResampleMode::AA_LANCZOS; }

at::ScalarType compute_dtype(const at::Tensor& self)
{
    return (self.scalar_type() == at::kDouble && can_dispatch(get_device_context(self), torchvulkan::Kernel::RESAMPLE, at::kDouble)) ? at::kDouble : at::kFloat;
}

// quantized to int16 as ATen's _compute_index_ranges_int16_weights
struct FixedPointTaps {
    std::vector<int64_t> index_min;
    std::vector<int64_t> index_size;
    std::vector<int16_t> weights;
    int64_t taps = 0;
    int64_t precision = 0;
};

double cubic_convolution1(double x, double a) { return ((a + 2) * x - (a + 3)) * x * x + 1; }
double cubic_convolution2(double x, double a) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; }

double resample_filter(ResampleMode mode, double x)
{
    x = std::abs(x);
    if (mode == ResampleMode::LINEAR || mode == ResampleMode::AA_LINEAR) return x < 1.0 ? 1.0 - x : 0.0;
    if (mode == ResampleMode::AA_LANCZOS) {
        // Lanczos with a = 3 (PIL's), sinc(x) sinc(x / 3)
        if (x >= 3.0) return 0.0;
        if (x == 0.0) return 1.0;
        double px = M_PI * x;
        return 3.0 * std::sin(px) * std::sin(px / 3.0) / (px * px);
    }
    double a = mode == ResampleMode::AA_CUBIC ? -0.5 : -0.75;
    if (x < 1.0) return cubic_convolution1(x, a);
    if (x < 2.0) return cubic_convolution2(x, a);
    return 0.0;
}

FixedPointTaps fixed_point_taps(int64_t input, int64_t output, bool align_corners, c10::optional<double> opt_scale, ResampleMode mode)
{
    bool antialias = is_aa(mode);
    int64_t interp_size = (mode == ResampleMode::LINEAR || mode == ResampleMode::AA_LINEAR) ? 2 : mode == ResampleMode::AA_LANCZOS ? 6 : 4;
    double scale = at::native::area_pixel_compute_scale<double>(input, output, align_corners, opt_scale);
    double support = antialias && scale >= 1.0 ? interp_size * 0.5 * scale : interp_size * 0.5;
    int64_t max_interp = antialias ? static_cast<int64_t>(std::ceil(support)) * 2 + 1 : interp_size;

    FixedPointTaps t;
    t.taps = max_interp;
    std::vector<double> weights(output * max_interp, 0.0);
    double wt_max = 0.0;
    for (int64_t i = 0; i < output; i++) {
        double* w = weights.data() + i * max_interp;
        int64_t xmin = 0, xsize = 0;
        if (antialias) {
            double center = scale * (i + 0.5);
            double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
            xmin = std::max(static_cast<int64_t>(center - support + 0.5), int64_t(0));
            xsize = std::clamp(std::min(static_cast<int64_t>(center + support + 0.5), input) - xmin, int64_t(0), max_interp);
            double total = 0.0;
            for (int64_t j = 0; j < xsize; j++) {
                w[j] = resample_filter(mode, (j + xmin - center + 0.5) * invscale);
                total += w[j];
            }
            for (int64_t j = 0; j < xsize && total != 0.0; j++) w[j] /= total;
        } else {
            // out-of-range taps fold onto the edge pixel, as _compute_indices_min_size_weights does
            bool cubic = max_interp > 2;
            double real = at::native::area_pixel_compute_source_index<double>(scale, i, align_corners, cubic);
            int64_t input_index = std::min(static_cast<int64_t>(std::floor(static_cast<float>(real))), input - 1);
            double lambda = std::min(std::max(real - input_index, 0.0), 1.0);
            int64_t half = static_cast<int64_t>(max_interp * 0.5);
            int64_t unbound_min = input_index - half + 1;
            int64_t unbound_max = input_index + half + 1;
            xmin = std::max(unbound_min, int64_t(0));
            xsize = std::clamp(std::min(unbound_max, input) - xmin, int64_t(0), max_interp);
            int64_t w_index = 0;
            for (int64_t j = 0; j < max_interp; j++) {
                double value = resample_filter(mode, static_cast<double>(j + 1 - half) - lambda);
                if (unbound_min + j <= 0) w_index = 0;
                else if (unbound_min + j >= input - 1) w_index = xsize - 1;
                w[w_index] += value;
                w_index++;
            }
        }
        for (int64_t j = 0; j < max_interp; j++) wt_max = std::max(wt_max, w[j]);
        t.index_min.push_back(xmin);
        t.index_size.push_back(xsize);
    }

    int64_t precision = 0;
    for (precision = 0; precision < 22; precision++) {
        int next = static_cast<int>(0.5 + wt_max * (1 << (precision + 1)));
        if (next >= (1 << 15)) break;
    }
    t.precision = precision;
    for (double v : weights) {
        double scaled = v * (1 << precision);
        t.weights.push_back(static_cast<int16_t>(scaled < 0 ? static_cast<int>(-0.5 + scaled) : static_cast<int>(0.5 + scaled)));
    }
    return t;
}

void dispatch_resample_u8_shader(const at::Tensor& input, const at::Tensor& output, const FixedPointTaps& t, int64_t in_length, int64_t out_length, int64_t inner)
{
    uint64_t count = output.numel();
    if (count == 0) return;
    DeviceContext* device = get_device_context(output);
    at::Tensor index_min = at::tensor(t.index_min, at::kLong).to(output.device());
    at::Tensor index_size = at::tensor(t.index_size, at::kLong).to(output.device());
    at::Tensor weights = at::tensor(t.weights, at::kShort).to(output.device());
    uint32_t workgroupSizeX = get_dtype_workgroup_size(at::kByte, 1, device);

    kernels::ResampleU8::Spec spec{
        .WG_x = workgroupSizeX,
    };

    Bindings io;
    kernels::ResampleU8::Push push{
        .input = io.read(input),
        .output = io.write(output),
        .index_min = io.read(index_min),
        .index_size = io.read(index_size),
        .weights = io.read(weights),
        .count = count,
        .in_length = static_cast<uint32_t>(in_length),
        .out_length = static_cast<uint32_t>(out_length),
        .inner = static_cast<uint32_t>(inner),
        .taps = static_cast<uint32_t>(t.taps),
        .precision = static_cast<uint32_t>(t.precision),
    };

    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::RESAMPLE_U8, at::kByte, at::kShort}, device->default_subgroup_size, spec, push, io,
        get_group_count(count, workgroupSizeX), 1, 1);
}

at::Tensor with_length(const at::Tensor& t, int64_t axis, int64_t length)
{
    std::vector<int64_t> shape = t.sizes().vec();
    shape[axis] = length;
    return at::empty(shape, t.options());
}

int64_t elements_after(const at::Tensor& t, int64_t axis) { return c10::multiply_integers(t.sizes().slice(axis + 1)); }

// ATen's fixed-point separable uint8 passes
at::Tensor resample_forward_u8(const at::Tensor& self, const std::vector<int64_t>& output_size, const Scales& scales, ResampleMode mode, bool align_corners)
{
    at::Tensor current = self.contiguous();
    for (int64_t axis = current.dim() - 1; axis >= 2; axis--) {
        int64_t in_length = current.size(axis);
        int64_t out_length = output_size[axis - 2];
        if (in_length == out_length) continue;
        at::Tensor next = with_length(current, axis, out_length);
        dispatch_resample_u8_shader(current, next, fixed_point_taps(in_length, out_length, align_corners, scales[axis - 2], mode), in_length, out_length,
            elements_after(current, axis));
        current = next;
    }
    return current.is_same(self) ? self.clone() : current;
}

at::Tensor resample_axis(const at::Tensor& t, int64_t axis, int64_t in_length, int64_t out_length, c10::optional<double> opt_scale, ResampleMode mode,
    bool align_corners, bool backward)
{
    if (is_aa(mode) && in_length == out_length) return t;
    at::Tensor result = with_length(t, axis, backward ? in_length : out_length);
    double scale = axis_scale(in_length, out_length, !is_nearest(mode) && align_corners, opt_scale, t.scalar_type() == at::kDouble);
    double support = is_aa(mode) ? aa_support(mode, scale) : 0.0;
    dispatch_resample_shader(t, result, in_length, out_length, elements_after(t, axis), scale, support, mode, align_corners, backward);
    return result;
}

void check_resample_dtype(const at::Tensor& self, ResampleMode mode, int64_t dims)
{
    at::ScalarType dtype = self.scalar_type();
    bool floating = at::isFloatingType(dtype);
    bool allowed = floating;
    if (dtype == at::kByte) allowed = is_nearest(mode) || dims == 2;
    TORCH_CHECK_NOT_IMPLEMENTED(allowed, "\"upsample\" not implemented for '", dtype, "'");
}

// last axis first, as the CPU's separable path
at::Tensor resample_forward(const at::Tensor& self, const std::vector<int64_t>& output_size, const Scales& scales, ResampleMode mode, bool align_corners)
{
    check_resample_dtype(self, mode, static_cast<int64_t>(output_size.size()));
    if (self.numel() == 0) {
        std::vector<int64_t> shape = {self.size(0), self.size(1)};
        shape.insert(shape.end(), output_size.begin(), output_size.end());
        return at::empty(shape, self.options());
    }
    if (self.scalar_type() == at::kByte && !is_nearest(mode)) return resample_forward_u8(self, output_size, scales, mode, align_corners);

    at::Tensor current = self.to(compute_dtype(self)).contiguous();
    for (int64_t axis = self.dim() - 1; axis >= 2; axis--) {
        current = resample_axis(current, axis, self.size(axis), output_size[axis - 2], scales[axis - 2], mode, align_corners, /*backward=*/false);
    }
    return current.to(self.scalar_type());
}

at::Tensor resample_backward(const at::Tensor& grad_output, const std::vector<int64_t>& output_size, const std::vector<int64_t>& input_size,
    const Scales& scales, ResampleMode mode, bool align_corners)
{
    if (grad_output.numel() == 0) return at::zeros(input_size, grad_output.options());

    at::Tensor current = grad_output.to(compute_dtype(grad_output)).contiguous();
    for (int64_t axis = 2; axis < grad_output.dim(); axis++) {
        current = resample_axis(current, axis, input_size[axis], output_size[axis - 2], scales[axis - 2], mode, align_corners, /*backward=*/true);
    }
    return current.to(grad_output.scalar_type());
}

at::Tensor upsample_nearest1d_vulkan(const at::Tensor& self, c10::SymIntArrayRef output_size, c10::optional<double> scales)
{
    return resample_forward(self, to_ints(output_size), {scales}, ResampleMode::NEAREST, false);
}

at::Tensor upsample_nearest_exact1d_vulkan(const at::Tensor& self, c10::SymIntArrayRef output_size, c10::optional<double> scales)
{
    return resample_forward(self, to_ints(output_size), {scales}, ResampleMode::NEAREST_EXACT, false);
}

at::Tensor upsample_nearest2d_vulkan(const at::Tensor& self, c10::SymIntArrayRef output_size, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::NEAREST, false);
}

at::Tensor upsample_nearest_exact2d_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::NEAREST_EXACT, false);
}

at::Tensor upsample_nearest3d_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, c10::optional<double> scales_d, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_d, scales_h, scales_w}, ResampleMode::NEAREST, false);
}

at::Tensor upsample_nearest_exact3d_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, c10::optional<double> scales_d, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_d, scales_h, scales_w}, ResampleMode::NEAREST_EXACT, false);
}

at::Tensor upsample_linear1d_vulkan(const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales)
{
    return resample_forward(self, to_ints(output_size), {scales}, ResampleMode::LINEAR, align_corners);
}

at::Tensor upsample_bilinear2d_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::LINEAR, align_corners);
}

at::Tensor upsample_trilinear3d_vulkan(const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales_d,
    c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_d, scales_h, scales_w}, ResampleMode::LINEAR, align_corners);
}

at::Tensor upsample_bicubic2d_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::CUBIC, align_corners);
}

at::Tensor upsample_bilinear2d_aa_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::AA_LINEAR, align_corners);
}

at::Tensor upsample_bicubic2d_aa_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::AA_CUBIC, align_corners);
}

at::Tensor upsample_lanczos2d_aa_vulkan(
    const at::Tensor& self, c10::SymIntArrayRef output_size, bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_forward(self, to_ints(output_size), {scales_h, scales_w}, ResampleMode::AA_LANCZOS, align_corners);
}

at::Tensor upsample_nearest1d_backward_vulkan(
    const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size, c10::optional<double> scales)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales}, ResampleMode::NEAREST, false);
}

at::Tensor upsample_nearest_exact1d_backward_vulkan(
    const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size, c10::optional<double> scales)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales}, ResampleMode::NEAREST_EXACT, false);
}

at::Tensor upsample_nearest2d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::NEAREST, false);
}

at::Tensor upsample_nearest_exact2d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::NEAREST_EXACT, false);
}

at::Tensor upsample_nearest3d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    c10::optional<double> scales_d, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_d, scales_h, scales_w}, ResampleMode::NEAREST, false);
}

at::Tensor upsample_nearest_exact3d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    c10::optional<double> scales_d, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_d, scales_h, scales_w}, ResampleMode::NEAREST_EXACT, false);
}

at::Tensor upsample_linear1d_backward_vulkan(
    const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size, bool align_corners, c10::optional<double> scales)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales}, ResampleMode::LINEAR, align_corners);
}

at::Tensor upsample_bilinear2d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::LINEAR, align_corners);
}

at::Tensor upsample_trilinear3d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    bool align_corners, c10::optional<double> scales_d, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_d, scales_h, scales_w}, ResampleMode::LINEAR, align_corners);
}

at::Tensor upsample_bicubic2d_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::CUBIC, align_corners);
}

at::Tensor upsample_bilinear2d_aa_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::AA_LINEAR, align_corners);
}

at::Tensor upsample_bicubic2d_aa_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::AA_CUBIC, align_corners);
}

at::Tensor upsample_lanczos2d_aa_backward_vulkan(const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    bool align_corners, c10::optional<double> scales_h, c10::optional<double> scales_w)
{
    return resample_backward(grad_output, to_ints(output_size), to_ints(input_size), {scales_h, scales_w}, ResampleMode::AA_LANCZOS, align_corners);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("upsample_nearest1d.out", &StructuredKernel<&upsample_nearest1d_vulkan, at::meta::structured_upsample_nearest1d>::out);
    m.impl("_upsample_nearest_exact1d.out", &StructuredKernel<&upsample_nearest_exact1d_vulkan, at::meta::structured__upsample_nearest_exact1d>::out);
    m.impl("upsample_nearest2d.out", &StructuredKernel<&upsample_nearest2d_vulkan, at::meta::structured_upsample_nearest2d>::out);
    m.impl("_upsample_nearest_exact2d.out", &StructuredKernel<&upsample_nearest_exact2d_vulkan, at::meta::structured__upsample_nearest_exact2d>::out);
    m.impl("upsample_nearest3d.out", &StructuredKernel<&upsample_nearest3d_vulkan, at::meta::structured_upsample_nearest3d>::out);
    m.impl("_upsample_nearest_exact3d.out", &StructuredKernel<&upsample_nearest_exact3d_vulkan, at::meta::structured__upsample_nearest_exact3d>::out);
    m.impl("upsample_linear1d.out", &StructuredKernel<&upsample_linear1d_vulkan, at::meta::structured_upsample_linear1d>::out);
    m.impl("upsample_bilinear2d.out", &StructuredKernel<&upsample_bilinear2d_vulkan, at::meta::structured_upsample_bilinear2d>::out);
    m.impl("upsample_trilinear3d.out", &StructuredKernel<&upsample_trilinear3d_vulkan, at::meta::structured_upsample_trilinear3d>::out);
    m.impl("upsample_bicubic2d.out", &StructuredKernel<&upsample_bicubic2d_vulkan, at::meta::structured_upsample_bicubic2d>::out);
    m.impl("_upsample_bilinear2d_aa.out", &StructuredKernel<&upsample_bilinear2d_aa_vulkan, at::meta::structured__upsample_bilinear2d_aa>::out);
    m.impl("_upsample_bicubic2d_aa.out", &StructuredKernel<&upsample_bicubic2d_aa_vulkan, at::meta::structured__upsample_bicubic2d_aa>::out);
    m.impl("_upsample_lanczos2d_aa.out", &StructuredKernel<&upsample_lanczos2d_aa_vulkan, at::meta::structured__upsample_lanczos2d_aa>::out);
    m.impl("upsample_nearest1d_backward.grad_input",
        &StructuredKernel<&upsample_nearest1d_backward_vulkan, at::meta::structured_upsample_nearest1d_backward>::out);
    m.impl("_upsample_nearest_exact1d_backward.grad_input",
        &StructuredKernel<&upsample_nearest_exact1d_backward_vulkan, at::meta::structured__upsample_nearest_exact1d_backward>::out);
    m.impl("upsample_nearest2d_backward.grad_input",
        &StructuredKernel<&upsample_nearest2d_backward_vulkan, at::meta::structured_upsample_nearest2d_backward>::out);
    m.impl("_upsample_nearest_exact2d_backward.grad_input",
        &StructuredKernel<&upsample_nearest_exact2d_backward_vulkan, at::meta::structured__upsample_nearest_exact2d_backward>::out);
    m.impl("upsample_nearest3d_backward.grad_input",
        &StructuredKernel<&upsample_nearest3d_backward_vulkan, at::meta::structured_upsample_nearest3d_backward>::out);
    m.impl("_upsample_nearest_exact3d_backward.grad_input",
        &StructuredKernel<&upsample_nearest_exact3d_backward_vulkan, at::meta::structured__upsample_nearest_exact3d_backward>::out);
    m.impl(
        "upsample_linear1d_backward.grad_input", &StructuredKernel<&upsample_linear1d_backward_vulkan, at::meta::structured_upsample_linear1d_backward>::out);
    m.impl("upsample_bilinear2d_backward.grad_input",
        &StructuredKernel<&upsample_bilinear2d_backward_vulkan, at::meta::structured_upsample_bilinear2d_backward>::out);
    m.impl("upsample_trilinear3d_backward.grad_input",
        &StructuredKernel<&upsample_trilinear3d_backward_vulkan, at::meta::structured_upsample_trilinear3d_backward>::out);
    m.impl("upsample_bicubic2d_backward.grad_input",
        &StructuredKernel<&upsample_bicubic2d_backward_vulkan, at::meta::structured_upsample_bicubic2d_backward>::out);
    m.impl("_upsample_bilinear2d_aa_backward.grad_input",
        &StructuredKernel<&upsample_bilinear2d_aa_backward_vulkan, at::meta::structured__upsample_bilinear2d_aa_backward>::out);
    m.impl("_upsample_bicubic2d_aa_backward.grad_input",
        &StructuredKernel<&upsample_bicubic2d_aa_backward_vulkan, at::meta::structured__upsample_bicubic2d_aa_backward>::out);
    m.impl("_upsample_lanczos2d_aa_backward.grad_input",
        &StructuredKernel<&upsample_lanczos2d_aa_backward_vulkan, at::meta::structured__upsample_lanczos2d_aa_backward>::out);
}
