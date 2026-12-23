#pragma once
#include <ATen/TensorIterator.h>
#include <ATen/native/Resize.h>
#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/core/op_registration/adaption.h>
#include "api/fallback.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/builders.h"
#include "vulkan/shader.h"
#include "vulkan/autotuner.h"
#include "vulkan/kernel_args.h"
#include "generated/shader_structs.h"
#include <c10/core/Device.h>
#include <c10/core/impl/COW.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/MemoryFormat.h>
#include <c10/util/strides.h>
#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <vector>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

inline uint64_t batch_offset(const at::Tensor& t, int64_t batch) { return batch * t.stride(0) * t.element_size(); }

// the device a vulkan tensor lives on: ops dispatch there, whatever the current device is
inline DeviceContext* get_device_context(const at::Tensor& t)
{
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, "torchvulkan [ERROR]: Expected a vulkan tensor, but got one on ", t.device(), ".");
    return VulkanContext::Instance().GetDeviceContext(t.device().index());
}

// whether `kernel` was compiled for a storage kind that holds `dtype` (and `dtype2`, for kernels taking two) on this device
inline bool can_dispatch(const DeviceContext* device, torchvulkan::Kernel kernel, at::ScalarType dtype, at::ScalarType dtype2 = at::ScalarType::Undefined)
{
    return device->shader_manager->canDispatch(ShaderKey{kernel, dtype, dtype2});
}

// what a cast between two dtypes without a cast variant of their own goes through
inline at::ScalarType cast_bridge_dtype(at::ScalarType src, at::ScalarType dst)
{
    return at::isIntegralType(src, /*includeBool=*/true) && at::isIntegralType(dst, /*includeBool=*/true) ? at::kLong : at::kFloat;
}

// whether a cast runs on this device, directly or through cast_bridge_dtype
inline bool can_cast(const DeviceContext* device, at::ScalarType src, at::ScalarType dst)
{
    if (can_dispatch(device, torchvulkan::Kernel::CAST, src, dst)) return true;
    at::ScalarType mid = cast_bridge_dtype(src, dst);
    return can_dispatch(device, torchvulkan::Kernel::CAST, src, mid) && can_dispatch(device, torchvulkan::Kernel::CAST, mid, dst);
}

// the dtype whose byte-width variant moves `dtype`'s elements, for kernels that only copy (copy, index_gather)
inline c10::ScalarType get_dtype_width_variant(c10::ScalarType dtype)
{
    switch (c10::elementSize(dtype))
    {
        case 1: return c10::ScalarType::Byte;
        case 2: return c10::ScalarType::UInt16;
        case 4: return c10::ScalarType::UInt32;
        case 8: return c10::ScalarType::UInt64;
        case 16: return c10::ScalarType::ComplexDouble;
        default: TORCH_CHECK(false, "torchvulkan [ERROR]: no byte-width kernel for ", dtype, " elements.");
    }
}

// copy-only kernels move bytes, so a dtype is usable when its byte-width variant is
inline bool is_dtype_copyable(const at::Tensor& on, c10::ScalarType dtype, torchvulkan::Kernel kernel)
{
    return can_dispatch(get_device_context(on), kernel, get_dtype_width_variant(dtype));
}

// set by scripts/config.py, which compiles the shaders with the same table
inline int get_dtype_vec_size(at::ScalarType dtype) 
{
    size_t bytes = c10::elementSize(dtype);
    return bytes <= 16 ? torchvulkan::VEC_SIZE_FOR_BYTES[bytes] : 1;
}

// enough threads per workgroup to move 1KB, within what the device allows
inline uint32_t get_dtype_workgroup_size(at::ScalarType dtype, uint32_t vecSize, const DeviceContext* device) 
{
    size_t bytes = c10::elementSize(dtype);
    if (bytes == 0 || vecSize == 0) return 1;
    uint32_t size = static_cast<uint32_t>(1024 / (bytes * vecSize));
    size = std::min(size, device->properties.limits.maxComputeWorkGroupInvocations);
    size = std::min(size, device->properties.limits.maxComputeWorkGroupSize[0]);
    return std::max(size, 1u);
}

inline uint32_t get_group_count(uint64_t threads, uint32_t workgroupSize)
{
    uint64_t groups = (threads + workgroupSize - 1) / workgroupSize;
    TORCH_CHECK(groups <= std::numeric_limits<uint32_t>::max(), "torchvulkan [ERROR]: ", threads, " threads is too many for one dispatch.");
    return static_cast<uint32_t>(groups);
}

inline int64_t ceil_div(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

inline int64_t round_up(int64_t a, int64_t b)
{
    return ceil_div(a, b) * b;
}

inline uint64_t log2_ceil(uint64_t x)
{
    return std::bit_width(std::max<uint64_t>(x, 1) - 1);
}

inline bool fits_workgroup_size(const DeviceContext* device, uint64_t threads, uint32_t subgroupSize)
{
    const auto& limits = device->properties.limits;
    if (threads > limits.maxComputeWorkGroupInvocations || threads > limits.maxComputeWorkGroupSize[0]) return false;
    return !device->support_subgroup_control || threads <= static_cast<uint64_t>(subgroupSize) * device->max_workgroup_subgroups;
}

namespace kernels = torchvulkan::kernels;
using torchvulkan::PushScalar;

template <typename Spec, typename Push>
TuneDispatch kernel_dispatch(ShaderKey key, uint32_t subgroupSize, const Spec& spec, const Push& push, const Bindings& bindings, double flops, uint32_t groupX,
    uint32_t groupY = 1, uint32_t groupZ = 1)
{
    TuneDispatch d;
    d.key = key;
    d.subgroupSize = subgroupSize;
    d.spd = torchvulkan::build_spec(spec);
    d.pcs = torchvulkan::build_push(push, bindings);
    d.groupX = groupX;
    d.groupY = groupY;
    d.groupZ = groupZ;
    d.flops = flops;
    return d;
}

inline void dispatch_tuned_shader(DeviceContext* device, const TuneDispatch& d, const TuneConfig& config = {})
{
    DispatchCost cost{config.ns, d.flops};
    if (d.flops > 0 && config.flops > 0) cost.ns *= d.flops / config.flops;
    device->shader_manager->dispatchShader(d.key, d.subgroupSize, d.spd, d.pcs, d.groupX, d.groupY, d.groupZ, cost);
}

template <typename Spec, typename Push>
void dispatch_kernel(DeviceContext* device, ShaderKey key, uint32_t subgroupSize, const Spec& spec, const Push& push, const Bindings& bindings, uint32_t groupX,
    uint32_t groupY = 1, uint32_t groupZ = 1, const DispatchCost& cost = {})
{
    device->shader_manager->dispatchShader(
        key, subgroupSize, torchvulkan::build_spec(spec), torchvulkan::build_push(push, bindings), groupX, groupY, groupZ, cost);
}

template <typename Fn>
void for_each_range(int64_t total, int64_t limit, Fn&& fn)
{
    for (int64_t start = 0; start < total; start += limit) fn(start, std::min(limit, total - start));
}

// cached blocks count as free, and a power of two keeps the same tunings as free memory changes
inline int64_t rows_in_budget(DeviceContext* device, int64_t row_bytes, int64_t rows)
{
    size_t available = device->memoryFree() + device->cache.cachedDeviceBytes();
    int64_t budget = static_cast<int64_t>(std::max<size_t>(available / 2, size_t(64) << 20));
    int64_t fits = std::clamp<int64_t>(budget / std::max<int64_t>(row_bytes, 1), 1, std::max<int64_t>(rows, 1));
    return static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(fits)));
}

// Kernels index in uint32 and IntDivider is exact below 2^31, so every element of every operand must be
// reachable with a 31-bit element count and a 32-bit element offset. Larger tensors run on the CPU.
inline bool fits_32bit_indexing(std::initializer_list<at::Tensor> tensors)
{
    for (const at::Tensor& t : tensors)
    {
        if (!t.defined() || t.numel() == 0) continue;
        if (t.numel() > std::numeric_limits<int32_t>::max()) return false;
        uint64_t max_offset = 0;
        for (int64_t d = 0; d < t.dim(); d++)
        {
            if (t.stride(d) < 0) return false;
            max_offset += static_cast<uint64_t>(t.size(d) - 1) * static_cast<uint64_t>(t.stride(d));
        }
        if (max_offset > std::numeric_limits<uint32_t>::max()) return false;
    }
    return true;
}

inline bool fits_32bit_indexing(const at::TensorIterator& iter)
{
    for (int i = 0; i < iter.ntensors(); i++) {
        if (!fits_32bit_indexing({iter.tensor(i)})) return false;
    }
    return true;
}

// The metadata for a kernel that walks a TensorIterator's shape: the shape's sizes and fast-division
// constants, then one array of strides (in elements) per operand listed. An operand of -1 gets zero strides.
inline MetadataBuilder get_iter_metadata(const at::TensorIteratorBase& iter, std::initializer_list<int> operands)
{
    uint32_t ndim = static_cast<uint32_t>(iter.ndim());
    IntDivider sizes;
    for (uint32_t i = 0; i < ndim; i++) sizes.set(i, static_cast<uint32_t>(iter.shape()[i]));

    MetadataBuilder metadata{};
    metadata.push(sizes, ndim);
    for (int operand : operands)
    {
        uint32_t strides[MAX_DIMS] = {0};
        if (operand >= 0) {
            int64_t element_size = iter.element_size(operand);
            for (uint32_t i = 0; i < ndim; i++) strides[i] = static_cast<uint32_t>(iter.strides(operand)[i] / element_size);
        }
        metadata.push_array(strides, ndim);
    }
    return metadata;
}

// The same for a kernel that walks `sizes` directly, innermost dimension first, with each tensor's own strides.
inline MetadataBuilder get_shape_metadata(c10::IntArrayRef sizes, std::initializer_list<c10::IntArrayRef> strides_per_tensor)
{
    uint32_t ndim = static_cast<uint32_t>(sizes.size());
    IntDivider divider;
    for (uint32_t i = 0; i < ndim; i++) divider.set(i, static_cast<uint32_t>(sizes[ndim - 1 - i]));

    MetadataBuilder metadata{};
    metadata.push(divider, ndim);
    for (c10::IntArrayRef tensor_strides : strides_per_tensor)
    {
        uint32_t strides[MAX_DIMS] = {0};
        for (uint32_t i = 0; i < ndim; i++) strides[i] = static_cast<uint32_t>(tensor_strides[ndim - 1 - i]);
        metadata.push_array(strides, ndim);
    }
    return metadata;
}

// must match helpers/elementwise.slang
enum class OperandSource : uint32_t {
    TENSOR = 0,
    SCALAR = 1, // a CPU scalar
    SPLAT = 2, // a device tensor broadcast from one element
};

inline OperandSource operand_source(const at::TensorIteratorBase& iter, int arg)
{
    if (iter.is_cpu_scalar(arg)) return OperandSource::SCALAR;
    return iter.is_scalar(arg) ? OperandSource::SPLAT : OperandSource::TENSOR;
}

inline uint64_t bind_iter_operand(Bindings& io, const at::TensorIteratorBase& iter, int arg)
{
    const at::Tensor& t = iter.tensor(arg);
    uint64_t offset = static_cast<const char*>(iter.data_ptr(arg)) - static_cast<const char*>(t.const_data_ptr());
    return arg < iter.noutputs() ? io.write(t, offset) : io.read(t, offset);
}

inline bool is_iter_contiguous(const at::TensorIteratorBase& iter, std::initializer_list<int> args)
{
    if (iter.ndim() == 0) return true;
    if (iter.ndim() > 1) return false;
    for (int arg : args) {
        if (arg >= 0 && iter.strides(arg)[0] != iter.element_size(arg)) return false;
    }
    return true;
}

// operands in the order the shader takes their strides, -1 for one it doesn't read element by element
struct IterLayout {
    bool contiguous;
    uint32_t ndim;
    uint64_t numel;
    uint32_t workgroup_size;
    uint32_t groups;

    IterLayout(const at::TensorIteratorBase& iter, std::initializer_list<int> operands, at::ScalarType dtype, uint32_t vec = 1)
        : contiguous(is_iter_contiguous(iter, operands)), ndim(contiguous ? 0 : static_cast<uint32_t>(iter.ndim())), numel(static_cast<uint64_t>(iter.numel())),
          workgroup_size(get_dtype_workgroup_size(dtype, vec, get_device_context(iter.output()))),
          groups(get_group_count(contiguous ? (numel + vec - 1) / vec : numel, workgroup_size))
    {
        if (contiguous) return;
        builder_ = get_iter_metadata(iter, operands);
        metadata_ = builder_.build();
    }
    IterLayout(const IterLayout&) = delete; // metadata_ points into builder_
    IterLayout& operator=(const IterLayout&) = delete;

    const Metadata* metadata() const { return contiguous ? nullptr : &metadata_; }

private:
    MetadataBuilder builder_;
    Metadata metadata_{};
};

// as CUDA's gpu_kernel does
template <typename Fn>
void for_each_32bit_iter(at::TensorIteratorBase& iter, Fn&& fn)
{
    if (iter.can_use_32bit_indexing()) return fn(iter);
    for (at::TensorIterator& sub : iter.with_32bit_indexing()) fn(sub);
}

template <typename Prepare, typename Fn>
void with_prepared_inputs(at::TensorIteratorBase& iter, at::ScalarType out_dtype, Prepare&& prepare, Fn&& fn)
{
    TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);
    at::Tensor& out = const_cast<at::Tensor&>(iter.output());
    bool rebuild = out.scalar_type() != out_dtype;
    std::vector<at::Tensor> inputs;
    for (int arg = 1; arg < iter.ntensors(); arg++) {
        const at::Tensor& t = iter.tensor(arg);
        at::Tensor prepared = arg == 2 && iter.is_cpu_scalar(2) ? t : prepare(t.to(out.device()));
        rebuild = rebuild || !prepared.is_same(t);
        inputs.push_back(std::move(prepared));
    }
    if (!rebuild) return fn(iter);

    at::Tensor result = out.scalar_type() == out_dtype ? out : at::empty_like(out, out.options().dtype(out_dtype));
    at::TensorIteratorConfig config;
    config.set_check_mem_overlap(false).check_all_same_dtype(false).allow_cpu_scalars(true).add_output(result);
    for (const at::Tensor& t : inputs) config.add_owned_const_input(t);
    at::TensorIterator prepared = config.build();
    fn(prepared);
    if (!result.is_same(out)) out.copy_(result);
}

enum class ScalarOperands {
    NONE,
    SECOND,
    ANY,
};

// TensorIterator leaves a device iterator's operands in their own dtypes
template <typename Fn>
void with_common_dtype(at::TensorIteratorBase& iter, at::ScalarType dtype, ScalarOperands scalars, Fn&& fn)
{
    auto by_value = [&](int arg) { return iter.is_cpu_scalar(arg) && (scalars == ScalarOperands::ANY || (scalars == ScalarOperands::SECOND && arg == 2)); };
    auto matches = [&](int arg) { return by_value(arg) || (iter.dtype(arg) == dtype && !iter.is_cpu_scalar(arg)); };
    bool all_match = true;
    for (int arg = 0; arg < iter.ntensors(); arg++) all_match = all_match && matches(arg);
    if (all_match) return fn(iter);

    TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);
    const at::Tensor& out = iter.output();
    at::Tensor result = out.scalar_type() == dtype ? out : at::Tensor();
    // promoting again gives `dtype`, which an uncast CPU scalar (a wrapped double) doesn't change
    at::TensorIteratorConfig config;
    config.set_check_mem_overlap(false).check_all_same_dtype(false).allow_cpu_scalars(true).promote_inputs_to_common_dtype(true).add_output(result);
    for (int arg = iter.noutputs(); arg < iter.ntensors(); arg++) {
        config.add_owned_const_input(matches(arg) ? iter.tensor(arg) : iter.tensor(arg).to(out.device(), dtype));
    }
    at::TensorIterator cast = config.build();
    TORCH_INTERNAL_ASSERT(cast.common_dtype() == dtype, "torchvulkan [ERROR]: ", cast.common_dtype(), " is not the common dtype ", dtype, ".");
    fn(cast);
    if (!result.defined()) const_cast<at::Tensor&>(out).copy_(cast.output());
}

// the CPU kernel raises for a dtype the op doesn't take
template <typename Stub, typename... Args>
void run_on_cpu(at::TensorIteratorBase& iter, Stub&, Args&&... args)
{
    TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);
    at::ScalarType dtype = iter.common_dtype();
    at::TensorIteratorConfig config;
    config.set_check_mem_overlap(false).check_all_same_dtype(false).allow_cpu_scalars(true).declare_static_dtype(dtype);
    config.add_owned_output(at::Tensor());
    for (int arg = iter.noutputs(); arg < iter.ntensors(); arg++) config.add_owned_const_input(iter.tensor(arg).to(at::kCPU, dtype));
    at::TensorIterator cpu = config.build();
    // not the stub's call operator: its signature depends on the CPU flags torch was built with
    Stub::DEFAULT(cpu, std::forward<Args>(args)...);
    if (iter.numel() == 0) return;
    TORCHVULKAN_FALLBACK("An elementwise op on ", dtype, " can't run on the Vulkan device. Falling back to CPU.");
    const_cast<at::Tensor&>(iter.output()).copy_(cpu.output());
}

enum class Dtypes {
    ALL,
    NO_BOOL,
    FLOATING,
};

inline bool takes(Dtypes dtypes, at::ScalarType dtype)
{
    if (at::isComplexType(dtype)) return false; // built from real ops
    switch (dtypes) {
        case Dtypes::ALL: return true;
        case Dtypes::NO_BOOL: return dtype != at::kBool;
        default: return at::isFloatingType(dtype);
    }
}

// an empty tensor returns after the dtype check, which has to raise for it too
template <typename Dispatch, typename Stub, typename... Args>
void run_elementwise(
    at::TensorIteratorBase& iter, torchvulkan::Kernel kernel, Dtypes dtypes, ScalarOperands scalars, Dispatch&& dispatch, Stub& stub, const Args&... args)
{
    at::ScalarType dtype = iter.common_dtype();
    if (!takes(dtypes, dtype)) return run_on_cpu(iter, stub, args...);
    if (iter.numel() == 0) return;
    if (!can_dispatch(get_device_context(iter.output()), kernel, dtype)) return run_on_cpu(iter, stub, args...);
    with_common_dtype(iter, dtype, scalars, [&](at::TensorIteratorBase& common) { for_each_32bit_iter(common, dispatch); });
}

inline at::Tensor& iter_output(at::TensorIteratorBase& iter, int arg = 0) { return const_cast<at::Tensor&>(iter.output(arg)); }

inline int get_dtype_digits(at::ScalarType dtype)
{
    switch (dtype)
    {
        case at::kDouble: return std::numeric_limits<double>::digits;
        case at::kFloat: return std::numeric_limits<float>::digits;
        case at::kHalf: return std::numeric_limits<c10::Half>::digits;
        case at::kBFloat16: return std::numeric_limits<c10::BFloat16>::digits;
        case at::kFloat8_e4m3fn: return std::numeric_limits<c10::Float8_e4m3fn>::digits;
        case at::kFloat8_e5m2: return std::numeric_limits<c10::Float8_e5m2>::digits;
        case at::kFloat8_e4m3fnuz: return std::numeric_limits<c10::Float8_e4m3fnuz>::digits;
        case at::kFloat8_e5m2fnuz: return std::numeric_limits<c10::Float8_e5m2fnuz>::digits;
        case at::kFloat8_e8m0fnu: return std::numeric_limits<c10::Float8_e8m0fnu>::digits;

        case at::kBool: return std::numeric_limits<bool>::digits;
        case at::kByte: return std::numeric_limits<uint8_t>::digits;
        case at::kChar: return std::numeric_limits<int8_t>::digits;
        case at::kShort: return std::numeric_limits<int16_t>::digits;
        case at::kUInt16: return std::numeric_limits<uint16_t>::digits;
        case at::kInt: return std::numeric_limits<int32_t>::digits;
        case at::kUInt32: return std::numeric_limits<uint32_t>::digits;
        case at::kLong: return std::numeric_limits<int64_t>::digits;
        case at::kUInt64: return std::numeric_limits<uint64_t>::digits;

        default: TORCH_CHECK(false, "torchvulkan [ERROR]: Unsupported dtype ", dtype, ".");
    }
}

inline std::pair<double, double> get_dtype_limits(at::ScalarType dtype)
{
    switch (dtype)
    {
        case at::kDouble: return {std::numeric_limits<double>::lowest(), std::numeric_limits<double>::max()};
        case at::kFloat: return {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max()};
        case at::kHalf: return {static_cast<double>(std::numeric_limits<c10::Half>::lowest()), static_cast<double>(std::numeric_limits<c10::Half>::max())};
        case at::kBFloat16: return {static_cast<double>(std::numeric_limits<c10::BFloat16>::lowest()), static_cast<double>(std::numeric_limits<c10::BFloat16>::max())};
        case at::kFloat8_e4m3fn: return {static_cast<double>(std::numeric_limits<c10::Float8_e4m3fn>::lowest()), static_cast<double>(std::numeric_limits<c10::Float8_e4m3fn>::max())};
        case at::kFloat8_e5m2: return {static_cast<double>(std::numeric_limits<c10::Float8_e5m2>::lowest()), static_cast<double>(std::numeric_limits<c10::Float8_e5m2>::max())};
        case at::kFloat8_e4m3fnuz: return {static_cast<double>(std::numeric_limits<c10::Float8_e4m3fnuz>::lowest()), static_cast<double>(std::numeric_limits<c10::Float8_e4m3fnuz>::max())};
        case at::kFloat8_e5m2fnuz: return {static_cast<double>(std::numeric_limits<c10::Float8_e5m2fnuz>::lowest()), static_cast<double>(std::numeric_limits<c10::Float8_e5m2fnuz>::max())};
        case at::kFloat8_e8m0fnu: return {static_cast<double>(std::numeric_limits<c10::Float8_e8m0fnu>::lowest()), static_cast<double>(std::numeric_limits<c10::Float8_e8m0fnu>::max())};

        case at::kBool: return {0, 1};
        case at::kByte: return {std::numeric_limits<uint8_t>::lowest(), std::numeric_limits<uint8_t>::max()};
        case at::kChar: return {std::numeric_limits<int8_t>::lowest(), std::numeric_limits<int8_t>::max()};
        case at::kShort: return {std::numeric_limits<int16_t>::lowest(), std::numeric_limits<int16_t>::max()};
        case at::kUInt16: return {std::numeric_limits<uint16_t>::lowest(), std::numeric_limits<uint16_t>::max()};
        case at::kInt: return {std::numeric_limits<int32_t>::lowest(), std::numeric_limits<int32_t>::max()};
        case at::kUInt32: return {std::numeric_limits<uint32_t>::lowest(), std::numeric_limits<uint32_t>::max()};
        case at::kLong: return {static_cast<double>(std::numeric_limits<int64_t>::lowest()), static_cast<double>(std::numeric_limits<int64_t>::max())};
        case at::kUInt64: return {0, static_cast<double>(std::numeric_limits<uint64_t>::max())};

        default: TORCH_CHECK(false, "torchvulkan [ERROR]: Unsupported dtype ", dtype, ".");
    }
}

inline double get_dtype_epsilon(at::ScalarType dtype)
{
    switch (dtype)
    {
        case at::kDouble: return std::numeric_limits<double>::epsilon();
        case at::kHalf: return static_cast<double>(std::numeric_limits<c10::Half>::epsilon());
        case at::kBFloat16: return static_cast<double>(std::numeric_limits<c10::BFloat16>::epsilon());
        case at::kFloat8_e4m3fn: return static_cast<double>(std::numeric_limits<c10::Float8_e4m3fn>::epsilon());
        case at::kFloat8_e5m2: return static_cast<double>(std::numeric_limits<c10::Float8_e5m2>::epsilon());
        case at::kFloat8_e4m3fnuz: return static_cast<double>(std::numeric_limits<c10::Float8_e4m3fnuz>::epsilon());
        case at::kFloat8_e5m2fnuz: return static_cast<double>(std::numeric_limits<c10::Float8_e5m2fnuz>::epsilon());
        case at::kFloat8_e8m0fnu: return static_cast<double>(std::numeric_limits<c10::Float8_e8m0fnu>::epsilon());
        default: return std::numeric_limits<float>::epsilon();
    }
}

inline double get_dtype_smallest_normal(at::ScalarType dtype)
{
    switch (dtype)
    {
        case at::kDouble: return std::numeric_limits<double>::min();
        case at::kHalf: return static_cast<double>(std::numeric_limits<c10::Half>::min());
        case at::kBFloat16: return static_cast<double>(std::numeric_limits<c10::BFloat16>::min());
        case at::kFloat8_e4m3fn: return static_cast<double>(std::numeric_limits<c10::Float8_e4m3fn>::min());
        case at::kFloat8_e5m2: return static_cast<double>(std::numeric_limits<c10::Float8_e5m2>::min());
        case at::kFloat8_e4m3fnuz: return static_cast<double>(std::numeric_limits<c10::Float8_e4m3fnuz>::min());
        case at::kFloat8_e5m2fnuz: return static_cast<double>(std::numeric_limits<c10::Float8_e5m2fnuz>::min());
        case at::kFloat8_e8m0fnu: return static_cast<double>(std::numeric_limits<c10::Float8_e8m0fnu>::min());
        default: return std::numeric_limits<float>::min();
    }
}

inline int64_t round_to_dtype(int64_t value, at::ScalarType dtype)
{
    switch (dtype)
    {
        case at::kDouble: return static_cast<int64_t>(static_cast<double>(value));
        case at::kHalf: return static_cast<int64_t>(static_cast<float>(c10::Half(static_cast<float>(value))));
        case at::kBFloat16: return static_cast<int64_t>(static_cast<float>(c10::BFloat16(static_cast<float>(value))));
        case at::kFloat8_e4m3fn: return static_cast<int64_t>(static_cast<float>(c10::Float8_e4m3fn(static_cast<float>(value))));
        case at::kFloat8_e5m2: return static_cast<int64_t>(static_cast<float>(c10::Float8_e5m2(static_cast<float>(value))));
        case at::kFloat8_e4m3fnuz: return static_cast<int64_t>(static_cast<float>(c10::Float8_e4m3fnuz(static_cast<float>(value))));
        case at::kFloat8_e5m2fnuz: return static_cast<int64_t>(static_cast<float>(c10::Float8_e5m2fnuz(static_cast<float>(value))));
        case at::kFloat8_e8m0fnu: return static_cast<int64_t>(static_cast<float>(c10::Float8_e8m0fnu(static_cast<float>(value))));
        default: return static_cast<int64_t>(static_cast<float>(value));
    }
}

inline void check_floating(const at::Tensor& self, const char* name)
{
    TORCH_CHECK_NOT_IMPLEMENTED(at::isFloatingType(self.scalar_type()), name, " is not implemented for '", self.scalar_type(), "'.");
}

inline std::vector<int64_t> compute_strides(
    c10::IntArrayRef sizes, 
    at::MemoryFormat format) 
{
    if (format == at::MemoryFormat::Contiguous) {
        auto strides = c10::contiguous_strides(sizes);
        return std::vector<int64_t>(strides.begin(), strides.end());
    }

    if (format == at::MemoryFormat::ChannelsLast && sizes.size() == 4) {
        auto strides = c10::get_channels_last_strides_2d(sizes);
        return std::vector<int64_t>(strides.begin(), strides.end());
    }

    if (format == at::MemoryFormat::ChannelsLast3d && sizes.size() == 5) {
        auto strides = c10::get_channels_last_strides_3d(sizes);
        return std::vector<int64_t>(strides.begin(), strides.end());
    }

    TORCH_CHECK(false, "torchvulkan [ERROR]: Unsupported memory format for sizes.");
}

inline at::Tensor promote_to_float(const at::Tensor& self)
{
    if (self.is_floating_point() || self.is_complex()) return self;
    return self.to(c10::typeMetaToScalarType(at::get_default_dtype()));
}

inline void check_out_device(const at::Tensor& out, const at::Tensor& input)
{
    TORCH_CHECK(!input.is_privateuseone() || out.device() == input.device(), "Expected out tensor to have device ", input.device(), ", but got ",
        out.device(), " instead");
}

// for an op that isn't structured; structured ones take StructuredKernel
inline at::Tensor& fill_out(at::Tensor& out, const at::Tensor& res)
{
    TORCH_CHECK(!res.is_privateuseone() || out.is_privateuseone(),
        "Expected out tensor to have device ", res.device(), ", but got ", out.device(), " instead");
    TORCH_CHECK(at::canCast(res.scalar_type(), out.scalar_type()),
        "result type ", res.scalar_type(), " can't be cast to the desired output type ", out.scalar_type()
    );
    if (res.is_same(out)) return out;
    // warns, as torch does, when it resizes a non-empty out; a resized out takes a dense result's layout, as a
    // TensorIterator output does
    if (at::native::resize_output(out, res.sizes()) && res.is_non_overlapping_and_dense() && out.strides() != res.strides()) {
        out.as_strided_(res.sizes(), res.strides());
    }
    out.copy_(res);
    return out;
}

template <typename... Results, typename... Outs>
std::tuple<Outs&...> fill_outs(const std::tuple<Results...>& results, Outs&... outs)
{
    static_assert(sizeof...(Results) == sizeof...(Outs));
    std::apply([&](const Results&... result) { (fill_out(outs, result), ...); }, results);
    return std::forward_as_tuple(outs...);
}

inline at::OptionalScalarRef meta_arg(const std::optional<at::Scalar>& value)
{
    return value.has_value() ? at::OptionalScalarRef(&value.value()) : at::OptionalScalarRef();
}

inline at::OptionalTensorRef meta_arg(const std::optional<at::Tensor>& value)
{
    return value.has_value() && value->defined() ? at::OptionalTensorRef(*value) : at::OptionalTensorRef();
}

inline at::IntArrayRef meta_arg(c10::SymIntArrayRef value) { return C10_AS_INTARRAYREF_SLOW(value); }
inline int64_t meta_arg(const c10::SymInt& value) { return value.guard_int(__FILE__, __LINE__); }

template <typename T>
const T& meta_arg(const T& value)
{
    return value;
}

template <typename T>
struct schema_arg {
    using type = T;
};
template <>
struct schema_arg<at::OptionalScalarRef> {
    using type = const std::optional<at::Scalar>&;
};
template <>
struct schema_arg<at::OptionalTensorRef> {
    using type = const std::optional<at::Tensor>&;
};
template <typename T>
using schema_arg_t = typename schema_arg<T>::type;

// torchgen's resize_out
inline void resize_structured_out(at::Tensor& out, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options)
{
    TORCH_CHECK(options.dtype() == out.dtype(), "Expected out tensor to have dtype ", options.dtype(), ", but got ", out.dtype(), " instead");
    TORCH_CHECK(options.device() == out.device(), "Expected out tensor to have device ", options.device(), ", but got ", out.device(), " instead");
    if (at::native::resize_output(out, sizes)) {
        if (!strides.empty()) out.as_strided_(sizes, strides);
        else if (options.memory_format_opt().has_value()) out.unsafeGetTensorImpl()->empty_tensor_restride(*options.memory_format_opt());
    }
}

// torchgen's wrapper for a structured op whose impl() runs a DispatchStub:
//   m.impl("mul.out", &Structured<at::native::structured_mul_out>::out);
template <typename Op, typename Meta = decltype(&Op::meta)>
struct Structured;

template <typename Op, typename Result, typename Class, typename First, typename... Rest>
struct Structured<Op, Result (Class::*)(First, Rest...)> {
    // torchgen's create_out
    struct Functional final : Op {
        void set_output_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            set_output_raw_strided(index, sizes, strides, options);
        }

        void set_output_raw_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            output = strides.empty() ? at::empty(sizes, options) : at::empty_strided(sizes, strides, options);
            if constexpr (std::is_base_of_v<at::TensorIteratorBase, Op>) Op::set_output_raw_strided(index, sizes, strides, options);
        }

        const at::Tensor& maybe_get_output(int64_t) override { return output; }

        at::Tensor output;
    };

    // torchgen's resize_out
    struct Out final : Op {
        explicit Out(at::Tensor& out) : output(out) {}

        void set_output_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            set_output_raw_strided(index, sizes, strides, options);
        }

        void set_output_raw_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            resize_structured_out(output, sizes, strides, options);
            if constexpr (std::is_base_of_v<at::TensorIteratorBase, Op>) Op::set_output_raw_strided(index, sizes, strides, options);
        }

        const at::Tensor& maybe_get_output(int64_t) override { return output; }

        at::Tensor& output;
    };

    // torchgen's check_inplace
    struct Inplace final : Op {
        explicit Inplace(at::Tensor& self) : output(self) {}

        void set_output_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            set_output_raw_strided(index, sizes, strides, options);
        }

        void set_output_raw_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            TORCH_CHECK(options.dtype() == output.dtype(), "Bad in-place call: input tensor dtype ", output.dtype(), " and output tensor dtype ",
                options.dtype(), " should match");
            TORCH_CHECK(options.device() == output.device(), "Bad in-place call: input tensor device ", output.device(), " and output tensor device ",
                options.device(), " should match");
            TORCH_CHECK(sizes == output.sizes(), "Bad in-place call: input tensor size ", output.sizes(), " and output tensor size ", sizes, " should match");
            if constexpr (std::is_base_of_v<at::TensorIteratorBase, Op>) Op::set_output_raw_strided(index, sizes, strides, options);
        }

        const at::Tensor& maybe_get_output(int64_t) override { return output; }

        at::Tensor& output;
    };

    static at::Tensor functional(schema_arg_t<First> first, schema_arg_t<Rest>... rest)
    {
        Functional op;
        op.meta(meta_arg(first), meta_arg(rest)...);
        op.impl(meta_arg(first), meta_arg(rest)..., op.output);
        return std::move(op.output);
    }

    static at::Tensor& out(schema_arg_t<First> first, schema_arg_t<Rest>... rest, at::Tensor& output)
    {
        Out op(output);
        op.meta(meta_arg(first), meta_arg(rest)...);
        op.impl(meta_arg(first), meta_arg(rest)..., output);
        return output;
    }

    static at::Tensor& inplace(at::Tensor& self, schema_arg_t<Rest>... rest)
        requires std::is_same_v<First, const at::Tensor&>
    {
        Inplace op(self);
        op.meta(self, meta_arg(rest)...);
        op.impl(self, meta_arg(rest)..., self);
        return self;
    }
};

template <typename T>
struct output_count : std::integral_constant<size_t, 1> {};
template <typename... T>
struct output_count<std::tuple<T...>> : std::integral_constant<size_t, sizeof...(T)> {};

template <size_t>
using out_ref = at::Tensor&;

// torchgen's device check
template <typename... Args>
void check_same_device(const Args&... args)
{
    std::optional<c10::Device> common;
    auto check = [&](const auto& arg) {
        using T = std::remove_cvref_t<decltype(arg)>;
        if constexpr (std::is_same_v<T, at::Tensor> || std::is_same_v<T, std::optional<at::Tensor>> || std::is_same_v<T, at::TensorList>) {
            c10::impl::check_and_update_common_device(common, arg, "torchvulkan", "");
        }
    };
    (check(args), ...);
}

template <typename T>
const T& kernel_arg(const T& arg, at::ScalarType)
{
    return arg;
}

inline std::optional<at::ScalarType> kernel_arg(const std::optional<at::ScalarType>&, at::ScalarType out) { return out; }

// torchgen's wrapper around a function: meta() checks the arguments and lays out the outputs, then `kernel` runs
//   using Nearest2dOp = StructuredKernel<&upsample_nearest2d_vulkan, at::meta::structured_upsample_nearest2d>;
//   m.impl("upsample_nearest2d.out", &Nearest2dOp::out);
template <auto kernel, typename Meta, typename Fn = decltype(kernel)>
struct StructuredKernel;

template <auto kernel, typename Meta, typename Result, typename... Args>
struct StructuredKernelBase {
    static constexpr size_t N = output_count<Result>::value;

    struct Out final : Meta {
        explicit Out(std::array<at::Tensor*, N> outs) : outputs(outs) {}

        void set_output_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            set_output_raw_strided(index, sizes, strides, options);
        }

        void set_output_raw_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            resize_structured_out(*outputs[index], sizes, strides, options);
            if constexpr (std::is_base_of_v<at::TensorIteratorBase, Meta>) Meta::set_output_raw_strided(index, sizes, strides, options);
        }

        const at::Tensor& maybe_get_output(int64_t index) override { return *outputs[index]; }

        std::array<at::Tensor*, N> outputs;
    };

    // meta() may take a reference to an output before it sets the shape (bmm), so they are made eagerly
    struct Functional final : Meta {
        void set_output_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            set_output_raw_strided(index, sizes, strides, options);
        }

        void set_output_raw_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) override
        {
            outputs[index] = strides.empty() ? at::detail::empty_meta(sizes, options) : at::detail::empty_strided_meta(sizes, strides, options);
            if constexpr (std::is_base_of_v<at::TensorIteratorBase, Meta>) Meta::set_output_raw_strided(index, sizes, strides, options);
        }

        const at::Tensor& maybe_get_output(int64_t index) override { return outputs[index]; }

        std::array<at::Tensor, N> outputs;
    };

    static void check_devices(const Args&... args)
    {
        if constexpr (!std::is_base_of_v<at::TensorIteratorBase, Meta>) check_same_device(args...);
    }

    static void copy_result(at::Tensor& out, const at::Tensor& result)
    {
        if (!result.defined() || result.is_same(out)) return;
        TORCH_CHECK(at::canCast(result.scalar_type(), out.scalar_type()), "result type ", result.scalar_type(), " can't be cast to the desired output type ",
            out.scalar_type());
        out.copy_(result);
    }

    template <typename Seq>
    struct Variant;

    template <size_t... I>
    struct Variant<std::index_sequence<I...>> {
        static Result functional(Args... args)
        {
            check_devices(args...);
            Functional op;
            op.meta(meta_arg(args)...);
            return kernel(kernel_arg(args, op.outputs[0].scalar_type())...);
        }

        static auto out(Args... args, out_ref<I>... outs) -> std::conditional_t<N == 1, at::Tensor&, std::tuple<out_ref<I>...>>
        {
            check_devices(args...);
            Out op({&outs...});
            op.meta(meta_arg(args)...);
            Result result = kernel(kernel_arg(args, op.outputs[0]->scalar_type())...);
            if constexpr (N == 1) {
                (copy_result(outs, result), ...);
                return (outs, ...);
            } else {
                (copy_result(outs, std::get<I>(result)), ...);
                return std::forward_as_tuple(outs...);
            }
        }
    };
};

template <auto kernel, typename Meta, typename Result, typename... Args>
struct StructuredWriter {
    static constexpr size_t N = output_count<std::remove_cvref_t<Result>>::value;
    using Out = typename StructuredKernelBase<kernel, Meta, std::remove_cvref_t<Result>, Args...>::Out;

    template <size_t... I, size_t... O>
    static Result run(std::tuple<Args&&...> args, std::index_sequence<I...>, std::index_sequence<O...>)
    {
        if constexpr (!std::is_base_of_v<at::TensorIteratorBase, Meta>) check_same_device(std::get<I>(args)...);
        Out op({&std::get<sizeof...(I) + O>(args)...});
        op.meta(meta_arg(std::get<I>(args))...);
        return std::apply(kernel, args);
    }

    static Result out(Args... args)
    {
        return run(std::forward_as_tuple(std::forward<Args>(args)...), std::make_index_sequence<sizeof...(Args) - N>(), std::make_index_sequence<N>());
    }
};

template <typename T>
inline constexpr bool writes_outputs = std::is_lvalue_reference_v<T>;
template <typename... T>
inline constexpr bool writes_outputs<std::tuple<T...>> = (std::is_lvalue_reference_v<T> && ...);

template <auto kernel, typename Meta, typename Result, typename... Args>
struct StructuredKernel<kernel, Meta, Result (*)(Args...)>
    : std::conditional_t<writes_outputs<Result>, StructuredWriter<kernel, Meta, Result, Args...>,
          typename StructuredKernelBase<kernel, Meta, Result, Args...>::template Variant<std::make_index_sequence<output_count<Result>::value>>> {};

// integer reductions accumulate in int64 to avoid overflow
inline c10::ScalarType reduce_compute_dtype(const at::Tensor& self, c10::optional<at::ScalarType> dtype)
{
    if (dtype.has_value()) return *dtype;
    if (at::isIntegralType(self.scalar_type(), /*includeBool=*/true) && self.scalar_type() != at::kLong) {
        return at::kLong;
    }
    return self.scalar_type();
}

inline bool is_low_prec(at::ScalarType dtype)
{
    return dtype == at::kHalf || dtype == at::kBFloat16 || at::isFloat8Type(dtype);
}

// the dtype a reduction accumulates in is not always the dtype it returns
inline c10::ScalarType reduce_accumulate_dtype(c10::ScalarType dtype)
{
    if (dtype == at::kComplexHalf) return at::kComplexFloat;
    return is_low_prec(dtype) ? at::kFloat : dtype;
}

// a result built as a view of a private buffer (view_as_complex of real pairs, a moved or narrowed scratch tensor):
// the same storage as a new tensor, so the op doesn't return a view the way no CPU kernel does
inline at::Tensor unview(const at::Tensor& t)
{
    if (!t.is_view()) return t;
    at::Tensor fresh = at::empty({0}, t.options());
    fresh.set_(t.storage(), t.storage_offset(), t.sizes(), t.strides());
    return fresh;
}

// resizes out= the way TensorIterator would lay it out (channels_last inputs give a channels_last out); meta copies
// of the inputs stand in so working out the strides allocates nothing
inline void resize_output_like(at::Tensor& out, at::IntArrayRef shape, std::initializer_list<at::Tensor> inputs)
{
    if (out.sizes().equals(shape)) return;
    at::TensorIteratorConfig config;
    config.check_all_same_dtype(false).add_owned_output(at::Tensor());
    for (const at::Tensor& t : inputs) {
        // one dtype for all: only the layouts matter, and mixed dtypes with an undefined output trip TensorIterator's checks
        config.add_owned_const_input(at::empty_strided(t.sizes(), t.strides(), t.options().device(at::kMeta).dtype(at::kByte)));
    }
    at::TensorIterator iter = config.build();
    at::native::resize_output(out, shape);
    out.as_strided_(shape, iter.output().strides());
}

// torch's Scalar::to<T> check (out of range, or an imaginary part for a real dtype), which its fills make
inline void check_scalar_convertible(const at::Scalar& value, at::ScalarType dtype)
{
    switch (dtype) {
        case at::kBool: (void)value.to<bool>(); break;
        case at::kByte: (void)value.to<uint8_t>(); break;
        case at::kChar: (void)value.to<int8_t>(); break;
        case at::kShort: (void)value.to<int16_t>(); break;
        case at::kInt: (void)value.to<int32_t>(); break;
        case at::kLong: (void)value.to<int64_t>(); break;
        case at::kHalf: (void)value.to<at::Half>(); break;
        case at::kBFloat16: (void)value.to<at::BFloat16>(); break;
        case at::kFloat: (void)value.to<float>(); break;
        case at::kDouble: (void)value.to<double>(); break;
        case at::kComplexHalf: (void)value.to<c10::complex<at::Half>>(); break;
        case at::kComplexFloat: (void)value.to<c10::complex<float>>(); break;
        case at::kComplexDouble: (void)value.to<c10::complex<double>>(); break;
        default: break;
    }
}

// a bool byte may hold any nonzero value (a uint8 viewed as bool); kernels share uint8's, so read it as 0/1 first
inline at::Tensor normalize_bool(const at::Tensor& t)
{
    if (t.scalar_type() != at::kBool || !t.is_privateuseone()) return t;
    return at::ne(t.view(at::kByte), 0);
}

// bool(x), as count_nonzero, any, all, nonzero and logical_not test it: a float goes through the cast to bool, which
// reads its bits (a compare with 0 sees a subnormal as zero on GPUs that flush them, Apple's)
inline at::Tensor nonzero_mask(const at::Tensor& t)
{
    return at::isFloatingType(t.scalar_type()) ? t.to(at::kBool) : at::ne(t, 0);
}

constexpr uint32_t SIMD_KERNEL = 0;
constexpr uint32_t COOP_KERNEL = 1;
constexpr uint32_t DOT2_KERNEL = 2;

// the subgroup sizes a kernel can be pinned to: a tuner axis
inline std::vector<uint32_t> subgroup_size_options(const DeviceContext* device)
{
    std::vector<uint32_t> sizes;
    for (uint32_t size = device->min_subgroup_size; size <= device->max_subgroup_size; size *= 2) sizes.push_back(size);
    return sizes;
}

inline std::vector<uint32_t> coop_block_sizes(const DeviceContext* device, at::ScalarType dtype, at::ScalarType accumulate)
{
    std::vector<uint32_t> sizes;
    // the cooperative-matrix kernels take native dtypes only: an emulated one runs the SIMD kernels
    if (!device->support_coopmat || device->dtype_mode[static_cast<size_t>(dtype)] != torchvulkan::DtypeMode::NATIVE) return sizes;
    for (const CoopMatShape& s : device->coopmat_shapes)
    {
        if (s.a != dtype || s.b != dtype || s.c != accumulate || s.result != accumulate) continue;
        if (s.m != s.n || s.m != s.k) continue; // we do not support differing block_m and block_n sizes
        sizes.push_back(s.m);
    }
    return sizes;
}

const uint32_t COOP_PAD = 8; // PAD in helpers/gemm_coop.slang

// the tile of a kernel built on helpers/gemm_coop.slang
struct CoopTiling {
    uint32_t block;
    uint32_t warps_m;
    uint32_t warps_n;
    uint32_t frags_m;
    uint32_t frags_n;
    uint32_t bk;
    uint32_t subgroup;
    uint32_t shared = 1;
};

inline CoopTiling coop_tiling(const TuneConfig& config, uint32_t block, uint32_t shared = 1)
{
    return CoopTiling{block, config["warps_m"], config["warps_n"], config["frags_m"], config["frags_n"], config["bk"], config["subgroup"], shared};
}

inline uint32_t coop_tile_m(const CoopTiling& t) { return t.block * t.warps_m * t.frags_m; }
inline uint32_t coop_tile_n(const CoopTiling& t) { return t.block * t.warps_n * t.frags_n; }
inline uint32_t coop_subgroups(const CoopTiling& t) { return t.warps_m * t.warps_n; }
inline uint32_t coop_threads(const CoopTiling& t) { return coop_subgroups(t) * t.subgroup; }

inline kernels::GemmTile coop_tile_spec(const CoopTiling& t)
{
    return kernels::GemmTile{
        .WORKGROUP_SIZE = coop_threads(t),
        .SUBGROUP_SIZE = t.subgroup,
        .WARPS_M = t.warps_m,
        .WARPS_N = t.warps_n,
        .WARP_FRAGS_M = t.frags_m,
        .WARP_FRAGS_N = t.frags_n,
        .BK = t.bk,
        .BLOCK_SIZE = t.block,
        .USE_SHARED_MEMORY = t.shared,
    };
}

// the shared memory of a kernel built on helpers/gemm_coop.slang: must match Shared<T> and EpilogueShared there
inline uint64_t coop_shared_bytes(const CoopTiling& t, bool a_transposed, bool b_transposed, uint64_t pad, at::ScalarType dtype, at::ScalarType accumulate)
{
    uint64_t tile_m = coop_tile_m(t), tile_n = coop_tile_n(t), bk = t.bk;
    uint64_t stage_a = a_transposed ? bk * (tile_m + pad) : tile_m * (bk + pad);
    uint64_t stage_b = b_transposed ? tile_n * (bk + pad) : bk * (tile_n + pad);
    uint64_t staged = t.shared ? 2 * (stage_a + stage_b) : tile_m * bk + bk * tile_n;
    uint64_t epilogue = uint64_t(coop_subgroups(t)) * t.block * t.block;
    return c10::elementSize(dtype) * staged + c10::elementSize(accumulate) * epilogue;
}

inline bool coop_tile_fits(const DeviceContext* device, const CoopTiling& t, uint64_t max_m, uint64_t max_n)
{
    if (coop_subgroups(t) > 8 || !fits_workgroup_size(device, coop_threads(t), t.subgroup)) return false;
    return coop_tile_m(t) <= std::max<uint64_t>(2 * max_m, t.block) && coop_tile_n(t) <= std::max<uint64_t>(2 * max_n, t.block);
}

inline bool is_dtype_float(at::ScalarType dtype)
{
    return dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kDouble;
}

// the complex dtype a real one pairs into: complex128 for float64, complex64 otherwise
inline c10::ScalarType get_dtype_complex(c10::ScalarType real)
{
    return real == at::kDouble ? at::kComplexDouble : at::kComplexFloat;
}

// 0 = none, 1 = mean, 2 = sum, as torch's Reduction enum
inline at::Tensor reduce_loss(const at::Tensor& loss, int64_t reduction)
{
    if (reduction == 1) return at::mean(loss);
    if (reduction == 2) return at::sum(loss);
    return loss;
}

inline std::vector<int64_t> to_ints(c10::SymIntArrayRef sizes)
{
    std::vector<int64_t> values;
    for (const c10::SymInt& s : sizes) values.push_back(s.guard_int(__FILE__, __LINE__));
    return values;
}

// the dtype a random kernel samples in: float64 for float64 outputs, float32 otherwise (T.Real in philox.slang)
inline c10::ScalarType random_real_dtype(c10::ScalarType dtype)
{
    return dtype == at::kDouble ? at::kDouble : at::kFloat;
}

// the dtype a random kernel generates in when the device cannot write `dtype`
inline c10::ScalarType random_proxy_dtype(c10::ScalarType dtype)
{
    return at::isFloatingType(dtype) ? at::kFloat : at::kLong;
}

// a parameter packed for IRandomReal.fromBits: a float in the low 32 bits, or a whole double
inline uint64_t random_real_bits(double value, c10::ScalarType real)
{
    if (real == at::kDouble) {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(double));
        return bits;
    }

    float narrowed = static_cast<float>(value);
    uint32_t bits = 0;
    std::memcpy(&bits, &narrowed, sizeof(float));
    return bits;
}
