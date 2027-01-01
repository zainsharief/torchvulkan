#include <torch/extension.h>
#include <c10/util/bit_cast.h>
#include <limits>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <c10/core/MemoryFormat.h>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/fallback.h"

namespace {

// A copy whose coalesced iterator is a (batched) 2D transpose: the output is contiguous along
// dimension 0 and the input along dimension 1, as in weight.t().contiguous(). Runs the tiled
// transpose_copy kernel and returns true, or returns false to leave it to the generic copy.
bool dispatch_transpose_copy(const at::TensorIterator& iter, const at::Tensor& src, const at::Tensor& dst)
{
    const int ndim = iter.ndim();
    const int64_t esize = iter.element_size(0);
    if ((ndim != 2 && ndim != 3) || iter.element_size(1) != esize || (esize != 2 && esize != 4 && esize != 8)) return false;
    auto out_strides = iter.strides(0);
    auto in_strides = iter.strides(1);
    if (out_strides[0] != esize || in_strides[1] != esize || in_strides[0] == esize) return false;
    // a broadcast input (stride 0, e.g. x.unsqueeze(-1).expand(..., 2).contiguous()) isn't a transpose: with a short
    // broadcast dimension most of each 64-row tile would sit idle, so the generic copy is faster
    if (in_strides[0] == 0) return false;
    for (int i = 0; i < ndim; i++)
        if (out_strides[i] % esize != 0 || in_strides[i] % esize != 0 || in_strides[i] < 0 || out_strides[i] < 0) return false;

    DeviceContext* device = get_device_context(dst);
    const auto& limits = device->properties.limits;
    const uint64_t n0 = iter.shape()[0], n1 = iter.shape()[1];
    const uint64_t batch = ndim == 3 ? iter.shape()[2] : 1;
    constexpr uint64_t TILE = 64;
    if ((n0 + TILE - 1) / TILE > limits.maxComputeWorkGroupCount[0] || (n1 + TILE - 1) / TILE > limits.maxComputeWorkGroupCount[1] ||
        batch > limits.maxComputeWorkGroupCount[2] || limits.maxComputeWorkGroupInvocations < 256) return false;
    // the shader's tile is TILE x (TILE + 1) elements: 33 KB for 8-byte elements, over Apple's 32 KB
    if (TILE * (TILE + 1) * static_cast<uint64_t>(esize) > limits.maxComputeSharedMemorySize) return false;

    ShaderKey shader_key{torchvulkan::Kernel::TRANSPOSE_COPY, get_dtype_width_variant(dst.scalar_type())};
    if (!can_dispatch(device, torchvulkan::Kernel::TRANSPOSE_COPY, get_dtype_width_variant(dst.scalar_type()))) return false;

    Bindings io;
    kernels::TransposeCopy::Push push{
        .tensor_in = io.read(src),
        .tensor_out = io.write(dst),
        .n0 = static_cast<uint32_t>(n0),
        .n1 = static_cast<uint32_t>(n1),
        .in_stride0 = static_cast<uint32_t>(in_strides[0] / esize),
        .out_stride1 = static_cast<uint32_t>(out_strides[1] / esize),
        .in_stride2 = static_cast<uint32_t>(ndim == 3 ? in_strides[2] / esize : 0),
        .out_stride2 = static_cast<uint32_t>(ndim == 3 ? out_strides[2] / esize : 0),
    };
    dispatch_kernel(device, shader_key, device->default_subgroup_size, kernels::TransposeCopy::Spec{}, push, io, static_cast<uint32_t>((n0 + TILE - 1) / TILE),
        static_cast<uint32_t>((n1 + TILE - 1) / TILE), static_cast<uint32_t>(batch));
    return true;
}

// rows contiguous on both sides copy in words of up to 16 bytes
int64_t copy_word_size(const at::TensorIterator& iter, uint64_t address_in, uint64_t address_out)
{
    const int64_t esize = iter.element_size(0);
    if (iter.ndim() == 0 || iter.strides(0)[0] != esize || iter.strides(1)[0] != esize) return esize;
    for (int64_t word : {16, 8, 4}) {
        if (word <= esize) break;
        bool fits = (iter.shape()[0] * esize) % word == 0 && address_in % word == 0 && address_out % word == 0;
        for (int d = 1; d < iter.ndim(); d++) fits = fits && iter.strides(0)[d] % word == 0 && iter.strides(1)[d] % word == 0;
        if (fits) return word;
    }
    return esize;
}

void dispatch_copy_shader(const at::Tensor& src, const at::Tensor& dst)
{
    at::TensorIterator iter = at::TensorIteratorConfig()
        .set_check_mem_overlap(true)
        .add_output(dst)
        .add_const_input(src)
        .build();

    uint64_t numel = iter.numel();
    if (numel == 0) return;
    int32_t out_dims = static_cast<int32_t>(iter.ndim());
    TORCH_CHECK(out_dims <= MAX_DIMS, "torchvulkan [ERROR]: A strided copy has ", out_dims, " dimensions after coalescing; the copy shader supports ", MAX_DIMS, ".");
    TORCH_CHECK(fits_32bit_indexing(iter), "torchvulkan [ERROR]: A strided copy of ", numel, " elements is too large for the copy shader's 32-bit indexing.");

    if (dispatch_transpose_copy(iter, src, dst)) return;

    DeviceContext* device = get_device_context(dst);
    materialize_cow(dst);
    const int64_t esize = iter.element_size(0);
    const int64_t word = copy_word_size(iter, get_tensor_address(src), get_tensor_address(dst));
    at::ScalarType word_dtype = word == 16 ? at::kComplexDouble : word == 8 ? at::kUInt64 : word == 4 ? at::kUInt32 : dst.scalar_type();
    ShaderKey shader_key{torchvulkan::Kernel::COPY, get_dtype_width_variant(word_dtype)};
    uint32_t workgroupSizeX = get_dtype_workgroup_size(word_dtype, 1, device);
    uint64_t words = numel / (word / esize);

    kernels::Copy::Spec spec{
        .NDIM = out_dims,
        .WG_x = workgroupSizeX,
    };

    // get_iter_metadata's layout, in words
    IntDivider sizes;
    for (int32_t i = 0; i < out_dims; i++) sizes.set(i, static_cast<uint32_t>(i == 0 ? iter.shape()[0] * esize / word : iter.shape()[i]));
    MetadataBuilder metadataBuilder{};
    metadataBuilder.push(sizes, out_dims);
    for (int operand : {1, 0}) {
        uint32_t strides[MAX_DIMS] = {0};
        for (int32_t i = 0; i < out_dims; i++) strides[i] = static_cast<uint32_t>(i == 0 ? iter.strides(operand)[0] / esize : iter.strides(operand)[i] / word);
        metadataBuilder.push_array(strides, out_dims);
    }
    Metadata metadata = metadataBuilder.build();

    Bindings io;
    kernels::Copy::Push push{
        .tensor_in = io.read(src),
        .tensor_out = io.write(dst),
        .metadata = &metadata,
        .numel = words,
    };

    dispatch_kernel(device, shader_key, device->default_subgroup_size, spec, push, io, get_group_count(words, workgroupSizeX), 1, 1);
}

void copy_host_to_vulkan(at::Tensor src, const at::Tensor& dst)
{
    if (src.scalar_type() != dst.scalar_type()) src = src.to(dst.scalar_type());
    if (!src.is_contiguous()) src = src.contiguous();

    materialize_cow(dst);
    void* dest_ptr = extract_buffer(dst.storage());
    uint64_t dest_offset = extract_buffer_offset(dst.storage()) + dst.storage_offset() * dst.itemsize();
    if (dst.is_contiguous()) {
        globalVulkanAllocator.copy_host_to_device(dest_ptr, dest_offset, src.data_ptr(), dst.nbytes());
        return;
    }

    at::Tensor staging = at::empty_like(dst, dst.options().memory_format(at::MemoryFormat::Contiguous));
    void* staging_ptr = extract_buffer(staging.storage());
    uint64_t staging_offset = extract_buffer_offset(staging.storage()) + staging.storage_offset() * dst.itemsize();
    globalVulkanAllocator.copy_host_to_device(staging_ptr, staging_offset, src.data_ptr(), dst.nbytes());
    dispatch_copy_shader(staging, dst);
}

void copy_vulkan_to_host(at::Tensor src, const at::Tensor& dst)
{
    bool expanded = false;
    at::Tensor distinct = src;
    for (int64_t d = 0; d < src.dim(); d++)
    {
        if (src.stride(d) == 0 && src.size(d) > 1)
        {
            distinct = distinct.narrow(d, 0, 1);
            expanded = true;
        }
    }

    if (expanded)
    {
        at::Tensor host = at::empty(distinct.sizes(), dst.options().memory_format(at::MemoryFormat::Contiguous));
        copy_vulkan_to_host(distinct, host);
        dst.copy_(host.expand(src.sizes()));
        return;
    }

    if (src.scalar_type() != dst.scalar_type())
    {
        if (!can_cast(get_device_context(src), src.scalar_type(), dst.scalar_type())) {
            // the bytes copy over unchanged; the CPU converts them
            at::Tensor host = at::empty(src.sizes(), src.options().device(at::kCPU).memory_format(at::MemoryFormat::Contiguous));
            copy_vulkan_to_host(src, host);
            dst.copy_(host);
            return;
        }

        at::Tensor temp = at::empty_like(src, src.options().dtype(dst.scalar_type()).memory_format(at::MemoryFormat::Contiguous));
        torchvulkan::dispatch_cast_shader(src, temp);
        src = std::move(temp);
    }

    if (!src.is_contiguous()) src = src.contiguous();

    void* src_ptr = extract_buffer(src.storage());
    uint64_t src_offset = extract_buffer_offset(src.storage()) + src.storage_offset() * src.itemsize();

    if (dst.is_contiguous()) {
        globalVulkanAllocator.copy_device_to_host(dst.data_ptr(), src_ptr, src_offset, dst.nbytes());
        return;
    }

    at::Tensor staging = at::empty_like(dst, dst.options().memory_format(at::MemoryFormat::Contiguous));
    globalVulkanAllocator.copy_device_to_host(staging.data_ptr(), src_ptr, src_offset, staging.nbytes());
    dst.copy_(staging);
}

void copy_complex_vulkan_to_vulkan(const at::Tensor& src, const at::Tensor& dst)
{
    if (src.is_complex() && dst.is_complex()) {
        at::view_as_real(dst).copy_(at::view_as_real(src));
    } else if (dst.is_complex()) {
        at::Tensor pairs = at::view_as_real(dst);
        pairs.select(-1, 0).copy_(src);
        pairs.select(-1, 1).zero_();
    } else {
        dst.copy_(at::view_as_real(src).select(-1, 0));
    }
}

void copy_vulkan_to_vulkan(const at::Tensor& src, const at::Tensor& dst)
{
    if (src.scalar_type() != dst.scalar_type() && (src.is_complex() || dst.is_complex()))
    {
        copy_complex_vulkan_to_vulkan(src, dst);
        return;
    }

    if (src.scalar_type() != dst.scalar_type())
    {
        if (!can_cast(get_device_context(src), src.scalar_type(), dst.scalar_type())) {
            TORCHVULKAN_FALLBACK("A copy from ", src.scalar_type(), " to ", dst.scalar_type(), " can't run on the Vulkan device. Falling back to CPU.");
            dst.copy_(src.cpu());
            return;
        }

        torchvulkan::dispatch_cast_shader(src, dst);
        return;
    }

    if (src.scalar_type() == at::kBool) 
    {
        torchvulkan::dispatch_cast_shader(src, dst);
        return;
    }

    if (src.is_contiguous() && dst.is_contiguous())
    {
        void* src_ptr = extract_buffer(src.storage());
        uint64_t src_offset = extract_buffer_offset(src.storage()) + src.storage_offset() * src.itemsize();
        materialize_cow(dst);
        void* dest_ptr = extract_buffer(dst.storage());
        uint64_t dest_offset = extract_buffer_offset(dst.storage()) + dst.storage_offset() * dst.itemsize();
        globalVulkanAllocator.copy_device_to_device(dest_ptr, dest_offset, src_ptr, src_offset, dst.nbytes());
        return;
    }

    dispatch_copy_shader(src, dst);
}

} // namespace

at::Tensor torchvulkan::copy_vulkan(
    const at::Tensor& self,
    const at::Tensor& dst,
    bool /* non_blocking */)
{
    if (dst.numel() == 0) return dst;

    // as at::native::copy_, copying a tensor onto its own memory is a no-op (and vkCmdCopyBuffer forbids overlapping regions)
    if (self.is_alias_of(dst) && self.storage_offset() == dst.storage_offset() && self.sizes().equals(dst.sizes()) &&
        self.strides().equals(dst.strides()) && self.scalar_type() == dst.scalar_type() &&
        self.is_conj() == dst.is_conj() && self.is_neg() == dst.is_neg()) {
        return dst;
    }

    if (dst.is_conj() || dst.is_neg()) 
    {
        at::Tensor stored = dst, value = self;
        if (stored.is_conj()) {
            stored = at::_conj(stored);
            value = value.conj();
        }
        if (stored.is_neg()) {
            stored = at::_neg_view(stored);
            value = at::_neg_view(value);
        }
        torchvulkan::copy_vulkan(value, stored, false);
        return dst;
    }

    // a lazily conjugated or negated source copies its stored values, then the copy applies the pending op
    if (self.is_conj() || self.is_neg()) {
        if (self.device().is_cpu()) return torchvulkan::copy_vulkan(self.resolve_conj().resolve_neg(), dst, false);
        at::Tensor stored = self;
        if (stored.is_conj()) stored = at::_conj(stored);
        if (stored.is_neg()) stored = at::_neg_view(stored);
        at::Tensor resolved = stored.clone();
        at::Tensor pairs = resolved.is_complex() ? at::view_as_real(resolved) : resolved;
        if (self.is_conj()) pairs.select(-1, 1).neg_();
        if (self.is_neg()) pairs.neg_();
        return torchvulkan::copy_vulkan(resolved, dst, false);
    }

    at::Tensor src = (self.sizes() == dst.sizes()) ? self : self.expand(dst.sizes());
    bool src_vulkan = src.device().type() == c10::DeviceType::PrivateUse1;
    bool dst_vulkan = dst.device().type() == c10::DeviceType::PrivateUse1;

    // work happens on the vulkan side's device; the guard puts the caller's device back afterwards
    c10::OptionalDeviceGuard guard(dst_vulkan ? dst.device() : src.device());

    if (!src_vulkan && dst_vulkan) copy_host_to_vulkan(src.cpu(), dst);
    else if (src_vulkan && dst.device().is_cpu()) copy_vulkan_to_host(src, dst);
    else if (src_vulkan && !dst_vulkan) dst.copy_(src.cpu());
    else if (src.device() == dst.device()) copy_vulkan_to_vulkan(src, dst);
    else {
        TORCH_WARN_ONCE("torchvulkan [WARNING]: Source and destination are on different Vulkan devices. Copying through the CPU.");
        dst.copy_(src.cpu());
    }

    return dst;
}

namespace {

at::Tensor copy_from_vulkan(
    const at::Tensor& self,
    const at::Tensor& dst,
    bool non_blocking)
{
    return torchvulkan::copy_vulkan(self, dst, non_blocking);
}

at::Tensor copy_from_and_resize_vulkan(
    const at::Tensor& self,
    const at::Tensor& dst)
{
    torchvulkan::resize_vulkan(dst, self.sizes(), c10::nullopt);
    return torchvulkan::copy_vulkan(self, dst, false);
}

at::Tensor& copy_vulkan_(at::Tensor& self, const at::Tensor& src, bool non_blocking) {
    // swap the arguments to match the expected order
    torchvulkan::copy_vulkan(src, self, non_blocking);
    return self;
}

at::Scalar local_scalar_dense_vulkan(const at::Tensor& self)
{
    TORCH_CHECK(self.numel() > 0, "torchvulkan [ERROR]: _local_scalar_dense: Empty tensor not supported");
    return self.cpu().item();
}

// without this, Module.to("vulkan") replaces each Parameter instead of setting .data, which unties shared weights
bool has_compatible_shallow_copy_type_vulkan(const at::Tensor& self, const at::Tensor& from)
{
    auto dense = [](const at::Tensor& t) { return t.layout() == at::kStrided && (t.is_cpu() || t.is_privateuseone()); };
    return self.unsafeGetTensorImpl()->has_compatible_shallow_copy_type(from.key_set()) || (dense(self) && dense(from));
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_copy_from", &copy_from_vulkan);
    m.impl("_copy_from_and_resize", &copy_from_and_resize_vulkan);
    m.impl("copy_", &copy_vulkan_);
    m.impl("_local_scalar_dense", &local_scalar_dense_vulkan);
    m.impl("_has_compatible_shallow_copy_type", &has_compatible_shallow_copy_type_vulkan);
}
