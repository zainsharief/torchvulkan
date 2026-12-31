#pragma once
#include <ATen/core/Scalar.h>
#include <ATen/core/Tensor.h>
#include <c10/util/SmallVector.h>
#include "memory.h"
#include <c10/core/ScalarType.h>
#include <c10/util/Exception.h>
#include <array>
#include <cstring>
#include <string_view>
#include <type_traits>

#define MAX_PUSH_CONSTANT_BYTES 128
#define MAX_PUSH_CONSTANT_FIELDS 40
#define MAX_SPEC_CONSTANTS 48
#define MAX_SPEC_DATA_BYTES 256
#define MAX_DIMS 64
#define MAX_METADATA_SECTIONS 8

struct SpecializationArgs {
    const void* data = nullptr;
    const size_t* offsets = nullptr;
    const size_t* sizes = nullptr;
    const uint32_t* ids = nullptr;
    const char* const* names = nullptr;
    const uint32_t numConstants = 0;
    const std::string_view key{};
};

class SpecializationBuilder {
public:
    template <typename T>
    SpecializationBuilder& push(const char* name, const T& value)
    {
        // arithmetic types only: struct padding would leak into the key, and bool is 1 byte where VkBool32 is 4
        static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T, bool>, "specialization constants must be non-bool arithmetic types");
        TORCH_CHECK(numConstants_ < MAX_SPEC_CONSTANTS, "torchvulkan [ERROR]: Too many specialization constants!");
        TORCH_CHECK(data_size_ + sizeof(T) <= MAX_SPEC_DATA_BYTES, "torchvulkan [ERROR]: Specialization constant data exceeded buffer!");
        TORCH_CHECK(key_size_ + 1 + sizeof(T) <= key_buffer.size(), "torchvulkan [ERROR]: Specialization constant data exceeded buffer!");

        offsets_array[numConstants_] = data_size_;
        sizes_array[numConstants_] = sizeof(T);
        ids_array[numConstants_] = next_id_++;
        names_array[numConstants_] = name;
        numConstants_++;

        std::memcpy(data_buffer.data() + data_size_, &value, sizeof(T));
        data_size_ += sizeof(T);

        key_buffer[key_size_] = static_cast<uint8_t>(sizeof(T));
        std::memcpy(key_buffer.data() + key_size_ + 1, &value, sizeof(T));
        key_size_ += 1 + sizeof(T);

        return *this;
    }

    template <typename T>
    SpecializationBuilder& set(const char* name, uint32_t id, const T& value)
    {
        if (id != next_id_) at(id);
        return push(name, value);
    }

    // the next push goes to constant_id `id`: a module's constants can start past an imported library's
    SpecializationBuilder& at(uint32_t id) {
        TORCH_CHECK(id >= next_id_, "torchvulkan [ERROR]: specialization constant ids must increase.");
        TORCH_CHECK(key_size_ + 5 <= key_buffer.size(), "torchvulkan [ERROR]: Specialization constant data exceeded buffer!");
        next_id_ = id;
        key_buffer[key_size_] = 0; // a size no constant has
        std::memcpy(key_buffer.data() + key_size_ + 1, &id, sizeof(id));
        key_size_ += 1 + sizeof(id);
        return *this;
    }

    const void* data() const { return data_buffer.data(); }
    const size_t* offsets() const { return offsets_array.data(); }
    const size_t* sizes() const { return sizes_array.data(); }
    const uint32_t* ids() const { return ids_array.data(); }
    const char* const* names() const { return names_array.data(); }
    uint32_t numConstants() const { return numConstants_; }

    std::string_view key() const { return std::string_view(reinterpret_cast<const char*>(key_buffer.data()), key_size_); }
    SpecializationArgs build() const { return {data(), offsets(), sizes(), ids(), names(), numConstants(), key()}; }

private:
    std::array<uint8_t, MAX_SPEC_DATA_BYTES> data_buffer{};
    std::array<size_t, MAX_SPEC_CONSTANTS> offsets_array{};
    std::array<size_t, MAX_SPEC_CONSTANTS> sizes_array{};
    std::array<uint32_t, MAX_SPEC_CONSTANTS> ids_array{};
    std::array<const char*, MAX_SPEC_CONSTANTS> names_array{};
    std::array<uint8_t, MAX_SPEC_CONSTANTS + MAX_SPEC_DATA_BYTES> key_buffer{};
    uint32_t numConstants_ = 0;
    uint32_t next_id_ = 0;
    size_t data_size_ = 0;
    size_t key_size_ = 0;
};

struct Metadata;

struct PushConstantField {
    const char* name;
    uint32_t offset;
    uint32_t size;
};

// read() and write() also order the dispatch against other work
class Bindings {
public:
    uint64_t read(const at::Tensor& t, uint64_t byte_offset = 0)
    {
        if (!t.defined()) return 0;
        reads(t);
        return get_tensor_address(t) + byte_offset;
    }

    uint64_t write(const at::Tensor& t, uint64_t byte_offset = 0)
    {
        if (!t.defined()) return 0;
        writes(t);
        return get_tensor_address(t) + byte_offset;
    }

    template <size_t N>
    std::array<uint64_t, N> read_array(at::TensorList tensors)
    {
        TORCH_CHECK(tensors.size() <= N, "torchvulkan [ERROR]: a kernel takes at most ", N, " of these tensors.");
        std::array<uint64_t, N> addresses{};
        for (size_t i = 0; i < tensors.size(); i++) addresses[i] = read(tensors[i]);
        return addresses;
    }

    // for a tensor reached through a metadata block
    void reads(const at::Tensor& t)
    {
        if (t.defined()) reads_.push_back(t);
    }

    void writes(const at::Tensor& t)
    {
        if (!t.defined()) return;
        materialize_cow(t);
        writes_.push_back(t);
    }

    at::TensorList read_tensors() const { return reads_; }
    at::TensorList write_tensors() const { return writes_; }

private:
    c10::SmallVector<at::Tensor, 4> reads_;
    c10::SmallVector<at::Tensor, 2> writes_;
};

class PushConstantBuilder {
public:
    template <typename T>
    PushConstantBuilder& push(const char* name, const T& value)
    {
        static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T, bool>, "push constants must be non-bool arithmetic types");
        return append(name, &value, sizeof(T));
    }

    template <typename T, size_t N>
    PushConstantBuilder& push_array(const char* name, const std::array<T, N>& arr)
    {
        return append(name, arr.data(), sizeof(T) * N);
    }

    PushConstantBuilder& bind(const Bindings& bindings)
    {
        bindings_ = bindings;
        return *this;
    }

    // 8- and 16-bit scalars are pushed widened to 32 bits, matching T.PushScalar in core/dtype.slang (float8 as the
    // float32 its value is, as a SmallFloat computes):
    // storagePushConstant8/16 are optional and AMD's Windows driver for RDNA2 supports neither.
    // Half, bfloat16 and float8 are rounded to their own type first, so the shader sees the same value.
    // floating dtypes cast as the CPU's TensorIterator casts a wrapped double: out of range is inf, not an error
    PushConstantBuilder& push_scalar(const char* name, const at::Scalar& value, at::ScalarType dtype)
    {
        bool real_float = value.isFloatingPoint() || value.isIntegral(/*includeBool=*/false);
        switch (dtype) {
            case at::kByte: return push(name, static_cast<uint32_t>(value.to<uint8_t>()));
            case at::kChar: return push(name, static_cast<int32_t>(value.to<int8_t>()));
            case at::kShort: return push(name, static_cast<int32_t>(value.to<int16_t>()));
            case at::kInt: return push(name, value.to<int32_t>());
            case at::kLong: return push(name, value.to<int64_t>());
            case at::kBool: return push(name, static_cast<uint32_t>(value.to<bool>()));
            case at::kHalf: return push(name, static_cast<float>(real_float ? c10::Half(static_cast<float>(value.toDouble())) : value.to<c10::Half>()));
            case at::kBFloat16:
                return push(name, static_cast<float>(real_float ? c10::BFloat16(static_cast<float>(value.toDouble())) : value.to<c10::BFloat16>()));
            case at::ScalarType::UInt16: return push(name, static_cast<uint32_t>(value.to<uint16_t>()));
            case at::ScalarType::UInt32: return push(name, value.to<uint32_t>());
            case at::ScalarType::UInt64: return push(name, value.to<uint64_t>());
            case at::kDouble: return push(name, value.to<double>());
            case at::kFloat: return push(name, real_float ? static_cast<float>(value.toDouble()) : value.to<float>());
            case at::ScalarType::Float8_e4m3fn:
                return push(name, static_cast<float>(real_float ? c10::Float8_e4m3fn(static_cast<float>(value.toDouble())) : value.to<c10::Float8_e4m3fn>()));
            case at::ScalarType::Float8_e5m2:
                return push(name, static_cast<float>(real_float ? c10::Float8_e5m2(static_cast<float>(value.toDouble())) : value.to<c10::Float8_e5m2>()));
            case at::ScalarType::Float8_e4m3fnuz:
                return push(
                    name, static_cast<float>(real_float ? c10::Float8_e4m3fnuz(static_cast<float>(value.toDouble())) : value.to<c10::Float8_e4m3fnuz>()));
            case at::ScalarType::Float8_e5m2fnuz:
                return push(
                    name, static_cast<float>(real_float ? c10::Float8_e5m2fnuz(static_cast<float>(value.toDouble())) : value.to<c10::Float8_e5m2fnuz>()));
            case at::ScalarType::Float8_e8m0fnu:
                return push(name, static_cast<float>(real_float ? c10::Float8_e8m0fnu(static_cast<float>(value.toDouble())) : value.to<c10::Float8_e8m0fnu>()));
            default: TORCH_CHECK(false, "torchvulkan [ERROR]: Unsupported dtype for scalar value.");
        }
    }

    // a scalar operand (a wrapped Python number) converts as a tensor element does: an integer wraps, as static_cast does
    // (8- and 16-bit results widened to 32 bits, as in push_scalar)
    PushConstantBuilder& push_operand_scalar(const char* name, const at::Scalar& value, at::ScalarType dtype)
    {
        if (!at::isIntegralType(dtype, /*includeBool=*/false) || !value.isIntegral(/*includeBool=*/false)) return push_scalar(name, value, dtype);
        int64_t v = value.type() == at::ScalarType::UInt64 ? static_cast<int64_t>(value.to<uint64_t>()) : value.toLong();
        switch (dtype) {
            case at::kByte: return push(name, static_cast<uint32_t>(static_cast<uint8_t>(v)));
            case at::kChar: return push(name, static_cast<int32_t>(static_cast<int8_t>(v)));
            case at::kShort: return push(name, static_cast<int32_t>(static_cast<int16_t>(v)));
            case at::kInt: return push(name, static_cast<int32_t>(v));
            case at::ScalarType::UInt16: return push(name, static_cast<uint32_t>(static_cast<uint16_t>(v)));
            case at::ScalarType::UInt32: return push(name, static_cast<uint32_t>(v));
            case at::ScalarType::UInt64: return push(name, static_cast<uint64_t>(v));
            default: return push(name, v);
        }
    }

    PushConstantBuilder& push_metadata(const char* name, const Metadata* metadata)
    {
        if (metadata != nullptr) {
            TORCH_CHECK(metadata_ == nullptr, "torchvulkan [ERROR]: A kernel can only take one metadata block.");
            metadata_ = metadata;
            metadata_offset_ = current_size;
        }
        return push(name, uint64_t(0));
    }

    const void* data() const { return buffer.data(); }
    size_t size() const { return (current_size + 3) & ~size_t(3); }
    const Metadata* metadata() const { return metadata_; }
    size_t metadata_offset() const { return metadata_offset_; }
    const PushConstantField* fields() const { return fields_.data(); }
    uint32_t num_fields() const { return num_fields_; }
    at::TensorList read_tensors() const { return bindings_.read_tensors(); }
    at::TensorList write_tensors() const { return bindings_.write_tensors(); }

private:
    PushConstantBuilder& append(const char* name, const void* data, size_t size)
    {
        TORCH_CHECK(current_size + size <= MAX_PUSH_CONSTANT_BYTES, "torchvulkan [ERROR]: Push constants exceeded ", MAX_PUSH_CONSTANT_BYTES, " bytes!");
        TORCH_CHECK(num_fields_ < MAX_PUSH_CONSTANT_FIELDS, "torchvulkan [ERROR]: Too many push constants!");
        fields_[num_fields_++] = {name, static_cast<uint32_t>(current_size), static_cast<uint32_t>(size)};
        std::memcpy(buffer.data() + current_size, data, size);
        current_size += size;
        return *this;
    }

    std::array<uint8_t, MAX_PUSH_CONSTANT_BYTES> buffer{}; // vulkan guarantees at least 128 bytes of push constant space on all devices
    size_t current_size = 0;
    std::array<PushConstantField, MAX_PUSH_CONSTANT_FIELDS> fields_{};
    uint32_t num_fields_ = 0;
    Bindings bindings_;
    const Metadata* metadata_ = nullptr;
    size_t metadata_offset_ = 0;
};

struct IntDivider 
{
    uint32_t divisor[MAX_DIMS];
    uint32_t multiplier[MAX_DIMS];
    uint32_t shift_val[MAX_DIMS];

    IntDivider() 
    {
        for (int i = 0; i < MAX_DIMS; ++i) {
            divisor[i] = 1;
            multiplier[i] = 1;
            shift_val[i] = 0;
        }
    }

    void set(int idx, uint32_t d) {
        divisor[idx] = d;
        
        uint32_t shift = 0;
        for (shift = 0; shift < 32; shift++) {
            if ((1U << shift) >= d) break;
        }
        shift_val[idx] = shift;
        
        uint64_t one = 1;
        uint64_t magic = ((one << 32) * ((one << shift) - d)) / d + 1;
        multiplier[idx] = static_cast<uint32_t>(magic);
    }
};

struct Metadata {
    const void* data;
    size_t size;
    uint32_t count;
};

class MetadataBuilder {
public:
    // the int divider data for the output shape, packed to ndim: divisor[ndim], multiplier[ndim], shift_val[ndim]
    MetadataBuilder& push(const IntDivider& divider, uint32_t ndim)
    {
        beginArray();
        append(divider.divisor, ndim * sizeof(uint32_t));
        append(divider.multiplier, ndim * sizeof(uint32_t));
        append(divider.shift_val, ndim * sizeof(uint32_t));
        return *this;
    }

    // one array of per-dimension strides, in elements, packed to ndim
    MetadataBuilder& push_array(const uint32_t* strides, uint32_t ndim)
    {
        beginArray();
        append(strides, ndim * sizeof(uint32_t));
        return *this;
    }

    // one array of 8-byte values (device addresses, float64 bits): push these before 4-byte arrays to keep them aligned
    MetadataBuilder& push_array(const uint64_t* values, uint32_t count)
    {
        beginArray();
        append(values, count * sizeof(uint64_t));
        return *this;
    }

    Metadata build() 
    { 
        current_size = (current_size + 7) & ~size_t(7); // the address tensor holds 8 byte entries
        append(offsets.data(), count * sizeof(uint64_t));
        return {buffer.data(), current_size, count}; 
    }

private:
    void beginArray()
    {
        TORCH_CHECK(count < MAX_METADATA_SECTIONS, "torchvulkan [ERROR]: Metadata exceeded ", MAX_METADATA_SECTIONS, " arrays!");

        offsets[count] = current_size;
        count++;
    }

    void append(const void* data, size_t size) 
    {
        TORCH_CHECK(current_size + size <= MAX_SIZE, "torchvulkan [ERROR]: Metadata exceeded maximum value! Increase if necessary.");
        
        std::memcpy(buffer.data() + current_size, data, size);
        current_size += size;
    }

    static const uint32_t MAX_SIZE = 2048; // can increase if needed, but this should be sufficient
    std::array<uint8_t, MAX_SIZE> buffer{}; 
    std::array<uint64_t, MAX_METADATA_SECTIONS> offsets{};
    uint32_t count = 0;
    size_t current_size = 0;
};
