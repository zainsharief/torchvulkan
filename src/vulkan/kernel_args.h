#pragma once
#include <ATen/core/Scalar.h>
#include <array>
#include <type_traits>
#include <utility>
#include "builders.h"

namespace torchvulkan {

// no default, so an initializer that leaves one out doesn't compile
template <typename T>
struct Required {
    Required(T v) : value(std::move(v)) {}

    template <typename U>
        requires(std::is_arithmetic_v<T> && !std::is_same_v<T, U> && (std::is_arithmetic_v<U> || std::is_enum_v<U>))
    Required(U v) : value(static_cast<T>(v))
    {
        static_assert(std::is_floating_point_v<T> || !std::is_floating_point_v<U>, "an integer constant can't take a floating-point value");
        if constexpr (std::is_integral_v<T> && std::is_integral_v<U> && !std::is_same_v<U, bool>) {
            TORCH_CHECK(std::in_range<T>(v), "torchvulkan [ERROR]: ", v, " doesn't fit in the ", sizeof(T), "-byte constant it is passed as.");
        }
    }

    T value;
};

// a constant in the dtype the variant computes in; an operand wraps integers as a tensor element would
struct PushScalar {
    at::Scalar value;
    at::ScalarType dtype;
    bool operand = false;
};

template <typename T>
struct is_std_array : std::false_type {};
template <typename T, size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

template <typename Spec>
SpecializationBuilder build_spec(const Spec& spec)
{
    SpecializationBuilder builder{};
    spec.visit([&](const char* name, uint32_t id, uint32_t value) { builder.set(name, id, value); });
    return builder;
}

template <typename Push>
PushConstantBuilder build_push(const Push& push, const Bindings& bindings)
{
    PushConstantBuilder builder{};
    builder.bind(bindings);
    push.visit([&](const char* name, const auto& value) {
        using V = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<V, PushScalar>) {
            if (value.operand) builder.push_operand_scalar(name, value.value, value.dtype);
            else builder.push_scalar(name, value.value, value.dtype);
        } else if constexpr (std::is_same_v<V, const Metadata*>) builder.push_metadata(name, value);
        else if constexpr (is_std_array<V>::value) builder.push_array(name, value);
        else builder.push(name, value);
    });
    return builder;
}

} // namespace torchvulkan
