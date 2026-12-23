#pragma once
#include <array>
#include <cstdint>
#include "generated/shader_kernels.h"

// amdgpu resets a submission after 2 s, Windows a dispatch after about as long
constexpr double MAX_SUBMIT_NS = 100e6;
constexpr double MAX_DISPATCH_NS = 250e6;

// `ns` from the tuner or a kernel's own model; without it the time is guessed from the flops and the bytes touched
struct DispatchCost {
    double ns = 0;
    double flops = 0;
};

// Estimates each operation's time and corrects it, per kernel, by how long the submissions took. An `ns` it was given is
// only ever raised: a kernel that converged early says nothing about one that won't.
class SubmitPacer {
public:
    struct Estimate {
        double ns;
        uint16_t slot;
    };

    static constexpr uint16_t COPY_SLOT = 2 * static_cast<uint16_t>(torchvulkan::Kernel::COUNT);

    Estimate dispatch(torchvulkan::Kernel kernel, const DispatchCost& cost, uint64_t bytes) const;
    Estimate copy(uint64_t bytes) const;

    void add(const Estimate& estimate);
    bool full(const Estimate& next) const { return pending_ns() > 0 && pending_ns() + next.ns > MAX_SUBMIT_NS; }
    void submitted(double ns);

private:
    static constexpr size_t SLOTS = COPY_SLOT + 1;

    std::array<double, SLOTS> correction_ = [] {
        std::array<double, SLOTS> ones{};
        ones.fill(1.0);
        return ones;
    }();
    std::array<double, SLOTS> pending_{};
    double pending_guessed_ = 0;
    double pending_trusted_ = 0;

    static bool trusted(size_t slot) { return slot % 2 == 1; }
    double pending_ns() const { return pending_guessed_ + pending_trusted_; }
};
