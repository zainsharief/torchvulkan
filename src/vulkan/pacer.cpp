#include "pacer.h"
#include <algorithm>

namespace {

// a slow integrated GPU: 5 GB/s and 50 GFLOPS
constexpr double NS_PER_BYTE = 0.2;
constexpr double NS_PER_FLOP = 0.02;

constexpr double MIN_CORRECTION = 1.0 / 256;
constexpr double MAX_CORRECTION = 256;
constexpr double MAX_RAISE = 16;
constexpr double MAX_LOWER = 4;
// a shorter submission mostly measures the submit itself
constexpr double MIN_RAISE_NS = 10e6;

} // namespace

SubmitPacer::Estimate SubmitPacer::dispatch(torchvulkan::Kernel kernel, const DispatchCost& cost, uint64_t bytes) const
{
    bool trusted = cost.ns > 0;
    uint16_t slot = static_cast<uint16_t>(2 * static_cast<size_t>(kernel) + (trusted ? 1 : 0));
    double ns = trusted ? cost.ns : std::max(bytes * NS_PER_BYTE, cost.flops * NS_PER_FLOP);
    return {ns * correction_[slot], slot};
}

SubmitPacer::Estimate SubmitPacer::copy(uint64_t bytes) const { return {bytes * NS_PER_BYTE * correction_[COPY_SLOT], COPY_SLOT}; }

void SubmitPacer::add(const Estimate& estimate)
{
    pending_[estimate.slot] += estimate.ns;
    (trusted(estimate.slot) ? pending_trusted_ : pending_guessed_) += estimate.ns;
}

void SubmitPacer::submitted(double ns)
{
    double estimated = pending_ns();
    bool judge_trusted = pending_trusted_ > pending_guessed_;
    double ratio = estimated > 0 ? ns / estimated : 1.0;
    if (ratio > 1.0 && ns < MIN_RAISE_NS) ratio = 1.0;
    ratio = std::clamp(ratio, 1.0 / MAX_LOWER, MAX_RAISE);

    for (size_t slot = 0; slot < SLOTS; slot++) {
        if (pending_[slot] > 0 && trusted(slot) == judge_trusted) {
            correction_[slot] = std::clamp(correction_[slot] * ratio, judge_trusted ? 1.0 : MIN_CORRECTION, MAX_CORRECTION);
        }
        pending_[slot] = 0;
    }
    pending_guessed_ = pending_trusted_ = 0;
}
