#include "HoldDetector.hpp"
#include <algorithm>

HoldDetector::HoldDetector(const HoldDetectorConfig& cfg) : config_(cfg) {}

void HoldDetector::reset() {
    window_.clear();
    in_hold_ = false;
}

HoldDetector::Event HoldDetector::process(const cg_handshot& shot, const MotionEnergy::Sample& energy) {
    Event ev;
    if (!energy.valid) {
        in_hold_ = false;
        return ev;
    }

    const double now          = shot.timestamp;
    const double window_start = now - config_.smooth_k_ms / 1000.0;
    window_.push_back({energy.prev_time, now, energy.value});
    window_.erase(window_.begin(), std::find_if(window_.begin(), window_.end(),
        [&](const Interval& i) { return i.end > window_start; }));

    const float smoothed = config_.smooth_k_ms > 0.0 ? smoothedEnergy(now) : energy.value;
    ev.energy_valid    = true;
    ev.smoothed_energy = smoothed;

    const bool below = smoothed < config_.t_hold;
    if (below) {
        if (!in_hold_) {
            in_hold_       = true;
            hold_emitted_  = false;
            hold_start_    = energy.prev_time;
            hold_frames_   = 0;
            hold_argmin_e_ = std::numeric_limits<float>::infinity();
        }
        ++hold_frames_;
        if (smoothed < hold_argmin_e_) {
            hold_argmin_e_ = smoothed;
            hold_argmin_   = shot;
        }
        ev.hold_run_frames = hold_frames_;
        ev.hold_run_ms     = (now - hold_start_) * 1000.0;
    }

    // The frame that ends a run counts toward its length too. k_hold_ms is set
    // for that: about a fifth of the recorded holds complete on such a frame.
    if (in_hold_ && !hold_emitted_ && (now - hold_start_) * 1000.0 >= config_.k_hold_ms) {
        hold_emitted_    = true;
        ev.hold_detected = true;
        ev.rep_shot      = hold_argmin_;
        ev.start_time    = hold_start_;
        ev.end_time      = now;
    }
    if (!below) in_hold_ = false;
    return ev;
}

// Mean over the last smooth_k_ms, weighted by time. Only the part of a frame's
// interval inside the window counts, so a frame that is almost exactly
// smooth_k_ms old does not change the result by being just in or just out.
float HoldDetector::smoothedEnergy(double now) const {
    const double window_start = now - config_.smooth_k_ms / 1000.0;
    double sum = 0.0, weight = 0.0;
    for (const auto& i : window_) {
        const double w = i.end - std::max(i.start, window_start);
        sum    += i.energy * w;
        weight += w;
    }
    return static_cast<float>(sum / weight);
}
