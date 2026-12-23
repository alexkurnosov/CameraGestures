#include "MotionGate.hpp"

MotionGate::MotionGate(const MotionGateConfig& cfg, double buffer_ms)
    : config_(cfg), buffer_ms_(buffer_ms) {}

void MotionGate::reset() {
    state_ = MotionGateState::closed;
    above_threshold_since_.reset();
    below_threshold_since_.reset();
    gate_buffer_.clear();
}

MotionGate::Event MotionGate::endCycle(Event::EndReason reason) {
    Event ev{Event::Kind::cycle_ended};
    ev.cycle_buffer.swap(gate_buffer_);
    ev.end_reason = reason;
    reset();
    return ev;
}

MotionGate::Event MotionGate::loseHand() {
    if (state_ == MotionGateState::open) return endCycle(Event::EndReason::hand_lost);
    reset();
    return {Event::Kind::still_closed};
}

MotionGate::Event MotionGate::process(const cg_handshot& shot, const MotionEnergy::Sample& energy) {
    const double now = shot.timestamp;

    if (state_ == MotionGateState::closed) {
        if (energy.valid && energy.value > config_.t_open) {
            if (!above_threshold_since_) above_threshold_since_ = energy.prev_time;
            if ((now - *above_threshold_since_) * 1000.0 >= config_.k_open_ms) {
                reset();
                state_     = MotionGateState::open;
                open_time_ = now;
                return {Event::Kind::opened};
            }
        } else {
            above_threshold_since_.reset();
        }
        return {Event::Kind::still_closed};
    }

    // state == open
    gate_buffer_.push_back(shot);

    if (energy.valid && energy.value < config_.t_close) {
        if (!below_threshold_since_) below_threshold_since_ = energy.prev_time;
        if ((now - *below_threshold_since_) * 1000.0 >= config_.k_close_ms) {
            return endCycle(Event::EndReason::low_energy);
        }
    } else {
        below_threshold_since_.reset();
    }
    if ((now - open_time_) * 1000.0 >= buffer_ms_) return endCycle(Event::EndReason::buffer_cap);
    return {Event::Kind::still_open};
}
