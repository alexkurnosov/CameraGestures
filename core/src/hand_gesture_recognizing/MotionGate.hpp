#pragma once
#include "CooldownQueue.hpp"
#include "MotionEnergy.hpp"
#include "CameraGestures/Types.h"
#include <vector>
#include <optional>

// Pure state machine, with no threading, no callbacks and no I/O.
// Feed one hand's shots in order, inspect the returned Event.

// Defaults are in cg_recognizer_default_config().
struct MotionGateConfig {
    float  t_open      = 0.0f; // per second, see MotionEnergy
    double k_open_ms   = 0.0;
    float  t_close     = 0.0f;
    double k_close_ms  = 0.0;
    double cooldown_ms = 0.0;
    CooldownQueue::Rules cooldown_rules;
};

enum class MotionGateState { closed, open };

class MotionGate {
public:
    struct Event {
        enum class Kind { still_closed, opened, still_open, cycle_ended };
        // Why a cycle ended (only meaningful for cycle_ended). When the energy
        // and the buffer cap both close the gate on the same frame, low_energy wins.
        enum class EndReason { none, hand_lost, low_energy, buffer_cap };
        Kind                   kind;
        std::vector<cg_handshot> cycle_buffer; // only set for cycle_ended
        EndReason              end_reason   = EndReason::none;
    };

    // buffer_ms: the longest cycle, counted from the shot that opened the gate.
    MotionGate(const MotionGateConfig& cfg, double buffer_ms);

    void reset();

    // Feed one present shot and its energy; returns the event it produced.
    // A shot without energy neither starts nor continues a run.
    Event process(const cg_handshot& shot, const MotionEnergy::Sample& energy);

    // The hand is gone: ends an open cycle.
    Event loseHand();

    MotionGateState state()        const { return state_; }
    int             bufferCount()  const { return static_cast<int>(gate_buffer_.size()); }

private:
    MotionGateConfig          config_;
    double                    buffer_ms_;
    MotionGateState           state_     = MotionGateState::closed;
    double                    open_time_ = 0.0;

    // Start of the current run. It is the time of the frame before the run,
    // because the run's first energy covers the time since that frame.
    std::optional<double>     above_threshold_since_;
    std::optional<double>     below_threshold_since_;
    std::vector<cg_handshot>  gate_buffer_;

    Event endCycle(Event::EndReason reason);
};
