#pragma once
#include "MotionEnergy.hpp"
#include <vector>
#include <limits>

// Pure Phase-2 hold-detection state machine, with no threading and no I/O.
// Feed one hand's shots while the Phase-1 gate is open; inspect the returned Event.

// Defaults are in cg_recognizer_default_config().
struct HoldDetectorConfig {
    float  t_hold      = 0.0f; // per second, see MotionEnergy
    double k_hold_ms   = 0.0;
    double smooth_k_ms = 0.0;
};

class HoldDetector {
public:
    struct Event {
        bool      hold_detected = false;
        cg_handshot rep_shot    = {};
        double    start_time    = 0.0;
        double    end_time      = 0.0;

        // Per-frame state after this shot, for telemetry. energy_valid is false
        // when the shot had no energy, which ends the run.
        bool      energy_valid    = false;
        float     smoothed_energy = 0.0f;
        int       hold_run_frames = 0;    // frames in the current below-T_hold run; 0 = none
        double    hold_run_ms     = 0.0;  // duration of that run, as compared to k_hold_ms
    };

    explicit HoldDetector(const HoldDetectorConfig& cfg);

    void  reset();
    Event process(const cg_handshot& shot, const MotionEnergy::Sample& energy);

private:
    HoldDetectorConfig config_;

    // The energies the smoothing window can still reach.
    struct Interval {
        double start, end; // the frame before, and the frame
        float  energy;
    };
    std::vector<Interval> window_;

    bool        in_hold_        = false;
    double      hold_start_     = 0.0; // time of the frame before the run, as in MotionGate
    int         hold_frames_    = 0;
    cg_handshot hold_argmin_    = {};  // the run's stillest frame
    float       hold_argmin_e_  = std::numeric_limits<float>::infinity();
    bool        hold_emitted_   = false;

    float smoothedEnergy(double now) const;
};
