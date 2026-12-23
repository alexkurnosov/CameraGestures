#pragma once
#include "CameraGestures/Types.h"
#include <deque>
#include <optional>
#include <vector>

// Motion energy of one hand, in hand sizes per second: the sum of the 21
// landmark distances between two normalised hands, divided by the time between
// them. The gate and the hold detector use the same value.
//
// A frame is compared with the newest frame of the hand that is at least
// kMinSpanSec older, not with the previous one. Landmark jitter has about the
// same size in every frame, so a shorter span gives a higher energy for the
// same movement, and the thresholds would depend on the frame rate.
class MotionEnergy {
public:
    static constexpr double kMinSpanSec = 0.060;
    // No energy against an older frame: a hand that returns elsewhere did not
    // make that movement.
    static constexpr double kMaxSpanSec = 0.200;

    struct Sample {
        float  value     = 0.0f;
        bool   valid     = false; // false: there was no frame to compare with
        double prev_time = 0.0;   // the hand's previous frame; the frame covers the time since it
    };

    // Feed the present shots of one hand, each later than the one before.
    Sample process(const cg_handshot& shot);

    void reset();

    // Wrist-relative, scale-normalised 63-dim vector, or empty on degenerate input.
    static std::vector<float> normalize(const cg_handshot& shot);
    // Sum of the per-landmark L2 distances between two such vectors.
    static float distance(const std::vector<float>& a, const std::vector<float>& b);

private:
    struct Frame {
        double             time;
        std::vector<float> coords;
    };
    std::deque<Frame>     frames_; // oldest first; [0] is the frame to compare with
    std::optional<double> last_time_;
};
