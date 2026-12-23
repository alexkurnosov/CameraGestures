#include "MotionEnergy.hpp"
#include <cmath>

void MotionEnergy::reset() {
    frames_.clear();
    last_time_.reset();
}

MotionEnergy::Sample MotionEnergy::process(const cg_handshot& shot) {
    const double now = shot.timestamp;
    Sample s;
    s.prev_time = last_time_.value_or(now);
    last_time_  = now;

    // Drop the frames that a newer one, also old enough, replaces.
    while (frames_.size() > 1 && now - frames_[1].time >= kMinSpanSec) frames_.pop_front();

    std::vector<float> coords = normalize(shot);
    if (coords.empty()) return s;
    if (!frames_.empty()) {
        const double span = now - frames_.front().time;
        if (span >= kMinSpanSec && span <= kMaxSpanSec) {
            s.value = static_cast<float>(distance(coords, frames_.front().coords) / span);
            s.valid = true;
        }
    }
    frames_.push_back({now, std::move(coords)});
    return s;
}

std::vector<float> MotionEnergy::normalize(const cg_handshot& shot) {
    if (shot.is_absent) return {};
    const auto& lm = shot.landmarks;
    const float wx = lm[0].x, wy = lm[0].y, wz = lm[0].z;
    const float dx = lm[9].x - wx, dy = lm[9].y - wy, dz = lm[9].z - wz;
    const float scale = std::sqrt(dx*dx + dy*dy + dz*dz);
    if (scale < 1e-6f) return {};

    std::vector<float> coords(63);
    for (int i = 0; i < 21; ++i) {
        coords[i*3]   = (lm[i].x - wx) / scale;
        coords[i*3+1] = (lm[i].y - wy) / scale;
        coords[i*3+2] = (lm[i].z - wz) / scale;
    }
    return coords;
}

float MotionEnergy::distance(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0f;
    for (int i = 0; i < 21; ++i) {
        const float dx = a[i*3]   - b[i*3];
        const float dy = a[i*3+1] - b[i*3+1];
        const float dz = a[i*3+2] - b[i*3+2];
        sum += std::sqrt(dx*dx + dy*dy + dz*dz);
    }
    return sum;
}
