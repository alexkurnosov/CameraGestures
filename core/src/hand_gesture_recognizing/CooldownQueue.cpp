#include "CooldownQueue.hpp"
#include <utility>

void CooldownQueue::openWindow(const Gesture& opener, double now) {
    open_        = true;
    end_         = now + cooldown_sec_;
    opener_id_   = opener.prediction.gesture_id;
    opener_slot_ = opener.slot;
}

CooldownQueue::Submission CooldownQueue::submit(Gesture&& gesture, double now,
                                                std::optional<Gesture>* replaced) {
    if (!open_) {
        openWindow(gesture, now);
        return Submission::emit;
    }
    if (opener_id_ == gesture.prediction.gesture_id && opener_slot_ != gesture.slot) {
        return Submission::dropped;
    }
    *replaced = std::exchange(held_, std::move(gesture));
    return Submission::queued;
}

std::optional<CooldownQueue::Gesture> CooldownQueue::expire(double now) {
    open_ = false;
    auto held = std::exchange(held_, std::nullopt);
    if (held) openWindow(*held, now);
    return held;
}

std::optional<CooldownQueue::Gesture> CooldownQueue::reset() {
    open_ = false;
    return std::exchange(held_, std::nullopt);
}
