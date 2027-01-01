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
    const bool repeat    = opener_id_ == gesture.prediction.gesture_id;
    const bool same_hand = opener_slot_ == gesture.slot;
    const auto rule      = same_hand ? rules_.same_hand : rules_.other_hand;
    const auto dropped   = same_hand ? Submission::dropped_same_hand : Submission::dropped_other_hand;
    if (!open_) {
        if (repeat && gesture.lowered && rule != CG_COOLDOWN_REPEAT_WAIT) return dropped;
        openWindow(gesture, now);
        return Submission::emit;
    }
    if (repeat) {
        if (rule != CG_COOLDOWN_REPEAT_WAIT) {
            if (rule == CG_COOLDOWN_REPEAT_RESTART && !held_) end_ = now + cooldown_sec_;
            return dropped;
        }
    } else if (rules_.different == CG_COOLDOWN_DIFFERENT_DROP) {
        return Submission::dropped_different;
    }
    *replaced = std::exchange(held_, std::move(gesture));
    return Submission::queued;
}

std::optional<CooldownQueue::Gesture> CooldownQueue::expire() {
    open_ = false;
    auto held = std::exchange(held_, std::nullopt);
    if (held) openWindow(*held, end_);
    return held;
}

std::optional<CooldownQueue::Gesture> CooldownQueue::reset() {
    open_ = false;
    opener_id_.clear();
    return std::exchange(held_, std::nullopt);
}
