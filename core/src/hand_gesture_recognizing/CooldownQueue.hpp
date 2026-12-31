#pragma once
#include "CameraGestures/Types.h"
#include <optional>
#include <string>
#include <vector>

// The cooldown between reported gestures. It has no clock of its own: every
// call passes the time.
//
// A gesture that arrives outside a cooldown window is reported and opens a
// window. A gesture that arrives inside a window is held until the window
// ends. Only one gesture is held: a second one inside the same window replaces
// the first, which is never reported.
//
// One exception: inside a window, the gesture that opened it arriving from
// the other hand is dropped, so the same gesture made with both hands is
// reported once. The same gesture from the same hand is held.
//
// The caller ends a window that is over with expire() before it submits.
class CooldownQueue {
public:
    struct Gesture {
        cg_gesture_prediction    prediction{};
        std::vector<cg_handshot> shots;
        int                      candidate_set_size = -1;
        int                      slot        = 0;   // the hand that made it
        double                   detected_at = 0.0;
    };

    enum class Submission {
        emit,    // report the gesture now; a window has started
        queued,  // held until the window ends
        dropped, // the gesture that opened the window, from the other hand
    };

    explicit CooldownQueue(double cooldown_sec) : cooldown_sec_(cooldown_sec) {}

    // The gesture is moved from only when it is queued. `replaced` receives the
    // held gesture it replaces, if any.
    Submission submit(Gesture&& gesture, double now, std::optional<Gesture>* replaced);

    bool windowOver(double now) const { return open_ && now >= end_; }

    // Ends the window. Returns the held gesture, which the caller reports now;
    // it starts the next window.
    std::optional<Gesture> expire(double now);

    // Forgets the window. Returns the held gesture, which is never reported.
    std::optional<Gesture> reset();

    double             cooldownSec() const { return cooldown_sec_; }
    const std::string& openerId()    const { return opener_id_; }
    int                openerSlot()  const { return opener_slot_; }

private:
    void openWindow(const Gesture& opener, double now);

    double                 cooldown_sec_;
    bool                   open_ = false;
    double                 end_  = 0.0;
    std::string            opener_id_;
    int                    opener_slot_ = 0;
    std::optional<Gesture> held_;
};
