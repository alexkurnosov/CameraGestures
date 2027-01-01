#pragma once
#include "CameraGestures/HandGestureRecognizing.h"
#include <optional>
#include <string>
#include <vector>

// The cooldown between reported gestures. It has no clock of its own: every
// call passes the time.
//
// A gesture that arrives outside a cooldown window is reported and opens a
// window. The rules say what happens to one that arrives inside a window. Only
// one gesture waits for the end: a later one that waits takes its place, and the
// first is never reported.
//
// A repeat never restarts the window while a gesture waits. Otherwise one hand
// that holds its gesture could delay the other hand's gesture without limit.
//
// A repeat can also come long after the window, when a hand that held its
// gesture still is lowered. The caller marks it, and it is dropped unless the
// rule is to wait.
//
// The caller ends a window that is over with expire() before it submits.
class CooldownQueue {
public:
    // What to do with a gesture inside a window. "Repeat" is the gesture that
    // opened the window.
    struct Rules {
        cg_cooldown_repeat    same_hand  = CG_COOLDOWN_REPEAT_RESTART;
        cg_cooldown_repeat    other_hand = CG_COOLDOWN_REPEAT_RESTART;
        cg_cooldown_different different  = CG_COOLDOWN_DIFFERENT_DROP;
    };

    struct Gesture {
        cg_gesture_prediction    prediction{};
        std::vector<cg_handshot> shots;
        int                      candidate_set_size = -1;
        int                      slot        = 0;   // the hand that made it
        double                   detected_at = 0.0;
        // Nothing but the movement that ended the same gesture, held still.
        bool                     lowered     = false;
    };

    enum class Submission {
        emit,              // report the gesture now; a window has started
        queued,            // held until the window ends
        dropped_same_hand, // a repeat
        dropped_other_hand,
        dropped_different,
    };

    CooldownQueue(double cooldown_sec, Rules rules) : cooldown_sec_(cooldown_sec), rules_(rules) {}

    // The gesture is moved from only when it is queued. `replaced` receives the
    // held gesture it replaces, if any.
    Submission submit(Gesture&& gesture, double now, std::optional<Gesture>* replaced);

    bool   windowOver(double now) const { return open_ && now >= end_; }
    double windowEnd()            const { return end_; }

    // Ends the window. Returns the held gesture, which the caller reports now;
    // it starts the next window at the end of this one.
    std::optional<Gesture> expire();

    // Forgets the window. Returns the held gesture, which is never reported.
    std::optional<Gesture> reset();

    double             cooldownSec() const { return cooldown_sec_; }
    const std::string& openerId()    const { return opener_id_; }
    int                openerSlot()  const { return opener_slot_; }

private:
    void openWindow(const Gesture& opener, double now);

    double                 cooldown_sec_;
    Rules                  rules_;
    bool                   open_ = false;
    double                 end_  = 0.0;
    std::string            opener_id_;
    int                    opener_slot_ = 0;
    std::optional<Gesture> held_;
};
