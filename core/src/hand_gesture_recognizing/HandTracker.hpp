#pragma once
#include "CameraGestures/Types.h"
#include <array>

// Gives each hand of a frame a slot (0 or 1) that it keeps while it is
// tracked. MediaPipe's per-frame hand index changes when the number of hands
// changes, and its left/right label is wrong in about 1 % of two-hand frames,
// so neither can name a hand alone.
//
// Pure state, no timers and no callbacks: the same frames give the same
// slots, live and in a replay.

// A hand unseen for longer than this is lost: its slot is free again, and the
// recognizer ends its cycle. The tracker, the recognizer and the film buffer
// share it so they agree on when a hand is gone.
constexpr double kHandLostSec = 0.2;

inline bool handLost(double last_seen, double now) {
    return now - last_seen > kHandLostSec;
}

class HandTracker {
public:
    static constexpr int kSlots = 2;

    // Two matchings whose total distances differ by less than this are a tie,
    // and the labels decide. Both matching errors in the recordings happened
    // at about 0.01 of the frame.
    static constexpr float kTouchingDistance = 0.03f;

    // shots: the present hands of one frame, in MediaPipe's order, all with
    // the same timestamp. Writes each hand's slot to slots_out, or -1 for a
    // hand beyond kSlots. A frame with no hands needs no call.
    void assign(const cg_handshot* shots, int n, int* slots_out);

    void reset();

private:
    struct Slot {
        bool          used       = false;
        double        last_seen  = 0.0;
        float         x          = 0.0f; // mean of the landmarks' x and y
        float         y          = 0.0f;
        cg_handedness label      = CG_HAND_UNKNOWN;
        int           last_index = -1;   // MediaPipe index in the slot's last frame
    };
    std::array<Slot, kSlots> slots_{};
};
