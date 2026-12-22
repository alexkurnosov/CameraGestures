#include "HandsRecognizer.hpp"
#include "CameraGestures/Types.h"
#include "HandTracker.hpp"

// ---- C++ class implementation -------------------------------------------

namespace {

cg_handshot absentShot(double timestamp) {
    cg_handshot shot{};
    shot.timestamp  = timestamp;
    shot.handedness = CG_HAND_UNKNOWN;
    shot.is_absent  = 1;
    return shot;
}

} // namespace

HandsRecognizer::HandsRecognizer() = default;

HandsRecognizer::~HandsRecognizer() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (film_) { cg_handfilm_destroy(film_); film_ = nullptr; }
}

void HandsRecognizer::setCallback(cg_handshot_callback cb, void* userdata) {
    std::lock_guard<std::mutex> lock(mutex_);
    callback_ = cb;
    userdata_ = userdata;
}

void HandsRecognizer::pushFrame(const cg_handshot* shots, const int* slots, int n,
                                double timestamp) {
    std::lock_guard<std::mutex> lock(mutex_);

    int followed = -1; // index in this frame of the hand the film follows
    int first    = -1; // first tracked hand in this frame
    for (int i = 0; i < n; ++i) {
        if (slots[i] < 0) continue;
        if (first == -1) first = i;
        if (slots[i] == followed_slot_) followed = i;
    }

    if (followed_slot_ == -1 || (followed == -1 && handLost(followed_seen_, timestamp))) {
        // No film yet, or the followed hand is gone: take the next hand.
        if (first == -1) {
            if (film_) add(absentShot(timestamp));
            return;
        }
        if (!film_) film_ = cg_handfilm_create(shots[first].timestamp);
        followed_slot_ = slots[first];
        followed       = first;
    }

    if (followed == -1) {
        add(absentShot(timestamp));
        return;
    }
    followed_seen_ = timestamp;
    add(shots[followed]);
}

void HandsRecognizer::add(const cg_handshot& shot) {
    cg_handfilm_add_shot(film_, &shot);
    if (callback_) callback_(&shot, userdata_);
}

cg_handfilm_ref HandsRecognizer::harvest() {
    std::lock_guard<std::mutex> lock(mutex_);
    cg_handfilm_ref result = film_ ? film_ : cg_handfilm_create(0.0);
    film_          = nullptr;
    followed_slot_ = -1;
    return result;
}

void HandsRecognizer::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (film_) { cg_handfilm_destroy(film_); film_ = nullptr; }
    followed_slot_ = -1;
}

// ---- C ABI (thin wrapper over HandsRecognizer) --------------------------

struct cg_hands_recognizer_s {
    HandsRecognizer impl;
};

extern "C" {

cg_hands_recognizer_ref cg_hands_recognizer_create(void) {
    return new cg_hands_recognizer_s{};
}

void cg_hands_recognizer_destroy(cg_hands_recognizer_ref ref) {
    delete ref;
}

void cg_hands_recognizer_set_callback(
    cg_hands_recognizer_ref ref,
    cg_handshot_callback    callback,
    void*                   userdata)
{
    if (ref) ref->impl.setCallback(callback, userdata);
}

void cg_hands_recognizer_push_frame(
    cg_hands_recognizer_ref ref,
    const cg_handshot*      shots,
    const int*              slots,
    int                     n,
    double                  timestamp)
{
    if (ref) ref->impl.pushFrame(shots, slots, n, timestamp);
}

cg_handfilm_ref cg_hands_recognizer_harvest(cg_hands_recognizer_ref ref) {
    return ref ? ref->impl.harvest() : nullptr;
}

void cg_hands_recognizer_reset(cg_hands_recognizer_ref ref) {
    if (ref) ref->impl.reset();
}

} // extern "C"
