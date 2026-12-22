#pragma once
#include "CameraGestures/HandsRecognizing.h"
#include <mutex>

/* Internal C++ class backing cg_hands_recognizer_ref.
 *
 * Manages a rolling HandFilm buffer that follows one hand: the first real
 * shot anchors the start time and picks the hand; frames without that hand
 * add absent shots; once that hand is lost the next hand that appears takes
 * over. Absent shots are only appended after the first real shot (as in the
 * iOS V1 HandsRecognizing.currentHandfilm logic).
 */
class HandsRecognizer {
public:
    HandsRecognizer();
    ~HandsRecognizer();

    void setCallback(cg_handshot_callback cb, void* userdata);

    void pushFrame(const cg_handshot* shots, const int* slots, int n, double timestamp);

    /* Snapshot the film, reset buffer, return heap-allocated ref (caller destroys). */
    cg_handfilm_ref harvest();

    /* Discard current film. */
    void reset();

private:
    cg_handshot_callback callback_  = nullptr;
    void*                userdata_  = nullptr;
    cg_handfilm_ref      film_      = nullptr;
    int                  followed_slot_ = -1; // -1 = no film in progress
    double               followed_seen_ = 0.0;
    std::mutex           mutex_;

    void add(const cg_handshot& shot);
};
