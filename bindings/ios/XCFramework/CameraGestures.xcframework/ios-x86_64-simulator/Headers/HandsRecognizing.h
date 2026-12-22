#ifndef CG_HANDS_RECOGNIZING_H
#define CG_HANDS_RECOGNIZING_H

#include "Types.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle for a HandsRecognizer instance.
 * Manages a rolling HandFilm buffer; platform binding drives landmark detection. */
typedef struct cg_hands_recognizer_s* cg_hands_recognizer_ref;

/* Fired for every shot the film takes (the followed hand's shots and the
 * absent shots between them), once a film is in progress. */
typedef void (*cg_handshot_callback)(const cg_handshot* shot, void* userdata);

/* Create / destroy. */
cg_hands_recognizer_ref cg_hands_recognizer_create(void);
void                    cg_hands_recognizer_destroy(cg_hands_recognizer_ref);

/* Register a callback fired on each shot the film takes. */
void cg_hands_recognizer_set_callback(
    cg_hands_recognizer_ref,
    cg_handshot_callback callback,
    void* userdata);

/* Push one camera frame: its present hands and their slots from
 * cg_hand_tracker_assign. n == 0 is a frame with no hand. A hand with slot -1
 * is ignored.
 *
 * The film follows the hand that started it. A frame without that hand adds
 * an absent shot at timestamp. Once that hand is lost (unseen for 200 ms), the
 * film continues with the next hand that appears. Frames before the first
 * hand are dropped. */
void cg_hands_recognizer_push_frame(
    cg_hands_recognizer_ref,
    const cg_handshot* shots,
    const int*         slots,
    int                n,
    double             timestamp);

/* Harvest the accumulated film and reset the internal buffer.
 * Returns a heap-allocated cg_handfilm_ref; caller MUST call cg_handfilm_destroy. */
cg_handfilm_ref cg_hands_recognizer_harvest(cg_hands_recognizer_ref);

/* Reset without returning the film. */
void cg_hands_recognizer_reset(cg_hands_recognizer_ref);


/* -------------------------------------------------------------------------
 * Hand tracker: gives each hand of a frame a slot, 0 or 1, that the hand
 * keeps while it is tracked.
 *
 * A hand is matched to the slot whose last position (the mean of its
 * landmarks' x and y) is nearest, so that the total distance is smallest.
 * When the possible matchings are within 0.03 of each other, the hands are
 * touching and the left/right labels decide, then MediaPipe's order. A slot
 * is free again when its hand has been unseen for 200 ms; a new hand gets the
 * lowest free slot. No timers: the same frames give the same slots.
 * ---------------------------------------------------------------------- */

#define CG_MAX_HANDS 2

typedef struct cg_hand_tracker_s* cg_hand_tracker_ref;

cg_hand_tracker_ref cg_hand_tracker_create(void);
void                cg_hand_tracker_destroy(cg_hand_tracker_ref);

/* shots: the present hands of one frame, in MediaPipe's order, all with the
 * frame's timestamp. Writes each hand's slot to slots_out (n entries), -1 for
 * a hand beyond CG_MAX_HANDS. A frame with no hands needs no call. */
void cg_hand_tracker_assign(cg_hand_tracker_ref,
                            const cg_handshot* shots,
                            int                n,
                            int*               slots_out);

/* Forget every hand, e.g. when the camera restarts. */
void cg_hand_tracker_reset(cg_hand_tracker_ref);


#ifdef __cplusplus
}
#endif

#endif /* CG_HANDS_RECOGNIZING_H */
