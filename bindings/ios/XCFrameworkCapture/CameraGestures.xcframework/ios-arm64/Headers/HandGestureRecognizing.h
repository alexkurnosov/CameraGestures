#ifndef CG_HAND_GESTURE_RECOGNIZING_H
#define CG_HAND_GESTURE_RECOGNIZING_H

#include "Types.h"
#include "GestureModel.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Opaque handle
 * ---------------------------------------------------------------------- */

typedef struct cg_recognizer_s* cg_recognizer_ref;

/* -------------------------------------------------------------------------
 * Configuration
 * ---------------------------------------------------------------------- */

/* Motion energy is the sum of the 21 landmark distances between a hand and the
 * same hand at least 60 ms earlier, divided by the time between them, with both
 * hands normalised to their size. Its unit is hand sizes per second, and
 * t_open, t_close and t_hold are in that unit. A shot has no energy when the
 * earlier frame is missing or more than 200 ms older.
 *
 * Every duration of a run counts from the frame before the run. */

/* What happens to a gesture recognised during the cooldown. */

/* The gesture that started the cooldown, made again. */
typedef enum cg_cooldown_repeat {
    CG_COOLDOWN_REPEAT_WAIT    = 0, /* reported when the cooldown ends */
    CG_COOLDOWN_REPEAT_DROP    = 1, /* never reported */
    CG_COOLDOWN_REPEAT_RESTART = 2  /* never reported, and the cooldown starts again, unless
                                       another gesture waits for its end */
} cg_cooldown_repeat;

/* Any other gesture. */
typedef enum cg_cooldown_different {
    CG_COOLDOWN_DIFFERENT_WAIT = 0, /* reported when the cooldown ends */
    CG_COOLDOWN_DIFFERENT_DROP = 1  /* never reported */
} cg_cooldown_different;

/* Phase-1 motion gate parameters. */
typedef struct cg_motion_gate_config {
    float  t_open;       /* energy threshold to open the gate */
    double k_open_ms;    /* gate opens after exceeding t_open for this many ms */
    float  t_close;      /* energy threshold to close the gate */
    double k_close_ms;   /* gate closes after falling below t_close for this many ms */
    double cooldown_ms;  /* length of the cooldown after a reported gesture;
                            0 = every recognised gesture is reported at once */
    cg_cooldown_repeat    cooldown_same_hand;  /* a repeat from the same hand */
    cg_cooldown_repeat    cooldown_other_hand; /* a repeat from the other hand */
    cg_cooldown_different cooldown_different;  /* a different gesture, from either hand */
} cg_motion_gate_config;

/* Phase-2 holds-mode parameters. */
typedef struct cg_holds_config {
    float  t_hold;                /* smoothed energy threshold for a hold run */
    double k_hold_ms;             /* minimum hold duration (ms) */
    double smooth_k_ms;           /* smoothing window for energy (ms) */
    double t_commit_ms;           /* T_commit timer duration (ms) */
    double t_min_buffer_ms;       /* minimum gate-open duration before commit (ms) */
    float  tau_pose_confidence;   /* min pose-classifier confidence */
    float  tau_phase3_confidence; /* Phase-3 masked-argmax threshold */
} cg_holds_config;

/* Full recognizer configuration. */
typedef struct cg_recognizer_config {
    int                  gate_enabled;       /* bool: 1 to enable Phase-1 gate */
    cg_motion_gate_config motion_gate;
    double               gesture_buffer_ms;   /* longest cycle, from the shot that opened the gate (ms) */
    int                  holds_enabled;       /* bool: 1 to enable Phase-2 holds mode */
    cg_holds_config      holds;
    float                confidence_threshold; /* Phase-3 threshold (unrestricted path) */
    int                  retain_landmarks_for_review; /* bool: 1 to populate hold landmarks
                                                         in holds-telemetry callback */
} cg_recognizer_config;

/* The library's default parameters, defined only here. */
cg_recognizer_config cg_recognizer_default_config(void);

/* -------------------------------------------------------------------------
 * Telemetry — what the library decided, as it decided it
 *
 * These report the recognizer's own values; they are never recomputed. A
 * frame's decision events are delivered before its telemetry row.
 * ---------------------------------------------------------------------- */

/* One row per cg_recognizer_process_shot call, emitted after the shot has been
 * fully processed (gate, Phase 2, any commit it triggered). Fixed-width fields:
 * the row is meant to be written to disk verbatim.
 *
 * The deadlines, buffer_count and gate_open are those of the shot's hand. An
 * absent shot (slot -1) belongs to no hand: gate_open is 1 if any hand's gate
 * is open, buffer_count is the largest open buffer, and the deadlines are 0. */
typedef struct cg_frame_telemetry {
    double  timestamp;            /* the shot's timestamp */
    double  commit_deadline;      /* pending T_commit deadline after this shot; 0 = none pending */
    double  min_buffer_deadline;  /* pending T_min_buffer deadline; 0 = none or already satisfied */
    float   raw_energy;           /* the energy MotionGate compared against t_open / t_close */
    float   smoothed_energy;      /* HoldDetector's smoothed energy, compared against t_hold */
    float   hold_run_ms;          /* duration of the current below-t_hold run; 0 = not in a run */
    int32_t hold_run_frames;      /* frames in that run; 0 = not in a run */
    int32_t track_index;          /* MediaPipe per-frame hand index; -1 = not known to the recognizer */
    int32_t buffer_count;         /* MotionGate buffer count after this shot */
    uint8_t handedness;           /* the shot's cg_handedness */
    uint8_t is_absent;
    uint8_t gate_enabled;         /* 0 = Phase 1 disabled; the shot was not processed */
    uint8_t gate_open;            /* gate state after this shot, including Phase-2 resets */
    uint8_t raw_energy_valid;     /* 0 = no frame of the hand to compare with, a shot not
                                     later than the hand's last one, an absent shot, or
                                     gate disabled */
    uint8_t smoothed_energy_valid;/* 1 only when HoldDetector ran on this shot: gate open,
                                     holds mode on, pose model loaded, raw energy valid. hold_run_* are
                                     meaningful only when this is 1. */
    int8_t  slot;                 /* the shot's hand slot; -1 = absent shot */
    uint8_t reserved;
} cg_frame_telemetry;

typedef enum cg_decision_event_kind {
    CG_EVENT_GATE_OPENED       = 0,
    CG_EVENT_CYCLE_ENDED       = 1, /* reason: cg_cycle_end_reason */
    CG_EVENT_CYCLE_SKIPPED     = 2, /* reason: cg_cycle_skip_reason — no Phase 3 ran */
    CG_EVENT_HOLD_COMPLETED    = 3, /* reason: cg_prefix_action */
    CG_EVENT_PHASE3_PREDICTION = 4, /* reason: 0 */
    CG_EVENT_COMMIT_FIRED      = 5, /* reason: cg_commit_gate */
    /* The cooldown, shared by both hands. */
    CG_EVENT_COOLDOWN_STARTED   = 6, /* a gesture was reported; reason: 0 */
    CG_EVENT_COOLDOWN_EXPIRED   = 7, /* slot and gesture_id: what opened the window; reason: 0 */
    CG_EVENT_GESTURE_SUPPRESSED = 8  /* a gesture is never reported; reason: cg_suppress_reason */
} cg_decision_event_kind;

typedef enum cg_cycle_end_reason {
    CG_CYCLE_END_HAND_LOST      = 0, /* gate: the hand was unseen for 200 ms */
    CG_CYCLE_END_LOW_ENERGY     = 1, /* gate: energy below t_close for k_close_ms */
    CG_CYCLE_END_BUFFER_CAP     = 2, /* gate: cycle reached gesture_buffer_ms */
    CG_CYCLE_END_PHASE2_DISCARD = 3, /* Phase 2 reset the gate: no prefix, idle reset or discard */
    CG_CYCLE_END_COMMITTED      = 4, /* a Phase-2 commit reset the gate */
    CG_CYCLE_END_EXTERNAL_RESET = 5  /* cg_recognizer_reset_gate / gate disabled while open */
} cg_cycle_end_reason;

typedef enum cg_cycle_skip_reason {
    CG_CYCLE_SKIP_ALREADY_COMMITTED = 0, /* Phase 2 already committed this cycle */
    CG_CYCLE_SKIP_EMPTY_BUFFER      = 1,
    CG_CYCLE_SKIP_NO_MODEL          = 2, /* no gesture model loaded */
    CG_CYCLE_SKIP_TOO_FEW_FRAMES    = 3  /* fewer frames than recognition needs */
} cg_cycle_skip_reason;

typedef enum cg_commit_gate {
    CG_COMMIT_IMMEDIATE    = 0, /* fired on the hold itself; no deadline was pending */
    CG_COMMIT_T_COMMIT     = 1, /* fired by the timer; T_commit was the later deadline */
    CG_COMMIT_T_MIN_BUFFER = 2  /* fired by the timer; T_min_buffer was the later deadline */
} cg_commit_gate;

typedef enum cg_prefix_action {
    CG_PREFIX_NOT_OBSERVED       = 0, /* pose rejected (low confidence / prediction failed) */
    CG_PREFIX_NO_PREFIX          = 1,
    CG_PREFIX_LIVE_PREFIX        = 2,
    CG_PREFIX_COMMIT_NOW         = 3,
    CG_PREFIX_START_COMMIT_TIMER = 4,
    CG_PREFIX_IDLE_RESET         = 5,
    CG_PREFIX_IDLE_DISCARD       = 6,
    CG_PREFIX_IDLE_COMMIT        = 7
} cg_prefix_action;

typedef enum cg_suppress_reason {
    CG_SUPPRESS_REPLACED       = 0, /* a later gesture in the same window took its place */
    CG_SUPPRESS_OTHER_HAND     = 1, /* the last reported gesture, from the other hand */
    CG_SUPPRESS_COOLDOWN_RESET = 2, /* it was waiting at cg_recognizer_reset_cooldown */
    CG_SUPPRESS_SAME_HAND      = 3, /* the last reported gesture, from the same hand */
    CG_SUPPRESS_DIFFERENT      = 4  /* a different gesture, with CG_COOLDOWN_DIFFERENT_DROP */
} cg_suppress_reason;

/* A discrete decision. Fields not listed for an event's kind are zero / NULL.
 * All pointers are valid only for the duration of the callback. */
typedef struct cg_decision_event {
    int    kind;          /* cg_decision_event_kind */
    int    reason;        /* per kind, see cg_decision_event_kind */
    int    slot;          /* the hand the event is about */
    double timestamp;     /* shot timestamp, or the tick's `now` for timer-fired events */
    int    buffer_count;  /* CYCLE_ENDED, CYCLE_SKIPPED, PHASE3_PREDICTION: frames in the cycle */

    /* HOLD_COMPLETED */
    int    pose_id;             /* -1 if the pose prediction failed */
    double hold_start_time;
    double rep_shot_time;       /* the representative (minimum-energy) frame classified */
    const int* observed_seq;    /* pose sequence after this hold */
    int    n_observed;

    /* HOLD_COMPLETED: pose confidence. PHASE3_PREDICTION: confidence of
     * top_gesture_id, emitted or not, 0 when the model had no candidate.
     * COOLDOWN_STARTED, GESTURE_SUPPRESSED: confidence of gesture_id. */
    float  confidence;
    /* HOLD_COMPLETED: confidence >= tau_pose_confidence.
     * PHASE3_PREDICTION: a gesture was emitted. */
    int    accepted;

    /* PHASE3_PREDICTION */
    int         restricted;     /* 1 = masked argmax over candidate_ids, 0 = unrestricted */
    const char* gesture_id;     /* emitted gesture, "" when none; also set by the cooldown events */
    const char* top_gesture_id; /* the model's best candidate, emitted or not, "" when none */

    /* PHASE3_PREDICTION (restricted) and COMMIT_FIRED */
    const char* const* candidate_ids;
    int                n_candidates;

    /* COMMIT_FIRED: the pending deadlines at the moment it fired */
    double commit_deadline;
    double min_buffer_deadline;

    /* COOLDOWN_STARTED, GESTURE_SUPPRESSED: when the gesture was recognised */
    double detected_at;
    double cooldown_sec;        /* COOLDOWN_STARTED: the length of the window */
    const char* replaced_by;    /* GESTURE_SUPPRESSED: the later gesture's id, "" when none */
} cg_decision_event;

/* Stable lowercase names for logs and files, e.g. "cycle_ended", "low_energy".
 * Never NULL; unknown values return "unknown". */
const char* cg_decision_event_kind_name(int kind);
const char* cg_decision_event_reason_name(int kind, int reason);

/* -------------------------------------------------------------------------
 * Lifecycle
 * ---------------------------------------------------------------------- */

/* Create a recognizer with the given config.
 * gesture_model: a fully loaded cg_gesture_model_ref (may be NULL for testing;
 *                recognizer will not emit gestures until a model is attached).
 * Returns NULL on allocation failure. */
cg_recognizer_ref cg_recognizer_create(const cg_recognizer_config* config,
                                        cg_gesture_model_ref gesture_model);

void cg_recognizer_destroy(cg_recognizer_ref recognizer);

/* -------------------------------------------------------------------------
 * Callbacks
 * ---------------------------------------------------------------------- */

/* Called when a gesture is reported.
 *
 * A reported gesture starts a cooldown window of cooldown_ms, shared by both
 * hands. cooldown_same_hand, cooldown_other_hand and cooldown_different say
 * what happens to a gesture recognised inside the window. Only one gesture
 * waits for the end of the window; a later one takes its place. It is reported
 * by the first shot at or after the end, with a hand or without.
 *
 * A hand that held its gesture still is often recognised again when it is
 * lowered, long after the window. In holds mode such a repeat of the last
 * reported gesture is dropped too, unless the rule is to wait. It is the
 * hand's first movement since the gesture, without leaving the view, and no
 * pose matched in it.
 *
 * context: opaque pointer forwarded to callback.
 * film:    transient cg_handfilm_ref — valid only for the duration of the call.
 *          Do NOT destroy it; do NOT retain it past the callback.
 * slot:    the hand the gesture came from. */
typedef void (*cg_gesture_callback)(void* context,
                                    const cg_gesture_prediction* prediction,
                                    cg_handfilm_ref              film,
                                    int                          candidate_set_size,
                                    int                          slot);

/* Called when a hand's Phase-1 gate state or buffer count may have changed. */
typedef void (*cg_gate_update_callback)(void* context, int slot, int gate_open, int buffer_count);

/* Called when Phase-2 detects a hold (holds mode only), on the hand in slot.
 * observed_seq / n_observed: current pose ID sequence.
 * rep_shot / normalized_coords: non-null only when retain_landmarks_for_review=1;
 *   both pointers are valid only for the duration of the call. */
typedef void (*cg_holds_telemetry_callback)(void* context,
                                             int    slot,
                                             int    pose_id,
                                             float  confidence,
                                             const int* observed_seq,
                                             int    n_observed,
                                             const char* matched_gesture,
                                             const cg_handshot* rep_shot,
                                             const float* normalized_coords,
                                             int    normalized_coords_len);

void cg_recognizer_set_gesture_callback(cg_recognizer_ref         recognizer,
                                         cg_gesture_callback       callback,
                                         void*                     context);

void cg_recognizer_set_gate_update_callback(cg_recognizer_ref       recognizer,
                                             cg_gate_update_callback callback,
                                             void*                   context);

void cg_recognizer_set_holds_telemetry_callback(cg_recognizer_ref           recognizer,
                                                 cg_holds_telemetry_callback callback,
                                                 void*                       context);

/* Called once per processed shot. row is valid only for the duration of the call. */
typedef void (*cg_frame_telemetry_callback)(void* context, const cg_frame_telemetry* row);

/* Called for each decision event. event is valid only for the duration of the call. */
typedef void (*cg_decision_event_callback)(void* context, const cg_decision_event* event);

void cg_recognizer_set_frame_telemetry_callback(cg_recognizer_ref           recognizer,
                                                 cg_frame_telemetry_callback callback,
                                                 void*                       context);

void cg_recognizer_set_decision_event_callback(cg_recognizer_ref          recognizer,
                                                cg_decision_event_callback callback,
                                                void*                      context);

/* -------------------------------------------------------------------------
 * Runtime control
 * ---------------------------------------------------------------------- */

/* Push one shot through the pipeline. Must be called from a single serial
 * queue/thread.
 *
 * Each hand has its own gate, holds, observed poses and commit timers.
 * slot: the hand's slot from cg_hand_tracker_assign, 0 or 1. Pass every hand
 * of a frame, one call each. A frame with no hand is one absent shot with
 * slot -1, which only moves the time forward.
 *
 * Every shot first ends the cycle of any hand unseen for more than 200 ms
 * (reason hand_lost), including the shot's own hand after a long gap. Only
 * shots do this, never timer ticks, so a replay of the same shots makes the
 * same decisions. A shot that is not later than its hand's last one is ignored,
 * apart from its telemetry row. */
void cg_recognizer_process_shot(cg_recognizer_ref    recognizer,
                                 const cg_handshot*   shot,
                                 int                  slot);

/* Tick every hand's T_commit / T_min_buffer timers.
 * now: current time (seconds since Unix epoch).
 * Must be called periodically (e.g. every 10 ms) from the same serial queue,
 * and up to a shot's time before that shot is processed. Ticks do not end the
 * cooldown: it follows the times of the shots, and a gesture recognised by a
 * timer counts from its deadline, so how often this is called changes nothing.
 * Returns 1 if a commit was triggered this tick. */
int cg_recognizer_tick_timers(cg_recognizer_ref recognizer, double now);

/* Reset all Phase-1 and Phase-2 state of both hands. The cooldown continues. */
void cg_recognizer_reset_gate(cg_recognizer_ref recognizer);

/* Forget the cooldown and drop the gesture that waits for its end. Call it when
 * the camera stops, because the timers stop with it and the gesture would
 * otherwise be reported at the next start. */
void cg_recognizer_reset_cooldown(cg_recognizer_ref recognizer);

/* Enable / disable Phase-1 gate at runtime. */
void cg_recognizer_set_gate_enabled(cg_recognizer_ref recognizer, int enabled);

/* Enable / disable Phase-2 bypass (forces Phase-3 to run unrestricted). */
void cg_recognizer_set_bypass_phase2(cg_recognizer_ref recognizer, int bypass);

/* Attach a (re)loaded gesture model. */
void cg_recognizer_set_gesture_model(cg_recognizer_ref    recognizer,
                                      cg_gesture_model_ref model);

/* The config in effect: the one passed to cg_recognizer_create, with
 * gate_enabled as last set by cg_recognizer_set_gate_enabled.
 * Returns 1 on success. */
int cg_recognizer_get_config(cg_recognizer_ref recognizer, cg_recognizer_config* out);

/* Returns 1 while Phase-2 bypass is on. */
int cg_recognizer_get_bypass_phase2(cg_recognizer_ref recognizer);

#ifdef __cplusplus
}
#endif

#endif /* CG_HAND_GESTURE_RECOGNIZING_H */
