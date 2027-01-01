#pragma once
#include "MotionEnergy.hpp"
#include "MotionGate.hpp"
#include "HoldDetector.hpp"
#include "PrefixMatcher.hpp"
#include "CooldownQueue.hpp"
#include "GestureModel.hpp"
#include "HandTracker.hpp"
#include "CameraGestures/Types.h"
#include "CameraGestures/HandGestureRecognizing.h"
#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <memory>
#include <set>
#include <vector>
#include <string>

// Mirror of iOS HandGestureRecognizing/HandGestureRecognizing.swift.
//
// Threading model: this class is NOT thread-safe. The caller (Swift binding)
// must serialise all calls on a dedicated serial queue — exactly as the iOS
// V1 pod did with handshotQueue.

// --------------------------------------------------------------------------
// Configuration
// --------------------------------------------------------------------------

// Defaults are in cg_recognizer_default_config().
struct HoldsConfig {
    float  t_hold             = 0.0f;
    double k_hold_ms          = 0.0;
    double smooth_k_ms        = 0.0;
    double t_commit_ms        = 0.0;
    double t_min_buffer_ms    = 0.0;
    float  tau_pose_confidence = 0.0f;
    float  tau_phase3_confidence = 0.0f;
};

struct HandGestureRecognizingConfig {
    // Phase 1
    bool             gate_enabled       = false;
    MotionGateConfig motion_gate;
    double           gesture_buffer_ms = 0.0; // counted from the shot that opened the gate

    // Phase 2 (optional — when present, holds-mode is active)
    std::optional<HoldsConfig> holds;

    // Phase 3
    float confidence_threshold = 0.0f;

    // Review support: when true, rep_shot + normalized_coords are populated in
    // the holds-telemetry callback (training app only; production apps pay no cost).
    bool retain_landmarks_for_review = false;
};

HandGestureRecognizingConfig toCppConfig(const cg_recognizer_config& c);

// --------------------------------------------------------------------------
// Callbacks (all invoked synchronously, i.e. on the caller's thread)
// --------------------------------------------------------------------------

struct DetectedGestureInfo {
    cg_gesture_prediction prediction;
    cg_handfilm_ref       film;          // caller must NOT destroy; valid only during callback
    int                   candidate_set_size = -1; // -1 = unrestricted
    int                   slot = 0;      // the hand the gesture came from
};

using GestureCallback      = std::function<void(const DetectedGestureInfo&)>;
using GateUpdateCallback   = std::function<void(int slot, MotionGateState, int buffer_count)>;
using HoldsTelemetryCallback = std::function<void(int slot, int pose_id, float confidence,
                                                   const std::vector<int>& observed_seq,
                                                   const std::string& matched_gesture,
                                                   const cg_handshot* rep_shot,
                                                   const std::vector<float>& normalized_coords)>;
using FrameTelemetryCallback = std::function<void(const cg_frame_telemetry&)>;
using DecisionEventCallback  = std::function<void(const cg_decision_event&)>;

// Test seam: stands in for a TFLite pose model so Phase 2 can be driven
// deterministically. Never set in production code.
struct PoseOverrideForTesting {
    CgPoseManifest manifest;
    std::function<bool(const cg_handshot&, int* pose_id, float* confidence)> predict;
    // Optional: the gesture of a finished cycle, in place of the gesture model.
    std::function<std::string(int slot, cg_handfilm_ref film)> gesture;
};

// --------------------------------------------------------------------------
// Pending commit state (used for T_commit / T_min_buffer timers)
// --------------------------------------------------------------------------
struct PendingCommit {
    std::set<std::string> candidate_set;
    double                commit_deadline;   // absolute timestamp (epoch seconds)
    double                min_buffer_deadline; // 0 if already satisfied

    double dueAt() const { return std::max(commit_deadline, min_buffer_deadline); }
};

// --------------------------------------------------------------------------
// HandGestureRecognizing
// --------------------------------------------------------------------------

class HandGestureRecognizing {
public:
    // Callbacks — set before first processShot() call.
    GestureCallback         on_gesture;
    GateUpdateCallback      on_gate_update;
    HoldsTelemetryCallback  on_holds_telemetry;
    FrameTelemetryCallback  on_frame_telemetry;
    DecisionEventCallback   on_decision_event;

    // bypassPhase2Filter: always run Phase 3 unrestricted even in holds mode.
    bool bypass_phase2 = false;

    explicit HandGestureRecognizing(const HandGestureRecognizingConfig& cfg);
    ~HandGestureRecognizing();

    // Attach GestureModel (must outlive this object).
    void setGestureModel(GestureModel* model);

    // Enable / disable the Phase-1 gate at runtime.
    void setGateEnabled(bool enabled);

    // Main per-shot entry point. slot: the hand's slot from HandTracker, or -1
    // for an absent shot, which only moves the time forward. Every shot first
    // ends the cycle of any hand unseen for longer than kHandLostSec. A shot
    // that is not later than the hand's last one is ignored, because some
    // training films repeat a timestamp.
    // It also ends a cooldown that is over by the shot's time.
    // Fires on_gesture synchronously when a gesture is reported.
    void processShot(const cg_handshot& shot, int slot);

    // Tick every hand's T_commit / T_min_buffer timers. Must be called by the
    // platform layer at regular intervals (e.g. every ~10 ms on the serial
    // queue). Returns true if a commit was fired.
    bool tickTimers(double now);

    // Reset all gate / Phase-2 state of both hands. The cooldown continues.
    void resetGateState();

    // Forget the cooldown and drop the gesture that waits for its end.
    void resetCooldown();

    // Accumulated in-progress handfilm (used by the Swift binding to expose
    // harvestHandfilm / resetHandfilm equivalents).
    cg_handfilm_ref borrowCurrentFilm(); // caller does NOT own; ref valid until next processShot()

    const HandGestureRecognizingConfig& config() const { return config_; }

    // Replace the pose model with a fake (see PoseOverrideForTesting).
    void setPoseOverrideForTesting(PoseOverrideForTesting override_);

private:
    HandGestureRecognizingConfig config_;
    GestureModel*                model_      = nullptr;

    // Everything one hand's cycle needs. The model, the bypass flag and the
    // callbacks are shared.
    struct Hand {
        int                            slot = 0;
        MotionEnergy                   energy; // outlives a cycle: it restarts only with the hand
        std::unique_ptr<MotionGate>    gate;
        std::unique_ptr<HoldDetector>  hold_detector;
        std::unique_ptr<PrefixMatcher> prefix_matcher;

        std::vector<cg_handshot>     cycle_buffer;
        double                       gate_open_time    = 0.0;
        bool                         already_committed = false;
        // Non-null while T_commit / T_min_buffer is pending.
        std::optional<PendingCommit> pending_commit;

        // The last gesture recognised from this hand since it came into view,
        // and how often the gate has opened since. Both for the cooldown.
        std::string last_gesture;
        int         openings_since_gesture = 0;

        bool   seen           = false; // a shot arrived since the hand was last lost
        double last_shot_time = 0.0;
    };
    std::array<Hand, HandTracker::kSlots> hands_;

    // Current film handle (rebuilt each cycle from the gate buffer)
    cg_handfilm_ref current_film_ = nullptr;

    std::optional<PoseOverrideForTesting> pose_override_;

    // Telemetry for the shot being processed; reset at the start of processShot.
    struct FrameScratch {
        float  raw_energy       = 0.0f;
        bool   raw_energy_valid = false;
        float  smoothed_energy  = 0.0f;
        bool   smoothed_valid   = false;
        int    hold_run_frames  = 0;
        double hold_run_ms      = 0.0;
    };
    FrameScratch frame_;
    double       last_shot_time_ = 0.0;

    CooldownQueue cooldown_; // shared by both hands

    void createPrefixMatchers(const CgPoseManifest& manifest);
    void loseHand(Hand& hand, double now);
    void handleShotWithGate(Hand& hand, const cg_handshot& shot);
    void handleGateEvent(Hand& hand, MotionGate::Event event, double now);
    void handleCycleEnd(Hand& hand, std::vector<cg_handshot> buffer, double now);
    void handlePhase2Hold(Hand& hand, const cg_handshot& rep_shot, double start_t, double end_t);
    void scheduleCommitOrDefer(Hand& hand, std::set<std::string> candidate_set, double now);
    // `now` timestamps the events; the deadlines are those pending when it fired.
    void triggerPhase3Commit(Hand& hand, const std::set<std::string>& candidate_set,
                             cg_commit_gate gate, double now,
                             double commit_deadline = 0.0, double min_buffer_deadline = 0.0);
    void recognizeRestricted(int slot, cg_handfilm_ref film,
                             const std::set<std::string>& candidates,
                             double now, double gesture_time);
    void recognizeUnrestricted(int slot, cg_handfilm_ref film, double now, double gesture_time);
    // Reports the gesture, or holds or drops it inside a cooldown window.
    // now: the gesture's time.
    void submitGesture(int slot, cg_handfilm_ref film, const cg_gesture_prediction& pred,
                       int candidate_set_size, double now);
    void endCooldownIfOver(double now);
    void reportCooldownStarted(const cg_gesture_prediction& pred, int slot,
                               double detected_at, double now);
    void reportSuppressed(const CooldownQueue::Gesture& gesture, cg_suppress_reason reason,
                          const char* replaced_by, double now);
    void reportGateUpdate(const Hand& hand);
    cg_handfilm_ref makeFilm(const std::vector<cg_handshot>& shots);
    void resetHand(Hand& hand);

    // Pose model access, routed through the test override when one is set.
    bool                  poseAvailable() const;
    bool                  predictPose(const cg_handshot& shot, int* pose_id, float* confidence);
    const CgPoseManifest* poseManifest() const;

    // Gesture model access, with the same override. candidates is NULL for an
    // unrestricted prediction. Threshold 0, so a rejected prediction can report
    // its best candidate.
    bool gestureAvailable() const;
    bool predictGesture(int slot, cg_handfilm_ref film,
                        const std::vector<const char*>* candidates, cg_gesture_prediction* pred);

    // Telemetry emission; no-ops when the corresponding callback is unset.
    void reportFrameTelemetry(const cg_handshot& shot, int slot);
    void reportEvent(const cg_decision_event& ev);
    void reportCycleEnded(int slot, cg_cycle_end_reason reason, int buffer_count, double now);
};
