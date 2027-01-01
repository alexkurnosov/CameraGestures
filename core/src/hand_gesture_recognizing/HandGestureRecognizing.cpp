#include "HandGestureRecognizing.hpp"
#include "CameraGestures/Types.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <utility>

namespace {

cg_prefix_action toCPrefixAction(PrefixMatcher::Action::Kind k) {
    using K = PrefixMatcher::Action::Kind;
    switch (k) {
    case K::no_prefix:          return CG_PREFIX_NO_PREFIX;
    case K::live_prefix:        return CG_PREFIX_LIVE_PREFIX;
    case K::commit_now:         return CG_PREFIX_COMMIT_NOW;
    case K::start_commit_timer: return CG_PREFIX_START_COMMIT_TIMER;
    case K::idle_reset:         return CG_PREFIX_IDLE_RESET;
    case K::idle_discard:       return CG_PREFIX_IDLE_DISCARD;
    case K::idle_commit:        return CG_PREFIX_IDLE_COMMIT;
    }
    return CG_PREFIX_NOT_OBSERVED;
}

cg_cycle_end_reason toCEndReason(MotionGate::Event::EndReason r) {
    using R = MotionGate::Event::EndReason;
    switch (r) {
    case R::hand_lost:    return CG_CYCLE_END_HAND_LOST;
    case R::low_energy:   return CG_CYCLE_END_LOW_ENERGY;
    case R::buffer_cap:   return CG_CYCLE_END_BUFFER_CAP;
    case R::none:         break;
    }
    return CG_CYCLE_END_LOW_ENERGY; // unreachable: cycle_ended always carries a reason
}

std::vector<const char*> cStrings(const std::set<std::string>& ids) {
    std::vector<const char*> out;
    out.reserve(ids.size());
    for (const auto& id : ids) out.push_back(id.c_str());
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

HandGestureRecognizing::HandGestureRecognizing(const HandGestureRecognizingConfig& cfg)
    : config_(cfg), cooldown_(cfg.motion_gate.cooldown_ms / 1000.0, cfg.motion_gate.cooldown_rules) {
    for (int i = 0; i < HandTracker::kSlots; ++i) {
        Hand& hand = hands_[i];
        hand.slot = i;
        hand.gate = std::make_unique<MotionGate>(cfg.motion_gate, cfg.gesture_buffer_ms);
        if (cfg.holds.has_value()) {
            const auto& h = *cfg.holds;
            hand.hold_detector = std::make_unique<HoldDetector>(
                HoldDetectorConfig{h.t_hold, h.k_hold_ms, h.smooth_k_ms});
            // PrefixMatcher is created once setGestureModel() is called and
            // model.poseManifest() is available.
        }
    }
}

HandGestureRecognizing::~HandGestureRecognizing() {
    if (current_film_) cg_handfilm_destroy(current_film_);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void HandGestureRecognizing::createPrefixMatchers(const CgPoseManifest& manifest) {
    for (auto& hand : hands_) hand.prefix_matcher = std::make_unique<PrefixMatcher>(manifest);
}

void HandGestureRecognizing::setGestureModel(GestureModel* model) {
    model_ = model;
    // If holds-mode is configured and the model has a pose manifest, create
    // the PrefixMatchers now.
    if (config_.holds.has_value() && model_ && model_->isPoseLoaded()) {
        const CgPoseManifest* manifest = model_->poseManifest();
        if (manifest) createPrefixMatchers(*manifest);
    }
}

void HandGestureRecognizing::setPoseOverrideForTesting(PoseOverrideForTesting override_) {
    pose_override_ = std::move(override_);
    if (config_.holds.has_value()) createPrefixMatchers(pose_override_->manifest);
}

void HandGestureRecognizing::setGateEnabled(bool enabled) {
    config_.gate_enabled = enabled;
    if (!enabled) resetGateState();
}

void HandGestureRecognizing::processShot(const cg_handshot& shot, int slot) {
    frame_          = FrameScratch{};
    last_shot_time_ = shot.timestamp;
    if (slot >= HandTracker::kSlots) slot = -1;
    endCooldownIfOver(shot.timestamp);

    if (config_.gate_enabled) {
        // A shot, not a timer tick, ends a lost hand's cycle, so a replay that
        // feeds the same shots makes the same decisions. This includes the
        // shot's own hand after a long gap.
        for (auto& hand : hands_) {
            if (hand.seen && handLost(hand.last_shot_time, shot.timestamp)) {
                loseHand(hand, shot.timestamp);
            }
        }
        if (slot >= 0 && !shot.is_absent) {
            Hand& hand = hands_[slot];
            if (!hand.seen || shot.timestamp > hand.last_shot_time) {
                hand.seen           = true;
                hand.last_shot_time = shot.timestamp;
                handleShotWithGate(hand, shot);
            }
        }
    } else {
        // Legacy per-film mode: no gate, recognition fires from handfilm stream.
        // (Training App v2 always uses gate-enabled; this path exists for parity.)
    }

    reportFrameTelemetry(shot, shot.is_absent ? -1 : slot);
}

bool HandGestureRecognizing::tickTimers(double now) {
    // The earlier deadline first, so the cooldown gets the gestures in order.
    static_assert(HandTracker::kSlots == 2);
    std::array<Hand*, 2> order{&hands_[0], &hands_[1]};
    const auto &first = hands_[0].pending_commit, &second = hands_[1].pending_commit;
    if (first && second && second->dueAt() < first->dueAt()) std::swap(order[0], order[1]);

    bool fired = false;
    for (Hand* next : order) {
        Hand& hand = *next;
        if (!hand.pending_commit) continue;
        if (hand.already_committed) { hand.pending_commit.reset(); continue; }

        auto& pc = *hand.pending_commit;

        // Wait for min-buffer first.
        if (pc.min_buffer_deadline > 0.0 && now < pc.min_buffer_deadline) continue;
        // Then wait for T_commit.
        if (now < pc.commit_deadline) continue;

        // Both deadlines satisfied — fire. The later of the two is the one that gated it.
        auto   candidate_set = pc.candidate_set;
        double commit_dl     = pc.commit_deadline;
        double min_buf_dl    = pc.min_buffer_deadline;
        hand.pending_commit.reset();
        cg_commit_gate gate = (min_buf_dl > commit_dl) ? CG_COMMIT_T_MIN_BUFFER : CG_COMMIT_T_COMMIT;
        triggerPhase3Commit(hand, candidate_set, gate, now, commit_dl, min_buf_dl);
        fired = true;
    }
    return fired;
}

void HandGestureRecognizing::resetGateState() {
    for (auto& hand : hands_) {
        if (hand.gate->state() == MotionGateState::open) {
            reportCycleEnded(hand.slot, CG_CYCLE_END_EXTERNAL_RESET,
                             static_cast<int>(hand.cycle_buffer.size()), last_shot_time_);
        }
        resetHand(hand);
        hand.seen = false;
        hand.last_gesture.clear();
        reportGateUpdate(hand);
    }
}

void HandGestureRecognizing::resetHand(Hand& hand) {
    hand.energy.reset();
    hand.gate->reset();
    if (hand.hold_detector)  hand.hold_detector->reset();
    if (hand.prefix_matcher) hand.prefix_matcher->reset();
    hand.cycle_buffer.clear();
    hand.already_committed = false;
    hand.pending_commit.reset();
}

cg_handfilm_ref HandGestureRecognizing::borrowCurrentFilm() {
    return current_film_;
}

// ---------------------------------------------------------------------------
// Private — gate logic
// ---------------------------------------------------------------------------

void HandGestureRecognizing::loseHand(Hand& hand, double now) {
    hand.seen = false;
    hand.energy.reset();
    const bool was_open = hand.gate->state() == MotionGateState::open;
    handleGateEvent(hand, hand.gate->loseHand(), now);
    hand.last_gesture.clear(); // after the cycle that ended with the hand
    if (was_open) reportGateUpdate(hand);
}

void HandGestureRecognizing::handleShotWithGate(Hand& hand, const cg_handshot& shot) {
    const MotionEnergy::Sample energy = hand.energy.process(shot);
    frame_.raw_energy       = energy.value;
    frame_.raw_energy_valid = energy.valid;

    auto event = hand.gate->process(shot, energy);

    if (event.kind == MotionGate::Event::Kind::still_open) {
        hand.cycle_buffer.push_back(shot);
        // Phase-2 hold detection.
        if (hand.hold_detector && poseAvailable()) {
            auto hold_event = hand.hold_detector->process(shot, energy);
            frame_.smoothed_valid  = hold_event.energy_valid;
            frame_.smoothed_energy = hold_event.smoothed_energy;
            frame_.hold_run_frames = hold_event.hold_run_frames;
            frame_.hold_run_ms     = hold_event.hold_run_ms;
            if (hold_event.hold_detected) {
                handlePhase2Hold(hand, hold_event.rep_shot,
                                 hold_event.start_time, hold_event.end_time);
            }
        }
    } else {
        handleGateEvent(hand, std::move(event), shot.timestamp);
    }

    reportGateUpdate(hand);
}

// Gate events other than still_open, whether a shot or a lost hand caused them.
void HandGestureRecognizing::handleGateEvent(Hand& hand, MotionGate::Event event, double now) {
    switch (event.kind) {
    case MotionGate::Event::Kind::still_closed:
    case MotionGate::Event::Kind::still_open:
        break;

    case MotionGate::Event::Kind::opened: {
        cg_decision_event ev{};
        ev.kind      = CG_EVENT_GATE_OPENED;
        ev.slot      = hand.slot;
        ev.timestamp = now;
        reportEvent(ev);
        ++hand.openings_since_gesture;
        hand.cycle_buffer.clear();
        hand.gate_open_time    = now;
        hand.already_committed = false;
        hand.pending_commit.reset();
        if (hand.hold_detector)  hand.hold_detector->reset();
        if (hand.prefix_matcher) hand.prefix_matcher->reset();
        break;
    }

    case MotionGate::Event::Kind::cycle_ended:
        reportCycleEnded(hand.slot, toCEndReason(event.end_reason),
                         static_cast<int>(event.cycle_buffer.size()), now);
        hand.pending_commit.reset();
        handleCycleEnd(hand, std::move(event.cycle_buffer), now);
        break;
    }
}

void HandGestureRecognizing::handleCycleEnd(Hand& hand, std::vector<cg_handshot> buffer,
                                            double now) {
    cg_decision_event skip{};
    skip.kind         = CG_EVENT_CYCLE_SKIPPED;
    skip.slot         = hand.slot;
    skip.timestamp    = now;
    skip.buffer_count = static_cast<int>(buffer.size());

    // Holds mode: if Phase 2 already committed this cycle, skip Phase 3.
    if (hand.already_committed) {
        hand.already_committed = false;
        hand.cycle_buffer.clear();
        if (hand.prefix_matcher) hand.prefix_matcher->reset();
        skip.reason = CG_CYCLE_SKIP_ALREADY_COMMITTED;
        reportEvent(skip);
        return;
    }

    if (buffer.empty() || !gestureAvailable()) {
        skip.reason = buffer.empty() ? CG_CYCLE_SKIP_EMPTY_BUFFER : CG_CYCLE_SKIP_NO_MODEL;
        reportEvent(skip);
        return;
    }

    // Require at least 5 real frames; brief false-positive cycles (1–2 frames)
    // produce feature vectors with all-zero velocity/std that map to garbage
    // gesture predictions even above the confidence threshold.
    static constexpr int kMinFramesForRecognition = 5;
    if (static_cast<int>(buffer.size()) < kMinFramesForRecognition) {
        skip.reason = CG_CYCLE_SKIP_TOO_FEW_FRAMES;
        reportEvent(skip);
        return;
    }

    cg_handfilm_ref film = makeFilm(buffer);

    if (config_.gate_enabled && config_.holds.has_value()) {
        // Gate-close commit path.
        std::optional<std::set<std::string>> candidate_set;
        if (hand.prefix_matcher) candidate_set = hand.prefix_matcher->gateCloseCommitSet();
        if (hand.prefix_matcher) hand.prefix_matcher->reset();
        hand.cycle_buffer.clear();

        if (candidate_set && !bypass_phase2) {
            recognizeRestricted(hand.slot, film, *candidate_set, now, now);
        } else {
            recognizeUnrestricted(hand.slot, film, now, now);
        }
    } else {
        recognizeUnrestricted(hand.slot, film, now, now);
    }

    cg_handfilm_destroy(film);
}

// ---------------------------------------------------------------------------
// Private — Phase-2 hold handler
// ---------------------------------------------------------------------------

void HandGestureRecognizing::handlePhase2Hold(
        Hand& hand, const cg_handshot& rep_shot, double start_t, double end_t) {
    if (!config_.holds.has_value()) return;
    const auto& holds_cfg = *config_.holds;

    if ((!model_ && !pose_override_) || !hand.prefix_matcher) return;
    PrefixMatcher& matcher = *hand.prefix_matcher;

    cg_decision_event hold_ev{};
    hold_ev.kind            = CG_EVENT_HOLD_COMPLETED;
    hold_ev.slot            = hand.slot;
    hold_ev.reason          = CG_PREFIX_NOT_OBSERVED;
    hold_ev.timestamp       = end_t;
    hold_ev.hold_start_time = start_t;
    hold_ev.rep_shot_time   = rep_shot.timestamp;
    auto reportHold = [&](int reason) {
        const auto& seq    = matcher.observedSequence();
        hold_ev.reason       = reason;
        hold_ev.observed_seq = seq.data();
        hold_ev.n_observed   = static_cast<int>(seq.size());
        reportEvent(hold_ev);
    };

    // Predict pose cluster.
    int   pose_id    = 0;
    float confidence = 0.0f;
    int ok = predictPose(rep_shot, &pose_id, &confidence);
    if (!ok) {
        hold_ev.pose_id = -1;
        reportHold(CG_PREFIX_NOT_OBSERVED);
        return;
    }
    hold_ev.pose_id    = pose_id;
    hold_ev.confidence = confidence;

    // Compute normalised pose vector for review if requested (shared by both
    // telemetry call-sites below; empty when flag is off).
    std::vector<float> norm_coords;
    if (config_.retain_landmarks_for_review) {
        norm_coords = MotionEnergy::normalize(rep_shot);
    }

    // Reject below τ_pose_confidence.
    if (confidence < holds_cfg.tau_pose_confidence) {
        // Report telemetry but don't advance the sequence.
        if (on_holds_telemetry) {
            on_holds_telemetry(hand.slot, pose_id, confidence,
                               matcher.observedSequence(), "",
                               &rep_shot, norm_coords);
        }
        reportHold(CG_PREFIX_NOT_OBSERVED);
        return;
    }

    CgClusterKind kind = poseManifest()
        ? poseManifest()->clusterKind(pose_id)
        : CgClusterKind::unconfirmed;

    auto action = matcher.observe(pose_id, kind);

    // Telemetry
    if (on_holds_telemetry) {
        std::string matched;
        if (auto cs = matcher.gateCloseCommitSet()) {
            if (!cs->empty()) matched = *cs->begin();
        }
        on_holds_telemetry(hand.slot, pose_id, confidence,
                           matcher.observedSequence(), matched,
                           &rep_shot, norm_coords);
    }

    hold_ev.accepted = 1;
    reportHold(toCPrefixAction(action.kind));

    double now = rep_shot.timestamp;

    switch (action.kind) {
    case PrefixMatcher::Action::Kind::no_prefix:
    case PrefixMatcher::Action::Kind::idle_discard:
        hand.pending_commit.reset();
        matcher.reset();
        reportCycleEnded(hand.slot, CG_CYCLE_END_PHASE2_DISCARD,
                         static_cast<int>(hand.cycle_buffer.size()), end_t);
        hand.cycle_buffer.clear();
        hand.gate->reset();
        break;

    case PrefixMatcher::Action::Kind::live_prefix:
        hand.pending_commit.reset();
        break;

    case PrefixMatcher::Action::Kind::commit_now:
        hand.pending_commit.reset();
        scheduleCommitOrDefer(hand, action.candidate_set, now);
        break;

    case PrefixMatcher::Action::Kind::start_commit_timer: {
        hand.pending_commit.reset();
        double commit_dl = now + holds_cfg.t_commit_ms / 1000.0;
        // min-buffer check
        double elapsed_ms = (now - hand.gate_open_time) * 1000.0;
        double min_buf_dl = 0.0;
        if (elapsed_ms < holds_cfg.t_min_buffer_ms) {
            min_buf_dl = hand.gate_open_time + holds_cfg.t_min_buffer_ms / 1000.0;
        }
        hand.pending_commit = PendingCommit{action.candidate_set, commit_dl, min_buf_dl};
        break;
    }

    case PrefixMatcher::Action::Kind::idle_reset:
        hand.pending_commit.reset();
        matcher.reset();
        reportCycleEnded(hand.slot, CG_CYCLE_END_PHASE2_DISCARD,
                         static_cast<int>(hand.cycle_buffer.size()), end_t);
        hand.cycle_buffer.clear();
        hand.gate->reset();
        break;

    case PrefixMatcher::Action::Kind::idle_commit:
        hand.pending_commit.reset();
        scheduleCommitOrDefer(hand, action.candidate_set, now);
        break;
    }
}

void HandGestureRecognizing::scheduleCommitOrDefer(
        Hand& hand, std::set<std::string> candidate_set, double now) {
    double elapsed_ms = (now - hand.gate_open_time) * 1000.0;
    double remaining  = 0.0;
    if (config_.holds.has_value()) {
        remaining = config_.holds->t_min_buffer_ms - elapsed_ms;
    }

    if (remaining <= 0.0) {
        // `now` is the representative frame's time; the event happens on this shot.
        triggerPhase3Commit(hand, candidate_set, CG_COMMIT_IMMEDIATE, last_shot_time_);
    } else {
        // Defer: set pending_commit with min_buffer_deadline only; T_commit deadline = 0.
        double min_buf_dl = hand.gate_open_time + (config_.holds->t_min_buffer_ms / 1000.0);
        hand.pending_commit = PendingCommit{candidate_set, now /* commit_dl = now = immediate once buffer satisfied */, min_buf_dl};
    }
}

void HandGestureRecognizing::triggerPhase3Commit(Hand& hand,
                                                 const std::set<std::string>& candidate_set,
                                                 cg_commit_gate gate, double now,
                                                 double commit_deadline,
                                                 double min_buffer_deadline) {
    if (hand.already_committed) return;
    hand.already_committed = true;

    if (on_decision_event) {
        auto ids = cStrings(candidate_set);
        cg_decision_event ev{};
        ev.kind                = CG_EVENT_COMMIT_FIRED;
        ev.slot                = hand.slot;
        ev.reason              = gate;
        ev.timestamp           = now;
        ev.candidate_ids       = ids.data();
        ev.n_candidates        = static_cast<int>(ids.size());
        ev.commit_deadline     = commit_deadline;
        ev.min_buffer_deadline = min_buffer_deadline;
        reportEvent(ev);
    }

    auto buffer = hand.cycle_buffer;
    if (hand.prefix_matcher) hand.prefix_matcher->reset();
    hand.cycle_buffer.clear();
    if (hand.gate->state() == MotionGateState::open) {
        reportCycleEnded(hand.slot, CG_CYCLE_END_COMMITTED, static_cast<int>(buffer.size()), now);
    }
    hand.gate->reset();

    if (buffer.empty() || !gestureAvailable()) {
        cg_decision_event skip{};
        skip.kind         = CG_EVENT_CYCLE_SKIPPED;
        skip.slot         = hand.slot;
        skip.reason       = buffer.empty() ? CG_CYCLE_SKIP_EMPTY_BUFFER : CG_CYCLE_SKIP_NO_MODEL;
        skip.timestamp    = now;
        skip.buffer_count = static_cast<int>(buffer.size());
        reportEvent(skip);
        return;
    }

    // A timer's gesture counts from its deadline, not from the tick that fired it.
    const double gesture_time =
        gate == CG_COMMIT_IMMEDIATE ? now : std::max(commit_deadline, min_buffer_deadline);
    cg_handfilm_ref film = makeFilm(buffer);
    if (bypass_phase2) {
        recognizeUnrestricted(hand.slot, film, now, gesture_time);
    } else {
        recognizeRestricted(hand.slot, film, candidate_set, now, gesture_time);
    }
    cg_handfilm_destroy(film);
}

// ---------------------------------------------------------------------------
// Private — recognition
// ---------------------------------------------------------------------------

void HandGestureRecognizing::recognizeRestricted(
        int slot, cg_handfilm_ref film, const std::set<std::string>& candidates,
        double now, double gesture_time) {
    float tau = config_.confidence_threshold;
    if (config_.holds.has_value()) tau = config_.holds->tau_phase3_confidence;

    std::vector<const char*> c_ids = cStrings(candidates);

    // The threshold is applied here. The inference still runs once.
    cg_gesture_prediction pred{};
    bool found = predictGesture(slot, film, &c_ids, &pred);
    bool ok = found && pred.confidence >= tau;

    cg_decision_event ev{};
    ev.kind           = CG_EVENT_PHASE3_PREDICTION;
    ev.slot           = slot;
    ev.timestamp      = now;
    ev.buffer_count   = static_cast<int>(cg_handfilm_shot_count(film));
    ev.restricted     = 1;
    ev.accepted       = ok ? 1 : 0;
    ev.gesture_id     = ok ? pred.gesture_id : "";
    ev.top_gesture_id = found ? pred.gesture_id : "";
    ev.confidence     = found ? pred.confidence : 0.0f;
    ev.candidate_ids  = c_ids.data();
    ev.n_candidates  = static_cast<int>(c_ids.size());
    reportEvent(ev);

    if (ok) submitGesture(slot, film, pred, static_cast<int>(candidates.size()), gesture_time);
}

void HandGestureRecognizing::recognizeUnrestricted(int slot, cg_handfilm_ref film,
                                                   double now, double gesture_time) {
    cg_gesture_prediction pred{};
    bool found = predictGesture(slot, film, nullptr, &pred);
    bool ok = found && pred.confidence >= config_.confidence_threshold;

    cg_decision_event ev{};
    ev.kind           = CG_EVENT_PHASE3_PREDICTION;
    ev.slot           = slot;
    ev.timestamp      = now;
    ev.buffer_count   = static_cast<int>(cg_handfilm_shot_count(film));
    ev.restricted     = 0;
    ev.accepted       = ok ? 1 : 0;
    ev.gesture_id     = ok ? pred.gesture_id : "";
    ev.top_gesture_id = found ? pred.gesture_id : "";
    ev.confidence     = found ? pred.confidence : 0.0f;
    reportEvent(ev);

    if (ok) submitGesture(slot, film, pred, -1, gesture_time);
}

// ---------------------------------------------------------------------------
// Private — cooldown
// ---------------------------------------------------------------------------

void HandGestureRecognizing::submitGesture(int slot, cg_handfilm_ref film,
                                           const cg_gesture_prediction& pred,
                                           int candidate_set_size, double now) {
    // A hand that holds its gesture still is not recognised again until it is
    // lowered. That movement matches no pose, but the gesture model has to
    // answer, and often gives the same gesture.
    Hand& hand = hands_[slot];
    const bool pose_matched = candidate_set_size >= 0;
    const bool lowered = !pose_matched && !bypass_phase2 && hand.prefix_matcher && poseAvailable()
                      && hand.openings_since_gesture == 1 && hand.last_gesture == pred.gesture_id;
    // A hand is lowered once; its next movement is a new gesture.
    hand.last_gesture           = lowered ? "" : pred.gesture_id;
    hand.openings_since_gesture = 0;

    if (cooldown_.cooldownSec() > 0.0) {
        endCooldownIfOver(now);

        CooldownQueue::Gesture gesture{pred, {}, candidate_set_size, slot, now, lowered};
        gesture.shots.resize(cg_handfilm_shot_count(film));
        for (size_t i = 0; i < gesture.shots.size(); ++i) {
            cg_handfilm_get_shot(film, i, &gesture.shots[i]);
        }
        std::optional<CooldownQueue::Gesture> replaced;
        const auto submission = cooldown_.submit(std::move(gesture), now, &replaced);
        if (replaced) reportSuppressed(*replaced, CG_SUPPRESS_REPLACED, pred.gesture_id, now);
        switch (submission) {
        case CooldownQueue::Submission::emit:
            reportCooldownStarted(pred, slot, now, now);
            break;
        case CooldownQueue::Submission::queued:
            return;
        case CooldownQueue::Submission::dropped_same_hand:
            reportSuppressed(gesture, CG_SUPPRESS_SAME_HAND, "", now);
            return;
        case CooldownQueue::Submission::dropped_other_hand:
            reportSuppressed(gesture, CG_SUPPRESS_OTHER_HAND, "", now);
            return;
        case CooldownQueue::Submission::dropped_different:
            reportSuppressed(gesture, CG_SUPPRESS_DIFFERENT, "", now);
            return;
        }
    }
    if (on_gesture) on_gesture({pred, film, candidate_set_size, slot});
}

void HandGestureRecognizing::endCooldownIfOver(double now) {
    // A held gesture starts the next window, which can be over as well after a
    // gap between shots.
    while (cooldown_.windowOver(now)) {
        const double      end    = cooldown_.windowEnd(); // expire() changes these
        const std::string opener = cooldown_.openerId();

        cg_decision_event ev{};
        ev.kind       = CG_EVENT_COOLDOWN_EXPIRED;
        ev.slot       = cooldown_.openerSlot();
        ev.timestamp  = end;
        ev.gesture_id = opener.c_str();

        auto held = cooldown_.expire();
        reportEvent(ev);
        if (!held) return;

        reportCooldownStarted(held->prediction, held->slot, held->detected_at, end);
        if (!on_gesture) continue;
        cg_handfilm_ref film = makeFilm(held->shots);
        on_gesture({held->prediction, film, held->candidate_set_size, held->slot});
        cg_handfilm_destroy(film);
    }
}

void HandGestureRecognizing::resetCooldown() {
    if (auto held = cooldown_.reset()) {
        reportSuppressed(*held, CG_SUPPRESS_COOLDOWN_RESET, "", last_shot_time_);
    }
}

void HandGestureRecognizing::reportCooldownStarted(const cg_gesture_prediction& pred, int slot,
                                                   double detected_at, double now) {
    cg_decision_event ev{};
    ev.kind         = CG_EVENT_COOLDOWN_STARTED;
    ev.slot         = slot;
    ev.timestamp    = now;
    ev.gesture_id   = pred.gesture_id;
    ev.confidence   = pred.confidence;
    ev.detected_at  = detected_at;
    ev.cooldown_sec = cooldown_.cooldownSec();
    reportEvent(ev);
}

void HandGestureRecognizing::reportSuppressed(const CooldownQueue::Gesture& gesture,
                                              cg_suppress_reason reason,
                                              const char* replaced_by, double now) {
    cg_decision_event ev{};
    ev.kind        = CG_EVENT_GESTURE_SUPPRESSED;
    ev.reason      = reason;
    ev.slot        = gesture.slot;
    ev.timestamp   = now;
    ev.gesture_id  = gesture.prediction.gesture_id;
    ev.confidence  = gesture.prediction.confidence;
    ev.detected_at = gesture.detected_at;
    ev.replaced_by = replaced_by;
    reportEvent(ev);
}

// ---------------------------------------------------------------------------
// Private — utilities
// ---------------------------------------------------------------------------

void HandGestureRecognizing::reportGateUpdate(const Hand& hand) {
    if (on_gate_update) {
        on_gate_update(hand.slot, hand.gate->state(), hand.gate->bufferCount());
    }
}

cg_handfilm_ref HandGestureRecognizing::makeFilm(const std::vector<cg_handshot>& shots) {
    double start = shots.empty() ? 0.0 : shots.front().timestamp;
    cg_handfilm_ref film = cg_handfilm_create(start);
    for (const auto& shot : shots) {
        cg_handfilm_add_shot(film, &shot);
    }
    return film;
}

bool HandGestureRecognizing::poseAvailable() const {
    if (pose_override_) return true;
    return model_ && model_->isPoseLoaded();
}

bool HandGestureRecognizing::predictPose(const cg_handshot& shot,
                                         int* pose_id, float* confidence) {
    if (pose_override_) return pose_override_->predict(shot, pose_id, confidence);
    return model_->predictPose(shot, pose_id, confidence) != 0;
}

bool HandGestureRecognizing::gestureAvailable() const {
    if (pose_override_ && pose_override_->gesture) return true;
    return model_ && model_->isLoaded();
}

bool HandGestureRecognizing::predictGesture(int slot, cg_handfilm_ref film,
                                            const std::vector<const char*>* candidates,
                                            cg_gesture_prediction* pred) {
    if (pose_override_ && pose_override_->gesture) {
        const std::string id = pose_override_->gesture(slot, film);
        std::snprintf(pred->gesture_id, sizeof pred->gesture_id, "%s", id.c_str());
        pred->confidence = 1.0f;
        return true;
    }
    if (!candidates) return model_->classify(film, 0.0f, pred) != 0;
    return model_->classifyRestricted(film, candidates->data(),
                                      static_cast<int>(candidates->size()), 0.0f, pred) != 0;
}

const CgPoseManifest* HandGestureRecognizing::poseManifest() const {
    if (pose_override_) return &pose_override_->manifest;
    return model_ ? model_->poseManifest() : nullptr;
}

// ---------------------------------------------------------------------------
// Private — telemetry
// ---------------------------------------------------------------------------

void HandGestureRecognizing::reportFrameTelemetry(const cg_handshot& shot, int slot) {
    if (!on_frame_telemetry) return;

    cg_frame_telemetry row{};
    row.timestamp    = shot.timestamp;
    row.slot         = static_cast<int8_t>(slot);
    if (slot >= 0) {
        const Hand& hand = hands_[slot];
        if (hand.pending_commit) {
            row.commit_deadline     = hand.pending_commit->commit_deadline;
            row.min_buffer_deadline = hand.pending_commit->min_buffer_deadline;
        }
        row.buffer_count = hand.gate->bufferCount();
        row.gate_open    = hand.gate->state() == MotionGateState::open ? 1 : 0;
    } else {
        // An absent shot belongs to no hand: report the open gate, if any.
        for (const auto& hand : hands_) {
            if (hand.gate->state() != MotionGateState::open) continue;
            row.gate_open    = 1;
            row.buffer_count = std::max(row.buffer_count, hand.gate->bufferCount());
        }
    }
    row.raw_energy            = frame_.raw_energy;
    row.raw_energy_valid      = frame_.raw_energy_valid ? 1 : 0;
    row.smoothed_energy_valid = frame_.smoothed_valid ? 1 : 0;
    if (frame_.smoothed_valid) {
        row.smoothed_energy = frame_.smoothed_energy;
        row.hold_run_frames = frame_.hold_run_frames;
        row.hold_run_ms     = static_cast<float>(frame_.hold_run_ms);
    }
    row.track_index  = -1;
    row.handedness   = static_cast<uint8_t>(shot.handedness);
    row.is_absent    = shot.is_absent ? 1 : 0;
    row.gate_enabled = config_.gate_enabled ? 1 : 0;
    on_frame_telemetry(row);
}

void HandGestureRecognizing::reportEvent(const cg_decision_event& ev) {
    if (on_decision_event) on_decision_event(ev);
}

void HandGestureRecognizing::reportCycleEnded(int slot, cg_cycle_end_reason reason,
                                              int buffer_count, double now) {
    if (!on_decision_event) return;
    cg_decision_event ev{};
    ev.kind         = CG_EVENT_CYCLE_ENDED;
    ev.slot         = slot;
    ev.reason       = reason;
    ev.timestamp    = now;
    ev.buffer_count = buffer_count;
    on_decision_event(ev);
}
