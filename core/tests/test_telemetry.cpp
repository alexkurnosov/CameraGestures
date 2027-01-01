/*
 * test_telemetry.cpp — session capture Stage 1: frame telemetry and decision events.
 *
 * Synthetic hand streams with a controlled motion energy drive the
 * recognizer through each decision. Phase 2 runs on PoseOverrideForTesting, so
 * no TFLite model is needed and the pose sequence is exact.
 */

#include <gtest/gtest.h>
#include "CameraGestures/HandGestureRecognizing.h"
#include "HandGestureRecognizing.hpp"
#include "MotionEnergy.hpp"
#include <cmath>
#include <set>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Synthetic hand stream
// ---------------------------------------------------------------------------

namespace {

constexpr double kDt = 0.04; // 25 fps; keeps k_open (105 ms) and k_hold (145 ms) off frame boundaries

// A straight "hand": landmark i at (0.5 + 0.01 i, 0.5 + 0.02 i). The wrist (0)
// and middle MCP (9) fix the normalisation, so shifting every other landmark
// by `dx` moves the normalised hand by a
// distance of exactly 19 * |dx| / scale.
cg_handshot poseShot(double t, float dx) {
    cg_handshot s{};
    s.timestamp  = t;
    s.handedness = CG_HAND_RIGHT;
    for (int i = 0; i < 21; ++i) {
        s.landmarks[i].x = 0.5f + 0.01f * i + ((i == 0 || i == 9) ? 0.0f : dx);
        s.landmarks[i].y = 0.5f + 0.02f * i;
        s.landmarks[i].z = 0.0f;
    }
    return s;
}

cg_handshot absentShot(double t) {
    cg_handshot s{};
    s.timestamp  = t;
    s.handedness = CG_HAND_RIGHT;
    s.is_absent  = 1;
    return s;
}

// Landmark shift that moves the normalised hand by the given distance.
float shiftForDistance(float distance) {
    const float scale = std::sqrt(0.09f * 0.09f + 0.18f * 0.18f);
    return distance * scale / 19.0f;
}

// Builds a stream frame by frame; moving on in one direction at a constant
// speed holds the energy (per second) constant.
struct Stream {
    std::vector<cg_handshot> shots;
    double t    = 1000.0;
    float  dx   = 0.0f; // the last pose's shift

    Stream& move(int frames, float energy) {
        for (int i = 0; i < frames; ++i) {
            dx += shiftForDistance(energy * static_cast<float>(kDt));
            shots.push_back(poseShot(t, dx));
            t += kDt;
        }
        return *this;
    }
    Stream& still(int frames) { // repeats the last pose
        for (int i = 0; i < frames; ++i) {
            shots.push_back(poseShot(t, dx));
            t += kDt;
        }
        return *this;
    }
    Stream& absent(int frames = 1) {
        for (int i = 0; i < frames; ++i) { shots.push_back(absentShot(t)); t += kDt; }
        return *this;
    }
};

// Records everything the recognizer reports.
struct Recorder {
    std::vector<cg_frame_telemetry> rows;
    struct Event { int kind; int reason; double t; double commit_dl; double min_buf_dl; int slot; };
    std::vector<Event> events;

    void attach(HandGestureRecognizing& r) {
        r.on_frame_telemetry = [this](const cg_frame_telemetry& row) { rows.push_back(row); };
        r.on_decision_event  = [this](const cg_decision_event& e) {
            events.push_back({e.kind, e.reason, e.timestamp,
                              e.commit_deadline, e.min_buffer_deadline, e.slot});
        };
    }
    std::vector<Event> ofKind(int kind) const {
        std::vector<Event> out;
        for (const auto& e : events) if (e.kind == kind) out.push_back(e);
        return out;
    }
};

// Feed shots and tick timers at each shot time, as the replay rig does.
void run(HandGestureRecognizing& r, const std::vector<cg_handshot>& shots) {
    for (const auto& s : shots) {
        r.processShot(s, s.is_absent ? -1 : 0);
        r.tickTimers(s.timestamp);
    }
}

HandGestureRecognizingConfig gateConfig() {
    cg_recognizer_config cfg = cg_recognizer_default_config();
    cfg.gate_enabled = 1;
    return toCppConfig(cfg);
}

HandGestureRecognizingConfig holdsConfig() {
    cg_recognizer_config cfg = cg_recognizer_default_config();
    cfg.gate_enabled  = 1;
    cfg.holds_enabled = 1;
    return toCppConfig(cfg);
}

// Two regular poses. Pose 1 completes gesture "a" with nothing longer, so a
// hold on it commits at once. Pose 2 completes "b" but also starts "c", so a
// hold on it starts the T_commit timer.
PoseOverrideForTesting fakePoseModel(int pose_id, float confidence = 0.95f) {
    PoseOverrideForTesting o;
    o.manifest.version = 2;
    o.manifest.pose_clusters["1"] = CgPoseCluster{"p1", CgClusterKind::regular};
    o.manifest.pose_clusters["2"] = CgPoseCluster{"p2", CgClusterKind::regular};
    o.manifest.gesture_templates["a"] = {{1}};
    o.manifest.gesture_templates["b"] = {{2}};
    o.manifest.gesture_templates["c"] = {{2, 1}};
    o.predict = [pose_id, confidence](const cg_handshot&, int* id, float* conf) {
        *id   = pose_id;
        *conf = confidence;
        return true;
    };
    return o;
}

} // namespace

// ---------------------------------------------------------------------------
// One row per processed shot (through the public C API)
// ---------------------------------------------------------------------------

TEST(FrameTelemetry, OneRowPerShotThroughCApi) {
    cg_recognizer_config cfg = cg_recognizer_default_config();
    cfg.gate_enabled = 1;
    cg_recognizer_ref rec = cg_recognizer_create(&cfg, nullptr);
    ASSERT_NE(rec, nullptr);

    std::vector<cg_frame_telemetry> rows;
    cg_recognizer_set_frame_telemetry_callback(rec,
        [](void* ctx, const cg_frame_telemetry* row) {
            static_cast<std::vector<cg_frame_telemetry>*>(ctx)->push_back(*row);
        }, &rows);

    Stream s;
    s.move(40, 60.0f).still(20).absent(5).move(35, 30.0f); // 100 shots, gate opens and closes
    ASSERT_EQ(s.shots.size(), 100u);
    for (const auto& shot : s.shots) {
        cg_recognizer_process_shot(rec, &shot, shot.is_absent ? -1 : 0);
        cg_recognizer_tick_timers(rec, shot.timestamp);
    }

    ASSERT_EQ(rows.size(), 100u);
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(rows[i].timestamp, s.shots[i].timestamp);
        EXPECT_EQ(rows[i].track_index, -1);
        if (i > 0) EXPECT_GT(rows[i].timestamp, rows[i - 1].timestamp);
    }

    // Unsetting the callback stops the rows.
    cg_recognizer_set_frame_telemetry_callback(rec, nullptr, nullptr);
    cg_recognizer_process_shot(rec, &s.shots.back(), 0);
    EXPECT_EQ(rows.size(), 100u);

    cg_recognizer_destroy(rec);
}

// ---------------------------------------------------------------------------
// Raw energy is the value the gate used
// ---------------------------------------------------------------------------

TEST(FrameTelemetry, RawEnergyIsDistanceOverTime) {
    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);

    cg_handshot a = poseShot(10.0, 0.0f);
    cg_handshot b = poseShot(10.08, 0.013f);
    b.landmarks[4].y += 0.02f; // not just a uniform shift
    r.processShot(a, 0);
    r.processShot(b, 0);

    ASSERT_EQ(rec.rows.size(), 2u);
    EXPECT_EQ(rec.rows[0].raw_energy_valid, 0); // no earlier frame to compare with
    EXPECT_EQ(rec.rows[0].raw_energy, 0.0f);
    EXPECT_EQ(rec.rows[1].raw_energy_valid, 1);
    const float distance = MotionEnergy::distance(MotionEnergy::normalize(b), MotionEnergy::normalize(a));
    EXPECT_GT(distance, 0.0f);
    EXPECT_FLOAT_EQ(rec.rows[1].raw_energy, static_cast<float>(distance / (10.08 - 10.0)));
}

// ---------------------------------------------------------------------------
// Smoothed energy validity
// ---------------------------------------------------------------------------

TEST(FrameTelemetry, SmoothedEnergyAbsentWhileGateClosed) {
    HandGestureRecognizing r(holdsConfig());
    r.setPoseOverrideForTesting(fakePoseModel(1));
    Recorder rec;
    rec.attach(r);

    Stream s;
    s.move(60, 9.0f).still(20); // below t_open: the gate never opens
    run(r, s.shots);

    ASSERT_EQ(rec.rows.size(), s.shots.size());
    for (const auto& row : rec.rows) {
        EXPECT_EQ(row.gate_open, 0);
        EXPECT_EQ(row.smoothed_energy_valid, 0);
        EXPECT_EQ(row.hold_run_frames, 0);
    }
    EXPECT_TRUE(rec.ofKind(CG_EVENT_GATE_OPENED).empty());
}

TEST(FrameTelemetry, SmoothedEnergyAbsentWithoutPoseModel) {
    HandGestureRecognizing r(holdsConfig()); // holds mode, but no pose model
    Recorder rec;
    rec.attach(r);

    Stream s;
    s.move(20, 60.0f);
    run(r, s.shots);

    int open_rows = 0;
    for (const auto& row : rec.rows) {
        if (row.gate_open) ++open_rows;
        EXPECT_EQ(row.smoothed_energy_valid, 0);
    }
    EXPECT_GT(open_rows, 10);
}

TEST(FrameTelemetry, SmoothedEnergyPresentWhileGateOpenWithPoseModel) {
    // Positive control for the two tests above: a pose model is present. Its
    // confidence stays under tau_pose_confidence, so holds never commit and
    // the gate is not reset mid-stream.
    HandGestureRecognizing r(holdsConfig());
    r.setPoseOverrideForTesting(fakePoseModel(1, 0.1f));
    Recorder rec;
    rec.attach(r);

    Stream s;
    s.move(12, 60.0f);
    run(r, s.shots);

    int valid = 0;
    for (const auto& row : rec.rows) {
        if (row.smoothed_energy_valid) {
            ++valid;
            EXPECT_EQ(row.gate_open, 1);
        }
    }
    EXPECT_GT(valid, 5);
}

// ---------------------------------------------------------------------------
// Cycle-end reasons
// ---------------------------------------------------------------------------

namespace {

std::vector<Recorder::Event> cycleEnds(HandGestureRecognizingConfig cfg,
                                       const std::vector<cg_handshot>& shots) {
    HandGestureRecognizing r(cfg);
    Recorder rec;
    rec.attach(r);
    run(r, shots);
    return rec.ofKind(CG_EVENT_CYCLE_ENDED);
}

} // namespace

TEST(DecisionEvents, CycleEndReasonsAreDistinct) {
    Stream absent_end;
    absent_end.move(10, 60.0f).absent(7); // past the 200 ms lost-hand limit
    auto a = cycleEnds(gateConfig(), absent_end.shots);

    Stream low_energy_end;
    low_energy_end.move(10, 60.0f).still(10);
    auto b = cycleEnds(gateConfig(), low_energy_end.shots);

    auto capped = gateConfig();
    capped.gesture_buffer_ms = 200.0;
    Stream cap_end;
    cap_end.move(12, 60.0f);
    auto c = cycleEnds(capped, cap_end.shots);

    ASSERT_EQ(a.size(), 1u);
    ASSERT_GE(b.size(), 1u);
    ASSERT_GE(c.size(), 1u);
    EXPECT_EQ(a[0].reason, CG_CYCLE_END_HAND_LOST);
    EXPECT_EQ(b[0].reason, CG_CYCLE_END_LOW_ENERGY);
    EXPECT_EQ(c[0].reason, CG_CYCLE_END_BUFFER_CAP);

    // With no gesture model the cycle is skipped, and says why.
    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    run(r, absent_end.shots);
    auto skipped = rec.ofKind(CG_EVENT_CYCLE_SKIPPED);
    ASSERT_EQ(skipped.size(), 1u);
    EXPECT_EQ(skipped[0].reason, CG_CYCLE_SKIP_NO_MODEL);
}

// ---------------------------------------------------------------------------
// Commit deadline attribution
// ---------------------------------------------------------------------------

namespace {

// Moderate motion: opens the gate (> t_open), keeps it open (> t_close), and
// smooths below t_hold, so a hold completes 160 ms after the gate opens,
// inside T_min_buffer (200 ms).
std::vector<Recorder::Event> commitsFor(int pose_id, Recorder& rec) {
    HandGestureRecognizing r(holdsConfig());
    r.setPoseOverrideForTesting(fakePoseModel(pose_id));
    rec.attach(r);
    Stream s;
    s.move(25, 30.0f);
    run(r, s.shots);
    return rec.ofKind(CG_EVENT_COMMIT_FIRED);
}

} // namespace

TEST(DecisionEvents, CommitReportsTheGatingDeadline) {
    // Pose 1 → commit_now, deferred only by T_min_buffer.
    Recorder rec_min;
    auto by_min_buffer = commitsFor(1, rec_min);
    // Pose 2 → start_commit_timer; T_commit ends after T_min_buffer.
    Recorder rec_commit;
    auto by_t_commit = commitsFor(2, rec_commit);

    ASSERT_FALSE(by_min_buffer.empty());
    ASSERT_FALSE(by_t_commit.empty());

    const auto& m = by_min_buffer[0];
    EXPECT_EQ(m.reason, CG_COMMIT_T_MIN_BUFFER);
    EXPECT_GT(m.min_buf_dl, m.commit_dl);
    EXPECT_GE(m.t, m.min_buf_dl);

    const auto& c = by_t_commit[0];
    EXPECT_EQ(c.reason, CG_COMMIT_T_COMMIT);
    EXPECT_GE(c.commit_dl, c.min_buf_dl);
    EXPECT_GE(c.t, c.commit_dl);

    EXPECT_NE(m.reason, c.reason);

    // The hold that led there was reported with the prefix action taken.
    auto holds_min = rec_min.ofKind(CG_EVENT_HOLD_COMPLETED);
    auto holds_commit = rec_commit.ofKind(CG_EVENT_HOLD_COMPLETED);
    ASSERT_FALSE(holds_min.empty());
    ASSERT_FALSE(holds_commit.empty());
    EXPECT_EQ(holds_min[0].reason, CG_PREFIX_COMMIT_NOW);
    EXPECT_EQ(holds_commit[0].reason, CG_PREFIX_START_COMMIT_TIMER);

    // Pending deadlines show up in the frame rows while the commit waits.
    bool saw_pending = false;
    for (const auto& row : rec_commit.rows) {
        if (row.commit_deadline > 0.0 && row.timestamp < c.t) saw_pending = true;
    }
    EXPECT_TRUE(saw_pending);

    // The commit resets the gate, and that cycle end is reported as a commit.
    auto ends = rec_min.ofKind(CG_EVENT_CYCLE_ENDED);
    ASSERT_FALSE(ends.empty());
    EXPECT_EQ(ends[0].reason, CG_CYCLE_END_COMMITTED);
}

// ---------------------------------------------------------------------------
// Event names
// ---------------------------------------------------------------------------

TEST(DecisionEvents, NamesAreStable) {
    EXPECT_STREQ(cg_decision_event_kind_name(CG_EVENT_CYCLE_ENDED), "cycle_ended");
    EXPECT_STREQ(cg_decision_event_reason_name(CG_EVENT_CYCLE_ENDED, CG_CYCLE_END_BUFFER_CAP),
                 "buffer_cap");
    EXPECT_STREQ(cg_decision_event_reason_name(CG_EVENT_COMMIT_FIRED, CG_COMMIT_T_MIN_BUFFER),
                 "t_min_buffer");
    EXPECT_STREQ(cg_decision_event_kind_name(99), "unknown");
    EXPECT_STREQ(cg_decision_event_reason_name(CG_EVENT_CYCLE_SKIPPED, 99), "unknown");
}

// ---------------------------------------------------------------------------
// Two hands: one cycle per hand (motion energy Stage 2)
// ---------------------------------------------------------------------------

namespace {

// Interleaves two hands' streams frame by frame, hand a in slot 0 and hand b
// in slot 1, and feeds them as the binding does: every hand of a frame, then a
// timer tick at the frame time.
void runTwoHands(HandGestureRecognizing& r, const Stream& a, const Stream& b) {
    ASSERT_EQ(a.shots.size(), b.shots.size());
    for (size_t i = 0; i < a.shots.size(); ++i) {
        r.processShot(a.shots[i], 0);
        r.processShot(b.shots[i], 1);
        r.tickTimers(a.shots[i].timestamp);
    }
}

// The same still hand with a different shape: a change between it and a
// Stream's hand within a frame or two is far above t_open.
Stream otherStillHand(int frames) {
    Stream s;
    s.dx = shiftForDistance(5.0f);
    s.still(frames);
    return s;
}

} // namespace

TEST(TwoHands, StillHandsKeepBothGatesClosed) {
    Stream a;
    a.still(60);
    const Stream b = otherStillHand(60);

    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    runTwoHands(r, a, b);
    EXPECT_TRUE(rec.ofKind(CG_EVENT_GATE_OPENED).empty());
    for (const auto& row : rec.rows) EXPECT_EQ(row.gate_open, 0);

    // Control: the same frames as one hand, as before Stage 2, look like motion.
    HandGestureRecognizing one(gateConfig());
    Recorder rec_one;
    rec_one.attach(one);
    // (Two frames of each, because energy looks two frames back at 25 fps.)
    for (size_t i = 0; i < a.shots.size(); ++i) {
        one.processShot(i % 4 < 2 ? a.shots[i] : b.shots[i], 0);
    }
    EXPECT_FALSE(rec_one.ofKind(CG_EVENT_GATE_OPENED).empty());
}

TEST(TwoHands, RowsAndEventsCarryTheSlot) {
    Stream a;
    a.still(30);
    Stream b;
    b.move(30, 60.0f);

    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    runTwoHands(r, a, b);

    auto opened = rec.ofKind(CG_EVENT_GATE_OPENED);
    ASSERT_EQ(opened.size(), 1u);
    EXPECT_EQ(opened[0].slot, 1);
    ASSERT_EQ(rec.rows.size(), 60u);
    for (size_t i = 0; i < rec.rows.size(); ++i) {
        EXPECT_EQ(rec.rows[i].slot, static_cast<int>(i % 2));
        if (i % 2 == 0) EXPECT_EQ(rec.rows[i].gate_open, 0) << "row " << i; // the still hand
    }
}

TEST(TwoHands, GapOf150msContinuesTheCycle) {
    Stream s;
    s.move(10, 60.0f);
    s.t += 0.11; // the next shot comes 150 ms after the last one
    s.move(10, 60.0f);

    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    run(r, s.shots);
    EXPECT_EQ(rec.ofKind(CG_EVENT_GATE_OPENED).size(), 1u);
    EXPECT_TRUE(rec.ofKind(CG_EVENT_CYCLE_ENDED).empty());
    EXPECT_EQ(rec.rows.back().gate_open, 1);
}

TEST(TwoHands, GapOf250msEndsTheCycle) {
    Stream s;
    s.move(10, 60.0f);
    s.t += 0.21; // the next shot comes 250 ms after the last one
    const double resume = s.t;
    s.move(10, 60.0f);

    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    run(r, s.shots);
    auto ends = rec.ofKind(CG_EVENT_CYCLE_ENDED);
    ASSERT_EQ(ends.size(), 1u);
    EXPECT_EQ(ends[0].reason, CG_CYCLE_END_HAND_LOST);
    EXPECT_EQ(ends[0].t, resume); // the hand's own shot ends it
    EXPECT_EQ(ends[0].slot, 0);
    // The hand starts a new cycle with no energy against the shot before the gap.
    EXPECT_EQ(rec.ofKind(CG_EVENT_GATE_OPENED).size(), 2u);
}

TEST(TwoHands, AbsentShotsAloneDoNotEndTheCycle) {
    Stream s;
    s.move(10, 60.0f).absent(4).move(10, 60.0f); // 200 ms between the hand's shots

    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    run(r, s.shots);
    EXPECT_TRUE(rec.ofKind(CG_EVENT_CYCLE_ENDED).empty());
}

TEST(TwoHands, OtherHandsShotEndsALostHandsCycle) {
    Stream a;
    a.move(10, 60.0f);
    Stream b = otherStillHand(20);

    HandGestureRecognizing r(gateConfig());
    Recorder rec;
    rec.attach(r);
    for (size_t i = 0; i < b.shots.size(); ++i) {
        if (i < a.shots.size()) r.processShot(a.shots[i], 0);
        r.processShot(b.shots[i], 1);
    }
    auto ends = rec.ofKind(CG_EVENT_CYCLE_ENDED);
    ASSERT_EQ(ends.size(), 1u);
    EXPECT_EQ(ends[0].reason, CG_CYCLE_END_HAND_LOST);
    EXPECT_EQ(ends[0].slot, 0);
    const double last_a = a.shots.back().timestamp;
    EXPECT_GT(ends[0].t - last_a, 0.2);
    EXPECT_LE(ends[0].t - last_a, 0.2 + kDt + 1e-9);
}

TEST(TwoHands, TimerCommitReportsItsHand) {
    Stream a;
    a.still(25);
    Stream b;
    b.move(25, 30.0f); // as in CommitReportsTheGatingDeadline: a hold on pose 2 starts T_commit

    HandGestureRecognizing r(holdsConfig());
    r.setPoseOverrideForTesting(fakePoseModel(2));
    Recorder rec;
    rec.attach(r);
    runTwoHands(r, a, b);

    auto holds = rec.ofKind(CG_EVENT_HOLD_COMPLETED);
    ASSERT_FALSE(holds.empty());
    EXPECT_EQ(holds[0].reason, CG_PREFIX_START_COMMIT_TIMER);
    EXPECT_EQ(holds[0].slot, 1);
    auto commits = rec.ofKind(CG_EVENT_COMMIT_FIRED);
    ASSERT_FALSE(commits.empty()); // the hand keeps moving, so the gate opens again
    EXPECT_EQ(commits[0].reason, CG_COMMIT_T_COMMIT);
    EXPECT_EQ(commits[0].slot, 1);
    for (const auto& e : rec.events) EXPECT_EQ(e.slot, 1) << "event kind " << e.kind;
}

// ---------------------------------------------------------------------------
// The cooldown does not depend on the timer ticks
// ---------------------------------------------------------------------------

namespace {

struct CooldownRun {
    std::vector<std::string> events;  // every cooldown event with its exact time
    std::vector<std::string> reports; // what the app gets
};

// Two hands that keep making gestures by T_min_buffer (pose 1) or T_commit
// (pose 2). tick_sec: the timer interval; 0 = only just before each shot.
CooldownRun cooldownRun(const CooldownQueue::Rules& rules, int pose_id, double tick_sec) {
    HandGestureRecognizingConfig cfg = holdsConfig();
    cfg.motion_gate.cooldown_rules = rules;
    HandGestureRecognizing r(cfg);
    PoseOverrideForTesting o = fakePoseModel(pose_id);
    // The film decides the gesture, so equal films give equal gestures.
    o.gesture = [](int slot, cg_handfilm_ref film) {
        cg_handshot last{};
        cg_handfilm_get_shot(film, cg_handfilm_shot_count(film) - 1, &last);
        const int frame = static_cast<int>(std::lround(last.timestamp / kDt));
        return std::string((frame / 20 + slot * (frame / 50)) % 2 ? "x" : "y");
    };
    r.setPoseOverrideForTesting(o);

    CooldownRun out;
    r.on_decision_event = [&](const cg_decision_event& e) {
        if (e.kind != CG_EVENT_COOLDOWN_STARTED && e.kind != CG_EVENT_COOLDOWN_EXPIRED
                && e.kind != CG_EVENT_GESTURE_SUPPRESSED) return;
        out.events.push_back(std::string(cg_decision_event_kind_name(e.kind)) + " "
            + cg_decision_event_reason_name(e.kind, e.reason) + " " + e.gesture_id + " "
            + std::to_string(e.slot) + " " + std::to_string(e.timestamp) + " "
            + std::to_string(e.detected_at));
    };
    r.on_gesture = [&](const auto& g) {
        out.reports.push_back(std::string(g.prediction.gesture_id) + std::to_string(g.slot));
    };

    Stream a, b;
    a.move(300, 30.0f);
    b.still(7).move(293, 30.0f);
    double tick = a.shots[0].timestamp;
    for (size_t i = 0; i < a.shots.size(); ++i) {
        const double t = a.shots[i].timestamp;
        if (tick_sec > 0) {
            for (; tick < t; tick += tick_sec) r.tickTimers(tick);
        }
        r.tickTimers(std::nextafter(t, 0.0));
        r.processShot(a.shots[i], 0);
        r.processShot(b.shots[i], 1);
    }
    return out;
}

} // namespace

TEST(CooldownTicks, TheSameEventsWithATickEvery10msOrOnlyAtEachShot) {
    for (int pose_id : {1, 2}) {
        for (int rule = 0; rule < 18; ++rule) {
            const CooldownQueue::Rules rules{static_cast<cg_cooldown_repeat>(rule % 3),
                                             static_cast<cg_cooldown_repeat>(rule / 3 % 3),
                                             static_cast<cg_cooldown_different>(rule / 9)};
            const CooldownRun fine   = cooldownRun(rules, pose_id, 0.010);
            const CooldownRun coarse = cooldownRun(rules, pose_id, 0.0);
            // A repeat that restarts the cooldown leaves one report, so count the events.
            ASSERT_GT(fine.events.size(), 10u) << "rule " << rule;
            EXPECT_EQ(fine.events, coarse.events) << "rule " << rule << ", pose " << pose_id;
            EXPECT_EQ(fine.reports, coarse.reports) << "rule " << rule << ", pose " << pose_id;
        }
    }
}

TEST(CooldownTicks, AWaitingGestureIsReportedByAShotAndNotByATick) {
    HandGestureRecognizingConfig cfg = holdsConfig();
    cfg.motion_gate.cooldown_rules.same_hand = CG_COOLDOWN_REPEAT_WAIT;
    HandGestureRecognizing r(cfg);
    PoseOverrideForTesting o = fakePoseModel(1);
    o.gesture = [](int, cg_handfilm_ref) { return std::string("x"); };
    r.setPoseOverrideForTesting(o);
    int reports = 0;
    r.on_gesture = [&](const auto&) { ++reports; };
    Stream s;
    s.move(20, 30.0f); // two cycles: one report, and a repeat that waits
    run(r, s.shots);
    ASSERT_EQ(reports, 1);
    r.tickTimers(s.t + 5.0);
    EXPECT_EQ(reports, 1);
    r.processShot(absentShot(s.t + 1.0), -1); // the hand is gone, the camera runs
    EXPECT_EQ(reports, 2);
}

// ---------------------------------------------------------------------------
// A hand that is lowered after it held its gesture still
// ---------------------------------------------------------------------------

namespace {

// The reports of a stream in which every cycle is recognised as "x".
int reportsOf(const Stream& s, cg_cooldown_repeat same_hand = CG_COOLDOWN_REPEAT_RESTART) {
    HandGestureRecognizingConfig cfg = holdsConfig();
    cfg.motion_gate.cooldown_rules.same_hand = same_hand;
    HandGestureRecognizing r(cfg);
    PoseOverrideForTesting o = fakePoseModel(1);
    o.gesture = [](int, cg_handfilm_ref) { return std::string("x"); };
    r.setPoseOverrideForTesting(o);
    int reports = 0;
    r.on_gesture = [&](const auto&) { ++reports; };
    run(r, s.shots);
    return reports;
}

// A raise comes to rest, so its pose matches. Then the hand is held still for
// 3 s, and the cooldown ends.
Stream raised() {
    Stream s;
    s.move(8, 100.0f).move(10, 30.0f).still(90);
    return s;
}

} // namespace

TEST(CooldownLoweredHand, IsNotReportedAgain) {
    EXPECT_EQ(reportsOf(raised()), 1);
    Stream out_of_view = raised();
    out_of_view.move(10, 100.0f).absent(15);
    EXPECT_EQ(reportsOf(out_of_view), 1);
    EXPECT_EQ(reportsOf(out_of_view, CG_COOLDOWN_REPEAT_WAIT),
              reportsOf(raised(), CG_COOLDOWN_REPEAT_WAIT) + 1);
}

TEST(CooldownLoweredHand, ANewGestureOfTheSameHandIsReported) {
    Stream pose_matched = raised();
    pose_matched.move(8, 100.0f).move(10, 30.0f).absent(15);
    EXPECT_EQ(reportsOf(pose_matched), 2);

    Stream left_the_view = raised();
    left_the_view.absent(15).move(10, 100.0f).absent(15);
    EXPECT_EQ(reportsOf(left_the_view), 2);

    Stream lowered_in_view = raised(); // then raised again
    lowered_in_view.move(10, 100.0f).still(60).move(10, 100.0f).absent(15);
    EXPECT_EQ(reportsOf(lowered_in_view), 2);
}
