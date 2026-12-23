/*
 * test_motion_energy.cpp: energy per second (motion energy Stage 3). The gate
 * and the holds must depend on movement and time, not on the frame rate.
 */

#include <gtest/gtest.h>
#include "HandGestureRecognizing.hpp"
#include "HoldDetector.hpp"
#include "MotionEnergy.hpp"
#include "MotionGate.hpp"
#include <cmath>
#include <functional>
#include <vector>

namespace {

constexpr double kStart = 1'700'000'000.0;

// A hand moved by `distance` in the unit of MotionEnergy::distance: 19 of its
// landmarks shift together, and the two that fix its size stay.
cg_handshot handAt(double t, double distance) {
    const double scale = std::sqrt(0.09 * 0.09 + 0.18 * 0.18);
    const float  dx    = static_cast<float>(distance * scale / 19.0);
    cg_handshot s{};
    s.timestamp  = t;
    s.handedness = CG_HAND_RIGHT;
    for (int i = 0; i < 21; ++i) {
        s.landmarks[i].x = 0.5f + 0.01f * i + ((i == 0 || i == 9) ? 0.0f : dx);
        s.landmarks[i].y = 0.5f + 0.02f * i;
    }
    return s;
}

// One movement, position over time, sampled at a frame rate.
std::vector<cg_handshot> sample(double fps, double seconds, double phase,
                                const std::function<double(double)>& position) {
    std::vector<cg_handshot> shots;
    for (int i = 0; phase + i / fps < seconds; ++i) {
        const double t = phase + i / fps;
        shots.push_back(handAt(kStart + t, position(t)));
    }
    return shots;
}

struct Decision { int kind; int reason; double t; };

struct GateRun {
    std::vector<Decision>           decisions;
    std::vector<cg_frame_telemetry> rows;

    double timeOf(int kind) const { // of the first one; -1 = none
        for (const auto& d : decisions) if (d.kind == kind) return d.t - kStart;
        return -1.0;
    }
};

HandGestureRecognizingConfig gateConfig() {
    cg_recognizer_config cfg = cg_recognizer_default_config();
    cfg.gate_enabled = 1;
    return toCppConfig(cfg);
}

GateRun runGate(const std::vector<cg_handshot>& shots) {
    HandGestureRecognizing r(gateConfig());
    GateRun out;
    r.on_decision_event  = [&](const cg_decision_event& e) { out.decisions.push_back({e.kind, e.reason, e.timestamp}); };
    r.on_frame_telemetry = [&](const cg_frame_telemetry& row) { out.rows.push_back(row); };
    for (const auto& s : shots) r.processShot(s, 0);
    return out;
}

MotionEnergy::Sample energyOf(float value, double prev_time) { return {value, true, prev_time}; }

} // namespace

// ---------------------------------------------------------------------------
// Energy
// ---------------------------------------------------------------------------

TEST(MotionEnergyPerSecond, ConstantSpeedGivesTheSameEnergyAtAnyRate) {
    for (double fps : {15.0, 24.0, 30.0, 60.0}) {
        SCOPED_TRACE(fps);
        MotionEnergy energy;
        int valid = 0;
        for (const auto& s : sample(fps, 1.0, 0.0, [](double t) { return 25.0 * t; })) {
            const auto e = energy.process(s);
            if (!e.valid) continue;
            ++valid;
            EXPECT_NEAR(e.value, 25.0f, 0.05f);
        }
        EXPECT_GT(valid, 10);
    }
}

TEST(MotionEnergyPerSecond, ComparesWithTheNewestFrameAtLeast60msOlder) {
    MotionEnergy energy;
    EXPECT_FALSE(energy.process(handAt(10.00, 0.0)).valid);
    EXPECT_FALSE(energy.process(handAt(10.04, 1.0)).valid); // only 40 ms
    const auto e = energy.process(handAt(10.08, 5.0));      // against 10.00, not 10.04
    ASSERT_TRUE(e.valid);
    EXPECT_NEAR(e.value, 5.0 / 0.08, 0.01);
    EXPECT_EQ(e.prev_time, 10.04);                          // but it covers the time since 10.04
    EXPECT_NEAR(energy.process(handAt(10.15, 5.0)).value, 0.0, 0.01); // against 10.08
}

TEST(MotionEnergyPerSecond, GapAbove200msGivesNoEnergy) {
    MotionEnergy energy;
    energy.process(handAt(10.0, 0.0));
    EXPECT_TRUE(energy.process(handAt(10.19, 1.0)).valid);
    EXPECT_FALSE(energy.process(handAt(10.40, 2.0)).valid);
    EXPECT_TRUE(energy.process(handAt(10.47, 3.0)).valid);
}

TEST(MotionEnergyPerSecond, HandWithoutSizeGivesNoEnergy) {
    MotionEnergy energy;
    energy.process(handAt(10.0, 0.0));
    cg_handshot flat{};
    flat.timestamp = 10.07;
    EXPECT_FALSE(energy.process(flat).valid);
    const auto e = energy.process(handAt(10.14, 7.0)); // against 10.0
    ASSERT_TRUE(e.valid);
    EXPECT_NEAR(e.value, 7.0 / 0.14, 0.01);
}

// ---------------------------------------------------------------------------
// Gate
// ---------------------------------------------------------------------------

TEST(GatePerSecond, SameMovementOpensAtTheSameTimeAtAnyRate) {
    // Rest, then a speed that grows to 40 per second within 0.2 s.
    auto position = [](double t) {
        const double u = t - 0.5;
        if (u <= 0.0) return 0.0;
        return u < 0.2 ? 100.0 * u * u : 4.0 + 40.0 * (u - 0.2);
    };
    for (double phase : {0.0, 0.011, 0.023, 0.031}) {
        SCOPED_TRACE(phase);
        std::vector<std::pair<double, double>> opened; // frame interval, time
        for (double fps : {15.0, 24.0, 30.0}) {
            const double t = runGate(sample(fps, 1.5, phase, position)).timeOf(CG_EVENT_GATE_OPENED);
            ASSERT_GT(t, 0.5) << fps;
            opened.push_back({1.0 / fps, t});
        }
        for (const auto& a : opened) {
            for (const auto& b : opened) {
                EXPECT_LE(std::abs(a.second - b.second), std::max(a.first, b.first) + 1e-6)
                    << 1.0 / a.first << " fps at " << a.second << ", " << 1.0 / b.first << " fps at " << b.second;
            }
        }
    }
}

TEST(GatePerSecond, BufferEndsAt1250msAtAnyRate) {
    for (double fps : {15.0, 24.0, 30.0}) {
        SCOPED_TRACE(fps);
        const GateRun run = runGate(sample(fps, 2.2, 0.0, [](double t) { return 40.0 * t; }));
        const double opened = run.timeOf(CG_EVENT_GATE_OPENED), ended = run.timeOf(CG_EVENT_CYCLE_ENDED);
        ASSERT_GT(opened, 0.0);
        ASSERT_GT(ended, opened);
        EXPECT_GE(ended - opened, 1.25 - 1e-6);
        EXPECT_LE(ended - opened, 1.25 + 1.0 / fps + 1e-6);
        for (const auto& d : run.decisions) {
            if (d.kind == CG_EVENT_CYCLE_ENDED) { EXPECT_EQ(d.reason, CG_CYCLE_END_BUFFER_CAP); }
        }
    }
}

TEST(GatePerSecond, RunsStartAtTheFrameBeforeThem) {
    MotionGate gate({10.0f, 75.0, 5.0f, 200.0, 0.0}, 1250.0);
    using Kind = MotionGate::Event::Kind;
    EXPECT_EQ(gate.process(handAt(1.04, 0), energyOf(20.0f, 1.00)).kind, Kind::still_closed); // 40 ms
    EXPECT_EQ(gate.process(handAt(1.08, 0), energyOf(20.0f, 1.04)).kind, Kind::opened);       // 80 ms
}

TEST(GatePerSecond, ShotWithoutEnergyEndsARun) {
    MotionGate gate({10.0f, 75.0, 5.0f, 200.0, 0.0}, 1250.0);
    using Kind = MotionGate::Event::Kind;
    gate.process(handAt(1.04, 0), energyOf(20.0f, 1.00));
    EXPECT_EQ(gate.process(handAt(1.08, 0), {}).kind, Kind::still_closed);
    EXPECT_EQ(gate.process(handAt(1.12, 0), energyOf(20.0f, 1.08)).kind, Kind::still_closed);
    EXPECT_EQ(gate.process(handAt(1.16, 0), energyOf(20.0f, 1.12)).kind, Kind::opened);
}

TEST(GatePerSecond, RepeatedTimestampIsIgnored) {
    const auto shots = sample(24.0, 1.5, 0.0, [](double t) { return 40.0 * t; });
    std::vector<cg_handshot> repeated;
    for (const auto& s : shots) {
        repeated.push_back(s);
        repeated.push_back(handAt(s.timestamp, 100.0)); // a large movement, if it counted
    }
    const GateRun a = runGate(shots), b = runGate(repeated);
    ASSERT_FALSE(a.decisions.empty());
    ASSERT_EQ(a.decisions.size(), b.decisions.size());
    for (size_t i = 0; i < a.decisions.size(); ++i) {
        EXPECT_EQ(a.decisions[i].kind, b.decisions[i].kind);
        EXPECT_EQ(a.decisions[i].t, b.decisions[i].t);
    }
    ASSERT_EQ(b.rows.size(), 2 * a.rows.size()); // still one row per shot
    for (size_t i = 0; i < a.rows.size(); ++i) {
        EXPECT_EQ(b.rows[2 * i].raw_energy, a.rows[i].raw_energy);
        EXPECT_EQ(b.rows[2 * i].buffer_count, a.rows[i].buffer_count);
        EXPECT_EQ(b.rows[2 * i + 1].raw_energy_valid, 0);
    }
}

TEST(GatePerSecond, EnergyContinuesAfterACycle) {
    const GateRun run = runGate(sample(24.0, 2.2, 0.0, [](double t) { return 40.0 * t; }));
    const double ended = run.timeOf(CG_EVENT_CYCLE_ENDED);
    ASSERT_GT(ended, 0.0);
    for (const auto& row : run.rows) {
        if (row.timestamp - kStart > ended) { EXPECT_EQ(row.raw_energy_valid, 1); }
    }
}

// ---------------------------------------------------------------------------
// Holds
// ---------------------------------------------------------------------------

TEST(HoldPerSecond, SmoothingIsWeightedByTime) {
    HoldDetector d({5.0f, 142.0, 100.0});
    d.process(handAt(1.03, 0), energyOf(10.0f, 1.00));
    // A dropped frame: 60 ms of energy 40 and 30 ms of energy 10.
    EXPECT_NEAR(d.process(handAt(1.09, 0), energyOf(40.0f, 1.03)).smoothed_energy,
                (30 * 10.0 + 60 * 40.0) / 90, 1e-3);
    // The window is the last 100 ms, so 10 ms of the first interval are left.
    EXPECT_NEAR(d.process(handAt(1.12, 0), energyOf(20.0f, 1.09)).smoothed_energy,
                (10 * 10.0 + 60 * 40.0 + 30 * 20.0) / 100, 1e-3);
}

TEST(HoldPerSecond, HoldLengthStartsAtTheFrameBeforeTheRun) {
    HoldDetector d({5.0f, 142.0, 0.0});
    EXPECT_FALSE(d.process(handAt(1.05, 0), energyOf(1.0f, 1.00)).hold_detected);
    EXPECT_FALSE(d.process(handAt(1.10, 0), energyOf(0.5f, 1.05)).hold_detected);
    const auto ev = d.process(handAt(1.15, 0), energyOf(1.0f, 1.10));
    ASSERT_TRUE(ev.hold_detected);
    EXPECT_EQ(ev.start_time, 1.00);
    EXPECT_EQ(ev.end_time, 1.15);
    EXPECT_EQ(ev.rep_shot.timestamp, 1.10); // the stillest frame
    EXPECT_EQ(ev.hold_run_frames, 3);
    EXPECT_FALSE(d.process(handAt(1.20, 0), energyOf(1.0f, 1.15)).hold_detected); // once per run
}

TEST(HoldPerSecond, FrameThatEndsTheRunCountsTowardItsLength) {
    HoldDetector d({5.0f, 142.0, 0.0});
    d.process(handAt(1.05, 0), energyOf(1.0f, 1.00));
    d.process(handAt(1.10, 0), energyOf(0.5f, 1.05));
    const auto ev = d.process(handAt(1.15, 0), energyOf(50.0f, 1.10));
    ASSERT_TRUE(ev.hold_detected);
    EXPECT_EQ(ev.rep_shot.timestamp, 1.10);
    EXPECT_EQ(ev.hold_run_frames, 0); // the run is over
}

TEST(HoldPerSecond, ShotWithoutEnergyEndsTheRun) {
    HoldDetector d({5.0f, 142.0, 0.0});
    d.process(handAt(1.05, 0), energyOf(1.0f, 1.00));
    d.process(handAt(1.10, 0), energyOf(1.0f, 1.05));
    EXPECT_FALSE(d.process(handAt(1.15, 0), {}).hold_detected);
    EXPECT_FALSE(d.process(handAt(1.20, 0), energyOf(1.0f, 1.15)).hold_detected);
}
