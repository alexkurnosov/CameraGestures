// Motion energy Stage 2: hand slots (cg_hand_tracker_*) and the film buffer
// that follows one hand (cg_hands_recognizer_push_frame).

#include "CameraGestures/CameraGestures.h"
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

namespace {

// A hand whose landmarks are spread around (cx, cy), so its mean position is
// (cx, cy).
cg_handshot hand(double t, float cx, float cy, cg_handedness label = CG_HAND_RIGHT) {
    cg_handshot s{};
    for (int i = 0; i < 21; ++i) {
        const float d = (i - 10) * 0.005f;
        s.landmarks[i] = {cx + d, cy - d, 0.0f};
    }
    s.timestamp  = t;
    s.handedness = label;
    return s;
}

struct Tracker {
    cg_hand_tracker_ref ref = cg_hand_tracker_create();
    ~Tracker() { cg_hand_tracker_destroy(ref); }

    std::vector<int> assign(std::vector<cg_handshot> shots) {
        std::vector<int> slots(shots.size(), -9);
        cg_hand_tracker_assign(ref, shots.data(), static_cast<int>(shots.size()), slots.data());
        return slots;
    }
};

const double dt = 1.0 / 24.0;

} // namespace

TEST(HandTracker, NewHandsGetTheLowestFreeSlots) {
    Tracker tr;
    EXPECT_EQ(tr.assign({hand(0, 0.3f, 0.5f)}), (std::vector<int>{0}));
    EXPECT_EQ(tr.assign({hand(dt, 0.3f, 0.5f), hand(dt, 0.7f, 0.5f)}), (std::vector<int>{0, 1}));
}

TEST(HandTracker, HandsKeepSlotsWhenMediaPipeSwapsTheirOrder) {
    Tracker tr;
    tr.assign({hand(0, 0.3f, 0.5f), hand(0, 0.7f, 0.5f)});
    EXPECT_EQ(tr.assign({hand(dt, 0.71f, 0.5f), hand(dt, 0.31f, 0.5f)}), (std::vector<int>{1, 0}));
}

TEST(HandTracker, RemainingHandKeepsItsSlotWhenTheOtherLeaves) {
    Tracker tr;
    tr.assign({hand(0, 0.3f, 0.5f), hand(0, 0.7f, 0.5f)});
    // The left hand leaves; MediaPipe now reports the right one at index 0.
    EXPECT_EQ(tr.assign({hand(dt, 0.7f, 0.5f)}), (std::vector<int>{1}));
    EXPECT_EQ(tr.assign({hand(2 * dt, 0.7f, 0.5f)}), (std::vector<int>{1}));
    // It comes back within 200 ms and gets its old slot.
    EXPECT_EQ(tr.assign({hand(3 * dt, 0.7f, 0.5f), hand(3 * dt, 0.3f, 0.5f)}),
              (std::vector<int>{1, 0}));
}

TEST(HandTracker, TouchingHandsAreMatchedByLabel) {
    Tracker tr;
    tr.assign({hand(0, 0.50f, 0.5f, CG_HAND_LEFT), hand(0, 0.51f, 0.5f, CG_HAND_RIGHT)});
    // The hands cross by less than the touching distance: the nearest matching
    // would swap them, the labels keep them.
    EXPECT_EQ(tr.assign({hand(dt, 0.505f, 0.5f, CG_HAND_LEFT), hand(dt, 0.500f, 0.5f, CG_HAND_RIGHT)}),
              (std::vector<int>{0, 1}));
    // Far apart, position wins over a wrong label.
    Tracker far;
    far.assign({hand(0, 0.3f, 0.5f, CG_HAND_LEFT), hand(0, 0.7f, 0.5f, CG_HAND_RIGHT)});
    EXPECT_EQ(far.assign({hand(dt, 0.3f, 0.5f, CG_HAND_RIGHT), hand(dt, 0.7f, 0.5f, CG_HAND_RIGHT)}),
              (std::vector<int>{0, 1}));
}

TEST(HandTracker, TouchingHandsWithSameLabelKeepMediaPipeOrder) {
    Tracker tr;
    tr.assign({hand(0, 0.50f, 0.5f), hand(0, 0.51f, 0.5f)});
    EXPECT_EQ(tr.assign({hand(dt, 0.505f, 0.5f), hand(dt, 0.500f, 0.5f)}), (std::vector<int>{0, 1}));
}

TEST(HandTracker, SlotIsFreedAfter200ms) {
    Tracker tr;
    tr.assign({hand(0.0, 0.3f, 0.5f), hand(0.0, 0.7f, 0.5f)});
    tr.assign({hand(0.10, 0.7f, 0.5f)});
    // Slot 0 was last seen at 0 and is free at 0.25: a new hand far from slot 1
    // takes it, and the hand near slot 1 keeps slot 1.
    EXPECT_EQ(tr.assign({hand(0.25, 0.7f, 0.5f), hand(0.25, 0.2f, 0.2f)}), (std::vector<int>{1, 0}));
    // Both lost: the next hand starts again at slot 0.
    EXPECT_EQ(tr.assign({hand(0.60, 0.7f, 0.5f)}), (std::vector<int>{0}));
}

TEST(HandTracker, HandsBeyondTwoGetNoSlot) {
    Tracker tr;
    EXPECT_EQ(tr.assign({hand(0, 0.2f, 0.5f), hand(0, 0.5f, 0.5f), hand(0, 0.8f, 0.5f)}),
              (std::vector<int>{0, 1, -1}));
}

// ---------------------------------------------------------------------------
// Film buffer
// ---------------------------------------------------------------------------

namespace {

struct Films {
    cg_hands_recognizer_ref ref = cg_hands_recognizer_create();
    ~Films() { cg_hands_recognizer_destroy(ref); }

    void push(double t, std::vector<cg_handshot> shots, std::vector<int> slots) {
        cg_hands_recognizer_push_frame(ref, shots.data(), slots.data(),
                                       static_cast<int>(shots.size()), t);
    }

    // x of each shot's first landmark, NAN for an absent shot.
    std::vector<float> harvest() {
        cg_handfilm_ref film = cg_hands_recognizer_harvest(ref);
        std::vector<float> xs;
        for (size_t i = 0; i < cg_handfilm_shot_count(film); ++i) {
            cg_handshot s{};
            cg_handfilm_get_shot(film, i, &s);
            xs.push_back(s.is_absent ? NAN : s.landmarks[10].x);
        }
        cg_handfilm_destroy(film);
        return xs;
    }
};

bool sameXs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) != std::isnan(b[i])) return false;
        if (!std::isnan(a[i]) && std::abs(a[i] - b[i]) > 1e-6f) return false;
    }
    return true;
}

} // namespace

TEST(FilmBuffer, FollowsTheHandThatStartedTheFilm) {
    Films f;
    f.push(0 * dt, {}, {});                                                 // dropped: no film yet
    f.push(1 * dt, {hand(1 * dt, 0.3f, 0.5f)}, {0});
    f.push(2 * dt, {hand(2 * dt, 0.7f, 0.5f), hand(2 * dt, 0.3f, 0.5f)}, {1, 0});
    f.push(3 * dt, {hand(3 * dt, 0.7f, 0.5f)}, {1});                        // followed hand missing
    f.push(4 * dt, {}, {});
    f.push(5 * dt, {hand(5 * dt, 0.3f, 0.5f)}, {0});
    EXPECT_TRUE(sameXs(f.harvest(), {0.3f, 0.3f, NAN, NAN, 0.3f}));
}

TEST(FilmBuffer, ContinuesWithTheNextHandOnceTheFollowedHandIsLost) {
    Films f;
    f.push(0.00, {hand(0.00, 0.3f, 0.5f)}, {0});
    f.push(0.10, {hand(0.10, 0.7f, 0.5f)}, {1});  // slot 0 unseen for 100 ms: absent
    f.push(0.25, {hand(0.25, 0.7f, 0.5f)}, {1});  // unseen for 250 ms: lost, follow slot 1
    f.push(0.30, {hand(0.30, 0.3f, 0.5f), hand(0.30, 0.7f, 0.5f)}, {0, 1});
    EXPECT_TRUE(sameXs(f.harvest(), {0.3f, NAN, 0.7f, 0.7f}));
}

TEST(FilmBuffer, IgnoresHandsWithoutASlot) {
    Films f;
    f.push(0.0, {hand(0.0, 0.2f, 0.5f)}, {-1});
    EXPECT_TRUE(f.harvest().empty());
}
