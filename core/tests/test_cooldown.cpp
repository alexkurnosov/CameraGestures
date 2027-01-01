/*
 * test_cooldown.cpp: the cooldown between reported gestures and its rules
 * (motion energy Stages 7 and 8). The tests up to "The other rules" came from
 * the iOS binding, with the rules it had.
 */

#include <gtest/gtest.h>
#include "CooldownQueue.hpp"
#include <cstdio>
#include <string>

namespace {

using Gesture    = CooldownQueue::Gesture;
using Submission = CooldownQueue::Submission;

Gesture gesture(const char* id, int slot = 0) {
    Gesture g;
    std::snprintf(g.prediction.gesture_id, sizeof g.prediction.gesture_id, "%s", id);
    g.slot = slot;
    return g;
}

std::string idOf(const std::optional<Gesture>& g) { return g ? g->prediction.gesture_id : ""; }

struct CooldownQueueTest : ::testing::Test {
    CooldownQueue          queue{1.0, {CG_COOLDOWN_REPEAT_WAIT, CG_COOLDOWN_REPEAT_DROP,
                                       CG_COOLDOWN_DIFFERENT_WAIT}};
    std::optional<Gesture> replaced;

    Submission submit(const char* id, int slot, double now) {
        replaced.reset();
        return queue.submit(gesture(id, slot), now, &replaced);
    }
};

} // namespace

TEST_F(CooldownQueueTest, TwoGesturesInOneWindowGiveOneReportAndOneReplacement) {
    EXPECT_EQ(submit("opener", 0, 10.0), Submission::emit);
    EXPECT_EQ(submit("first", 0, 10.2), Submission::queued);
    EXPECT_FALSE(replaced);
    EXPECT_EQ(submit("second", 0, 10.6), Submission::queued);
    EXPECT_EQ(idOf(replaced), "first");
    EXPECT_FALSE(queue.windowOver(10.99));
    EXPECT_TRUE(queue.windowOver(11.0));
    EXPECT_EQ(idOf(queue.expire()), "second");
}

TEST_F(CooldownQueueTest, AHeldGestureStartsTheNextWindow) {
    submit("a", 0, 0.0);
    submit("b", 0, 0.5);
    EXPECT_EQ(idOf(queue.expire()), "b");
    EXPECT_FALSE(queue.windowOver(1.9));
    EXPECT_EQ(submit("c", 0, 1.5), Submission::queued);
    EXPECT_TRUE(queue.windowOver(2.0));
}

TEST_F(CooldownQueueTest, AWindowWithNothingHeldEndsTheCooldown) {
    submit("a", 0, 0.0);
    EXPECT_FALSE(queue.expire());
    EXPECT_FALSE(queue.windowOver(5.0)); // no window is open
    EXPECT_EQ(submit("b", 0, 1.1), Submission::emit);
}

TEST_F(CooldownQueueTest, TheSameGestureFromTheOtherHandIsDropped) {
    EXPECT_EQ(submit("thumbs_up", 0, 0.0), Submission::emit);
    EXPECT_EQ(submit("thumbs_up", 1, 0.1), Submission::dropped_other_hand);
    EXPECT_FALSE(queue.expire());
}

TEST_F(CooldownQueueTest, TheSameGestureFromTheSameHandIsHeld) {
    submit("thumbs_up", 0, 0.0);
    EXPECT_EQ(submit("thumbs_up", 0, 0.5), Submission::queued);
    EXPECT_EQ(idOf(queue.expire()), "thumbs_up");
}

TEST_F(CooldownQueueTest, ADropLeavesAHeldGestureInPlace) {
    submit("thumbs_up", 0, 0.0);
    EXPECT_EQ(submit("victory", 1, 0.2), Submission::queued);
    EXPECT_EQ(submit("thumbs_up", 1, 0.3), Submission::dropped_other_hand);
    EXPECT_EQ(idOf(queue.expire()), "victory");
}

TEST_F(CooldownQueueTest, AHeldGestureOpensTheNextWindowForItsHand) {
    submit("a", 0, 0.0);
    submit("b", 1, 0.5);
    EXPECT_EQ(idOf(queue.expire()), "b");
    EXPECT_EQ(submit("b", 0, 1.2), Submission::dropped_other_hand);
}

// ---------------------------------------------------------------------------
// The other rules
// ---------------------------------------------------------------------------

TEST_F(CooldownQueueTest, DropLeavesTheWindowAsItIs) {
    queue = CooldownQueue(1.0, {CG_COOLDOWN_REPEAT_DROP, CG_COOLDOWN_REPEAT_DROP,
                                CG_COOLDOWN_DIFFERENT_DROP});
    EXPECT_EQ(submit("a", 0, 0.0), Submission::emit);
    EXPECT_EQ(submit("a", 0, 0.3), Submission::dropped_same_hand);
    EXPECT_EQ(submit("a", 1, 0.5), Submission::dropped_other_hand);
    EXPECT_EQ(submit("b", 0, 0.9), Submission::dropped_different);
    EXPECT_TRUE(queue.windowOver(1.0));
    EXPECT_FALSE(queue.expire());
}

TEST_F(CooldownQueueTest, RestartCountsFromTheLastRepeatOfEitherHand) {
    queue = CooldownQueue(1.0, {CG_COOLDOWN_REPEAT_RESTART, CG_COOLDOWN_REPEAT_RESTART,
                                CG_COOLDOWN_DIFFERENT_DROP});
    submit("a", 0, 0.0);
    EXPECT_EQ(submit("a", 0, 0.8), Submission::dropped_same_hand);
    EXPECT_EQ(submit("a", 1, 1.5), Submission::dropped_other_hand);
    EXPECT_EQ(submit("b", 0, 1.9), Submission::dropped_different);
    EXPECT_FALSE(queue.windowOver(2.49));
    EXPECT_TRUE(queue.windowOver(2.5));
}

TEST_F(CooldownQueueTest, EachHandHasItsOwnRuleForARepeat) {
    queue = CooldownQueue(1.0, {CG_COOLDOWN_REPEAT_DROP, CG_COOLDOWN_REPEAT_RESTART,
                                CG_COOLDOWN_DIFFERENT_WAIT});
    submit("a", 1, 0.0);
    EXPECT_EQ(submit("a", 1, 0.5), Submission::dropped_same_hand);
    EXPECT_TRUE(queue.windowOver(1.0));
    EXPECT_EQ(submit("a", 0, 0.6), Submission::dropped_other_hand);
    EXPECT_FALSE(queue.windowOver(1.0));
}

TEST_F(CooldownQueueTest, ARepeatDoesNotRestartWhileAGestureWaits) {
    queue = CooldownQueue(1.0, {CG_COOLDOWN_REPEAT_RESTART, CG_COOLDOWN_REPEAT_RESTART,
                                CG_COOLDOWN_DIFFERENT_WAIT});
    submit("a", 0, 0.0);
    EXPECT_EQ(submit("b", 1, 0.5), Submission::queued);
    EXPECT_EQ(submit("a", 0, 0.8), Submission::dropped_same_hand);
    EXPECT_TRUE(queue.windowOver(1.0));
    EXPECT_EQ(idOf(queue.expire()), "b");
}

TEST_F(CooldownQueueTest, ResetForgetsTheWindowAndReturnsTheHeldGesture) {
    submit("a", 0, 0.0);
    submit("b", 0, 0.5);
    EXPECT_EQ(idOf(queue.reset()), "b");
    EXPECT_FALSE(queue.windowOver(5.0));
    EXPECT_EQ(submit("c", 0, 0.6), Submission::emit);
}

// ---------------------------------------------------------------------------
// A lowered hand, after the window
// ---------------------------------------------------------------------------

TEST_F(CooldownQueueTest, ALoweredHandsRepeatIsDroppedAfterTheWindowUnlessTheRuleIsToWait) {
    for (auto rule : {CG_COOLDOWN_REPEAT_WAIT, CG_COOLDOWN_REPEAT_DROP, CG_COOLDOWN_REPEAT_RESTART}) {
        queue = CooldownQueue(1.0, {rule, CG_COOLDOWN_REPEAT_DROP, CG_COOLDOWN_DIFFERENT_DROP});
        submit("a", 0, 0.0);
        queue.expire();
        Gesture lowered = gesture("a", 0);
        lowered.lowered = true;
        EXPECT_EQ(queue.submit(std::move(lowered), 5.0, &replaced),
                  rule == CG_COOLDOWN_REPEAT_WAIT ? Submission::emit : Submission::dropped_same_hand);
    }
}

TEST_F(CooldownQueueTest, ALoweredHandIsReportedWhenItsGestureIsNotTheLastReportedOne) {
    queue = CooldownQueue(1.0, CooldownQueue::Rules{});
    submit("a", 0, 0.0);
    queue.expire();
    submit("b", 1, 2.0);
    queue.expire();
    Gesture lowered = gesture("a", 0);
    lowered.lowered = true;
    EXPECT_EQ(queue.submit(std::move(lowered), 5.0, &replaced), Submission::emit);
}
