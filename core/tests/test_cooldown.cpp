/*
 * test_cooldown.cpp: the cooldown between reported gestures (motion energy
 * Stage 7). The rule came from the iOS binding, and so did these tests.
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
    CooldownQueue          queue{1.0};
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
    EXPECT_EQ(idOf(queue.expire(11.0)), "second");
}

TEST_F(CooldownQueueTest, AHeldGestureStartsTheNextWindow) {
    submit("a", 0, 0.0);
    submit("b", 0, 0.5);
    EXPECT_EQ(idOf(queue.expire(1.0)), "b");
    EXPECT_FALSE(queue.windowOver(1.9));
    EXPECT_EQ(submit("c", 0, 1.5), Submission::queued);
    EXPECT_TRUE(queue.windowOver(2.0));
}

TEST_F(CooldownQueueTest, AWindowWithNothingHeldEndsTheCooldown) {
    submit("a", 0, 0.0);
    EXPECT_FALSE(queue.expire(1.0));
    EXPECT_FALSE(queue.windowOver(5.0)); // no window is open
    EXPECT_EQ(submit("b", 0, 1.1), Submission::emit);
}

TEST_F(CooldownQueueTest, TheSameGestureFromTheOtherHandIsDropped) {
    EXPECT_EQ(submit("thumbs_up", 0, 0.0), Submission::emit);
    EXPECT_EQ(submit("thumbs_up", 1, 0.1), Submission::dropped);
    EXPECT_FALSE(queue.expire(1.0));
}

TEST_F(CooldownQueueTest, TheSameGestureFromTheSameHandIsHeld) {
    submit("thumbs_up", 0, 0.0);
    EXPECT_EQ(submit("thumbs_up", 0, 0.5), Submission::queued);
    EXPECT_EQ(idOf(queue.expire(1.0)), "thumbs_up");
}

TEST_F(CooldownQueueTest, ADropLeavesAHeldGestureInPlace) {
    submit("thumbs_up", 0, 0.0);
    EXPECT_EQ(submit("victory", 1, 0.2), Submission::queued);
    EXPECT_EQ(submit("thumbs_up", 1, 0.3), Submission::dropped);
    EXPECT_EQ(idOf(queue.expire(1.0)), "victory");
}

TEST_F(CooldownQueueTest, AHeldGestureOpensTheNextWindowForItsHand) {
    submit("a", 0, 0.0);
    submit("b", 1, 0.5);
    EXPECT_EQ(idOf(queue.expire(1.0)), "b");
    EXPECT_EQ(submit("b", 0, 1.2), Submission::dropped);
}

TEST_F(CooldownQueueTest, ResetForgetsTheWindowAndReturnsTheHeldGesture) {
    submit("a", 0, 0.0);
    submit("b", 0, 0.5);
    EXPECT_EQ(idOf(queue.reset()), "b");
    EXPECT_FALSE(queue.windowOver(5.0));
    EXPECT_EQ(submit("c", 0, 0.6), Submission::emit);
}
