import XCTest
@testable import CooldownQueue

final class CooldownQueueTests: XCTestCase {

    private func isEmit(_ s: CooldownQueue<String>.Submission) -> Bool {
        if case .emit = s { return true }
        return false
    }

    /// Two gestures inside one cooldown window: the second replaces the first,
    /// so the window produces one emission and one suppression.
    func testTwoGesturesInsideOneWindowGiveOneEmissionAndOneSuppression() {
        var queue = CooldownQueue<String>()
        var emitted: [String] = []
        var suppressed: [String] = []

        func submit(_ gesture: String, at now: TimeInterval) {
            switch queue.submit(gesture, id: gesture, slot: 0, now: now, cooldown: 1.0) {
            case .emit:               emitted.append(gesture)
            case .queued(let old?):   suppressed.append(old)
            case .queued(nil):        break
            case .dropped:            XCTFail("one hand never drops")
            }
        }

        submit("opens the window", at: 10.0)
        XCTAssertEqual(emitted, ["opens the window"])
        emitted.removeAll()

        submit("first", at: 10.2)
        submit("second", at: 10.6)
        XCTAssertEqual(emitted, [])
        XCTAssertEqual(suppressed, ["first"])

        if let held = queue.expire(now: 11.0) { emitted.append(held) }
        XCTAssertEqual(emitted, ["second"])
        XCTAssertEqual(suppressed, ["first"])
    }

    func testEmittingTheHeldGestureStartsANewWindow() {
        var queue = CooldownQueue<String>()
        _ = queue.submit("a", id: "a", slot: 0, now: 0.0, cooldown: 1.0)
        _ = queue.submit("b", id: "b", slot: 0, now: 0.5, cooldown: 1.0)
        XCTAssertEqual(queue.expire(now: 1.0), "b")
        XCTAssertEqual(queue.cooldownEnd, 2.0)

        // Still inside the new window, so this one is held, not emitted.
        XCTAssertFalse(isEmit(queue.submit("c", id: "c", slot: 0, now: 1.5, cooldown: 1.0)))
    }

    func testAWindowWithNothingHeldEndsTheCooldown() {
        var queue = CooldownQueue<String>()
        _ = queue.submit("a", id: "a", slot: 0, now: 0.0, cooldown: 1.0)
        XCTAssertNil(queue.expire(now: 1.0))
        XCTAssertNil(queue.cooldownEnd)
        XCTAssertTrue(isEmit(queue.submit("b", id: "b", slot: 0, now: 1.1, cooldown: 1.0)))
    }

    // Motion energy Stage 2: two hands.

    private func isDropped(_ s: CooldownQueue<String>.Submission) -> Bool {
        if case .dropped = s { return true }
        return false
    }

    func testTheSameGestureFromTheOtherHandIsDroppedInsideTheWindow() {
        var queue = CooldownQueue<String>()
        XCTAssertTrue(isEmit(queue.submit("thumbs up, left", id: "thumbs_up", slot: 0, now: 0.0, cooldown: 1.0)))
        XCTAssertTrue(isDropped(queue.submit("thumbs up, right", id: "thumbs_up", slot: 1, now: 0.1, cooldown: 1.0)))
        // Nothing is held, so the window ends with nothing to emit.
        XCTAssertNil(queue.expire(now: 1.0))
    }

    func testTheSameGestureFromTheSameHandIsStillHeld() {
        var queue = CooldownQueue<String>()
        _ = queue.submit("first", id: "thumbs_up", slot: 0, now: 0.0, cooldown: 1.0)
        XCTAssertFalse(isDropped(queue.submit("again", id: "thumbs_up", slot: 0, now: 0.5, cooldown: 1.0)))
        XCTAssertEqual(queue.expire(now: 1.0), "again")
    }

    func testADifferentGestureFromTheOtherHandStillWaits() {
        var queue = CooldownQueue<String>()
        _ = queue.submit("thumbs up", id: "thumbs_up", slot: 0, now: 0.0, cooldown: 1.0)
        XCTAssertFalse(isDropped(queue.submit("victory", id: "victory", slot: 1, now: 0.2, cooldown: 1.0)))
        // A drop leaves the held gesture in place.
        XCTAssertTrue(isDropped(queue.submit("thumbs up", id: "thumbs_up", slot: 1, now: 0.3, cooldown: 1.0)))
        XCTAssertEqual(queue.expire(now: 1.0), "victory")
    }

    func testTheHeldGestureOpensTheNextWindowForItsHand() {
        var queue = CooldownQueue<String>()
        _ = queue.submit("a", id: "a", slot: 0, now: 0.0, cooldown: 1.0)
        _ = queue.submit("b", id: "b", slot: 1, now: 0.5, cooldown: 1.0)
        XCTAssertEqual(queue.expire(now: 1.0), "b")
        // "b" from hand 0 is the other hand now.
        XCTAssertTrue(isDropped(queue.submit("b", id: "b", slot: 0, now: 1.2, cooldown: 1.0)))
    }
}
