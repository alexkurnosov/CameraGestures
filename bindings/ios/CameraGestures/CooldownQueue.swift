// The cooldown between emitted gestures, as plain state with no timer and no
// clock of its own, so it can be tested alone (bindings/ios/Tests). It is
// generic for the same reason: the test builds this one file, without the
// library's types.
//
// A gesture that arrives outside a cooldown window is emitted and opens a
// window. A gesture that arrives inside a window is held until the window ends.
// Only one gesture is held: a second one inside the same window replaces the
// first, which is never emitted.
//
// One exception: inside a window, the gesture that opened it arriving from
// the other hand is dropped, so the same gesture made with both hands is
// reported once. The same gesture from the same hand is held as before.

import Foundation

struct CooldownQueue<Gesture> {

    enum Submission {
        /// Emit the gesture now. A cooldown window has started.
        case emit
        /// The gesture is held until the window ends. `suppressed` is the
        /// gesture it replaced, which is now discarded.
        case queued(suppressed: Gesture?)
        /// The gesture that opened the window, from the other hand. It is
        /// discarded, and a held gesture stays held.
        case dropped
    }

    private(set) var cooldownEnd: TimeInterval?
    private(set) var duration: TimeInterval = 0
    private var pending: (gesture: Gesture, id: String, slot: Int)?
    private var opener: (id: String, slot: Int)?

    /// id: the gesture's id. slot: the hand that made it.
    mutating func submit(_ gesture: Gesture, id: String, slot: Int,
                         now: TimeInterval, cooldown: TimeInterval) -> Submission {
        if let end = cooldownEnd, now < end {
            if let opener, opener.id == id, opener.slot != slot { return .dropped }
            let suppressed = pending?.gesture
            pending = (gesture, id, slot)
            return .queued(suppressed: suppressed)
        }
        cooldownEnd = now + cooldown
        duration    = cooldown
        opener      = (id, slot)
        return .emit
    }

    /// The window ended. Returns the held gesture, which the caller emits now;
    /// emitting it starts the next window, of the same duration.
    mutating func expire(now: TimeInterval) -> Gesture? {
        guard let held = pending else {
            cooldownEnd = nil
            opener      = nil
            return nil
        }
        pending     = nil
        cooldownEnd = now + duration
        opener      = (held.id, held.slot)
        return held.gesture
    }
}
