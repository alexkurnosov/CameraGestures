// What the library decided during one session, prepared for the metadata
// layers: telemetry rows and events turned into marks on the player's time axis.
//
// A whole session is read once. At 56 bytes a row, a 10-minute two-hand session
// costs about 2 MB, so a moving window like the shots' would save little.
//
// Every hand has a gate, a buffer, holds and deadlines of its own, so the marks
// are kept per hand, by slot. Only the cooldown is shared.
//
// Nothing here is recomputed from the shots. The layers show the library's own
// values, and a value it did not report stays missing.

#if CG_SESSION_CAPTURE

import Foundation
import CameraGestures

struct SessionLayers: Sendable {

    /// The rows of one hand and the spans made from them.
    struct Hand {
        let slot: Int
        let rows: [Row]
        let gateSpans: [Span]
        let commitWaits: [Span]
        let minBufferWaits: [Span]
    }

    struct Row {
        let time: TimeInterval
        let rawEnergy: Float?
        let smoothedEnergy: Float?
        let gateOpen: Bool
        let bufferCount: Int
    }

    struct Span {
        let start: TimeInterval
        let end: TimeInterval
    }

    struct Hold {
        let hand: Int
        let start: TimeInterval
        let end: TimeInterval
        let poseId: Int
        let confidence: Float
        let accepted: Bool
        let action: String
    }

    struct Prediction {
        let hand: Int
        let time: TimeInterval
        let accepted: Bool
        let restricted: Bool
        /// The model's best candidate. Nil for a rejected prediction in a session
        /// recorded before the library kept it.
        let gestureId: String?
        let confidence: Float
        let candidates: [String]
    }

    struct Note {
        let hand: Int
        let time: TimeInterval
        let text: String
    }

    struct Cooldown {
        let start: TimeInterval
        let end: TimeInterval
        let gestureId: String
    }

    struct Suppressed {
        let hand: Int
        /// When the gesture was detected, which is what the mark shows. The event
        /// itself is written later, when another gesture replaces this one.
        let detectedAt: TimeInterval
        let gestureId: String
        let confidence: Float
        /// Why it was never reported, in words.
        let cause: String
    }

    /// The hands with telemetry, by slot.
    let hands: [Hand]
    let config: SessionRecognizerConfig?

    let cycleEnds: [Note]
    /// Why the gate layer has nothing to show; nil when it has.
    let gateUnavailable: String?

    let holds: [Hold]
    /// Why the hold layer has nothing to show; nil when it has.
    let holdUnavailable: String?

    let predictions: [Prediction]
    let cycleSkips: [Note]

    let commits: [Note]
    let cooldowns: [Cooldown]
    let suppressed: [Suppressed]

    /// The recorded decisions. `start` is the player's time zero, on the shot
    /// clock. Nil when the reader cannot open the bundle.
    init?(url: URL, start: TimeInterval) {
        guard let reader = try? SessionReader(url: url) else { return nil }
        self.init(rows: reader.allTelemetry(), events: reader.events(), config: reader.config,
                  hasPoseModel: reader.hasPoseModel, start: start)
    }

    /// Recorded or replayed decisions.
    init(rows sourceRows: [SessionTelemetryRow], events: [SessionEvent],
         config: SessionRecognizerConfig?, hasPoseModel: Bool, start: TimeInterval) {
        self.config = config

        if sourceRows.isEmpty {
            gateUnavailable = "no telemetry in this session"
        } else if config?.gateEnabled == false {
            gateUnavailable = "the gate was off"
        } else {
            gateUnavailable = nil
        }

        // Decided from the values, so a model that failed to load is covered too.
        // The manifest only supplies the reason.
        if sourceRows.contains(where: { $0.smoothedEnergy != nil }) {
            holdUnavailable = nil
        } else if !hasPoseModel {
            holdUnavailable = "no pose model in this session"
        } else if config?.holdsEnabled == false {
            holdUnavailable = "holds mode was off"
        } else if config?.bypassPhase2 == true {
            holdUnavailable = "Phase 2 was bypassed"
        } else {
            holdUnavailable = "no smoothed energy recorded"
        }

        func relative(_ event: SessionEvent) -> TimeInterval { event.timestamp - start }
        func number(_ event: SessionEvent, _ key: String) -> Double { event.fields[key] as? Double ?? 0 }
        func hand(_ event: SessionEvent) -> Int { event.fields["slot"] as? Int ?? 0 }
        func note(_ event: SessionEvent) -> Note {
            Note(hand: hand(event), time: relative(event), text: event.reason)
        }
        func text(_ event: SessionEvent, _ key: String) -> String { event.fields[key] as? String ?? "" }
        func flag(_ event: SessionEvent, _ key: String) -> Bool { event.fields[key] as? Bool ?? false }
        func named(_ name: String) -> [SessionEvent] {
            events.filter { $0.name == name }.sorted { $0.timestamp < $1.timestamp }
        }

        let cycleEnds = named("cycle_ended").map(note)
        self.cycleEnds = cycleEnds
        cycleSkips = named("cycle_skipped").map(note)
        commits = named("commit_fired").map(note)

        let sessionEnd = (sourceRows.last?.timestamp ?? start) - start
        hands = Dictionary(grouping: sourceRows.filter { $0.slot != nil }) { $0.slot! }
            .sorted { $0.key < $1.key }
            .map { slot, rows in
                // A hand that leaves has no more rows, so its cycle ends in the
                // events only.
                let ends = cycleEnds.filter { $0.hand == slot }.map(\.time)
                return Hand(
                    slot: slot,
                    rows: rows.map {
                        Row(time: $0.timestamp - start, rawEnergy: $0.rawEnergy,
                            smoothedEnergy: $0.smoothedEnergy, gateOpen: $0.gateOpen,
                            bufferCount: $0.bufferCount)
                    },
                    gateSpans: Self.gateSpans(events.filter { hand($0) == slot }, start: start,
                                              sessionEnd: sessionEnd),
                    commitWaits: Self.waits(rows, cycleEnds: ends, start: start) { $0.commitDeadline },
                    minBufferWaits: Self.waits(rows, cycleEnds: ends, start: start) { $0.minBufferDeadline })
            }

        holds = named("hold_completed").map {
            Hold(hand: hand($0), start: number($0, "hold_start_time") - start, end: relative($0),
                 poseId: $0.fields["pose_id"] as? Int ?? -1,
                 confidence: Float(number($0, "confidence")),
                 accepted: flag($0, "accepted"), action: $0.reason)
        }
        predictions = named("phase3_prediction").map {
            let top = text($0, "top_gesture_id")
            let emitted = text($0, "gesture_id")
            return Prediction(hand: hand($0), time: relative($0), accepted: flag($0, "accepted"),
                              restricted: flag($0, "restricted"),
                              gestureId: !top.isEmpty ? top : !emitted.isEmpty ? emitted : nil,
                              confidence: Float(number($0, "confidence")),
                              candidates: $0.fields["candidates"] as? [String] ?? [])
        }
        suppressed = named("gesture_suppressed").map {
            Suppressed(hand: hand($0),
                       detectedAt: number($0, "detected_at") - start,
                       gestureId: text($0, "gesture_id"),
                       confidence: Float(number($0, "confidence")),
                       cause: Self.cause($0))
        }.sorted { $0.detectedAt < $1.detectedAt }

        let marks = events.filter { ["cooldown_started", "cooldown_expired", "cooldown_reset"].contains($0.name) }
                          .sorted { $0.timestamp < $1.timestamp }
        cooldowns = marks.indices.compactMap { i in
            guard marks[i].name == "cooldown_started" else { return nil }
            // A repeated gesture can start the cooldown again, so its duration
            // does not say when it ended.
            let end = i + 1 < marks.count ? relative(marks[i + 1]) : sessionEnd
            return Cooldown(start: relative(marks[i]), end: end,
                            gestureId: text(marks[i], "gesture_id"))
        }
    }

    private static func cause(_ event: SessionEvent) -> String {
        switch event.reason {
        case "same_gesture_same_hand":  return "repeat from the same hand"
        case "same_gesture_other_hand": return "repeat from the other hand"
        case "different_gesture":       return "different gesture in the cooldown"
        case "cooldown_reset":          return "the camera stopped"
        default:                        return "replaced by \(event.fields["replaced_by"] as? String ?? "")"
        }
    }

    // MARK: - Lookup

    /// Index of the last item at or before `time` in an array sorted by time.
    static func lastIndex<T>(in items: [T], atOrBefore time: TimeInterval,
                             by key: (T) -> TimeInterval) -> Int? {
        var low = 0, high = items.count
        while low < high {
            let middle = (low + high) / 2
            if key(items[middle]) <= time { low = middle + 1 } else { high = middle }
        }
        return low > 0 ? low - 1 : nil
    }

    // MARK: - Derived spans

    /// The cycles of one hand, from its events in recorded order.
    private static func gateSpans(_ events: [SessionEvent], start: TimeInterval,
                                  sessionEnd: TimeInterval) -> [Span] {
        var spans: [Span] = []
        var openedAt: TimeInterval?
        for event in events {
            if event.name == "gate_opened" {
                openedAt = event.timestamp - start
            } else if event.name == "cycle_ended", let opened = openedAt {
                spans.append(Span(start: opened, end: event.timestamp - start))
                openedAt = nil
            }
        }
        if let opened = openedAt { spans.append(Span(start: opened, end: sessionEnd)) }
        return spans
    }

    /// The times a deadline of one hand was pending. A wait ends at its deadline,
    /// at the row where the deadline is gone, or at the end of the cycle,
    /// whichever comes first. A deadline already past when it first appears gives
    /// a wait of zero length.
    private static func waits(_ rows: [SessionTelemetryRow], cycleEnds: [TimeInterval], start: TimeInterval,
                              deadline: (SessionTelemetryRow) -> TimeInterval?) -> [Span] {
        var spans: [Span] = []
        var open: (start: TimeInterval, deadline: TimeInterval)?
        func close(at time: TimeInterval) {
            guard let wait = open else { return }
            let waitStart = wait.start - start
            var end = min(wait.deadline, time) - start
            if let cycleEnd = cycleEnds.first(where: { $0 >= waitStart }) { end = min(end, cycleEnd) }
            spans.append(Span(start: waitStart, end: max(waitStart, end)))
            open = nil
        }
        for row in rows {
            let current = deadline(row)
            if current != open?.deadline {
                close(at: row.timestamp)
                if let current { open = (row.timestamp, current) }
            }
        }
        if let wait = open { close(at: wait.deadline) }
        return spans
    }
}

#endif
