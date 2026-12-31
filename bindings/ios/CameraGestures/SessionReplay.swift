// Session replay: run a recorded session through a fresh recognizer and find
// where its decisions differ from the recorded ones.
//
// The library does all of it (cg_session_replay_run): it loads its own copy of
// the models, so a replay does not share a model with a running recognizer.
// See SessionCapture.h for when the replay ticks the timers and what counts as
// a divergence. Compiled only with CG_SESSION_CAPTURE, like the reader.

#if CG_SESSION_CAPTURE

import Foundation
import CameraGesturesC

public enum SessionReplayError: Error {
    case failed(String)
}

/// A run of consecutive telemetry rows where the replay differs from the
/// recording.
public struct SessionDivergence: Sendable {
    public struct Fields: OptionSet, Sendable {
        public let rawValue: UInt32
        public init(rawValue: UInt32) { self.rawValue = rawValue }

        public static let gate      = Fields(rawValue: CG_DIVERGENCE_GATE.rawValue)
        public static let buffer    = Fields(rawValue: CG_DIVERGENCE_BUFFER.rawValue)
        public static let rawEnergy = Fields(rawValue: CG_DIVERGENCE_RAW_ENERGY.rawValue)
        public static let hold      = Fields(rawValue: CG_DIVERGENCE_HOLD.rawValue)
        public static let deadlines = Fields(rawValue: CG_DIVERGENCE_DEADLINES.rawValue)
        public static let events    = Fields(rawValue: CG_DIVERGENCE_EVENTS.rawValue)
    }

    public let firstRow: Int
    public let rowCount: Int
    /// Timestamps of the first and the last row, on the shot clock.
    public let start: TimeInterval
    public let end: TimeInterval
    public let track: Int
    public let fields: Fields
}

public struct SessionReplay {
    /// One per recorded row, in the same order.
    public let rows: [SessionTelemetryRow]
    /// The replayed core events. There are no binding events: the replay runs
    /// the library only. The cooldown events are not compared with the recording.
    public let events: [SessionEvent]
    public let divergences: [SessionDivergence]
    /// Names of the model files that differ from the recording, e.g.
    /// "gesture_model.tflite". Divergence is expected when this is not empty.
    public let differingModelFiles: [String]

    /// Takes seconds for a long session; run it off the main thread, with a
    /// reader of its own.
    public init(reader: SessionReader, modelFiles: SessionModelFiles) throws {
        let strings = CStrings()
        var files = cg_session_model_files(
            gesture_model: strings.make(modelFiles.gestureModel?.path),
            gesture_ids:   strings.make(modelFiles.gestureIds?.path),
            pose_model:    strings.make(modelFiles.poseModel?.path),
            pose_manifest: strings.make(modelFiles.poseManifest?.path),
            preprocessor:  nil)
        var message = [CChar](repeating: 0, count: 512)
        let replay = withExtendedLifetime(strings) {
            cg_session_replay_run(reader.ref, &files, &message, message.count)
        }
        guard let replay else { throw SessionReplayError.failed(String(cString: message)) }
        defer { cg_session_replay_destroy(replay) }

        var buffer = [cg_frame_telemetry](repeating: cg_frame_telemetry(),
                                          count: cg_session_replay_telemetry_count(replay))
        let read = cg_session_replay_read_telemetry(replay, 0, buffer.count, &buffer)
        rows = buffer.prefix(read).map(SessionTelemetryRow.init)

        events = (0..<cg_session_replay_event_count(replay)).compactMap { i in
            cg_session_replay_event_json(replay, i).flatMap(SessionEvent.init(line:))
        }

        divergences = (0..<cg_session_replay_divergence_count(replay)).map { i in
            var d = cg_session_divergence()
            cg_session_replay_get_divergence(replay, i, &d)
            return SessionDivergence(firstRow: d.first_row, rowCount: d.row_count,
                                     start: d.start, end: d.end, track: Int(d.track_index),
                                     fields: SessionDivergence.Fields(rawValue: d.fields))
        }

        let mismatch = UInt32(cg_session_replay_model_mismatch(replay))
        let names: [(cg_session_replay_model_file, String)] = [
            (CG_REPLAY_GESTURE_MODEL, "gesture_model.tflite"),
            (CG_REPLAY_GESTURE_IDS,   "gesture_ids.json"),
            (CG_REPLAY_POSE_MODEL,    "pose_model.tflite"),
            (CG_REPLAY_POSE_MANIFEST, "pose_manifest.json"),
        ]
        differingModelFiles = names.filter { mismatch & $0.0.rawValue != 0 }.map { $0.1 }
    }
}

#endif
