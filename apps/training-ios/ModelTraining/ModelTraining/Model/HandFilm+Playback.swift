import Foundation
import CameraGestures

/// A film on a time axis in seconds from its first frame.
extension HandFilm {

    /// Seconds between the first and the last frame.
    var playbackDuration: TimeInterval {
        frames.isEmpty ? 0 : playbackTime(ofFrame: frames.count - 1)
    }

    func playbackTime(ofFrame index: Int) -> TimeInterval {
        guard !frames.isEmpty else { return 0 }
        return frames[min(max(index, 0), frames.count - 1)].timestamp - frames[0].timestamp
    }

    /// Index of the latest frame at or before `time`; nil for an empty film. In a
    /// gap that is the frame before the gap. Old films can hold two hands of one
    /// camera frame, with the same timestamp. The first of them is taken, as in
    /// the training.
    func frameIndex(atPlaybackTime time: TimeInterval) -> Int? {
        guard let last = frames.indices.last(where: { playbackTime(ofFrame: $0) <= time }) else {
            return frames.isEmpty ? nil : 0
        }
        return frames.firstIndex { $0.timestamp == frames[last].timestamp }
    }
}
