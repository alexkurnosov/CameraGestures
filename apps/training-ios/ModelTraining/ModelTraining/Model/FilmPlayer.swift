import Foundation
import Combine
import QuartzCore
import CameraGestures

/// Plays one HandFilm at its recorded speed. Used by Hand Films and Reject
/// Corrections. The playhead is in seconds and follows the wall clock, and the
/// picture is the latest frame at or before it, so a gap between two frames
/// lasts as long as it did when the film was recorded.
@MainActor
final class FilmPlayer: NSObject, ObservableObject {

    @Published private(set) var film: HandFilm?
    /// Playhead, in seconds from the first frame.
    @Published private(set) var time: TimeInterval = 0
    @Published private(set) var isPlaying = false

    private var displayLink: CADisplayLink?
    private var anchorWallTime: CFTimeInterval = 0
    private var anchorTime: TimeInterval = 0

    var frameCount: Int { film?.frames.count ?? 0 }
    var duration: TimeInterval { film?.playbackDuration ?? 0 }
    var frameIndex: Int { film?.frameIndex(atPlaybackTime: time) ?? 0 }

    var points: [Point3D] {
        guard let film, !film.frames.isEmpty else { return [] }
        return film.frames[frameIndex].landmarks
    }

    /// Shows a film's first frame, paused.
    func load(_ film: HandFilm?) {
        pause()
        self.film = film
        time = 0
    }

    func play() {
        guard !isPlaying, duration > 0 else { return }
        if time >= duration { time = 0 }
        anchorWallTime = CACurrentMediaTime()
        anchorTime = time
        let link = CADisplayLink(target: self, selector: #selector(tick))
        link.add(to: .main, forMode: .common)
        displayLink = link
        isPlaying = true
    }

    /// Also releases the display link, which holds the player.
    func pause() {
        displayLink?.invalidate()
        displayLink = nil
        isPlaying = false
    }

    /// Moves the playhead and pauses.
    func seek(to newTime: TimeInterval) {
        pause()
        time = min(max(newTime, 0), duration)
    }

    @objc private func tick() {
        time = min(anchorTime + CACurrentMediaTime() - anchorWallTime, duration)
        if time >= duration { pause() }
    }
}
