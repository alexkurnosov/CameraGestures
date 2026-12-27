// Plays one .cgsession on the session's own time axis.
//
// A session has two hands with uneven frame intervals, so the player keeps a
// playhead in seconds and looks up the shot that was current at that time.
//
// A hand is identified by its slot, which the library gives it and keeps while
// the hand is tracked. The shots are stored by MediaPipe's index, which can
// change when a hand leaves, so the slot of each shot is read from telemetry.
//
// With video, the video leads: while the playhead is inside the video and the
// video is shown, the playhead is read from the video's position. Shot time and
// video time differ by a constant. Elsewhere the playhead follows the wall clock.

#if CG_SESSION_CAPTURE

import Foundation
import Combine
import QuartzCore
import AVFoundation
import CameraGestures

@MainActor
final class SessionPlayer: NSObject, ObservableObject, Identifiable {

    /// Buckets in the overview, over the whole session.
    nonisolated static let overviewBuckets = 600
    /// A hand has no shots while it is out of view. A shot older than this is
    /// not shown, so a hand that left does not stay on screen.
    nonisolated static let staleAfter: TimeInterval = 0.2
    /// Shots kept in memory around the playhead.
    private static let windowSize = 256

    let name: String
    /// Seconds between the first and the last shot.
    let duration: TimeInterval
    /// The slots of the hands with shots, ascending.
    let hands: [Int]

    /// Playhead, in seconds from the first shot.
    @Published private(set) var time: TimeInterval = 0
    @Published private(set) var isPlaying = false
    /// The hand shown; nil shows every hand.
    @Published var handFilter: Int?
    /// One row per entry of `hands`: whether the hand has a shot in each bucket.
    let overview: [[Bool]]
    /// The library's decisions, on the playhead's time axis. Nil until loaded.
    @Published private(set) var layers: SessionLayers?

    enum ReplayState {
        case notRun, running, failed(String), done(ReplayResult)
    }

    struct ReplayResult: Sendable {
        let layers: SessionLayers
        /// On the playhead's time axis, in row order.
        let divergences: [Divergence]
        let rowCount: Int
        /// Names of the model files that differ from the recording.
        let differingModelFiles: [String]
    }

    struct Divergence: Sendable {
        let start: TimeInterval
        let end: TimeInterval
        let rowCount: Int
        let fields: SessionDivergence.Fields
    }

    /// The session run again through the library with the installed models.
    @Published private(set) var replay: ReplayState = .notRun
    /// The charts show the replayed decisions instead of the recorded ones.
    @Published var showsReplayed = false

    /// The layers the charts show.
    var shownLayers: SessionLayers? {
        if showsReplayed, case .done(let result) = replay { return result.layers }
        return layers
    }

    /// Nil when the session has no video.
    let video: SessionVideoInfo?
    let avPlayer: AVPlayer?
    @Published var showsVideo = true {
        didSet { if showsVideo != oldValue { seek(to: time) } }
    }
    /// The playhead positions the video covers. Nil until the video is loaded.
    @Published private(set) var videoRange: Range<TimeInterval>?
    /// Why the video could not be loaded; nil while loading or once loaded.
    @Published private(set) var videoError: String?

    private let reader: SessionReader
    private let url: URL
    /// The models a replay runs with: the ones installed now.
    private let modelFiles: SessionModelFiles
    private let startTime: TimeInterval
    private var displayLink: CADisplayLink?
    private var anchorWallTime: CFTimeInterval = 0
    private var anchorTime: TimeInterval = 0
    /// Where a shot is stored.
    private struct ShotPlace {
        /// On the playhead's time axis.
        let time: TimeInterval
        /// Counts the frames of the session, with and without this hand.
        let frame: Int
        let track: Int
        let index: Int
    }

    /// Per slot, every shot of the hand, in time order.
    private let places: [Int: [ShotPlace]]
    /// Per track, the shots kept around the playhead.
    private var windows: [Int: (first: Int, shots: [HandShot])] = [:]

    private var timing: VideoTiming?
    /// The video is playing and sets the playhead.
    private var videoDriving = false
    private var seekInFlight = false
    private var pendingSeek: CMTime?

    init(url: URL, modelFiles: SessionModelFiles) throws {
        let reader = try SessionReader(url: url)
        let range = reader.timeRange ?? 0...0
        let duration = range.upperBound - range.lowerBound
        let places = Self.shotPlaces(reader: reader, start: range.lowerBound)
        self.reader = reader
        self.url = url
        self.modelFiles = modelFiles
        self.name = url.deletingPathExtension().lastPathComponent
        self.startTime = range.lowerBound
        self.duration = duration
        self.places = places
        self.hands = places.keys.sorted()
        self.overview = hands.map { Self.overviewRow(places[$0]!, duration: duration) }
        if let video = reader.video, FileManager.default.fileExists(atPath: video.url.path) {
            self.video = video
            let avPlayer = AVPlayer(url: video.url)
            avPlayer.automaticallyWaitsToMinimizeStalling = false
            self.avPlayer = avPlayer
        } else {
            self.video = nil
            self.avPlayer = nil
        }
        super.init()

        let start = startTime
        Task {
            layers = await Task.detached {
                SessionLayers(url: url, start: start)
            }.value
        }
        if let video, let item = avPlayer?.currentItem {
            Task { await loadVideo(video, item: item) }
        }
    }

    // MARK: - Replay

    /// Runs the replay in the background. It loads its own copy of the models,
    /// so a running recognizer is not disturbed.
    func runReplay() {
        if case .running = replay { return }
        replay = .running
        let url = url, files = modelFiles, start = startTime
        Task {
            replay = await Task.detached { () -> ReplayState in
                do {
                    // A second reader, because a reader must stay on one thread.
                    let reader = try SessionReader(url: url)
                    let result = try SessionReplay(reader: reader, modelFiles: files)
                    let layers = SessionLayers(rows: result.rows, events: result.events,
                                               config: reader.config, hasPoseModel: reader.hasPoseModel,
                                               start: start)
                    let divergences = result.divergences.map {
                        Divergence(start: $0.start - start, end: $0.end - start,
                                   rowCount: $0.rowCount, fields: $0.fields)
                    }
                    return .done(ReplayResult(layers: layers, divergences: divergences,
                                              rowCount: result.rows.count,
                                              differingModelFiles: result.differingModelFiles))
                } catch SessionReplayError.failed(let message) {
                    return .failed(message)
                } catch {
                    return .failed("\(error)")
                }
            }.value
        }
    }

    // MARK: - Current shots

    /// The hands the hand filter shows.
    var shownHands: [Int] { handFilter.map { [$0] } ?? hands }

    /// The shown hands' shots at the playhead. A hand out of view has none.
    var currentShots: [(hand: Int, shot: HandShot)] {
        shownHands.compactMap { hand in currentShot(hand: hand).map { (hand, $0) } }
    }

    /// The hand's latest shot at or before the playhead.
    private func currentShot(hand: Int) -> HandShot? {
        guard let shots = places[hand],
              let last = SessionLayers.lastIndex(in: shots, atOrBefore: time, by: { $0.time }),
              time - shots[last].time <= Self.staleAfter else { return nil }
        return shot(track: shots[last].track, at: shots[last].index)
    }

    private func shot(track: Int, at index: Int) -> HandShot {
        if let window = windows[track],
           index >= window.first, index < window.first + window.shots.count {
            return window.shots[index - window.first]
        }
        let first = index - index % Self.windowSize
        let shots = reader.shots(track: track, from: first, count: Self.windowSize)
        windows[track] = (first, shots)
        return shots[index - first]
    }

    // MARK: - Video

    enum VideoState {
        case unavailable, failed, loading, hidden, outOfRange, showing
    }

    var videoState: VideoState {
        guard video != nil else { return .unavailable }
        guard videoError == nil else { return .failed }
        guard let videoRange else { return .loading }
        guard showsVideo else { return .hidden }
        return videoRange.contains(time) ? .showing : .outOfRange
    }

    private struct VideoTiming {
        /// The playhead at video time 0. Negative when the video starts first.
        let offset: TimeInterval
        let duration: TimeInterval

        func videoTime(atPlayhead t: TimeInterval) -> TimeInterval { t - offset }
        func playhead(atVideoTime v: TimeInterval) -> TimeInterval { v + offset }
    }

    private var usesVideo: Bool { timing != nil && showsVideo }

    private func loadVideo(_ video: SessionVideoInfo, item: AVPlayerItem) async {
        let duration: TimeInterval
        do {
            duration = try await item.asset.load(.duration).seconds
        } catch {
            videoError = "duration: \(error.localizedDescription)"
            return
        }
        guard duration > 0 else {
            videoError = "the video is empty"
            return
        }
        // Seeks before the item is ready do not show a frame. Polled, because
        // a KVO stream drops a change that arrives while no value is awaited,
        // and a short video became ready in that gap and was never seen.
        while item.status == .unknown {
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
        if item.status == .failed {
            videoError = item.error?.localizedDescription ?? "the player failed"
            return
        }
        let timing = VideoTiming(offset: video.anchorTimestamp - startTime, duration: duration)
        self.timing = timing
        videoRange = timing.playhead(atVideoTime: 0)..<timing.playhead(atVideoTime: duration)
        seek(to: time)
    }

    /// Exact seeks, one at a time. While one runs, a newer target waits and
    /// replaces any older one.
    private func seekVideo(toPlayhead t: TimeInterval) {
        guard let timing else { return }
        // A millisecond past the frame's own time, so rounding never lands on
        // the frame before it.
        let v = min(max(timing.videoTime(atPlayhead: t), 0), timing.duration) + 0.001
        let target = CMTime(seconds: v, preferredTimescale: 1_000_000)
        if seekInFlight {
            pendingSeek = target
        } else {
            startSeek(target)
        }
    }

    private func startSeek(_ target: CMTime) {
        seekInFlight = true
        avPlayer?.seek(to: target, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] _ in
            Task { @MainActor in self?.seekFinished() }
        }
    }

    private func seekFinished() {
        seekInFlight = false
        if let next = pendingSeek {
            pendingSeek = nil
            startSeek(next)
            return
        }
        guard isPlaying else { return }
        if usesVideo, videoRange?.contains(time) == true {
            avPlayer?.play()
            videoDriving = true
        } else {
            setAnchor()
        }
    }

    // MARK: - Transport

    func play() {
        guard !isPlaying, duration > 0 else { return }
        let link = CADisplayLink(target: self, selector: #selector(tick))
        link.add(to: .main, forMode: .common)
        displayLink = link
        isPlaying = true
        // Puts the video on the playhead's frame before either moves.
        seek(to: time >= duration ? 0 : time)
    }

    /// Also releases the display link, which holds the player.
    func pause() {
        if videoDriving, let timing, let avPlayer {
            time = min(timing.playhead(atVideoTime: avPlayer.currentTime().seconds), duration)
        }
        videoDriving = false
        avPlayer?.pause()
        displayLink?.invalidate()
        displayLink = nil
        isPlaying = false
    }

    func seek(to newTime: TimeInterval) {
        time = min(max(newTime, 0), duration)
        setAnchor()
        if videoDriving {
            videoDriving = false
            avPlayer?.pause()
        }
        if usesVideo { seekVideo(toPlayhead: time) }
    }

    private func setAnchor() {
        anchorWallTime = CACurrentMediaTime()
        anchorTime = time
    }

    @objc private func tick() {
        // The playhead waits while the video seeks, so the two start together.
        if seekInFlight {
            setAnchor()
            return
        }
        if videoDriving, let timing, let avPlayer {
            let v = avPlayer.currentTime().seconds
            if avPlayer.rate != 0, v < timing.duration {
                advance(to: timing.playhead(atVideoTime: v))
                return
            }
            // The video ended. The wall clock carries on from its last frame.
            videoDriving = false
            time = min(videoRange?.upperBound ?? time, duration)
            setAnchor()
        }
        // The playhead follows the wall clock, not the number of ticks, so a
        // slow frame does not slow the session down.
        let newTime = anchorTime + CACurrentMediaTime() - anchorWallTime
        advance(to: newTime)
        if isPlaying, usesVideo, videoRange?.contains(newTime) == true {
            // Entering the video. It takes over once it is on the frame.
            seekVideo(toPlayhead: newTime)
        }
    }

    private func advance(to newTime: TimeInterval) {
        if newTime >= duration {
            time = duration
            pause()
        } else {
            time = newTime
        }
    }

    // MARK: - Shot places and overview

    private static func shotPlaces(reader: SessionReader, start: TimeInterval) -> [Int: [ShotPlace]] {
        var places: [Int: [ShotPlace]] = [:]
        var next: [Int: Int] = [:]
        var frame = 0
        var frameTime: TimeInterval?
        for row in reader.allTelemetry() {
            // The hands of one frame share a timestamp.
            if row.timestamp != frameTime { frame += 1; frameTime = row.timestamp }
            let index = next[row.track, default: 0]
            next[row.track] = index + 1
            // Rows and shots reach disk together, but a torn file can lose one.
            guard let slot = row.slot, index < reader.shotCount(track: row.track) else { continue }
            places[slot, default: []].append(ShotPlace(time: row.timestamp - start, frame: frame,
                                                       track: row.track, index: index))
        }
        return places
    }

    /// In a short session a bucket is shorter than a frame interval, so the
    /// buckets between two consecutive frames with the hand are filled too.
    private static func overviewRow(_ shots: [ShotPlace], duration: TimeInterval) -> [Bool] {
        let scale = Double(overviewBuckets) / max(duration, .leastNonzeroMagnitude)
        var row = [Bool](repeating: false, count: overviewBuckets)
        var previous: (shot: ShotPlace, bucket: Int)?
        for shot in shots {
            let bucket = min(max(Int(shot.time * scale), 0), overviewBuckets - 1)
            var first = bucket
            if let previous, shot.frame <= previous.shot.frame + 1,
               shot.time - previous.shot.time <= staleAfter {
                first = previous.bucket
            }
            for filled in first...bucket { row[filled] = true }
            previous = (shot, bucket)
        }
        return row
    }
}

#endif
