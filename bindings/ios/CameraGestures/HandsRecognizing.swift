// Stage 3: HandsRecognizing Swift wrapper.
// Public API is identical to the V1 HandsRecognizingModule so Training App v2
// compiles without source changes after the pod swap.
//
// Differences from V1:
// - Film buffer is managed by cg_hands_recognizer_ref (C ABI in the XCFramework).
// - harvestHandfilm() / resetHandfilm() delegate to the C layer.
// - No other behavioral changes.

import Foundation
import AVFoundation
import UIKit
import MediaPipeTasksVision
import CameraGesturesC

// MARK: - Error / Config / Callback types (mirror V1 Types.swift)

public enum HandsRecognizingError: Error {
    case cameraNotAvailable
    case cameraPermissionNotDetermined
    case invalidConfiguration
    case initializationFailed
    case processingError
    /// The camera's current format cannot run at this many frames per second.
    case unsupportedFrameRate(Int)

    public var localizedDescription: String {
        switch self {
        case .cameraNotAvailable:            return "Camera not available or permission denied"
        case .cameraPermissionNotDetermined: return "Camera permission not yet requested — call requestCameraPermission() first"
        case .invalidConfiguration:          return "Invalid configuration"
        case .initializationFailed:          return "Initialization failed"
        case .processingError:               return "Processing error"
        case .unsupportedFrameRate(let fps): return "The camera does not support \(fps) fps. Choose another Target FPS."
        }
    }
}

// Without this, a caller that holds a plain `Error` gets the system's generic text.
extension HandsRecognizingError: LocalizedError {
    public var errorDescription: String? { localizedDescription }
}

public struct HandsRecognizingConfig {
    public let cameraIndex:              Int
    /// Locks the camera to this rate. Nil lets the camera choose, which lowers
    /// the rate in low light.
    public var targetFPS:                Int?
    public let detectBothHands:          Bool
    public let minDetectionConfidence:   Float
    public let minTrackingConfidence:    Float
    public let handfilmMaxDuration:      TimeInterval

    public init(
        cameraIndex:            Int          = 0,
        targetFPS:              Int?         = nil,
        detectBothHands:        Bool         = true,
        minDetectionConfidence: Float        = 0.5,
        minTrackingConfidence:  Float        = 0.5,
        handfilmMaxDuration:    TimeInterval = 2.0
    ) {
        self.cameraIndex            = cameraIndex
        self.targetFPS              = targetFPS
        self.detectBothHands        = detectBothHands
        self.minDetectionConfidence = minDetectionConfidence
        self.minTrackingConfidence  = minTrackingConfidence
        self.handfilmMaxDuration    = handfilmMaxDuration
    }

    public static let defaultConfig = HandsRecognizingConfig()

    public func getHandLandmarkerOptions() -> HandLandmarkerOptions {
        let options = HandLandmarkerOptions()
        let baseOptions = BaseOptions()
        // hand_landmarker.task lives in CameraGesturesAssets.bundle (resource_bundles in podspec).
        // Search order: framework bundle → named asset bundle → any .bundle sidecar (fallback).
        let frameworkBundle = Bundle(for: HandsRecognizing.self)
        let assetsBundleURL =
            frameworkBundle.url(forResource: "CameraGesturesAssets", withExtension: "bundle")
            ?? Bundle.main.url(forResource: "CameraGesturesAssets", withExtension: "bundle")
        let taskPath: String? =
            assetsBundleURL.flatMap { Bundle(url: $0) }?
                .path(forResource: "hand_landmarker", ofType: "task")
            ?? frameworkBundle.path(forResource: "hand_landmarker", ofType: "task")
            ?? Bundle.main.path(forResource: "hand_landmarker", ofType: "task")
        if let modelPath = taskPath {
            baseOptions.modelAssetPath = modelPath
        } else {
            print("[HandsRecognizing] WARNING: hand_landmarker.task not found in any bundle")
        }
        options.baseOptions          = baseOptions
        options.numHands             = detectBothHands ? 2 : 1
        options.minHandDetectionConfidence = minDetectionConfidence
        options.minTrackingConfidence       = minTrackingConfidence
        options.minHandPresenceConfidence   = minDetectionConfidence
        options.runningMode                 = .liveStream
        return options
    }
}

/// See `HandsRecognizing.getCameraExposure()`. Durations in seconds.
public struct CameraExposure: Equatable {
    public let exposureDuration: Double
    public let iso: Float
    /// 1 / nominal frame rate.
    public let minFrameDuration: Double
    /// The longest frame auto-exposure may use.
    public let maxFrameDuration: Double
}

/// A hand of one camera frame, with the slot the hand tracker gave it. A hand
/// keeps its slot, 0 or 1, while it is tracked.
public struct TrackedHand: Equatable {
    public let slot: Int
    /// MediaPipe's per-frame hand index, which a session records as the track.
    public let mediaPipeIndex: Int
    public let shot: HandShot
}

/// The hands of one camera frame. `hands` is empty when no hand is in view.
public struct HandFrame {
    public let timestamp: TimeInterval
    public let hands: [TrackedHand]
    /// Capture timestamp of the frame (seconds).
    let pts: Double
}

public typealias HandFrameCallback = (HandFrame) -> Void
public typealias HandFilmCallback  = (HandFilm) -> Void

// MARK: - ShotClock

/// The clock of shots, timers and session events: the camera's steady clock,
/// shifted by one calendar reading so that its values still look like dates.
/// The system corrects the calendar clock while the app runs, and a shot
/// stamped from it would make a movement look faster or slower than it was.
private final class ShotClock {
    private let lock = NSLock()
    private var running: (source: CMClock, offset: Double)?

    /// Keeps the current offset if the clock is already running, so a camera
    /// restart inside one run does not move the time.
    func start(source: CMClock) {
        lock.lock()
        defer { lock.unlock() }
        guard running == nil else { return }
        running = (source, Date().timeIntervalSince1970 - CMClockGetTime(source).seconds)
    }

    func stop() {
        lock.lock()
        defer { lock.unlock() }
        running = nil
    }

    /// The calendar time while stopped, which is what `start` continues from.
    func now() -> TimeInterval {
        lock.lock()
        defer { lock.unlock() }
        guard let running else { return Date().timeIntervalSince1970 }
        return CMClockGetTime(running.source).seconds + running.offset
    }

    /// Nil while stopped.
    func time(atPTS pts: Double) -> TimeInterval? {
        lock.lock()
        defer { lock.unlock() }
        return running.map { pts + $0.offset }
    }
}

// MARK: - HandsRecognizing

public class HandsRecognizing: NSObject {

    // MARK: Properties

    private var config: HandsRecognizingConfig
    private var isRunning = false

    // C++ film buffer and hand tracker. The tracker is used on MediaPipe's
    // result queue only and needs no reset: a slot is free again 200 ms after
    // its hand was last seen, which a camera restart always exceeds.
    private let recognizerRef: cg_hands_recognizer_ref
    private let trackerRef:    cg_hand_tracker_ref

    // Callbacks
    /// Every camera frame, on MediaPipe's result queue.
    public var handFrameCallback: HandFrameCallback?
    public var handfilmCallback: HandFilmCallback?

    #if CG_SESSION_CAPTURE
    // Non-nil while a session records video. Set and read on the camera queue.
    private var sessionVideoWriter: SessionVideoWriter?
    #endif

    private let shotClock = ShotClock()

    // MediaPipe reports a result by the whole millisecond the frame was
    // submitted with, so the frame's exact times are kept under it until the
    // result arrives. Written on the camera queue, read on MediaPipe's.
    private let frameTimesLock = NSLock()
    private var frameTimesByMs: [Int: (timestamp: TimeInterval, pts: Double)] = [:]

    // MediaPipe
    private var landmarker: HandLandmarker?

    // Frame-cadence instrumentation (always on; cheap, read only on demand)
    private let frameRateMonitor = FrameRateMonitor()

    // Camera
    private var captureSession:  AVCaptureSession?
    private var videoOutput:     AVCaptureVideoDataOutput?
    private var processingQueue: DispatchQueue?

    // MARK: Initialization

    public override init() {
        self.config        = .init(detectBothHands: false)
        self.recognizerRef = cg_hands_recognizer_create()
        self.trackerRef    = cg_hand_tracker_create()
        super.init()
    }

    deinit {
        cg_hands_recognizer_destroy(recognizerRef)
        cg_hand_tracker_destroy(trackerRef)
    }

    // MARK: Configuration

    public func initialize(config: HandsRecognizingConfig) throws {
        self.config = config

        guard config.minDetectionConfidence >= 0.0 && config.minDetectionConfidence <= 1.0 else {
            throw HandsRecognizingError.invalidConfiguration
        }
        guard config.minTrackingConfidence >= 0.0 && config.minTrackingConfidence <= 1.0 else {
            throw HandsRecognizingError.invalidConfiguration
        }

        var options = config.getHandLandmarkerOptions()
        options.handLandmarkerLiveStreamDelegate = self

        do {
            landmarker = try HandLandmarker(options: options)
        } catch {
            print("HandLandmarker init error: \(error)")
        }

        try setupCameraSession()
    }

    // MARK: Lifecycle

    public func start() throws {
        guard !isRunning else { return }

        let cameraStatus = AVCaptureDevice.authorizationStatus(for: .video)
        switch cameraStatus {
        case .authorized:         break
        case .notDetermined:      throw HandsRecognizingError.cameraPermissionNotDetermined
        default:                  throw HandsRecognizingError.cameraNotAvailable
        }

        try applyTargetFPS()
        cg_hands_recognizer_reset(recognizerRef)
        frameRateMonitor.reset()
        try startCameraCapture()
    }

    public func stop() {
        stopKeepingClock()
        stopClock()
    }

    /// Stops the camera inside a run. The next `start()` continues the same
    /// clock, so one run has one difference between shot time and PTS.
    func stopKeepingClock() {
        isRunning = false
        stopCameraCapture()
        cg_hands_recognizer_reset(recognizerRef)
    }

    func stopClock() { shotClock.stop() }

    /// The current time on the clock of `HandShot.timestamp`.
    func now() -> TimeInterval { shotClock.now() }

    public var isTracking: Bool { isRunning }
    public func getConfig() -> HandsRecognizingConfig { config }

    /// See `HandsRecognizingConfig.targetFPS`. A change takes effect the next
    /// time the camera starts.
    public var targetFPS: Int? {
        get { config.targetFPS }
        set { config.targetFPS = newValue }
    }

    // MARK: Frame-cadence instrumentation

    /// Cadence of the landmark path since the last `start()`.
    ///
    /// Safe to call from any thread; intended for a debug readout or a
    /// before/after comparison across builds.
    public func getFrameRateStats() -> FrameRateStats { frameRateMonitor.snapshot() }

    /// Restarts the measurement window without restarting the camera.
    public func resetFrameRateStats() { frameRateMonitor.reset() }

    /// The camera's exposure right now. In low light auto-exposure lengthens
    /// each frame, up to `maxFrameDuration`, so the camera delivers fewer
    /// frames than its nominal rate. Nil before the camera is set up.
    public func getCameraExposure() -> CameraExposure? {
        guard let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device else {
            return nil
        }
        return CameraExposure(exposureDuration: device.exposureDuration.seconds,
                              iso:              device.iso,
                              minFrameDuration: device.activeVideoMinFrameDuration.seconds,
                              maxFrameDuration: device.activeVideoMaxFrameDuration.seconds)
    }

    // MARK: Camera utilities

    public static func requestCameraPermission() async -> Bool {
        await withCheckedContinuation { continuation in
            AVCaptureDevice.requestAccess(for: .video) { granted in
                continuation.resume(returning: granted)
            }
        }
    }

    public static func isCameraAvailable() -> Bool {
        !AVCaptureDevice.devices(for: .video).isEmpty
    }

    public static func getAvailableCameras() -> [AVCaptureDevice] {
        AVCaptureDevice.devices(for: .video)
    }

    // MARK: Private — camera setup

    private func setupCameraSession() throws {
        captureSession = AVCaptureSession()
        guard let captureSession else { throw HandsRecognizingError.initializationFailed }

        captureSession.beginConfiguration()
        captureSession.sessionPreset = .medium

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else {
            throw HandsRecognizingError.cameraNotAvailable
        }

        let cameraInput = try AVCaptureDeviceInput(device: camera)
        guard captureSession.canAddInput(cameraInput) else {
            throw HandsRecognizingError.cameraNotAvailable
        }
        captureSession.addInput(cameraInput)

        videoOutput = AVCaptureVideoDataOutput()
        guard let videoOutput else { throw HandsRecognizingError.initializationFailed }

        videoOutput.alwaysDiscardsLateVideoFrames = false
        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]

        guard captureSession.canAddOutput(videoOutput) else {
            throw HandsRecognizingError.initializationFailed
        }
        captureSession.addOutput(videoOutput)

        processingQueue = DispatchQueue(label: "com.cameragestures.processing", qos: .userInitiated)
        videoOutput.setSampleBufferDelegate(self, queue: processingQueue)

        captureSession.commitConfiguration()
    }

    /// Sets the camera's frame durations from `targetFPS`. `start()` calls it,
    /// and so does a session recorder, which describes the camera before it starts.
    func applyTargetFPS() throws {
        guard let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device else {
            throw HandsRecognizingError.initializationFailed
        }
        if let fps = config.targetFPS {
            let supported = device.activeFormat.videoSupportedFrameRateRanges.contains {
                $0.minFrameRate <= Double(fps) && Double(fps) <= $0.maxFrameRate
            }
            guard supported else { throw HandsRecognizingError.unsupportedFrameRate(fps) }
        }
        // An invalid time restores the format's default.
        let duration = config.targetFPS.map { CMTime(value: 1, timescale: CMTimeScale($0)) } ?? .invalid
        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        device.activeVideoMinFrameDuration = duration
        device.activeVideoMaxFrameDuration = duration
    }

    private func startCameraCapture() throws {
        guard let captureSession else { throw HandsRecognizingError.initializationFailed }
        // A session without audio runs on the host clock, also before it names its clock.
        shotClock.start(source: captureSession.synchronizationClock ?? CMClockGetHostTimeClock())
        isRunning = true
        DispatchQueue.global(qos: .userInitiated).async { captureSession.startRunning() }
    }

    private func stopCameraCapture() {
        captureSession?.stopRunning()
    }

    // MARK: Private — MediaPipe result conversion

    private func convertMediaPipeResults(_ result: HandLandmarkerResult, timestamp: TimeInterval, framePTS: Double) {
        var shots:   [HandShot] = []
        var indices: [Int]      = []
        for (handIndex, landmarks) in result.landmarks.enumerated() {
            let pts = landmarks.map { Point3D(x: $0.x, y: $0.y, z: $0.z ?? 0.0) }

            // MediaPipe occasionally returns an all-zero detection; it is no
            // hand, so it is dropped and does not count as one.
            let wrist = pts[0], lm9 = pts[9]
            let dx = lm9.x - wrist.x, dy = lm9.y - wrist.y, dz = lm9.z - wrist.z
            if dx*dx + dy*dy + dz*dz < 1e-12 { continue }

            let handedness: LeftOrRight
            if handIndex < result.handedness.count,
               let first = result.handedness[handIndex].first,
               let name  = first.categoryName {
                handedness = name.lowercased() == "left" ? .left : .right
            } else {
                handedness = .right
            }
            shots.append(HandShot(landmarks: pts, timestamp: timestamp, leftOrRight: handedness))
            indices.append(handIndex)
        }

        let cShots = shots.map { $0.toCStruct() }
        var slots  = [Int32](repeating: -1, count: cShots.count)
        if !cShots.isEmpty {
            cg_hand_tracker_assign(trackerRef, cShots, Int32(cShots.count), &slots)
        }
        cg_hands_recognizer_push_frame(recognizerRef, cShots, slots, Int32(cShots.count), timestamp)

        var hands: [TrackedHand] = []
        for (i, shot) in shots.enumerated() where slots[i] >= 0 {
            hands.append(TrackedHand(slot: Int(slots[i]), mediaPipeIndex: indices[i], shot: shot))
            frameRateMonitor.noteShot(timestamp: timestamp, isAbsent: false)
        }
        if hands.isEmpty { frameRateMonitor.noteShot(timestamp: timestamp, isAbsent: true) }
        handFrameCallback?(HandFrame(timestamp: timestamp, hands: hands, pts: framePTS))
    }

    private func noteFrameTimes(timestamp: TimeInterval, pts: Double, ms: Int) {
        frameTimesLock.lock()
        frameTimesByMs[ms] = (timestamp, pts)
        frameTimesLock.unlock()
    }

    private func takeFrameTimes(ms: Int) -> (timestamp: TimeInterval, pts: Double)? {
        frameTimesLock.lock()
        defer { frameTimesLock.unlock() }
        let times = frameTimesByMs[ms]
        // Frames MediaPipe dropped never get a result; their entries go here.
        frameTimesByMs = frameTimesByMs.filter { $0.key > ms }
        return times
    }

    #if CG_SESSION_CAPTURE
    /// The camera as configured, for a session manifest.
    func sessionCameraInfo() -> (preset: String?, width: Int32, height: Int32, fps: Double, position: Int32) {
        let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device
        var width: Int32 = 0, height: Int32 = 0, fps = 0.0
        if let device {
            let size = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
            width  = size.width
            height = size.height
            let frame = device.activeVideoMinFrameDuration.seconds
            if frame.isFinite, frame > 0 { fps = 1.0 / frame }
        }
        let position: cg_camera_position
        switch device?.position {
        case .front?: position = CG_CAMERA_POSITION_FRONT
        case .back?:  position = CG_CAMERA_POSITION_BACK
        default:      position = CG_CAMERA_POSITION_UNKNOWN
        }
        return (captureSession?.sessionPreset.rawValue, width, height, fps, Int32(position.rawValue))
    }

    /// The frames a session video would store, as the camera is set up and as
    /// the device is held now.
    func sessionVideoFormat() throws -> SessionVideoFormat {
        guard let videoOutput,
              let connection = videoOutput.connection(with: .video),
              let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device,
              let settings = videoOutput.recommendedVideoSettingsForAssetWriter(writingTo: .mov),
              let width = settings[AVVideoWidthKey] as? Int,
              let height = settings[AVVideoHeightKey] as? Int
        else { throw SessionCaptureError.startFailed("the camera is not set up, so its video format is unknown") }

        // The system knows which rotation levels the picture; older systems
        // have no equivalent, and a guessed rotation would misplace the overlay.
        guard #available(iOS 17.0, *) else {
            throw SessionCaptureError.startFailed("recording video needs iOS 17 or later")
        }
        let upright = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
            .videoRotationAngleForHorizonLevelCapture
        // The connection has already applied its own angle to the frames.
        let remaining = Int((upright - connection.videoRotationAngle).rounded())
        return SessionVideoFormat(width: Int32(width), height: Int32(height),
                                  rotationDegrees: Int32(((remaining % 360) + 360) % 360),
                                  mirrored: connection.isVideoMirrored)
    }

    /// Starts writing the camera frames to `url`. Frames arrive once the camera runs.
    func startSessionVideo(at url: URL, format: SessionVideoFormat) throws {
        let writer = try SessionVideoWriter(url: url, format: format)
        processingQueue?.sync { sessionVideoWriter = writer }
    }

    /// What the video writer has to tell the session since the last call.
    func takeSessionVideoNotes() -> [SessionVideoNote] {
        // Reading the reference off the camera queue is safe here: both this and
        // `finishSessionVideo` run on the recognizer's pipeline queue.
        sessionVideoWriter?.takeNotes() ?? []
    }

    /// Why the video file can no longer be written (e.g. the disk is full),
    /// or nil while it can. Called on the recognizer's pipeline queue, like
    /// `takeSessionVideoNotes`.
    func sessionVideoFailure() -> String? {
        sessionVideoWriter?.failure
    }

    /// Closes the video file, if one is being written, and returns the last notes.
    func finishSessionVideo() -> [SessionVideoNote] {
        var writer: SessionVideoWriter?
        processingQueue?.sync {
            writer = sessionVideoWriter
            sessionVideoWriter = nil
        }
        return writer?.finish(at: now()) ?? []
    }
    #endif
}

// MARK: - Convenience extensions

extension HandsRecognizing {

    public func startWithDefaultConfig() throws {
        try initialize(config: .defaultConfig)
        try start()
    }

    public func getCurrentHandfilm() -> HandFilm {
        // Peek without harvesting: harvest + push back is not ideal;
        // for debug use only. Use harvestHandfilm() for production.
        let ref = cg_hands_recognizer_harvest(recognizerRef)
        defer { cg_handfilm_destroy(ref) }
        return HandFilm(fromCRef: ref)
    }

    public func resetHandfilm() {
        cg_hands_recognizer_reset(recognizerRef)
    }

    public func harvestHandfilm() -> HandFilm {
        let ref = cg_hands_recognizer_harvest(recognizerRef)
        defer { cg_handfilm_destroy(ref) }
        return HandFilm(fromCRef: ref)
    }
}

// MARK: - HandLandmarkerLiveStreamDelegate

extension HandsRecognizing: HandLandmarkerLiveStreamDelegate {
    public func handLandmarker(
        _ handLandmarker: HandLandmarker,
        didFinishDetection result: HandLandmarkerResult?,
        timestampInMilliseconds: Int,
        error: Error?)
    {
        if let error {
            print("MediaPipe detection error: \(error)")
            return
        }
        if let result {
            frameRateMonitor.noteLandmarkerResult()
            guard let times = takeFrameTimes(ms: timestampInMilliseconds) else { return }
            convertMediaPipeResults(result, timestamp: times.timestamp, framePTS: times.pts)
        }
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension HandsRecognizing: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection)
    {
        guard isRunning,
              let landmarker,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        guard let timestamp = shotClock.time(atPTS: pts.seconds) else { return }
        frameRateMonitor.noteCameraFrame()
        do {
            let mpImage = try MPImage(pixelBuffer: pixelBuffer)
            let ms      = Int((timestamp * 1000).rounded())
            noteFrameTimes(timestamp: timestamp, pts: pts.seconds, ms: ms)
            #if CG_SESSION_CAPTURE
            sessionVideoWriter?.append(pixelBuffer, pts: pts, timestamp: timestamp)
            #endif
            try landmarker.detectAsync(image: mpImage, timestampInMilliseconds: ms)
        } catch {
            print("Frame processing error: \(error)")
        }
    }

    public func captureOutput(
        _ output: AVCaptureOutput,
        didDrop sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection)
    {
        frameRateMonitor.noteCameraDrop()
    }
}

// MARK: - HandShot ↔ cg_handshot conversion

private extension HandShot {
    func toCStruct() -> cg_handshot {
        var c       = cg_handshot()
        c.timestamp = self.timestamp
        c.handedness = self.leftOrRight == .left  ? CG_HAND_LEFT  :
                       self.leftOrRight == .right ? CG_HAND_RIGHT : CG_HAND_UNKNOWN
        c.is_absent  = self.isAbsent ? 1 : 0
        withUnsafeMutableBytes(of: &c.landmarks) { buf in
            let typed = buf.bindMemory(to: cg_point3d.self)
            for (i, pt) in self.landmarks.prefix(21).enumerated() {
                typed[i] = cg_point3d(x: pt.x, y: pt.y, z: pt.z)
            }
        }
        return c
    }
}

// MARK: - HandFilm from cg_handfilm_ref

private extension HandFilm {
    init(fromCRef ref: cg_handfilm_ref?) {
        guard let ref else { self.init(); return }
        let startTime = cg_handfilm_start_time(ref)
        self.init(startTime: startTime)
        let count = cg_handfilm_shot_count(ref)
        for i in 0..<count {
            var cShot = cg_handshot()
            guard cg_handfilm_get_shot(ref, i, &cShot) != 0 else { continue }
            addFrame(HandShot(fromCStruct: cShot))
        }
    }
}

private extension HandShot {
    init(fromCStruct c: cg_handshot) {
        var pts: [Point3D] = []
        pts.reserveCapacity(21)
        withUnsafeBytes(of: c.landmarks) { buf in
            let typed = buf.bindMemory(to: cg_point3d.self)
            for pt in typed { pts.append(Point3D(x: pt.x, y: pt.y, z: pt.z)) }
        }
        self.init(
            landmarks:    pts,
            timestamp:    c.timestamp,
            leftOrRight:  c.handedness == CG_HAND_LEFT ? .left :
                          c.handedness == CG_HAND_RIGHT ? .right : .unknown,
            isAbsent:     c.is_absent != 0
        )
    }
}
