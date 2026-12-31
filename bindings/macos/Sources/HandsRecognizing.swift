// macOS HandsRecognizing — Vision-based (no TFLite / no MediaPipe dependency).
//
// Hand landmark detection is performed by VisionHandLandmarker, which wraps
// Apple's VNDetectHumanHandPoseRequest. This replaces the broken two-stage
// TFLite pipeline (palm_detection_full + hand_landmarks_detector).
//
// The clock, the hand slots and the frame callback work as in the iOS binding.

import Foundation
import AVFoundation
import CameraGesturesC

// MARK: - Error / Config / Callback types

public enum HandsRecognizingError: Error {
    case cameraNotAvailable
    case cameraPermissionNotDetermined
    case invalidConfiguration
    case initializationFailed
    case modelLoadFailed(String)
    /// The camera's current format cannot run at this many frames per second.
    case unsupportedFrameRate(Int)

    public var localizedDescription: String {
        switch self {
        case .cameraNotAvailable:            return "Camera not available or permission denied"
        case .cameraPermissionNotDetermined: return "Camera permission not yet determined"
        case .invalidConfiguration:          return "Invalid configuration"
        case .initializationFailed:          return "Initialization failed"
        case .modelLoadFailed(let m):        return "Model load failed: \(m)"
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
    /// Locks the camera to this rate. Nil lets the camera choose. The built-in
    /// camera of a Mac usually supports only 30.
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
}

/// A hand of one camera frame, with the slot the hand tracker gave it. A hand
/// keeps its slot, 0 or 1, while it is tracked.
public struct TrackedHand: Equatable {
    public let slot: Int
    public let shot: HandShot
}

/// The hands of one camera frame. `hands` is empty when no hand is in view.
public struct HandFrame {
    public let timestamp: TimeInterval
    public let hands: [TrackedHand]
    /// Width / height of the camera picture.
    public let pictureAspect: Float

    /// The joints of a hand as fractions of the picture's width and height, for
    /// drawing. A shot's own x has the scale of the models' pictures.
    public func picturePoints(of hand: TrackedHand) -> [CGPoint] {
        hand.shot.landmarks.map {
            CGPoint(x: CGFloat($0.x * VisionHandLandmarker.modelAspect / pictureAspect), y: CGFloat($0.y))
        }
    }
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

    private var config: HandsRecognizingConfig = .defaultConfig
    private var isRunning = false

    // C++ film buffer and hand tracker. The tracker is used on the camera queue
    // only and needs no reset: a slot is free again 200 ms after its hand was
    // last seen, which a camera restart always exceeds.
    private let recognizerRef: cg_hands_recognizer_ref
    private let trackerRef:    cg_hand_tracker_ref

    // Camera queue only.
    private let landmarker    = VisionHandLandmarker()
    private var missingJoints = MissingJoints()

    private let shotClock = ShotClock()

    /// Every camera frame, on the camera queue.
    public var handFrameCallback: HandFrameCallback?
    public var handfilmCallback: HandFilmCallback?

    private var captureSession:  AVCaptureSession?
    private var videoOutput:     AVCaptureVideoDataOutput?

    // MARK: Init

    public override init() {
        self.recognizerRef = cg_hands_recognizer_create()
        self.trackerRef    = cg_hand_tracker_create()
        super.init()
    }

    deinit {
        cg_hands_recognizer_destroy(recognizerRef)
        cg_hand_tracker_destroy(trackerRef)
    }

    // MARK: Configuration

    public func initialize(config: HandsRecognizingConfig = .defaultConfig) throws {
        self.config = config
        try setupCameraSession()
    }

    // MARK: Lifecycle

    /// Returns when the camera runs. Don't create a preview layer for `previewSession`
    /// before that: it changes the session, and a session that is changed on one
    /// thread while it starts on another crashes.
    public func start() async throws {
        guard !isRunning else { return }
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized: break
        case .notDetermined: throw HandsRecognizingError.cameraPermissionNotDetermined
        default: throw HandsRecognizingError.cameraNotAvailable
        }
        try applyTargetFPS()
        cg_hands_recognizer_reset(recognizerRef)
        guard let session = captureSession else { throw HandsRecognizingError.initializationFailed }
        // A session without audio runs on the host clock, also before it names its clock.
        shotClock.start(source: session.synchronizationClock ?? CMClockGetHostTimeClock())
        isRunning = true
        await withCheckedContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                session.startRunning()
                cont.resume()
            }
        }
    }

    public func stop() {
        stopKeepingClock()
        stopClock()
    }

    /// Stops the camera inside a run. The next `start()` continues the same
    /// clock.
    func stopKeepingClock() {
        isRunning = false
        captureSession?.stopRunning()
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

    /// The underlying AVCaptureSession — pass to CameraPreviewView for live video display.
    public var previewSession: AVCaptureSession? { captureSession }

    // MARK: Camera permission

    public static func requestCameraPermission() async -> Bool {
        await withCheckedContinuation { cont in
            AVCaptureDevice.requestAccess(for: .video) { cont.resume(returning: $0) }
        }
    }

    public func resetHandfilm() { cg_hands_recognizer_reset(recognizerRef) }

    public func harvestHandfilm() -> HandFilm {
        let ref = cg_hands_recognizer_harvest(recognizerRef)
        defer { cg_handfilm_destroy(ref) }
        return HandFilm(fromCRef: ref)
    }

    // MARK: Private — camera setup

    private func setupCameraSession() throws {
        let session = AVCaptureSession()
        session.beginConfiguration()
        session.sessionPreset = .medium

        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera],
            mediaType: .video,
            position: .front)
        guard let camera = discovery.devices.first
                           ?? AVCaptureDevice.default(for: .video) else {
            throw HandsRecognizingError.cameraNotAvailable
        }

        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw HandsRecognizingError.cameraNotAvailable }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        // Vision accepts kCVPixelFormatType_32BGRA natively.
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        guard session.canAddOutput(output) else { throw HandsRecognizingError.initializationFailed }
        session.addOutput(output)

        let queue = DispatchQueue(label: "com.cameragestures.macos.processing", qos: .userInitiated)
        output.setSampleBufferDelegate(self, queue: queue)

        session.commitConfiguration()
        captureSession = session
        videoOutput    = output
    }

    /// Sets the camera's frame durations from `targetFPS`.
    private func applyTargetFPS() throws {
        guard let device = (captureSession?.inputs.first as? AVCaptureDeviceInput)?.device else {
            throw HandsRecognizingError.initializationFailed
        }
        // An invalid time restores the format's default.
        var duration = CMTime.invalid
        if let fps = config.targetFPS {
            // Some cameras report a rate like 30.00003, and setting a duration
            // outside the reported range is a crash, so it is limited to the range.
            let rate = Double(fps)
            guard let range = device.activeFormat.videoSupportedFrameRateRanges.first(where: {
                $0.minFrameRate - 0.01 <= rate && rate <= $0.maxFrameRate + 0.01
            }) else { throw HandsRecognizingError.unsupportedFrameRate(fps) }
            duration = min(max(CMTime(value: 1, timescale: CMTimeScale(fps)), range.minFrameDuration),
                           range.maxFrameDuration)
        }
        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        device.activeVideoMinFrameDuration = duration
        device.activeVideoMaxFrameDuration = duration
    }

    // MARK: Per-frame processing

    /// Finds the hands of one frame, gives them their slots, and passes them to
    /// the film and to `handFrameCallback`.
    func process(_ pixelBuffer: CVPixelBuffer, timestamp: TimeInterval) {
        let found = (try? landmarker.detect(pixelBuffer, maximumHands: config.detectBothHands ? 2 : 1)) ?? []
        let tracked = found.compactMap { hand in hand.jointsForTracking.map { (hand, $0) } }
        var slots = [Int32](repeating: -1, count: tracked.count)
        if !tracked.isEmpty {
            let shots = tracked.map {
                HandShot(landmarks: $1, timestamp: timestamp, leftOrRight: $0.handedness).toCHandshot()
            }
            cg_hand_tracker_assign(trackerRef, shots, Int32(shots.count), &slots)
        }

        var hands: [TrackedHand] = []
        for (i, (hand, _)) in tracked.enumerated() where slots[i] >= 0 {
            guard let joints = missingJoints.fill(hand.joints, slot: Int(slots[i]), time: timestamp) else { continue }
            hands.append(TrackedHand(slot: Int(slots[i]),
                                     shot: HandShot(landmarks: joints, timestamp: timestamp,
                                                    leftOrRight: hand.handedness)))
        }
        cg_hands_recognizer_push_frame(recognizerRef, hands.map { $0.shot.toCHandshot() },
                                       hands.map { Int32($0.slot) }, Int32(hands.count), timestamp)
        handFrameCallback?(HandFrame(timestamp: timestamp, hands: hands,
                                     pictureAspect: pixelBuffer.aspect))
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension HandsRecognizing: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection)
    {
        guard isRunning, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        guard let timestamp = shotClock.time(atPTS: pts.seconds) else { return }
        process(pixelBuffer, timestamp: timestamp)
    }
}

// MARK: - HandFilm from cg_handfilm_ref

private extension HandFilm {
    init(fromCRef ref: cg_handfilm_ref?) {
        guard let ref else { self.init(); return }
        self.init(startTime: cg_handfilm_start_time(ref))
        let count = cg_handfilm_shot_count(ref)
        for i in 0..<count {
            var cShot = cg_handshot()
            guard cg_handfilm_get_shot(ref, i, &cShot) != 0 else { continue }
            addFrame(HandShot(fromCStruct: cShot))
        }
    }
}
