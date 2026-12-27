// Stage 5: HandGestureRecognizing Swift binding.
// Public API is identical to the V1 HandGestureRecognizingFramework so Training App v2
// compiles without source changes after the pod swap in Stage 5.
//
// Threading: all C++ calls are serialised on `pipelineQueue` — exactly as V1 did
// with its private `handshotQueue`.
//
// Timer model: a DispatchSourceTimer ticks `cg_recognizer_tick_timers` every 10 ms
// while the gate is running, replacing the Swift Structured Concurrency Tasks used
// in V1.

import Foundation
import UIKit
import CameraGesturesC

// MARK: - Re-export types that V1 HandGestureRecognizingFramework exposed

// HandGestureRecognizingConfig, MotionGateConfig, HoldsConfig, MotionGateState,
// DetectedGesture, GestureRecognizingStats, GestureRecognizingStatus,
// HoldsTelemetry, and all callback typedefs are declared below, matching the
// V1 Types.swift from HandGestureRecognizingFramework verbatim.

// --------------------------------------------------------------------------
// MARK: - Configuration
// --------------------------------------------------------------------------

/// The default parameters, defined only in the C library.
@usableFromInline
let coreDefaults = cg_recognizer_default_config()

/// The energy thresholds are in hand sizes per second.
public struct MotionGateConfig {
    public let tOpen:      Float
    public let kOpenMs:    TimeInterval
    public let tClose:     Float
    public let kCloseMs:   TimeInterval
    public let cooldownMs: TimeInterval

    public init(tOpen:      Float        = coreDefaults.motion_gate.t_open,
                kOpenMs:    TimeInterval = coreDefaults.motion_gate.k_open_ms,
                tClose:     Float        = coreDefaults.motion_gate.t_close,
                kCloseMs:   TimeInterval = coreDefaults.motion_gate.k_close_ms,
                cooldownMs: TimeInterval = coreDefaults.motion_gate.cooldown_ms) {
        self.tOpen      = tOpen
        self.kOpenMs    = kOpenMs
        self.tClose     = tClose
        self.kCloseMs   = kCloseMs
        self.cooldownMs = cooldownMs
    }

    public static let defaultConfig = MotionGateConfig()
}

public struct HoldsConfig {
    public let tHold:              Float
    public let kHoldMs:            TimeInterval
    public let smoothKMs:          TimeInterval
    public let tCommitMs:          TimeInterval
    public let tMinBufferMs:       TimeInterval
    public let tauPoseConfidence:  Float
    public let tauPhase3Confidence: Float

    public init(tHold:              Float        = coreDefaults.holds.t_hold,
                kHoldMs:            TimeInterval = coreDefaults.holds.k_hold_ms,
                smoothKMs:          TimeInterval = coreDefaults.holds.smooth_k_ms,
                tCommitMs:          TimeInterval = coreDefaults.holds.t_commit_ms,
                tMinBufferMs:       TimeInterval = coreDefaults.holds.t_min_buffer_ms,
                tauPoseConfidence:  Float        = coreDefaults.holds.tau_pose_confidence,
                tauPhase3Confidence: Float       = coreDefaults.holds.tau_phase3_confidence) {
        self.tHold              = tHold
        self.kHoldMs            = kHoldMs
        self.smoothKMs          = smoothKMs
        self.tCommitMs          = tCommitMs
        self.tMinBufferMs       = tMinBufferMs
        self.tauPoseConfidence  = tauPoseConfidence
        self.tauPhase3Confidence = tauPhase3Confidence
    }

    public static let defaultConfig = HoldsConfig()
}

public struct HandGestureRecognizingConfig {
    public let handsRecognizingConfig: HandsRecognizingConfig
    public let gestureModelConfig:     GestureModelConfig
    public let enableRealTimeProcessing: Bool
    /// The longest cycle, counted from the shot that opened the gate.
    public let gestureBufferMs:        TimeInterval
    public let confidenceThreshold:    Float
    public let motionGateConfig:       MotionGateConfig?
    public let holdsConfig:            HoldsConfig?
    public let retainLandmarksForReview: Bool

    public init(handsRecognizingConfig: HandsRecognizingConfig = .defaultConfig,
                gestureModelConfig:     GestureModelConfig     = .defaultConfig,
                enableRealTimeProcessing: Bool = true,
                gestureBufferMs:        TimeInterval = coreDefaults.gesture_buffer_ms,
                confidenceThreshold:    Float = coreDefaults.confidence_threshold,
                motionGateConfig:       MotionGateConfig? = nil,
                holdsConfig:            HoldsConfig?      = nil,
                retainLandmarksForReview: Bool = false) {
        self.handsRecognizingConfig    = handsRecognizingConfig
        self.gestureModelConfig        = gestureModelConfig
        self.enableRealTimeProcessing  = enableRealTimeProcessing
        self.gestureBufferMs           = gestureBufferMs
        self.confidenceThreshold       = confidenceThreshold
        self.motionGateConfig          = motionGateConfig
        self.holdsConfig               = holdsConfig
        self.retainLandmarksForReview  = retainLandmarksForReview
    }

    public static let defaultConfig = HandGestureRecognizingConfig()
}

// --------------------------------------------------------------------------
// MARK: - Status
// --------------------------------------------------------------------------

public enum MotionGateState: Equatable {
    case closed, open
    public var displayName: String { self == .open ? "Open" : "Closed" }
}

public enum GestureRecognizingStatus: Equatable {
    case idle, initializing, running, paused, pausedForCorrection, stopping
    case error(String)
    public var isActive: Bool { self == .running }
    public var displayName: String {
        switch self {
        case .idle:                return "Idle"
        case .initializing:        return "Initializing"
        case .running:             return "Running"
        case .paused:              return "Paused"
        case .pausedForCorrection: return "Paused for Correction"
        case .stopping:            return "Stopping"
        case .error:               return "Error"
        }
    }
}

// --------------------------------------------------------------------------
// MARK: - Data types
// --------------------------------------------------------------------------

public struct DetectedGesture {
    public let prediction:          GesturePrediction
    public let handfilm:            HandFilm
    public let handedness:          LeftOrRight
    public let detectionTimestamp:  TimeInterval
    public let processingLatency:   TimeInterval
    public let candidateSetSize:    Int?
    /// The slot of the hand that made the gesture.
    public let slot:                Int

    public init(prediction:         GesturePrediction,
                handfilm:           HandFilm,
                handedness:         LeftOrRight,
                detectionTimestamp: TimeInterval = Date().timeIntervalSince1970,
                processingLatency:  TimeInterval = 0,
                candidateSetSize:   Int?         = nil,
                slot:               Int          = 0) {
        self.prediction         = prediction
        self.handfilm           = handfilm
        self.handedness         = handedness
        self.detectionTimestamp = detectionTimestamp
        self.processingLatency  = processingLatency
        self.candidateSetSize   = candidateSetSize
        self.slot               = slot
    }
}

public struct GestureRecognizingStats {
    public let totalGesturesDetected:   Int
    public let averageProcessingLatency: TimeInterval
    public let averageConfidence:        Float
    public let gesturesByType:          [String: Int]
    public let uptime:                  TimeInterval
    public let fps:                     Float

    public init(totalGesturesDetected:   Int           = 0,
                averageProcessingLatency: TimeInterval  = 0,
                averageConfidence:        Float         = 0,
                gesturesByType:          [String: Int]  = [:],
                uptime:                  TimeInterval   = 0,
                fps:                     Float          = 0) {
        self.totalGesturesDetected   = totalGesturesDetected
        self.averageProcessingLatency = averageProcessingLatency
        self.averageConfidence       = averageConfidence
        self.gesturesByType          = gesturesByType
        self.uptime                  = uptime
        self.fps                     = fps
    }
}

public struct HoldsTelemetry: Equatable {
    /// The slot of the hand that made the hold.
    public let slot:                Int
    public let lastPoseId:          Int?
    public let lastPoseLabel:       String?
    public let lastPoseConfidence:  Float?
    public let lastPoseKind:        String?
    public let observedSequence:    [Int]
    public let matchedGesture:      String?
    public let repShot:             HandShot?
    public let normalizedCoords:    [Float]?

    public init(slot:               Int     = 0,
                lastPoseId:         Int?    = nil,
                lastPoseLabel:      String? = nil,
                lastPoseConfidence: Float?  = nil,
                lastPoseKind:       String? = nil,
                observedSequence:   [Int]   = [],
                matchedGesture:     String? = nil,
                repShot:            HandShot? = nil,
                normalizedCoords:   [Float]?  = nil) {
        self.slot               = slot
        self.lastPoseId         = lastPoseId
        self.lastPoseLabel      = lastPoseLabel
        self.lastPoseConfidence = lastPoseConfidence
        self.lastPoseKind       = lastPoseKind
        self.observedSequence   = observedSequence
        self.matchedGesture     = matchedGesture
        self.repShot            = repShot
        self.normalizedCoords   = normalizedCoords
    }
}

// --------------------------------------------------------------------------
// MARK: - Errors
// --------------------------------------------------------------------------

public enum HandGestureRecognizingError: Error {
    case notInitialized
    case alreadyRunning
    case notRunning
    case handsRecognizingError(Error)
    case gestureModelError(Error)
    case configurationError(String)
    case cameraPermissionDenied
    case processingError(String)
}

// --------------------------------------------------------------------------
// MARK: - Callback typedefs
// --------------------------------------------------------------------------

public typealias GestureDetectionCallback    = (DetectedGesture) -> Void
/// The tracked hands of one camera frame; empty when no hand is in view.
public typealias HandTrackingUpdateCallback  = ([TrackedHand]) -> Void
public typealias StatusChangeCallback        = (GestureRecognizingStatus) -> Void
/// (slot, gate state, buffer count) of one hand.
public typealias MotionGateUpdateCallback    = (Int, MotionGateState, Int) -> Void
public typealias HoldsModeTelemetryCallback  = (HoldsTelemetry) -> Void

// --------------------------------------------------------------------------
// MARK: - HandGestureRecognizing
// --------------------------------------------------------------------------

public class HandGestureRecognizing {

    // MARK: Public callbacks

    public var gestureDetectionCallback:    GestureDetectionCallback?
    public var handTrackingUpdateCallback:  HandTrackingUpdateCallback?
    public var statusChangeCallback:        StatusChangeCallback?
    public var motionGateUpdateCallback:    MotionGateUpdateCallback?
    public var holdsModeTelemetryCallback:  HoldsModeTelemetryCallback?
    /// Every camera frame, on MediaPipe's result queue.
    public var handFrameCallback:           HandFrameCallback?
    public var handfilmCallback:            HandFilmCallback?
    #if CG_SESSION_CAPTURE
    /// Called on the main thread when a session ends on its own (low disk
    /// space, failed write) while the recognizer keeps running.
    public var sessionCaptureStoppedCallback: ((SessionCaptureStopReason) -> Void)?
    #endif

    // MARK: Runtime flags

    public var gateEnabled: Bool {
        get { _gateEnabled }
        set {
            _gateEnabled = newValue
            pipelineQueue.async { [weak self] in
                guard let self else { return }
                cg_recognizer_set_gate_enabled(self.recognizerRef, newValue ? 1 : 0)
            }
        }
    }

    public var bypassPhase2Filter: Bool {
        get { _bypassPhase2 }
        set {
            _bypassPhase2 = newValue
            pipelineQueue.async { [weak self] in
                guard let self else { return }
                cg_recognizer_set_bypass_phase2(self.recognizerRef, newValue ? 1 : 0)
            }
        }
    }

    // MARK: Properties

    private var config: HandGestureRecognizingConfig
    private var handsRecognizer: HandsRecognizing
    private var gestureModel: GestureModel

    private var isInitialized = false
    private var isRunning     = false
    private var startTime: TimeInterval = 0

    // C++ recognizer handle
    private var recognizerRef: cg_recognizer_ref?

    // Serial pipeline queue (same role as V1 handshotQueue)
    private let pipelineQueue = DispatchQueue(
        label: "com.cameragestures.pipeline", qos: .userInteractive)

    // Timer tick for T_commit / T_min_buffer
    private var timerSource: DispatchSourceTimer?

    // Stats
    private var detectedGestures:  [DetectedGesture]  = []
    private var processingTimes:   [TimeInterval]      = []
    private var confidenceScores:  [Float]             = []
    private var recentHandshots:   [HandShot]          = []

    // Cooldown (main thread)
    private var cooldown = CooldownQueue<DetectedGesture>()
    private var cooldownGen: Int = 0

    #if CG_SESSION_CAPTURE
    // Session capture (pipelineQueue only). Non-nil while a session is recorded.
    private var sessionRecorderRef: cg_session_recorder_ref?
    private var sessionBundleURL: URL?
    private var sessionMinimumFreeBytes: Int64 = 0
    /// Shot timestamp of the last free-space check.
    private var sessionLastSpaceCheck: Double = 0
    #endif

    private var _gateEnabled  = false
    private var _bypassPhase2 = false

    private var currentStatus: GestureRecognizingStatus = .idle {
        didSet {
            #if CG_SESSION_CAPTURE
            recordSessionEvent("status_changed", ["status": currentStatus.sessionEventName])
            #endif
            DispatchQueue.main.async { [weak self] in
                self?.statusChangeCallback?(self?.currentStatus ?? .idle)
            }
        }
    }

    // MARK: Initialisation

    public init() {
        self.config          = .defaultConfig
        self.handsRecognizer = HandsRecognizing()
        self.gestureModel    = GestureModel()
    }

    public init(config: HandGestureRecognizingConfig) {
        self.config          = config
        self.handsRecognizer = HandsRecognizing()
        self.gestureModel    = GestureModel(config: config.gestureModelConfig)
    }

    deinit {
        stopTimerTick()
        #if CG_SESSION_CAPTURE
        endSessionCaptureOnQueue()
        #endif
        if let ref = recognizerRef { cg_recognizer_destroy(ref) }
    }

    // MARK: Configuration

    public func initialize(config: HandGestureRecognizingConfig? = nil) async throws {
        guard !isInitialized else { return }
        currentStatus = .initializing
        if let c = config { self.config = c }

        do {
            try handsRecognizer.initialize(config: self.config.handsRecognizingConfig)
            setupHandsRecognizingCallbacks()
            try gestureModel.initialize(config: self.config.gestureModelConfig)
            buildRecognizer()
            isInitialized = true
            currentStatus = .idle
        } catch {
            currentStatus = .error(error.localizedDescription)
            throw HandGestureRecognizingError.configurationError(error.localizedDescription)
        }
    }

    // MARK: Lifecycle

    public func start() async throws {
        guard isInitialized else { throw HandGestureRecognizingError.notInitialized }
        guard !isRunning     else { throw HandGestureRecognizingError.alreadyRunning }
        guard await HandsRecognizing.requestCameraPermission() else {
            throw HandGestureRecognizingError.cameraPermissionDenied
        }
        do {
            currentStatus = .initializing
            try handsRecognizer.start()
            isRunning = true
            startTime = handsRecognizer.now()
            resetStats()
            startTimerTick()
            currentStatus = .running
        } catch {
            currentStatus = .error(error.localizedDescription)
            throw HandGestureRecognizingError.handsRecognizingError(error)
        }
    }

    public func stop() {
        guard isRunning else { return }
        currentStatus = .stopping
        handsRecognizer.stopKeepingClock()
        stopTimerTick()
        isRunning = false
        currentStatus = .idle
        #if CG_SESSION_CAPTURE
        // A session spans one prediction run.
        stopSessionCapture()
        #endif
        // Last, because the events above are still on the run's clock.
        handsRecognizer.stopClock()
    }

    public func pause() {
        guard isRunning else { return }
        handsRecognizer.stopKeepingClock()
        stopTimerTick()
        currentStatus = .paused
    }

    public func resume() async throws {
        guard currentStatus == .paused else { return }
        try handsRecognizer.start()
        startTimerTick()
        currentStatus = .running
    }

    public func pauseForCorrection() {
        guard isRunning else { return }
        handsRecognizer.stopKeepingClock()
        stopTimerTick()
        currentStatus = .pausedForCorrection
    }

    public func resumeFromCorrection() async throws {
        guard currentStatus == .pausedForCorrection else { return }
        try handsRecognizer.start()
        startTimerTick()
        pipelineQueue.async { [weak self] in
            guard let self, let ref = self.recognizerRef else { return }
            cg_recognizer_reset_gate(ref)
        }
        recordSessionEvent("gate_reset", ["reason": "correction"])
        currentStatus = .running
    }

    // MARK: Stats / state

    public func getStatus()     -> GestureRecognizingStatus { currentStatus }
    public func getConfig()     -> HandGestureRecognizingConfig { config }
    public var  isReady: Bool   { isInitialized && gestureModel.isLoaded }
    public var  isActive: Bool  { isRunning && currentStatus.isActive }

    public func getStatistics() -> GestureRecognizingStats {
        let uptime  = isRunning ? handsRecognizer.now() - startTime : 0
        let avgLat  = processingTimes.isEmpty  ? 0 : processingTimes.reduce(0,+) / Double(processingTimes.count)
        let avgConf = confidenceScores.isEmpty ? 0 : confidenceScores.reduce(0,+) / Float(confidenceScores.count)
        var byType: [String: Int] = [:]
        for g in detectedGestures { byType[g.prediction.gestureName, default: 0] += 1 }
        let fps = uptime > 0 ? Float(recentHandshots.count) / Float(uptime) : 0
        return GestureRecognizingStats(
            totalGesturesDetected:   detectedGestures.count,
            averageProcessingLatency: avgLat,
            averageConfidence:       avgConf,
            gesturesByType:          byType,
            uptime:                  uptime,
            fps:                     fps)
    }

    /// Cadence of the landmark path since recognition last started.
    ///
    /// Motion energy is per second, but a drop in this rate still leaves the
    /// gate and Phase 3 fewer shots to decide on. Use it to compare a build
    /// against a known baseline.
    public func getFrameRateStats() -> FrameRateStats { handsRecognizer.getFrameRateStats() }

    /// Restarts the cadence measurement window without restarting the camera.
    public func resetFrameRateStats() { handsRecognizer.resetFrameRateStats() }

    /// The camera's exposure right now; see `HandsRecognizing.getCameraExposure()`.
    public func getCameraExposure() -> CameraExposure? { handsRecognizer.getCameraExposure() }

    /// See `HandsRecognizing.targetFPS`. `initialize` sets it from the config.
    public var targetFPS: Int? {
        get { handsRecognizer.targetFPS }
        set { handsRecognizer.targetFPS = newValue }
    }

    public func getRecentGestures(limit: Int = 10) -> [DetectedGesture] {
        Array(detectedGestures.suffix(limit))
    }

    public func clearHistory() { resetStats() }

    // MARK: Model management

    /// - Parameter gestureIds: the server's class list for this model (from the
    ///   `gesture_ids.json` sidecar), in the model's output order. Passed
    ///   straight through to the loader — it defines how output indices map to
    ///   gestures, so it must not be sorted or added to on the way.
    public func loadModel(from path: String, gestureIds: [String] = []) throws {
        try gestureModel.loadModel(from: path, gestureIds: gestureIds)
        pipelineQueue.async { [weak self] in
            guard let self, let ref = self.recognizerRef else { return }
            cg_recognizer_set_gesture_model(ref, self.gestureModel.modelRef)
        }
    }

    public func loadPoseModel(tflitePath: String, manifestPath: String) throws {
        try gestureModel.loadPoseModel(tflitePath: tflitePath, manifestPath: manifestPath)
        // Rebuild recognizer so PrefixMatcher picks up the new manifest.
        pipelineQueue.async { [weak self] in self?.rebuildRecognizerOnQueue() }
    }

    /// Run pose inference on a single shot. Pass allScores: true to get softmax
    /// probabilities for every class (indexed by position in class_labels).
    public func predictPoseFromShot(_ shot: HandShot, allScores: Bool = false) throws -> PosePrediction? {
        try gestureModel.predictPoseFromShot(shot, allScores: allScores)
    }

    public func resetHandfilm() { handsRecognizer.resetHandfilm() }
    public func harvestHandfilm() -> HandFilm { handsRecognizer.harvestHandfilm() }

    public func updateConfig(_ newConfig: HandGestureRecognizingConfig) throws {
        let wasRunning = isRunning
        if wasRunning { stop() }
        self.config = newConfig
        try handsRecognizer.initialize(config: newConfig.handsRecognizingConfig)
        try gestureModel.initialize(config: newConfig.gestureModelConfig)
        buildRecognizer()
        if wasRunning { Task { try await start() } }
    }

    public func resetGateState() {
        pipelineQueue.async { [weak self] in
            guard let self, let ref = self.recognizerRef else { return }
            cg_recognizer_reset_gate(ref)
        }
        recordSessionEvent("gate_reset", ["reason": "external"])
    }

    // MARK: Convenience

    public func quickStart() async throws {
        try await initialize()
        try await start()
    }

    // MARK: - Private: build C++ recognizer

    private func buildRecognizer() {
        #if CG_SESSION_CAPTURE
        // The recorder is attached to the recognizer that is about to go.
        endSessionCaptureOnQueue()
        #endif
        if let old = recognizerRef { cg_recognizer_destroy(old); recognizerRef = nil }

        var c = coreDefaults
        c.gate_enabled        = config.motionGateConfig != nil ? 1 : 0
        c.gesture_buffer_ms   = config.gestureBufferMs
        c.confidence_threshold = config.confidenceThreshold

        if let mg = config.motionGateConfig {
            c.motion_gate.t_open     = mg.tOpen
            c.motion_gate.k_open_ms  = mg.kOpenMs
            c.motion_gate.t_close    = mg.tClose
            c.motion_gate.k_close_ms = mg.kCloseMs
            c.motion_gate.cooldown_ms = mg.cooldownMs
        }
        if let h = config.holdsConfig {
            c.holds_enabled              = 1
            c.holds.t_hold               = h.tHold
            c.holds.k_hold_ms            = h.kHoldMs
            c.holds.smooth_k_ms          = h.smoothKMs
            c.holds.t_commit_ms          = h.tCommitMs
            c.holds.t_min_buffer_ms      = h.tMinBufferMs
            c.holds.tau_pose_confidence  = h.tauPoseConfidence
            c.holds.tau_phase3_confidence = h.tauPhase3Confidence
        }
        c.retain_landmarks_for_review = config.retainLandmarksForReview ? 1 : 0

        recognizerRef = cg_recognizer_create(&c, gestureModel.modelRef)
        wireCallbacks()
    }

    private func rebuildRecognizerOnQueue() {
        buildRecognizer()
    }

    private func wireCallbacks() {
        guard let ref = recognizerRef else { return }

        // Gesture callback
        let selfPtr = Unmanaged.passRetained(self)
        cg_recognizer_set_gesture_callback(ref, { ctx, predPtr, film, candidateSize, slot in
            guard let ctx, let predPtr else { return }
            let hgr = Unmanaged<HandGestureRecognizing>.fromOpaque(ctx).takeUnretainedValue()
            hgr.handleGestureDetected(predPtr: predPtr, film: film,
                                      candidateSetSize: Int(candidateSize), slot: Int(slot))
        }, selfPtr.toOpaque())

        // Gate update callback
        cg_recognizer_set_gate_update_callback(ref, { ctx, slot, gateOpen, count in
            guard let ctx else { return }
            let hgr = Unmanaged<HandGestureRecognizing>.fromOpaque(ctx).takeUnretainedValue()
            let state: MotionGateState = gateOpen != 0 ? .open : .closed
            DispatchQueue.main.async { hgr.motionGateUpdateCallback?(Int(slot), state, Int(count)) }
        }, selfPtr.toOpaque())

        // Holds telemetry callback
        cg_recognizer_set_holds_telemetry_callback(ref, { ctx, slot, poseId, conf, seqPtr, seqLen, matchedPtr, repShotPtr, normCoordsPtr, normCoordsLen in
            guard let ctx else { return }
            let hgr = Unmanaged<HandGestureRecognizing>.fromOpaque(ctx).takeUnretainedValue()
            var seq: [Int] = []
            if let p = seqPtr { seq = (0..<Int(seqLen)).map { Int(p[$0]) } }
            let matched = matchedPtr.flatMap { String(cString: $0).nilIfEmpty() }
            let repShot: HandShot? = repShotPtr.map { HandShot(fromCStruct: $0.pointee) }
            let normalizedCoords: [Float]? = normCoordsPtr.map { ptr in
                (0..<Int(normCoordsLen)).map { ptr[$0] }
            }
            let telemetry = HoldsTelemetry(
                slot:               Int(slot),
                lastPoseId:         Int(poseId),
                lastPoseLabel:      nil,
                lastPoseConfidence: conf,
                lastPoseKind:       nil,
                observedSequence:   seq,
                matchedGesture:     matched,
                repShot:            repShot,
                normalizedCoords:   normalizedCoords)
            DispatchQueue.main.async { hgr.holdsModeTelemetryCallback?(telemetry) }
        }, selfPtr.toOpaque())

        // Release the retained reference when done wiring — the C++ side holds a raw
        // pointer, so we keep the Swift object alive through the recognizer's lifetime.
        // The deinit destroys the C++ recognizer before releasing self, which is safe.
        selfPtr.release()
    }

    // MARK: - Private: camera callbacks

    private func setupHandsRecognizingCallbacks() {
        handsRecognizer.handFrameCallback = { [weak self] frame in
            self?.handleFrame(frame)
            self?.handFrameCallback?(frame)
        }
        handsRecognizer.handfilmCallback = { [weak self] film in
            self?.handfilmCallback?(film)
            // In gate mode, recognition fires from the C++ pipeline — not from handfilms.
        }
    }

    /// Feeds every hand of the frame to the recognizer with its slot, or one
    /// absent shot when no hand is in view.
    private func handleFrame(_ frame: HandFrame) {
        pipelineQueue.async { [weak self] in
            guard let self else { return }
            let shots: [(shot: HandShot, slot: Int32, track: Int32)] = frame.hands.isEmpty
                ? [(HandShot.absent(timestamp: frame.timestamp), -1, -1)]
                : frame.hands.map { ($0.shot, Int32($0.slot), Int32($0.mediaPipeIndex)) }
            for entry in shots {
                self.recentHandshots.append(entry.shot)
                if self.recentHandshots.count > 30 { // only for the stats
                    self.recentHandshots.removeFirst()
                }
            }
            DispatchQueue.main.async { self.handTrackingUpdateCallback?(frame.hands) }

            guard let ref = self.recognizerRef else { return }
            for entry in shots {
                var c = entry.shot.toCHandshot()
                #if CG_SESSION_CAPTURE
                if let recorder = self.sessionRecorderRef {
                    self.recordVideoNotes(self.handsRecognizer.takeSessionVideoNotes(), to: recorder)
                    // Before process_shot, so the row and events the shot produces
                    // are attributed to its track.
                    var recorded = cg_session_shot(shot: c, pts: frame.pts,
                                                   track_index: entry.track, has_pts: 1)
                    cg_session_recorder_record_shot(recorder, &recorded)
                    self.endSessionCaptureIfNeeded(recorder, at: entry.shot.timestamp)
                }
                #endif
                cg_recognizer_process_shot(ref, &c, entry.slot)
            }
        }
    }

    // MARK: - Private: gesture received from C++ pipeline

    private func handleGestureDetected(predPtr: UnsafePointer<cg_gesture_prediction>,
                                        film: cg_handfilm_ref?,
                                        candidateSetSize: Int,
                                        slot: Int) {
        // Called on pipelineQueue from the C++ callback.
        let t0 = handsRecognizer.now()
        let pred = GesturePrediction(fromCStruct: predPtr.pointee)
        let handfilm = handfilmFromRef(film)
        let handedness = handfilm.frames.first?.leftOrRight ?? .unknown
        let now = handsRecognizer.now()
        let detected = DetectedGesture(
            prediction:         pred,
            handfilm:           handfilm,
            handedness:         handedness,
            detectionTimestamp: now,
            processingLatency:  now - t0,
            candidateSetSize:   candidateSetSize >= 0 ? candidateSetSize : nil,
            slot:               slot)

        let cooldownSec = (config.motionGateConfig?.cooldownMs ?? 1000) / 1000.0
        Task { @MainActor [weak self] in
            self?.emitOrQueueGated(detected, cooldown: cooldownSec)
        }
    }

    // MARK: - Private: cooldown (MainActor)

    @MainActor
    private func emitOrQueueGated(_ gesture: DetectedGesture, cooldown duration: TimeInterval) {
        let now = handsRecognizer.now()
        switch cooldown.submit(gesture, id: gesture.prediction.gestureId, slot: gesture.slot,
                               now: now, cooldown: duration) {
        case .emit:
            processDetectedGesture(gesture)
            scheduleCooldownExpiry(after: duration, gesture: gesture)
        case .queued(let suppressed):
            // A gesture that was waiting for the window to end is discarded
            // when another arrives in the same window.
            if let suppressed {
                recordSessionEvent("gesture_suppressed", [
                    "gesture_id":  suppressed.prediction.gestureId,
                    "confidence":  Double(suppressed.prediction.confidence),
                    "detected_at": suppressed.detectionTimestamp,
                    "slot":        suppressed.slot,
                    "replaced_by": gesture.prediction.gestureId,
                ])
            }
        case .dropped:
            recordSessionEvent("gesture_suppressed", [
                "gesture_id":  gesture.prediction.gestureId,
                "confidence":  Double(gesture.prediction.confidence),
                "detected_at": gesture.detectionTimestamp,
                "slot":        gesture.slot,
                "reason":      "same_gesture_other_hand",
            ])
        }
    }

    @MainActor
    private func scheduleCooldownExpiry(after duration: TimeInterval, gesture: DetectedGesture) {
        cooldownGen += 1
        let gen = cooldownGen
        recordSessionEvent("cooldown_started", [
            "duration":   duration,
            "gesture_id": gesture.prediction.gestureId,
        ])
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(duration * 1_000_000_000))
            self?.cooldownExpired(generation: gen)
        }
    }

    @MainActor
    private func cooldownExpired(generation: Int) {
        guard generation == cooldownGen else { return }
        recordSessionEvent("cooldown_expired")
        guard let g = cooldown.expire(now: handsRecognizer.now()) else { return }
        processDetectedGesture(g)
        scheduleCooldownExpiry(after: cooldown.duration, gesture: g)
    }

    @MainActor
    private func processDetectedGesture(_ gesture: DetectedGesture) {
        detectedGestures.append(gesture)
        processingTimes.append(gesture.processingLatency)
        confidenceScores.append(gesture.prediction.confidence)
        if detectedGestures.count > 1000 { detectedGestures.removeFirst(detectedGestures.count - 1000) }
        gestureDetectionCallback?(gesture)
    }

    // MARK: - Private: timer tick

    private func startTimerTick() {
        let src = DispatchSource.makeTimerSource(queue: pipelineQueue)
        src.schedule(deadline: .now(), repeating: .milliseconds(10))
        src.setEventHandler { [weak self] in
            guard let self, let ref = self.recognizerRef else { return }
            _ = cg_recognizer_tick_timers(ref, self.handsRecognizer.now())
        }
        src.resume()
        timerSource = src
    }

    private func stopTimerTick() {
        timerSource?.cancel()
        timerSource = nil
    }

    // MARK: - Private: helpers

    /// Adds a binding event to the session being recorded, if there is one.
    /// Compiles to nothing without CG_SESSION_CAPTURE.
    private func recordSessionEvent(_ event: String, _ fields: [String: Any] = [:]) {
        #if CG_SESSION_CAPTURE
        let t = handsRecognizer.now()
        pipelineQueue.async { [weak self] in
            guard let self, let recorder = self.sessionRecorderRef else { return }
            let json = (try? JSONSerialization.data(withJSONObject: fields))
                .flatMap { String(data: $0, encoding: .utf8) }
            cg_session_recorder_append_binding_event(recorder, t, event, json)
        }
        #endif
    }

    private func resetStats() {
        detectedGestures.removeAll()
        processingTimes.removeAll()
        confidenceScores.removeAll()
        recentHandshots.removeAll()
    }

    private func handfilmFromRef(_ ref: cg_handfilm_ref?) -> HandFilm {
        guard let ref else { return HandFilm() }
        let count = cg_handfilm_shot_count(ref)
        var film = HandFilm(startTime: cg_handfilm_start_time(ref))
        for i in 0..<count {
            var shot = cg_handshot()
            if cg_handfilm_get_shot(ref, i, &shot) != 0 {
                film.addFrame(HandShot(fromCStruct: shot))
            }
        }
        return film
    }
}

// --------------------------------------------------------------------------
// MARK: - Session capture
// --------------------------------------------------------------------------

#if CG_SESSION_CAPTURE
// The recognizer's side of SessionRecorder (SessionRecorder.swift), which is
// the public API.
extension HandGestureRecognizing {

    /// Creates the bundle and starts recording into it. The session ends at
    /// `stopSessionCapture()`, at `stop()`, or when the recognizer is rebuilt.
    func startSessionCapture(bundlePath: String,
                             modelFiles: SessionModelFiles,
                             includesVideo: Bool,
                             minimumFreeBytes: Int64,
                             extra: [String: String]) throws {
        guard isInitialized else { throw SessionCaptureError.recognizerNotInitialized }
        let bundleURL = URL(fileURLWithPath: bundlePath)
        // The bundle does not exist yet, so ask about the folder it goes into.
        if let free = freeBytes(at: bundleURL.deletingLastPathComponent()), free < minimumFreeBytes {
            throw SessionCaptureError.notEnoughSpace(availableBytes: free, minimumBytes: minimumFreeBytes)
        }
        // Before anything is created, so a camera that cannot record leaves no bundle.
        try handsRecognizer.applyTargetFPS()
        let videoFormat = try includesVideo ? handsRecognizer.sessionVideoFormat() : nil

        let strings = CStrings()
        let info = Bundle.main.infoDictionary
        let appVersion = [info?["CFBundleShortVersionString"], info?["CFBundleVersion"]]
            .compactMap { $0 as? String }.joined(separator: " ")
        var system = utsname()
        uname(&system)
        let deviceModel = withUnsafeBytes(of: &system.machine) {
            String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        let os = ProcessInfo.processInfo.operatingSystemVersion
        let camera = handsRecognizer.sessionCameraInfo()

        var extra = extra
        extra["target_fps"] = handsRecognizer.targetFPS.map(String.init) ?? "auto"
        var pairs = extra.sorted { $0.key < $1.key }.map {
            cg_session_kv(key: strings.make($0.key), value: strings.make($0.value))
        }
        var provenance = cg_session_provenance(
            app_version:  strings.make(appVersion),
            device_model: strings.make(deviceModel),
            os_version:   strings.make("iOS \(os.majorVersion).\(os.minorVersion).\(os.patchVersion)"),
            camera: cg_session_camera_info(preset: strings.make(camera.preset),
                                           width: camera.width, height: camera.height,
                                           fps: camera.fps, position: camera.position),
            video: cg_session_video_info(has_video: videoFormat == nil ? 0 : 1,
                                         width: videoFormat?.width ?? 0,
                                         height: videoFormat?.height ?? 0,
                                         rotation_degrees: videoFormat?.rotationDegrees ?? 0,
                                         mirrored: videoFormat?.mirrored == true ? 1 : 0,
                                         has_anchor: 0, anchor_pts: 0, anchor_timestamp: 0),
            extra: nil, n_extra: Int32(pairs.count))
        var files = cg_session_model_files(
            gesture_model: strings.make(modelFiles.gestureModel?.path),
            gesture_ids:   strings.make(modelFiles.gestureIds?.path),
            pose_model:    strings.make(modelFiles.poseModel?.path),
            pose_manifest: strings.make(modelFiles.poseManifest?.path),
            preprocessor:  strings.make(modelFiles.preprocessor?.path))

        // The structs point into `strings`, so it must outlive the start call.
        try withExtendedLifetime(strings) { try pipelineQueue.sync {
            guard sessionRecorderRef == nil else { throw SessionCaptureError.alreadyRecording }
            guard let recorder = cg_session_recorder_create(bundlePath) else {
                throw SessionCaptureError.startFailed("cannot create a recorder for \(bundlePath)")
            }
            let started = pairs.withUnsafeMutableBufferPointer { buffer -> Int32 in
                provenance.extra = UnsafePointer(buffer.baseAddress)
                return cg_session_recorder_start(recorder, recognizerRef, &provenance, &files)
            }
            guard started != 0 else {
                let reason = String(cString: cg_session_recorder_last_error(recorder))
                cg_session_recorder_destroy(recorder)
                throw SessionCaptureError.startFailed(reason)
            }
            if let videoFormat {
                do {
                    try handsRecognizer.startSessionVideo(
                        at: URL(fileURLWithPath: bundlePath).appendingPathComponent("video.mov"),
                        format: videoFormat)
                } catch {
                    // The user agreed to a session with video, so one without is not started.
                    cg_session_recorder_destroy(recorder)
                    try? FileManager.default.removeItem(atPath: bundlePath)
                    throw error
                }
            }
            sessionRecorderRef      = recorder
            sessionBundleURL        = bundleURL
            sessionMinimumFreeBytes = minimumFreeBytes
            sessionLastSpaceCheck   = 0
        } }
    }

    /// Finalises the session. Does nothing when none is being recorded.
    func stopSessionCapture() {
        pipelineQueue.sync { endSessionCaptureOnQueue() }
    }

    var isCapturingSession: Bool {
        pipelineQueue.sync { sessionRecorderRef != nil }
    }

    /// Writes the video writer's notes as binding events. `video_started` also
    /// carries the pair of times that ties the video clock to the shot clock.
    fileprivate func recordVideoNotes(_ notes: [SessionVideoNote], to recorder: cg_session_recorder_ref) {
        for note in notes {
            if note.event == "video_started", let pts = note.fields["pts"] as? Double {
                cg_session_recorder_set_video_anchor(recorder, pts, note.timestamp)
            }
            let json = (try? JSONSerialization.data(withJSONObject: note.fields))
                .flatMap { String(data: $0, encoding: .utf8) }
            cg_session_recorder_append_binding_event(recorder, note.timestamp, note.event, json)
        }
    }

    /// Ends the session on its own when a write has failed or free space is
    /// below the limit, and tells the app why. Free space is checked once a
    /// second of shot time. Pipeline queue, after the shot is recorded.
    fileprivate func endSessionCaptureIfNeeded(_ recorder: cg_session_recorder_ref, at timestamp: Double) {
        var reason: SessionCaptureStopReason?
        var fields: [String: Any] = [:]
        if cg_session_recorder_is_recording(recorder) == 0 {
            let error = String(cString: cg_session_recorder_last_error(recorder))
            reason = .writeFailed(error)
            fields = ["reason": "write_failed", "error": error]
        } else if let error = handsRecognizer.sessionVideoFailure() {
            reason = .writeFailed("video: \(error)")
            fields = ["reason": "write_failed", "error": "video: \(error)"]
        } else if timestamp - sessionLastSpaceCheck >= 1, let url = sessionBundleURL {
            sessionLastSpaceCheck = timestamp
            if let free = freeBytes(at: url), free < sessionMinimumFreeBytes {
                reason = .lowDiskSpace(availableBytes: free)
                fields = ["reason": "low_disk_space", "available_bytes": free,
                          "minimum_bytes": sessionMinimumFreeBytes]
            }
        }
        guard let reason else { return }

        // Lost when the recorder itself has failed; kept otherwise.
        let json = (try? JSONSerialization.data(withJSONObject: fields))
            .flatMap { String(data: $0, encoding: .utf8) }
        cg_session_recorder_append_binding_event(recorder, timestamp, "capture_stopped", json)
        endSessionCaptureOnQueue()
        DispatchQueue.main.async { [weak self] in self?.sessionCaptureStoppedCallback?(reason) }
    }

    fileprivate func endSessionCaptureOnQueue() {
        guard let recorder = sessionRecorderRef else { return }
        sessionRecorderRef = nil
        sessionBundleURL   = nil
        recordVideoNotes(handsRecognizer.finishSessionVideo(), to: recorder)
        cg_session_recorder_destroy(recorder) // stops first: flushes and finalises the manifest
    }
}

/// Bytes free on the volume that holds `url`: the space writes can use now,
/// not counting caches the system could clear. nil when the system cannot say.
private func freeBytes(at url: URL) -> Int64? {
    // A URL caches resource values until its run loop turns. The pipeline queue
    // has no run loop, so a reused URL would return its first number forever.
    (try? URL(fileURLWithPath: url.path).resourceValues(forKeys: [.volumeAvailableCapacityKey]))?
        .volumeAvailableCapacity.map(Int64.init)
}

/// C strings that live as long as this object, for filling C structs.
final class CStrings {
    private var pointers: [UnsafeMutablePointer<CChar>] = []

    func make(_ string: String?) -> UnsafePointer<CChar>? {
        guard let string, let copy = strdup(string) else { return nil }
        pointers.append(copy)
        return UnsafePointer(copy)
    }

    deinit { pointers.forEach { free($0) } }
}

private extension GestureRecognizingStatus {
    var sessionEventName: String {
        switch self {
        case .idle:                return "idle"
        case .initializing:        return "initializing"
        case .running:             return "running"
        case .paused:              return "paused"
        case .pausedForCorrection: return "paused_for_correction"
        case .stopping:            return "stopping"
        case .error:               return "error"
        }
    }
}
#endif

// --------------------------------------------------------------------------
// MARK: - Helpers
// --------------------------------------------------------------------------

private extension HandShot {
    func toCHandshot() -> cg_handshot {
        var c        = cg_handshot()
        c.timestamp  = self.timestamp
        c.handedness = self.leftOrRight == .left  ? CG_HAND_LEFT
                     : self.leftOrRight == .right ? CG_HAND_RIGHT : CG_HAND_UNKNOWN
        c.is_absent  = self.isAbsent ? 1 : 0
        withUnsafeMutableBytes(of: &c.landmarks) { buf in
            let typed = buf.bindMemory(to: cg_point3d.self)
            for (i, pt) in self.landmarks.prefix(21).enumerated() {
                typed[i] = cg_point3d(x: pt.x, y: pt.y, z: pt.z)
            }
        }
        return c
    }

    init(fromCStruct c: cg_handshot) {
        var lms: [Point3D] = []
        withUnsafeBytes(of: c.landmarks) { buf in
            let typed = buf.bindMemory(to: cg_point3d.self)
            for i in 0..<21 { lms.append(Point3D(x: typed[i].x, y: typed[i].y, z: typed[i].z)) }
        }
        self.init(landmarks: lms,
                  timestamp: c.timestamp,
                  leftOrRight: c.handedness == CG_HAND_LEFT ? .left
                             : c.handedness == CG_HAND_RIGHT ? .right : .unknown,
                  isAbsent: c.is_absent != 0)
    }
}

private extension GesturePrediction {
    init(fromCStruct c: cg_gesture_prediction) {
        var c = c
        let id   = withUnsafeBytes(of: &c.gesture_id)   { String(bytes: $0.prefix(while: { $0 != 0 }), encoding: .utf8) ?? "" }
        let name = withUnsafeBytes(of: &c.gesture_name) { String(bytes: $0.prefix(while: { $0 != 0 }), encoding: .utf8) ?? "" }
        self.init(gestureId: id, gestureName: name, confidence: c.confidence, timestamp: c.timestamp)
    }
}

private extension String {
    func nilIfEmpty() -> String? { isEmpty ? nil : self }
}

