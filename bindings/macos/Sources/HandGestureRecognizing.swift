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
import AVFoundation
import OSLog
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

/// What happens to the gesture that started the cooldown when it is recognised
/// again during the cooldown. Raw values as in the C library.
public enum CooldownRepeatRule: UInt32 {
    /// Reported when the cooldown ends.
    case wait
    /// Never reported.
    case drop
    /// Never reported, and the cooldown starts again, unless another gesture
    /// waits for its end.
    case restart
}

/// What happens to any other gesture that is recognised during the cooldown.
public enum CooldownDifferentRule: UInt32 {
    /// Reported when the cooldown ends.
    case wait
    /// Never reported.
    case drop
}

/// The energy thresholds are in hand sizes per second.
public struct MotionGateConfig {
    public let tOpen:      Float
    public let kOpenMs:    TimeInterval
    public let tClose:     Float
    public let kCloseMs:   TimeInterval
    /// Length of the cooldown after a reported gesture. Both hands share it.
    public let cooldownMs: TimeInterval
    public let cooldownSameHand:  CooldownRepeatRule
    public let cooldownOtherHand: CooldownRepeatRule
    public let cooldownDifferent: CooldownDifferentRule

    public init(tOpen:      Float        = coreDefaults.motion_gate.t_open,
                kOpenMs:    TimeInterval = coreDefaults.motion_gate.k_open_ms,
                tClose:     Float        = coreDefaults.motion_gate.t_close,
                kCloseMs:   TimeInterval = coreDefaults.motion_gate.k_close_ms,
                cooldownMs: TimeInterval = coreDefaults.motion_gate.cooldown_ms,
                cooldownSameHand:  CooldownRepeatRule =
                    CooldownRepeatRule(rawValue: coreDefaults.motion_gate.cooldown_same_hand.rawValue)!,
                cooldownOtherHand: CooldownRepeatRule =
                    CooldownRepeatRule(rawValue: coreDefaults.motion_gate.cooldown_other_hand.rawValue)!,
                cooldownDifferent: CooldownDifferentRule =
                    CooldownDifferentRule(rawValue: coreDefaults.motion_gate.cooldown_different.rawValue)!) {
        self.tOpen      = tOpen
        self.kOpenMs    = kOpenMs
        self.tClose     = tClose
        self.kCloseMs   = kCloseMs
        self.cooldownMs = cooldownMs
        self.cooldownSameHand  = cooldownSameHand
        self.cooldownOtherHand = cooldownOtherHand
        self.cooldownDifferent = cooldownDifferent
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

    public init(handsRecognizingConfig: HandsRecognizingConfig = .defaultConfig,
                gestureModelConfig:     GestureModelConfig     = .defaultConfig,
                enableRealTimeProcessing: Bool = true,
                gestureBufferMs:        TimeInterval = coreDefaults.gesture_buffer_ms,
                confidenceThreshold:    Float = coreDefaults.confidence_threshold,
                motionGateConfig:       MotionGateConfig? = nil,
                holdsConfig:            HoldsConfig?      = nil) {
        self.handsRecognizingConfig  = handsRecognizingConfig
        self.gestureModelConfig      = gestureModelConfig
        self.enableRealTimeProcessing = enableRealTimeProcessing
        self.gestureBufferMs         = gestureBufferMs
        self.confidenceThreshold     = confidenceThreshold
        self.motionGateConfig        = motionGateConfig
        self.holdsConfig             = holdsConfig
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
    case idle, initializing, running, paused, stopping
    case error(String)
    public var isActive: Bool { self == .running }
    public var displayName: String {
        switch self {
        case .idle:         return "Idle"
        case .initializing: return "Initializing"
        case .running:      return "Running"
        case .paused:       return "Paused"
        case .stopping:     return "Stopping"
        case .error:        return "Error"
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

/// The gesture model's best candidate for one cycle, also when it was rejected.
public struct BestGuess: Equatable {
    /// Empty when the model had no candidate.
    public let gestureId:  String
    public let confidence: Float
    /// Whether the confidence was high enough to recognise the gesture.
    public let accepted:   Bool
    public let slot:       Int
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

    public init(slot:               Int     = 0,
                lastPoseId:         Int?    = nil,
                lastPoseLabel:      String? = nil,
                lastPoseConfidence: Float?  = nil,
                lastPoseKind:       String? = nil,
                observedSequence:   [Int]   = [],
                matchedGesture:     String? = nil) {
        self.slot               = slot
        self.lastPoseId         = lastPoseId
        self.lastPoseLabel      = lastPoseLabel
        self.lastPoseConfidence = lastPoseConfidence
        self.lastPoseKind       = lastPoseKind
        self.observedSequence   = observedSequence
        self.matchedGesture     = matchedGesture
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
public typealias BestGuessCallback           = (BestGuess) -> Void
/// The tracked hands of one camera frame; empty when no hand is in view.
public typealias HandTrackingUpdateCallback  = ([TrackedHand]) -> Void
public typealias StatusChangeCallback        = (GestureRecognizingStatus) -> Void
/// (slot, gate state, buffer count) of one hand.
public typealias MotionGateUpdateCallback    = (Int, MotionGateState, Int) -> Void
public typealias HoldsModeTelemetryCallback  = (HoldsTelemetry) -> Void

// --------------------------------------------------------------------------
// MARK: - HandGestureRecognizing
// --------------------------------------------------------------------------

/// Read it with:
///   log show --last 5m --predicate 'subsystem == "com.cameragestures"'
private let decisionLog = Logger(subsystem: "com.cameragestures", category: "decisions")

public class HandGestureRecognizing {

    // MARK: Public callbacks

    public var gestureDetectionCallback:    GestureDetectionCallback?
    /// After each cycle the gesture model looked at, before the cooldown.
    public var bestGuessCallback:           BestGuessCallback?
    public var handTrackingUpdateCallback:  HandTrackingUpdateCallback?
    public var statusChangeCallback:        StatusChangeCallback?
    public var motionGateUpdateCallback:    MotionGateUpdateCallback?
    public var holdsModeTelemetryCallback:  HoldsModeTelemetryCallback?
    /// Every camera frame, on the camera queue.
    public var handFrameCallback:           HandFrameCallback?
    public var handfilmCallback:            HandFilmCallback?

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

    private var _gateEnabled  = false
    private var _bypassPhase2 = false

    private var currentStatus: GestureRecognizingStatus = .idle {
        didSet {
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
            // Set before the wait, so that a second start() or a stop() during it sees this one.
            isRunning = true
            startTime = handsRecognizer.now()
            resetStats()
            startTimerTick()
            try await handsRecognizer.start()
            guard isRunning else { return }
            currentStatus = .running
        } catch {
            stopTimerTick()
            isRunning = false
            currentStatus = .error(error.localizedDescription)
            throw HandGestureRecognizingError.handsRecognizingError(error)
        }
    }

    public func stop() {
        guard isRunning else { return }
        currentStatus = .stopping
        stopCamera()
        isRunning = false
        currentStatus = .idle
        handsRecognizer.stopClock()
    }

    public func pause() {
        guard isRunning else { return }
        stopCamera()
        currentStatus = .paused
    }

    public func resume() async throws {
        guard currentStatus == .paused else { return }
        try await handsRecognizer.start()
        startTimerTick()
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

    public func loadModel(from path: String,
                          registryPath: String? = nil,
                          gestureIds: [String] = []) throws {
        try gestureModel.loadModel(from: path, registryPath: registryPath,
                                   gestureIds: gestureIds)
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

    /// The underlying AVCaptureSession — pass to CameraPreviewView for live video display.
    public var previewSession: AVCaptureSession? { handsRecognizer.previewSession }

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
    }

    // MARK: Convenience

    public func quickStart() async throws {
        try await initialize()
        try await start()
    }

    // MARK: - Private: build C++ recognizer

    private func buildRecognizer() {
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
            c.motion_gate.cooldown_same_hand  = cg_cooldown_repeat(rawValue: mg.cooldownSameHand.rawValue)
            c.motion_gate.cooldown_other_hand = cg_cooldown_repeat(rawValue: mg.cooldownOtherHand.rawValue)
            c.motion_gate.cooldown_different  = cg_cooldown_different(rawValue: mg.cooldownDifferent.rawValue)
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
        // The C callback also passes rep_shot, normalized_coords and their length
        // (landmark review data, non-null only with retain_landmarks_for_review).
        // macOS HoldsTelemetry has no fields for them yet, so they are ignored
        // here; the iOS binding surfaces them as repShot / normalizedCoords.
        cg_recognizer_set_holds_telemetry_callback(ref, { ctx, slot, poseId, conf, seqPtr, seqLen, matchedPtr, _, _, _ in
            guard let ctx else { return }
            let hgr = Unmanaged<HandGestureRecognizing>.fromOpaque(ctx).takeUnretainedValue()
            var seq: [Int] = []
            if let p = seqPtr { seq = (0..<Int(seqLen)).map { Int(p[$0]) } }
            let matched = matchedPtr.flatMap { String(cString: $0).nilIfEmpty() }
            let telemetry = HoldsTelemetry(
                slot:               Int(slot),
                lastPoseId:         Int(poseId),
                lastPoseLabel:      nil,
                lastPoseConfidence: conf,
                lastPoseKind:       nil,
                observedSequence:   seq,
                matchedGesture:     matched)
            DispatchQueue.main.async { hgr.holdsModeTelemetryCallback?(telemetry) }
        }, selfPtr.toOpaque())

        // Decision events: every decision goes to the system log
        cg_recognizer_set_decision_event_callback(ref, { ctx, eventPtr in
            guard let ctx, let eventPtr else { return }
            let hgr = Unmanaged<HandGestureRecognizing>.fromOpaque(ctx).takeUnretainedValue()
            hgr.handleDecision(eventPtr.pointee)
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
            let shots: [(shot: HandShot, slot: Int32)] = frame.hands.isEmpty
                ? [(HandShot.absent(timestamp: frame.timestamp), Int32(-1))]
                : frame.hands.map { ($0.shot, Int32($0.slot)) }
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
                cg_recognizer_process_shot(ref, &c, entry.slot)
            }
        }
    }

    // MARK: - Private: decisions of the C++ pipeline

    private func handleDecision(_ event: cg_decision_event) {
        // Called on pipelineQueue from the C++ callback.
        let gestureId = event.gesture_id.map { String(cString: $0) } ?? ""
        let topId     = event.top_gesture_id.map { String(cString: $0) } ?? ""
        let kind      = String(cString: cg_decision_event_kind_name(event.kind))
        let reason    = String(cString: cg_decision_event_reason_name(event.kind, event.reason))
        decisionLog.notice("""
            t=\(event.timestamp, format: .fixed(precision: 3), privacy: .public) \
            slot=\(event.slot, privacy: .public) \(kind, privacy: .public) \(reason, privacy: .public) \
            gesture=\(gestureId.isEmpty ? topId : gestureId, privacy: .public) \
            confidence=\(event.confidence, format: .fixed(precision: 2), privacy: .public) \
            pose=\(event.pose_id, privacy: .public) \
            commit_deadline=\(event.commit_deadline, format: .fixed(precision: 3), privacy: .public)
            """)

        if event.kind == Int32(CG_EVENT_PHASE3_PREDICTION.rawValue) {
            let guess = BestGuess(gestureId: topId, confidence: event.confidence,
                                  accepted: event.accepted != 0, slot: Int(event.slot))
            DispatchQueue.main.async { [weak self] in self?.bestGuessCallback?(guess) }
        }
    }

    // MARK: - Private: gesture received from C++ pipeline

    private func handleGestureDetected(predPtr: UnsafePointer<cg_gesture_prediction>,
                                        film: cg_handfilm_ref?,
                                        candidateSetSize: Int,
                                        slot: Int) {
        // Called on pipelineQueue from the C++ callback, outside a cooldown.
        let t0 = handsRecognizer.now()
        let pred = GesturePrediction(fromCStruct: predPtr.pointee)
        let handfilm = handfilmFromRef(film)
        let handedness = handfilm.frames.first?.leftOrRight ?? .unknown
        let detected = DetectedGesture(
            prediction:         pred,
            handfilm:           handfilm,
            handedness:         handedness,
            // The gesture may have waited for the end of a cooldown.
            detectionTimestamp: handfilm.endTime,
            processingLatency:  handsRecognizer.now() - t0,
            candidateSetSize:   candidateSetSize >= 0 ? candidateSetSize : nil,
            slot:               slot)

        Task { @MainActor [weak self] in self?.processDetectedGesture(detected) }
    }

    // MARK: - Private: reported gestures (MainActor)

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

    /// Stops the camera and the timers. A gesture that waits for the end of the
    /// cooldown is dropped, or it would be reported at the next start.
    private func stopCamera() {
        handsRecognizer.stopKeepingClock()
        stopTimerTick()
        pipelineQueue.async { [weak self] in
            guard let self, let ref = self.recognizerRef else { return }
            cg_recognizer_reset_cooldown(ref)
        }
    }

    // MARK: - Private: helpers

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
// MARK: - Helpers
// --------------------------------------------------------------------------

// Internal (not private) so HandsRecognizing.swift and VisionHandLandmarker.swift
// can call init(fromCStruct:) without a redeclaration conflict.
extension HandShot {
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

