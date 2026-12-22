import Foundation
import Combine
import CameraGestures

@MainActor
class GestureRecognizerWrapper: ObservableObject {
    let recognizer: HandGestureRecognizing

    // Combine publishers — callbacks are set ONCE; multiple views subscribe
    let gestureDetected = PassthroughSubject<DetectedGesture, Never>()
    let handTrackingUpdate = PassthroughSubject<[TrackedHand], Never>()
    let statusChanged = PassthroughSubject<GestureRecognizingStatus, Never>()

    @Published var isRecognizing: Bool = false
    @Published var currentGesture: String?
    @Published var confidence: Float = 0.0
    @Published var lastError: String?

    // Phase 1 gate state per hand slot (updated via motionGateUpdateCallback)
    @Published var motionGateStates: [MotionGateState] = [.closed, .closed]
    @Published var gateBufferCounts: [Int] = [0, 0]
    var gateBufferCap: Int { recognizer.getConfig().gestureBufferSize }

    // Phase 2 telemetry (updated via holdsModeTelemetryCallback)
    @Published var holdsTelemetry: HoldsTelemetry = HoldsTelemetry()

    /// Version strings for the currently loaded models (used in confidence-log entries).
    /// Set by the training view when a new model is downloaded.
    var handfilmModelVersion: String = ""
    var poseModelVersion: String = ""

    #if CG_SESSION_CAPTURE
    /// The bundle the Camera tab is recording into, so the Sessions list can
    /// keep it from being deleted or shared half-written.
    @Published var recordingSessionURL: URL?
    /// A session that ended on its own (low disk space, failed write).
    let sessionCaptureStopped = PassthroughSubject<SessionCaptureStopReason, Never>()
    #endif

    private var targetFPSSubscription: AnyCancellable?

    init(recognizer: HandGestureRecognizing) {
        self.recognizer = recognizer
    }

    /// Wire up recognizer callbacks once. Each callback publishes to the
    /// corresponding Combine subject so multiple subscribers can react.
    func setupCallbacks() {
        recognizer.gestureDetectionCallback = { [weak self] gesture in
            DispatchQueue.main.async { self?.gestureDetected.send(gesture) }
        }
        recognizer.handTrackingUpdateCallback = { [weak self] hands in
            DispatchQueue.main.async { self?.handTrackingUpdate.send(hands) }
        }
        recognizer.statusChangeCallback = { [weak self] status in
            DispatchQueue.main.async { self?.statusChanged.send(status) }
        }
        recognizer.motionGateUpdateCallback = { [weak self] slot, state, count in
            DispatchQueue.main.async {
                guard let self, self.motionGateStates.indices.contains(slot) else { return }
                self.motionGateStates[slot] = state
                self.gateBufferCounts[slot] = count
            }
        }
        recognizer.holdsModeTelemetryCallback = { [weak self] telemetry in
            DispatchQueue.main.async {
                self?.holdsTelemetry = telemetry
            }
        }
        #if CG_SESSION_CAPTURE
        recognizer.sessionCaptureStoppedCallback = { [weak self] reason in
            DispatchQueue.main.async { self?.sessionCaptureStopped.send(reason) }
        }
        #endif
    }

    /// Build a config and initialize the underlying recognizer.
    /// Loads any previously downloaded preprocessor, gesture model, and pose model from disk.
    func initialize(appSettings: AppSettings) async throws {
        setupCallbacks()

        // Load preprocessor JS first — its constants (poseVectorSize, summaryFeaturesCount)
        // must be set before any TFLite model's input shape is validated.
        let preprocessorURL = appSettings.defaultPreprocessorURL()
        if FileManager.default.fileExists(atPath: preprocessorURL.path) {
            try? JSPreprocessorWrapper.shared.load(from: preprocessorURL)
        }

        let config = HandGestureRecognizingConfig(
            handsRecognizingConfig: appSettings.cameraConfig,
            gestureModelConfig: .defaultConfig,
            enableRealTimeProcessing: true,
            gestureBufferSize: 30,
            confidenceThreshold: appSettings.confidenceThreshold,
            motionGateConfig: .defaultConfig,
            holdsConfig: .defaultConfig,
            retainLandmarksForReview: true
        )
        try await recognizer.initialize(config: config)
        targetFPSSubscription = appSettings.$targetFPS.sink { [recognizer] in recognizer.targetFPS = $0 }

        // Load previously downloaded gesture model + gesture IDs sidecar.
        let tfliteURL = appSettings.defaultTFLiteModelURL()
        if FileManager.default.fileExists(atPath: tfliteURL.path) {
            let ids = (try? JSONDecoder().decode(
                [String].self,
                from: Data(contentsOf: appSettings.defaultGestureIdsURL())
            )) ?? []
            try? recognizer.loadModel(from: tfliteURL.path, gestureIds: ids)
        }

        loadPoseModelIfAvailable(appSettings: appSettings)
    }

    /// Loads pose_model.tflite + pose_manifest.json if both exist on disk.
    func loadPoseModelIfAvailable(appSettings: AppSettings) {
        let tflite = appSettings.defaultPoseModelURL()
        let manifest = appSettings.defaultPoseManifestURL()
        guard FileManager.default.fileExists(atPath: tflite.path),
              FileManager.default.fileExists(atPath: manifest.path) else { return }
        do {
            try recognizer.loadPoseModel(tflitePath: tflite.path, manifestPath: manifest.path)
        } catch {
            print("[GestureRecognizerWrapper] Failed to load pose model: \(error)")
        }
    }
}
