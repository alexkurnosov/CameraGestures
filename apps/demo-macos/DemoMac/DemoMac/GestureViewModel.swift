import Foundation
import Combine
import AVFoundation
// HandGestureRecognizing, HandsRecognizing, GestureModel, HandGestureTypes are
// compiled directly into this target from bindings/macos/Sources/.

enum PipelineState {
    case loading, ready, running, error(String)
}

@MainActor
class GestureViewModel: ObservableObject {

    // Confirmed gesture (confidence >= kConfirmedThreshold); cleared after 3 s.
    @Published var detectedGesture: String? = nil
    // The model's best candidate for the latest movement, also when rejected.
    @Published var bestGuess: BestGuess? = nil
    // The latest frame, for the skeleton overlay.
    @Published var handFrame: HandFrame?
    // Gate state of each hand, by slot.
    @Published var gates: [MotionGateState] = [.closed, .closed]
    // Mean rate over the last 30 camera frames.
    @Published var measuredFPS: Double = 0
    // Nil is Auto.
    @Published private(set) var targetFPS: Int? = nil
    /// Target FPS can't be changed while the camera starts.
    @Published private(set) var isStarting = false

    @Published var pipelineState: PipelineState = .loading

    private let recognizer = HandGestureRecognizing(
        config: HandGestureRecognizingConfig(
            motionGateConfig: .defaultConfig,
            holdsConfig: .defaultConfig
        )
    )
    private var clearTask: Task<Void, Never>?
    private var frameTimes: [TimeInterval] = []

    init() {
        Task { await setup() }
    }

    // MARK: Setup

    private func setup() async {
        do {
            let ids = try JSONDecoder().decode(
                [String].self, from: Data(contentsOf: URL(fileURLWithPath: bundledAssetPath("gesture_ids.json"))))

            try await recognizer.initialize()
            try recognizer.loadModel(from: bundledAssetPath("gesture_model.tflite"), gestureIds: ids)
            try recognizer.loadPoseModel(tflitePath: bundledAssetPath("pose_model.tflite"),
                                         manifestPath: bundledAssetPath("pose_manifest.json"))

            recognizer.bestGuessCallback = { [weak self] guess in
                Task { @MainActor [weak self] in self?.bestGuess = guess }
            }
            recognizer.motionGateUpdateCallback = { [weak self] slot, state, _ in
                Task { @MainActor [weak self] in
                    if self?.gates[slot] != state { self?.gates[slot] = state }
                }
            }

            recognizer.gestureDetectionCallback = { [weak self] detected in
                Task { @MainActor [weak self] in
                    self?.showGesture(detected.prediction.gestureName)
                }
            }

            recognizer.handFrameCallback = { [weak self] frame in
                Task { @MainActor [weak self] in self?.showFrame(frame) }
            }

            pipelineState = .ready
        } catch {
            pipelineState = .error(error.localizedDescription)
        }
    }

    /// Forward the session so ContentView can show a live preview.
    var previewSession: AVCaptureSession? { recognizer.previewSession }

    // MARK: Camera

    func startCamera() async {
        isStarting = true
        defer { isStarting = false }
        guard await HandsRecognizing.requestCameraPermission() else {
            pipelineState = .error("Camera permission denied")
            return
        }
        do {
            try await recognizer.start()
            pipelineState = .running
        } catch HandGestureRecognizingError.handsRecognizingError(let cause) {
            pipelineState = .error(cause.localizedDescription)
        } catch {
            pipelineState = .error(error.localizedDescription)
        }
    }

    /// Restarts the camera at the new rate. A camera that cannot run at it
    /// leaves the error on screen until another rate is chosen.
    func setTargetFPS(_ fps: Int?) async {
        targetFPS = fps
        recognizer.stop()
        recognizer.targetFPS = fps
        await startCamera()
    }

    func stopCamera() {
        recognizer.stop()
        pipelineState = .ready
    }

    // MARK: Private

    private func showFrame(_ frame: HandFrame) {
        handFrame = frame
        // The clock starts again with the camera.
        if let last = frameTimes.last, frame.timestamp <= last || frame.timestamp - last > 1 { frameTimes = [] }
        frameTimes.append(frame.timestamp)
        if frameTimes.count > 31 { frameTimes.removeFirst() }
        if frameTimes.count > 1, let first = frameTimes.first {
            measuredFPS = Double(frameTimes.count - 1) / (frame.timestamp - first)
        }
    }

    private func showGesture(_ name: String) {
        clearTask?.cancel()
        detectedGesture = name
        clearTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            if !Task.isCancelled { detectedGesture = nil }
        }
    }

    private func bundledAssetPath(_ name: String) throws -> String {
        if let path = Bundle.main.path(forResource: (name as NSString).deletingPathExtension,
                                       ofType: (name as NSString).pathExtension) {
            return path
        }
        throw NSError(domain: "DemoMac", code: 1,
                      userInfo: [NSLocalizedDescriptionKey:
                          "\(name) not found in bundle. Add it to the Xcode target."])
    }
}
