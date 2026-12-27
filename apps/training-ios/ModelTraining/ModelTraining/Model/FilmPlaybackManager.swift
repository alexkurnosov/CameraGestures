import Foundation
import Combine
import CameraGestures

enum PhaseFilter: String, CaseIterable, Identifiable {
    case all         = "All"
    case gesturesOnly = "Gestures"
    case posesOnly   = "Poses"

    var id: String { rawValue }
}

/// Which film Hand Films shows: the filters and the position in the filtered
/// list. FilmPlayer plays it.
@MainActor
class FilmPlaybackManager: ObservableObject {

    // MARK: - Published State

    @Published var currentIndex: Int = 0
    @Published var filterGestureId: String? = nil
    @Published var phaseFilter: PhaseFilter = .all
    @Published var errorsOnly: Bool = false
    @Published var outliersOnly: Bool = false
    /// Slider-controlled threshold (0...1). Higher = stricter (fewer, more extreme outliers).
    @Published var outlierThreshold: Double = 0.5

    // MARK: - Dependencies (set via configure)

    private(set) weak var trainingDataManager: TrainingDataManager?

    private var isConfigured = false

    // MARK: - Configuration

    func configure(dataManager: TrainingDataManager) {
        guard !isConfigured else { return }
        isConfigured = true
        self.trainingDataManager = dataManager
        objectWillChange.send()
    }

    // MARK: - Computed Properties

    var filteredExamples: [TrainingExample] {
        guard let trainingDataManager else { return [] }
        return trainingDataManager.trainingExamples
            .filter { ex in
                // Gesture filter
                if let gid = filterGestureId, ex.gestureId != gid { return false }
                // Phase filter
                switch phaseFilter {
                case .posesOnly:
                    let p = trainingDataManager.phaseByExample[ex.id] ?? "phase3"
                    if p != "pose" { return false }
                case .gesturesOnly:
                    let p = trainingDataManager.phaseByExample[ex.id] ?? "phase3"
                    if p != "phase3" { return false }
                case .all:
                    break
                }
                // Prediction error filter
                if errorsOnly {
                    guard trainingDataManager.predictionByExample[ex.id]?.isError == true else { return false }
                }
                // Outlier filter
                if outliersOnly {
                    guard let score = trainingDataManager.predictionByExample[ex.id]?.outlierScore,
                          score >= outlierThreshold else { return false }
                }
                return true
            }
            .sorted { $0.handfilm.startTime > $1.handfilm.startTime }
    }

    var currentExample: TrainingExample? {
        let examples = filteredExamples
        guard !examples.isEmpty, currentIndex < examples.count else { return nil }
        return examples[currentIndex]
    }

    var currentFilm: HandFilm? { currentExample?.handfilm }

    var currentHandedness: String {
        guard let film = currentFilm, let first = film.frames.first else { return "—" }
        switch first.leftOrRight {
        case .left: return "Left"
        case .right: return "Right"
        case .unknown: return "Unknown"
        }
    }

    // MARK: - Navigation

    func goToPrevious() {
        if currentIndex > 0 {
            currentIndex -= 1
        }
    }

    func goToNext() {
        let count = filteredExamples.count
        if currentIndex < count - 1 {
            currentIndex += 1
        }
    }

    func setFilter(_ gestureId: String?) {
        filterGestureId = gestureId
        currentIndex = 0
    }

    func setPhaseFilter(_ filter: PhaseFilter) {
        phaseFilter = filter
        currentIndex = 0
    }

    func setErrorsOnly(_ value: Bool) {
        errorsOnly = value
        currentIndex = 0
    }

    func setOutliersOnly(_ value: Bool) {
        outliersOnly = value
        currentIndex = 0
    }

    func setOutlierThreshold(_ value: Double) {
        outlierThreshold = value
        // Keep selection valid as the filtered set shrinks/grows under the new threshold.
        if currentIndex >= filteredExamples.count {
            currentIndex = max(0, filteredExamples.count - 1)
        }
    }

    // MARK: - Actions

    func deleteCurrentExample() {
        guard let example = currentExample else { return }
        let total = filteredExamples.count
        trainingDataManager?.deleteExample(id: example.id)
        if currentIndex >= total - 1 {
            currentIndex = max(0, total - 2)
        }
    }
}
