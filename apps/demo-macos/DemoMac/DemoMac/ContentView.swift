import SwiftUI
import AVFoundation

struct ContentView: View {
    @StateObject private var vm = GestureViewModel()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Camera preview + landmark overlay
            if case .running = vm.pipelineState {
                CameraPreviewView(session: vm.previewSession)
                    .ignoresSafeArea()
                if let frame = vm.handFrame {
                    ForEach(frame.hands, id: \.slot) { hand in
                        HandOverlayView(
                            points:        frame.picturePoints(of: hand),
                            color:         Self.handColors[hand.slot],
                            pictureAspect: CGFloat(frame.pictureAspect))
                            .ignoresSafeArea()
                    }
                }
            }

            VStack(spacing: 0) {
                statusBar.padding(12)
                Spacer()
                guessPanel
                    .padding(.horizontal, 16)
                    .padding(.bottom, 8)
                statusBadge
                    .padding(.bottom, 20)
            }
        }
        .frame(width: 640, height: 480)
        .task {
            if case .ready = vm.pipelineState {
                await vm.startCamera()
            }
        }
    }

    private static let handColors: [Color] = [.green, .cyan]

    // MARK: - Status bar: gates, measured rate, Target FPS

    private var statusBar: some View {
        HStack(spacing: 12) {
            ForEach(vm.gates.indices, id: \.self) { slot in
                Text("Hand \(slot): \(vm.gates[slot].displayName)")
                    .foregroundColor(vm.gates[slot] == .open ? Self.handColors[slot] : .white.opacity(0.6))
            }
            Text(String(format: "%.1f fps", vm.measuredFPS)).foregroundColor(.white.opacity(0.6))
            Spacer()
            Picker("Target FPS", selection: Binding(
                get: { vm.targetFPS },
                set: { fps in Task { await vm.setTargetFPS(fps) } })) {
                Text("Auto").tag(Int?.none)
                ForEach([15, 24, 30], id: \.self) { Text("\($0)").tag(Int?.some($0)) }
            }
            .fixedSize()
            .disabled(vm.isStarting)
        }
        .font(.caption.monospacedDigit())
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.black.opacity(0.78)))
        .environment(\.colorScheme, .dark)
    }

    // MARK: - Reported gesture and best guess

    private var guessPanel: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(vm.detectedGesture ?? "—")
                .font(.system(size: 30, weight: .bold, design: .rounded))
                .foregroundColor(vm.detectedGesture == nil ? .white.opacity(0.25) : .green)
            Spacer()
            if let guess = vm.bestGuess, !guess.gestureId.isEmpty {
                Text("best guess \(guess.gestureId) \(Int(guess.confidence * 100))%"
                     + (guess.accepted ? "" : ", rejected"))
                    .font(.caption.monospacedDigit())
                    .foregroundColor(guess.accepted ? .white.opacity(0.8) : .orange)
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 14).fill(Color.black.opacity(0.78)))
    }

    // MARK: - Status badge

    @ViewBuilder
    private var statusBadge: some View {
        switch vm.pipelineState {
        case .loading:
            Label("Loading model…", systemImage: "hourglass")
                .font(.caption).foregroundColor(.yellow)
        case .ready:
            Label("Ready", systemImage: "checkmark.circle")
                .font(.caption).foregroundColor(.green)
        case .running:
            Label("Recognizing gestures", systemImage: "waveform")
                .font(.caption).foregroundColor(.white.opacity(0.7))
        case .error(let msg):
            Label(msg, systemImage: "exclamationmark.triangle")
                .font(.caption).foregroundColor(.red)
                .multilineTextAlignment(.center)
        }
    }
}
