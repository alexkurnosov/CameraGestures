import SwiftUI
import CameraGestures

/// The hand at the playhead.
struct FilmSkeletonPanel: View {
    @ObservedObject var player: FilmPlayer

    var body: some View {
        ZStack {
            Color.black.opacity(0.85)
                .cornerRadius(12)
            HandSkeletonView(points: player.points)
                .cornerRadius(12)
            if player.frameCount == 0 {
                Text("No frames")
                    .foregroundColor(.secondary)
            }
        }
        .frame(maxWidth: .infinity)
        .frame(minHeight: 260)
    }
}

/// Slider in seconds, position and frame number, and the play button.
struct FilmPlayerControls: View {
    @ObservedObject var player: FilmPlayer
    /// Shown on the right side.
    let trailing: Text

    var body: some View {
        VStack(spacing: 6) {
            if player.duration > 0 {
                Slider(value: Binding(get: { player.time }, set: { player.seek(to: $0) }),
                       in: 0...player.duration)
            }

            HStack(spacing: 16) {
                Text(String(format: "%.2f s, frame %d of %d", player.time,
                            min(player.frameIndex + 1, player.frameCount), player.frameCount))
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .monospacedDigit()
                    .frame(maxWidth: .infinity, alignment: .leading)

                Button {
                    player.isPlaying ? player.pause() : player.play()
                } label: {
                    Image(systemName: player.isPlaying ? "pause.fill" : "play.fill")
                        .font(.title3)
                }
                .disabled(player.duration == 0)

                trailing
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .monospacedDigit()
                    .multilineTextAlignment(.trailing)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
        }
    }
}
