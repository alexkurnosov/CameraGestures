import SwiftUI

/// Draws the 21 MediaPipe hand landmarks + skeleton connections on top of the
/// camera preview, so we can visually confirm whether the landmark model is
/// actually tracking the user's hand.
///
/// Points arrive as fractions of the picture's width and height. The camera
/// preview uses .resizeAspectFill, so the displayed image is scaled to fill
/// the view (cropping the longer dimension). We mirror that transform here so
/// the skeleton lands on the visible portion of the frame.
struct HandOverlayView: View {
    let points: [CGPoint]
    let color:  Color
    let pictureAspect: CGFloat         // width / height

    /// MediaPipe hand-skeleton edges.
    private static let connections: [(Int, Int)] = [
        // Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        // Index
        (0, 5), (5, 6), (6, 7), (7, 8),
        // Middle
        (0, 9), (9, 10), (10, 11), (11, 12),
        // Ring
        (0, 13), (13, 14), (14, 15), (15, 16),
        // Pinky
        (0, 17), (17, 18), (18, 19), (19, 20),
        // Palm web
        (5, 9), (9, 13), (13, 17),
    ]

    var body: some View {
        GeometryReader { geo in
            if points.count == 21 {
                let viewPoints = points.map { Self.project($0, aspect: pictureAspect, viewSize: geo.size) }
                ZStack {
                    // Skeleton edges
                    Path { p in
                        for (a, b) in Self.connections {
                            p.move(to: viewPoints[a])
                            p.addLine(to: viewPoints[b])
                        }
                    }
                    .stroke(color, lineWidth: 2)

                    // Landmark dots
                    Path { p in
                        for pt in viewPoints {
                            p.addEllipse(in: CGRect(x: pt.x - 4, y: pt.y - 4,
                                                    width: 8,    height: 8))
                        }
                    }
                    .fill(color)
                }
                .allowsHitTesting(false)
            }
        }
    }

    /// Maps a picture point to the view, with the .resizeAspectFill cropping of
    /// the preview. The preview is mirrored, so x is too.
    private static func project(_ point: CGPoint, aspect: CGFloat, viewSize: CGSize) -> CGPoint {
        let height = max(viewSize.height, viewSize.width / aspect)
        let width  = height * aspect
        return CGPoint(x: (1 - point.x) * width  + (viewSize.width  - width)  / 2,
                       y: point.y       * height + (viewSize.height - height) / 2)
    }
}
