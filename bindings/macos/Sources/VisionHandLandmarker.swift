// VisionHandLandmarker.swift
// Finds hands with Apple Vision's VNDetectHumanHandPoseRequest and returns their
// joints in MediaPipe's order.
//
// Replaces the broken TFLite two-stage palm-detector → landmark pipeline.
// Vision provides reliable 21-landmark tracking on macOS 11+ with no model files.
//
// Coordinate-system notes:
//   - Vision uses bottom-left origin (Cocoa convention). The gesture model
//     expects top-left origin (MediaPipe convention). Flip: y_out = 1 - vision_y.
//   - Vision is 2D; z is set to 0 for every landmark.
//   - Vision gives x as a fraction of the picture's width. The models learned
//     from upright 3:4 phone pictures, and in a wider picture the same hand has
//     smaller x values, so it would look too narrow to them. x is therefore
//     given as a fraction of a 3:4 picture's width, and can be above 1.
//   - Mirroring is handled at the overlay layer (HandOverlayView mirrored:true).
//     Landmark coords are emitted in raw un-mirrored image space.

import Vision
import CoreVideo
import Foundation
import CameraGesturesC

// MARK: - Joint → MediaPipe index mapping

/// Vision joint names in MediaPipe canonical order (index 0–20).
/// Source: VNHumanHandPoseObservation.JointName documentation vs MediaPipe hand topology.
private let kJointOrder: [VNHumanHandPoseObservation.JointName] = [
    .wrist,                                         // 0
    .thumbCMC, .thumbMP, .thumbIP, .thumbTip,       // 1–4
    .indexMCP, .indexPIP, .indexDIP, .indexTip,     // 5–8
    .middleMCP, .middlePIP, .middleDIP, .middleTip, // 9–12
    .ringMCP, .ringPIP, .ringDIP, .ringTip,         // 13–16
    .littleMCP, .littlePIP, .littleDIP, .littleTip, // 17–20
]

// MARK: - VisionHand

/// A hand as Vision found it. Unlike MediaPipe, Vision leaves out a joint it
/// cannot see, which is nil here.
struct VisionHand {
    let joints: [Point3D?]
    let handedness: LeftOrRight

    /// All 21 joints for the hand tracker, which uses their mean position: the
    /// missing ones are put at the mean of the others, so they don't move it.
    /// Nil when no joint was found.
    var jointsForTracking: [Point3D]? {
        let found = joints.compactMap { $0 }
        guard !found.isEmpty else { return nil }
        let count = Float(found.count)
        let mean  = Point3D(x: found.reduce(0) { $0 + $1.x } / count,
                            y: found.reduce(0) { $0 + $1.y } / count,
                            z: 0)
        return joints.map { $0 ?? mean }
    }
}

// MARK: - MissingJoints

/// Gives a hand's missing joints their last position, if it is at most 200 ms
/// old. A missing joint must not get a fixed position, because its jump there
/// and back would look like a fast movement to the motion gate.
struct MissingJoints {
    private static let maxAge: TimeInterval = 0.2
    /// By slot, then joint.
    private var last = [[(point: Point3D, time: TimeInterval)?]](
        repeating: Array(repeating: nil, count: 21), count: Int(CG_MAX_HANDS))

    /// Nil when a missing joint has no recent position.
    mutating func fill(_ joints: [Point3D?], slot: Int, time: TimeInterval) -> [Point3D]? {
        for (i, joint) in joints.enumerated() {
            if let joint { last[slot][i] = (joint, time) }
        }
        var filled: [Point3D] = []
        for entry in last[slot] {
            guard let entry, time - entry.time <= Self.maxAge else { return nil }
            filled.append(entry.point)
        }
        return filled
    }
}

// MARK: - VisionHandLandmarker

/// Runs one `VNDetectHumanHandPoseRequest` per camera frame.
///
/// **Threading**: call `detect(_:maximumHands:)` on the capture queue
/// (`com.cameragestures.macos.processing`). Vision inference is synchronous
/// and runs on the same thread.
final class VisionHandLandmarker {

    /// Width / height of the pictures the models learned from.
    static let modelAspect: Float = 3.0 / 4.0

    // Re-using a sequence handler lets Vision apply temporal smoothing.
    private let sequenceHandler = VNSequenceRequestHandler()

    func detect(_ pixelBuffer: CVPixelBuffer, maximumHands: Int) throws -> [VisionHand] {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = maximumHands
        try sequenceHandler.perform([request], on: pixelBuffer, orientation: .up)
        let xScale = pixelBuffer.aspect / Self.modelAspect

        return (request.results ?? []).map { hand in
            let joints = kJointOrder.map { name -> Point3D? in
                guard let point = try? hand.recognizedPoint(name), point.confidence > 0.1 else { return nil }
                // Vision origin is bottom-left; flip Y to top-left.
                return Point3D(x: Float(point.x) * xScale, y: Float(1.0 - point.y), z: 0.0)
            }
            let handedness: LeftOrRight = hand.chirality == .left  ? .left
                                        : hand.chirality == .right ? .right : .unknown
            return VisionHand(joints: joints, handedness: handedness)
        }
    }
}

extension CVPixelBuffer {
    /// Width / height.
    var aspect: Float { Float(CVPixelBufferGetWidth(self)) / Float(CVPixelBufferGetHeight(self)) }
}
