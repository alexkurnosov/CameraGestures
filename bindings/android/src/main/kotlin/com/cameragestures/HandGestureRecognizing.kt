package com.cameragestures

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Stage 6 Android binding for HandGestureRecognizing (3-phase pipeline).
 *
 * Thread-safety: all public methods are internally serialised with a lock so that
 * processFrame (called from a MediaPipe result thread) and tickTimers (called from a
 * timer loop) never race on the underlying C++ recognizer.
 *
 * Usage:
 *   val rec = HandGestureRecognizing()
 *   rec.onGestureDetected = { name, confidence -> ... }
 *   rec.create(gestureModel)
 *   // per frame:
 *   rec.processFrame(handFrame)
 *   // periodically (~10 ms):
 *   rec.tickTimers(handsRecognizing.now())
 *   // when the camera stops:
 *   rec.cameraStopped()
 *   // on teardown:
 *   rec.destroy()
 */
class HandGestureRecognizing {

    var onGestureDetected: ((name: String, confidence: Float) -> Unit)? = null

    private val lock   = ReentrantLock()
    private var handle = 0L
    val isCreated: Boolean get() = handle != 0L

    /** Create the recognizer backed by an already-loaded GestureModel. */
    fun create(model: GestureModel): Boolean {
        if (model.nativeHandle() == 0L) return false
        lock.withLock {
            if (handle != 0L) destroyLocked()
            handle = RecognizerNative.create(model.nativeHandle())
        }
        return handle != 0L
    }

    /** Feed the hands of one camera frame. Call on every frame, also without a hand. */
    fun processFrame(frame: HandFrame) {
        report {
            if (frame.hands.isEmpty()) {
                RecognizerNative.processShot(handle, FloatArray(0), frame.timestamp,
                                             Handedness.UNKNOWN.code, -1)
            }
            for (hand in frame.hands) {
                val landmarks = FloatArray(63)
                hand.shot.copyLandmarks(landmarks, 0)
                RecognizerNative.processShot(handle, landmarks, frame.timestamp,
                                             hand.shot.handedness.code, hand.slot)
            }
        }
    }

    /**
     * Advance the cooldown and the T_commit / T_min_buffer timers. Call every
     * ~10 ms with [HandsRecognizing.now], which is on the clock of the shots.
     */
    fun tickTimers(nowSeconds: Double) {
        report { RecognizerNative.tickTimers(handle, nowSeconds) }
    }

    /** Runs [work] on the C++ recognizer, then reports the gestures it produced. */
    private fun report(work: () -> Unit) {
        val gestures = mutableListOf<String>()
        lock.withLock {
            if (handle == 0L) return
            work()
            while (true) gestures += RecognizerNative.pollGesture(handle) ?: break
        }
        for (encoded in gestures) {
            onGestureDetected?.invoke(encoded.substringBeforeLast('|'),
                                      encoded.substringAfterLast('|').toFloat())
        }
    }

    /** Whether the gate of the hand in [slot] is open. */
    fun isGateOpen(slot: Int): Boolean =
        lock.withLock { handle != 0L && RecognizerNative.isGateOpen(handle, slot) }

    /**
     * Call when the camera stops. A gesture that waits for the end of the
     * cooldown is dropped, or it would be reported after the stop.
     */
    fun cameraStopped() {
        lock.withLock { if (handle != 0L) RecognizerNative.resetCooldown(handle) }
    }

    /** Reset Phase-1 gate and Phase-2 state. */
    fun reset() {
        lock.withLock { if (handle != 0L) RecognizerNative.reset(handle) }
    }

    fun destroy() {
        lock.withLock { destroyLocked() }
    }

    private fun destroyLocked() {
        if (handle != 0L) {
            RecognizerNative.destroy(handle)
            handle = 0L
        }
    }
}

internal object RecognizerNative {
    init { System.loadLibrary("cameragestures") }

    @JvmStatic external fun create(modelHandle: Long): Long
    @JvmStatic external fun destroy(handle: Long)
    @JvmStatic external fun processShot(
        handle: Long, landmarks: FloatArray,
        timestamp: Double, handedness: Int, slot: Int
    )
    @JvmStatic external fun tickTimers(handle: Long, now: Double): Int
    @JvmStatic external fun reset(handle: Long)
    @JvmStatic external fun resetCooldown(handle: Long)
    @JvmStatic external fun isGateOpen(handle: Long, slot: Int): Boolean
    /** Returns the next reported gesture as "gesture_name|confidence", or null. */
    @JvmStatic external fun pollGesture(handle: Long): String?
}
