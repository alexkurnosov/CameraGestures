package com.cameragestures

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import java.io.ByteArrayOutputStream
import kotlin.math.abs

private const val TAG = "CameraGestures"

/**
 * The clock of shots and timers: the clock the camera stamps its frames with,
 * shifted by one calendar reading so that its values look like dates. The
 * calendar clock itself is corrected while the app runs, and a shot stamped
 * from it would make a movement look faster or slower than it was.
 *
 * Phones stamp frames either with the time since boot or with the time since
 * boot without sleep. The clock nearer to the first frame is the right one.
 */
private class ShotClock {
    private class Running(val sinceBoot: Boolean, val offsetNs: Long)
    private var running: Running? = null

    private fun readNs(sinceBoot: Boolean): Long =
        if (sinceBoot) SystemClock.elapsedRealtimeNanos() else System.nanoTime()

    /** The time of a frame, in seconds. The first frame starts the clock. */
    @Synchronized fun timeOf(frameNs: Long): Double {
        val clock = running ?: start(frameNs).also { running = it }
        return (frameNs + clock.offsetNs) / 1e9
    }

    private fun start(frameNs: Long): Running {
        val sinceBoot = abs(readNs(true) - frameNs) <= abs(readNs(false) - frameNs)
        val nowNs     = readNs(sinceBoot)
        Log.i(TAG, "Camera clock: ${if (sinceBoot) "elapsedRealtimeNanos" else "nanoTime"}, " +
                   "first frame ${(nowNs - frameNs) / 1_000_000} ms old")
        return Running(sinceBoot, System.currentTimeMillis() * 1_000_000L - nowNs)
    }

    /** The calendar time until the first frame. */
    @Synchronized fun now(): Double {
        val clock = running ?: return System.currentTimeMillis() / 1000.0
        return (readNs(clock.sinceBoot) + clock.offsetNs) / 1e9
    }

    @Synchronized fun stop() { running = null }
}

/**
 * Stage 3 Android binding for HandsRecognizing.
 *
 * Mirrors the iOS V1 HandsRecognizing API surface.
 * MediaPipe tasks-vision handles landmark detection; results are pushed to
 * the C++ film buffer via JNI (HandsRecognizerNative).
 */
class HandsRecognizing(private val context: Context) {

    // ---- Callbacks (mirrors iOS API) ----------------------------------------

    /** Every camera frame, on MediaPipe's result thread. */
    var handFrameCallback: ((HandFrame) -> Unit)? = null

    // ---- Config / state -----------------------------------------------------

    private var config: HandsRecognizingConfig = HandsRecognizingConfig()
    private var nativeHandle: Long = 0L
    private var landmarker: HandLandmarker? = null
    private val shotClock = ShotClock()

    // MediaPipe reports a result by the whole millisecond the frame was
    // submitted with, so the frame's exact time is kept under it until the
    // result arrives. Written on the camera thread, read on MediaPipe's.
    private val frameTimesByMs = HashMap<Long, Double>()

    // ---- Lifecycle ----------------------------------------------------------

    fun initialize(config: HandsRecognizingConfig) {
        this.config   = config
        nativeHandle  = HandsRecognizerNative.create()

        val modelPath = "hand_landmarker.task"   // bundled as Android asset

        val baseOpts = BaseOptions.builder()
            .setModelAssetPath(modelPath)
            .build()

        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(baseOpts)
            .setNumHands(if (config.detectBothHands) 2 else 1)
            .setMinHandDetectionConfidence(config.minDetectionConfidence)
            .setMinTrackingConfidence(config.minTrackingConfidence)
            .setMinHandPresenceConfidence(config.minDetectionConfidence)
            .setRunningMode(com.google.mediapipe.tasks.vision.core.RunningMode.LIVE_STREAM)
            .setResultListener { result, _ ->
                takeFrameTime(result.timestampMs())?.let { onLandmarkerResult(result, it) }
            }
            .setErrorListener { e -> Log.e(TAG, "MediaPipe error", e) }
            .build()

        landmarker = HandLandmarker.createFromOptions(context, options)
    }

    fun stop() {
        landmarker?.close()
        landmarker = null
        shotClock.stop()
        if (nativeHandle != 0L) {
            HandsRecognizerNative.reset(nativeHandle)
        }
    }

    fun destroy() {
        stop()
        if (nativeHandle != 0L) {
            HandsRecognizerNative.destroy(nativeHandle)
            nativeHandle = 0L
        }
    }

    /** The current time on the clock of [HandShot.timestamp], for the timers. */
    fun now(): Double = shotClock.now()

    /**
     * Push a camera frame to MediaPipe for async processing.
     * [frameNs] is ImageProxy.imageInfo.timestamp, the camera's time of the frame.
     * [rotationDegrees] is from ImageProxy.imageInfo.rotationDegrees — the rotation
     * needed to bring the raw sensor image upright (matches display orientation).
     */
    fun pushFrame(image: Image, frameNs: Long, rotationDegrees: Int = 0) {
        val landmarker = landmarker ?: run {
            Log.w(TAG, "pushFrame: landmarker is null — initialize() not called?")
            return
        }
        // Convert YUV_420_888 → Bitmap, then rotate to display orientation.
        var bitmap = image.toBitmap()
        if (rotationDegrees != 0) {
            val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }
        Log.v(TAG, "pushFrame: ${bitmap.width}x${bitmap.height} rot=${rotationDegrees}")
        val mpImage = BitmapImageBuilder(bitmap).build()
        val timestamp   = shotClock.timeOf(frameNs)
        val timestampMs = Math.round(timestamp * 1000)
        synchronized(frameTimesByMs) { frameTimesByMs[timestampMs] = timestamp }
        landmarker.detectAsync(mpImage, timestampMs)
    }

    private fun takeFrameTime(ms: Long): Double? = synchronized(frameTimesByMs) {
        val timestamp = frameTimesByMs[ms]
        // Frames MediaPipe dropped never get a result; their entries go here.
        frameTimesByMs.keys.removeAll { it <= ms }
        timestamp
    }

    /** Harvest the accumulated HandFilm and reset the buffer. */
    fun harvestHandfilm(): HandFilm {
        if (nativeHandle == 0L) return HandFilm(emptyList(), 0.0)
        val raw = HandsRecognizerNative.harvest(nativeHandle)
        return parseHandFilm(raw)
    }

    fun resetHandfilm() {
        if (nativeHandle != 0L) HandsRecognizerNative.reset(nativeHandle)
    }

    // ---- Private — MediaPipe result handler ---------------------------------

    private fun onLandmarkerResult(result: HandLandmarkerResult, timestamp: Double) {
        val shots = mutableListOf<HandShot>()
        for ((handIndex, points) in result.landmarks().withIndex()) {
            // MediaPipe occasionally returns an all-zero detection; it is no
            // hand, so it is dropped and does not count as one.
            val dx = points[9].x() - points[0].x()
            val dy = points[9].y() - points[0].y()
            val dz = points[9].z() - points[0].z()
            if (dx * dx + dy * dy + dz * dz < 1e-12f) continue

            val label = result.handedness().getOrNull(handIndex)?.firstOrNull()?.categoryName()
            shots += HandShot(points.map { Point3D(it.x(), it.y(), it.z()) }, timestamp,
                              if (label?.lowercase() == "left") Handedness.LEFT else Handedness.RIGHT)
        }

        val landmarks = FloatArray(shots.size * 63)
        shots.forEachIndexed { i, shot -> shot.copyLandmarks(landmarks, i * 63) }
        val slots = HandsRecognizerNative.pushFrame(
            nativeHandle, landmarks, IntArray(shots.size) { shots[it].handedness.code }, timestamp)

        val hands = shots.indices.filter { slots[it] >= 0 }.map { TrackedHand(slots[it], shots[it]) }
        handFrameCallback?.invoke(HandFrame(timestamp, hands))
    }

    // ---- Flat double-array → HandFilm ----------------------------------------

    private fun parseHandFilm(raw: DoubleArray): HandFilm {
        if (raw.size < 2) return HandFilm(emptyList(), 0.0)
        val startTime  = raw[0]
        val shotCount  = raw[1].toInt()
        val shots      = mutableListOf<HandShot>()
        for (i in 0 until shotCount) {
            val base       = 2 + i * 66
            val ts         = raw[base + 0]
            val handedness = raw[base + 1].toInt()
            val isAbsent   = raw[base + 2] != 0.0
            val pts        = (0 until 21).map { j ->
                Point3D(raw[base + 3 + j * 3].toFloat(), raw[base + 4 + j * 3].toFloat(),
                        raw[base + 5 + j * 3].toFloat())
            }
            shots += HandShot(pts, ts,
                when (handedness) { 0 -> Handedness.LEFT; 1 -> Handedness.RIGHT; else -> Handedness.UNKNOWN },
                isAbsent)
        }
        return HandFilm(shots, startTime)
    }

    // ---- YUV_420_888 → NV21 → Bitmap ----------------------------------------
    //
    // The U/V planes in YUV_420_888 can have pixelStride == 2 (semi-planar) or 1
    // (fully-planar). We must walk each pixel individually to build a correct NV21
    // array; a raw buffer.get() copy only works when pixelStride == 1.

    private fun Image.toBitmap(): Bitmap {
        val w = width; val h = height
        val nv21 = ByteArray(w * h * 3 / 2)

        // --- Y plane (always pixelStride == 1, but rowStride may be padded) ---
        val yPlane = planes[0]
        val yBuf   = yPlane.buffer
        val yRowStride = yPlane.rowStride
        if (yRowStride == w) {
            yBuf.get(nv21, 0, w * h)
        } else {
            for (row in 0 until h) {
                yBuf.position(row * yRowStride)
                yBuf.get(nv21, row * w, w)
            }
        }

        // --- VU interleaved for NV21 (V first, then U per pixel) --------------
        val vPlane = planes[2]; val uPlane = planes[1]
        val vBuf   = vPlane.buffer; val uBuf = uPlane.buffer
        val vRowStride   = vPlane.rowStride;   val uRowStride   = uPlane.rowStride
        val vPixelStride = vPlane.pixelStride; val uPixelStride = uPlane.pixelStride

        var offset = w * h
        for (row in 0 until h / 2) {
            for (col in 0 until w / 2) {
                nv21[offset++] = vBuf.get(row * vRowStride + col * vPixelStride)
                nv21[offset++] = uBuf.get(row * uRowStride + col * uPixelStride)
            }
        }

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, w, h, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, w, h), 90, out)
        return BitmapFactory.decodeByteArray(out.toByteArray(), 0, out.size())
    }
}

// ---- Data classes (Kotlin equivalents of C/Swift types) --------------------

data class Point3D(val x: Float, val y: Float, val z: Float)

/** [code] is the C library's cg_handedness. */
enum class Handedness(internal val code: Int) { LEFT(0), RIGHT(1), UNKNOWN(2) }

data class HandShot(
    val landmarks:   List<Point3D>,
    val timestamp:   Double,
    val handedness:  Handedness,
    val isAbsent:    Boolean = false
) {
    internal fun copyLandmarks(out: FloatArray, offset: Int) {
        landmarks.forEachIndexed { i, point ->
            out[offset + i * 3]     = point.x
            out[offset + i * 3 + 1] = point.y
            out[offset + i * 3 + 2] = point.z
        }
    }
}

/**
 * A hand of one camera frame, with the slot the hand tracker gave it. A hand
 * keeps its slot, 0 or 1, while it is tracked.
 */
data class TrackedHand(val slot: Int, val shot: HandShot)

/** The hands of one camera frame. [hands] is empty when no hand is in view. */
data class HandFrame(val timestamp: Double, val hands: List<TrackedHand>)

data class HandFilm(
    val frames:    List<HandShot>,
    val startTime: Double
) {
    val endTime:        Double get() = frames.lastOrNull()?.timestamp ?: startTime
    val gestureDuration: Double get() = endTime - startTime
    val inViewDuration: Double get() {
        val visible = frames.filter { !it.isAbsent }
        if (visible.size < 2) return 0.0
        return visible.zipWithNext().sumOf { (a, b) -> b.timestamp - a.timestamp }
    }
    val inViewFrameCount: Int get() = frames.count { !it.isAbsent }
}

data class HandsRecognizingConfig(
    val detectBothHands:        Boolean = true,
    val minDetectionConfidence: Float   = 0.5f,
    val minTrackingConfidence:  Float   = 0.5f
)

// ---- JNI native declarations -----------------------------------------------

internal object HandsRecognizerNative {
    init { System.loadLibrary("cameragestures") }

    @JvmStatic external fun create(): Long
    @JvmStatic external fun destroy(handle: Long)
    /** 63 landmark floats and one handedness per hand. Returns each hand's slot. */
    @JvmStatic external fun pushFrame(
        handle: Long, landmarks: FloatArray, handedness: IntArray, timestamp: Double): IntArray
    @JvmStatic external fun harvest(handle: Long): DoubleArray
    @JvmStatic external fun reset(handle: Long)
}
