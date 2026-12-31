package com.cameragestures.demo

import android.content.Context
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.cameragestures.GestureModel
import com.cameragestures.HandFrame
import com.cameragestures.HandGestureRecognizing
import com.cameragestures.HandsRecognizing
import com.cameragestures.HandsRecognizingConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONArray
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

private const val TAG = "GestureViewModel"

sealed class ModelState {
    object Loading : ModelState()
    object Ready : ModelState()
    data class Error(val message: String) : ModelState()
}

class GestureViewModel(private val context: Context) : ViewModel() {

    val detectedGesture = MutableStateFlow<String?>(null)
    val modelState      = MutableStateFlow<ModelState>(ModelState.Loading)
    /** Whether the gate of each hand is open, by slot. */
    val openGates       = MutableStateFlow(listOf(false, false))
    /** Mean rate over the last 30 camera frames. */
    val measuredFps     = MutableStateFlow(0.0)
    /** Null is Auto. */
    val targetFps       = MutableStateFlow<Int?>(null)
    val cameraError     = MutableStateFlow<String?>(null)

    // Single serial executor for all recognizer operations.
    private val pipelineExecutor = Executors.newSingleThreadExecutor()

    private val handsRecognizing     = HandsRecognizing(context)
    private val gestureModel         = GestureModel()
    private val gestureRecognizing   = HandGestureRecognizing()
    private val initialized          = AtomicBoolean(false)
    private val frameTimes           = ArrayDeque<Double>() // pipelineExecutor only

    init {
        viewModelScope.launch(Dispatchers.IO) { initPipeline() }
        startTimerLoop()
    }

    // ---- Init ---------------------------------------------------------------

    private fun initPipeline() {
        val gestureFile  = copyAsset("gesture_model.tflite")
        val idsFile      = copyAsset("gesture_ids.json")
        val poseFile     = copyAsset("pose_model.tflite")
        val manifestFile = copyAsset("pose_manifest.json")

        if (gestureFile == null || idsFile == null || poseFile == null || manifestFile == null) {
            modelState.value = ModelState.Error(
                "A model file is missing.\n" +
                "See PUT_MODEL_FILES_HERE.txt in apps/demo-android/app/src/main/assets/."
            )
            return
        }

        val ids = JSONArray(idsFile.readText()).let { json -> List(json.length()) { json.getString(it) } }
        if (!gestureModel.loadWithIds(gestureFile.absolutePath, ids)) {
            modelState.value = ModelState.Error("Failed to load gesture model (TFLite error).")
            return
        }
        if (!gestureModel.loadPose(poseFile.absolutePath, manifestFile.absolutePath)) {
            modelState.value = ModelState.Error("Failed to load pose model.")
            return
        }

        val created = gestureRecognizing.create(gestureModel)
        if (!created) {
            modelState.value = ModelState.Error("Failed to create recognizer.")
            return
        }

        gestureRecognizing.onGestureDetected = { name, confidence ->
            Log.d(TAG, "Gesture: $name (${String.format("%.2f", confidence)})")
            viewModelScope.launch {
                detectedGesture.value = name
                delay(3_000)
                detectedGesture.compareAndSet(name, null)
            }
        }

        // MediaPipe result thread → pipelineExecutor.
        handsRecognizing.handFrameCallback = { frame ->
            pipelineExecutor.execute {
                gestureRecognizing.processFrame(frame)
                openGates.value = List(2) { gestureRecognizing.isGateOpen(it) }
                measureFps(frame)
            }
        }

        handsRecognizing.initialize(HandsRecognizingConfig())
        initialized.set(true)
        modelState.value = ModelState.Ready
    }

    // ---- Camera frames ------------------------------------------------------

    /** Called from the CameraX ImageAnalysis executor on every frame. */
    fun onFrame(imageProxy: ImageProxy) {
        val image = imageProxy.image
        if (image != null && initialized.get()) {
            // MediaPipe detectAsync is thread-safe; call directly from the analyzer thread.
            val rotation = imageProxy.imageInfo.rotationDegrees
            handsRecognizing.pushFrame(image, imageProxy.imageInfo.timestamp, rotation)
        }
        imageProxy.close()
    }

    fun onCameraStopped() {
        pipelineExecutor.execute { gestureRecognizing.cameraStopped() }
    }

    private fun measureFps(frame: HandFrame) {
        // A gap means that the camera was restarted.
        if (frameTimes.isNotEmpty() && frame.timestamp - frameTimes.last() > 1) frameTimes.clear()
        frameTimes.addLast(frame.timestamp)
        if (frameTimes.size > 31) frameTimes.removeFirst()
        if (frameTimes.size > 1) {
            measuredFps.value = (frameTimes.size - 1) / (frameTimes.last() - frameTimes.first())
        }
    }

    // ---- Timer loop ---------------------------------------------------------

    private fun startTimerLoop() {
        viewModelScope.launch {
            while (isActive) {
                delay(10)
                if (initialized.get()) {
                    pipelineExecutor.execute { gestureRecognizing.tickTimers(handsRecognizing.now()) }
                }
            }
        }
    }

    // ---- Cleanup ------------------------------------------------------------

    override fun onCleared() {
        initialized.set(false)
        handsRecognizing.destroy()
        gestureRecognizing.destroy()
        gestureModel.destroy()
        pipelineExecutor.shutdown()
    }

    // ---- Helpers ------------------------------------------------------------

    private fun copyAsset(name: String): File? = try {
        // Copied on every start, so an updated app does not keep its old models.
        val file = File(context.filesDir, name)
        context.assets.open(name).use { input ->
            file.outputStream().use { input.copyTo(it) }
        }
        file
    } catch (e: Exception) {
        Log.w(TAG, "Asset not found: $name — ${e.message}")
        null
    }
}

class GestureViewModelFactory(private val context: Context) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T =
        GestureViewModel(context.applicationContext) as T
}
