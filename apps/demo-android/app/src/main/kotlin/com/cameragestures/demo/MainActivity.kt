package com.cameragestures.demo

import android.Manifest
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.os.Bundle
import android.util.Range
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.concurrent.futures.await
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.viewmodel.compose.viewModel
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.isGranted
import com.google.accompanist.permissions.rememberPermissionState
import com.google.accompanist.permissions.shouldShowRationale
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color    = Color.Black
                ) {
                    DemoScreen()
                }
            }
        }
    }
}

// ---- Root screen ------------------------------------------------------------

@OptIn(ExperimentalPermissionsApi::class)
@Composable
fun DemoScreen(
    vm: GestureViewModel = viewModel(
        factory = GestureViewModelFactory(LocalContext.current)
    )
) {
    val cameraPermission  = rememberPermissionState(Manifest.permission.CAMERA)
    val detectedGesture   by vm.detectedGesture.collectAsState()
    val modelState        by vm.modelState.collectAsState()
    val targetFps         by vm.targetFps.collectAsState()
    val cameraError       by vm.cameraError.collectAsState()

    LaunchedEffect(Unit) {
        if (!cameraPermission.status.isGranted) {
            cameraPermission.launchPermissionRequest()
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {

        when {
            !cameraPermission.status.isGranted -> {
                PermissionPlaceholder(
                    showRationale = cameraPermission.status.shouldShowRationale,
                    onRequest     = { cameraPermission.launchPermissionRequest() }
                )
            }
            else -> {
                CameraPreview(
                    targetFps = targetFps,
                    onFrame   = vm::onFrame,
                    onStopped = vm::onCameraStopped,
                    onError   = { vm.cameraError.value = it },
                    modifier  = Modifier.fillMaxSize()
                )

                // Status / error overlay (loading or error states)
                when (val state = modelState) {
                    is ModelState.Loading -> LoadingOverlay()
                    is ModelState.Error   -> ErrorOverlay(state.message)
                    is ModelState.Ready   -> { /* no status overlay */ }
                }

                // Gesture result overlay
                if (modelState is ModelState.Ready) {
                    GestureOverlay(
                        gesture  = detectedGesture,
                        modifier = Modifier.align(Alignment.BottomCenter)
                    )
                }
                cameraError?.let { ErrorOverlay(it) }
                StatusBar(vm, Modifier.align(Alignment.TopCenter))
            }
        }
    }
}

// ---- Camera preview ---------------------------------------------------------

/** [targetFps] locks the camera to a rate; null lets the camera choose. */
@Composable
fun CameraPreview(
    targetFps: Int?,
    onFrame:   (androidx.camera.core.ImageProxy) -> Unit,
    onStopped: () -> Unit,
    onError:   (String?) -> Unit,
    modifier:  Modifier = Modifier
) {
    val context        = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor       = remember { Executors.newSingleThreadExecutor() }
    val previewView    = remember { PreviewView(context) }

    DisposableEffect(Unit) { onDispose { executor.shutdown() } }

    // CameraX stops the camera with the activity.
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) onStopped()
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(targetFps) {
        // Use await() (concurrent-futures-ktx) to avoid a direct ListenableFuture reference.
        val provider = ProcessCameraProvider.getInstance(context).await()
        provider.unbindAll()
        onStopped()
        if (targetFps != null && !supportsFixedRate(provider, targetFps)) {
            onError("The camera does not support $targetFps fps. Choose another Target FPS.")
            return@LaunchedEffect
        }
        onError(null)

        val previewBuilder = Preview.Builder()
        if (targetFps != null) lockRate(previewBuilder, targetFps)
        val preview = previewBuilder.build().also {
            it.setSurfaceProvider(previewView.surfaceProvider)
        }

        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(previewView.display?.rotation ?: android.view.Surface.ROTATION_0)
            .build()
            .also { it.setAnalyzer(executor, onFrame) }

        provider.bindToLifecycle(lifecycleOwner, CAMERA, preview, analysis)
    }

    AndroidView(factory = { previewView }, modifier = modifier)
}

private val CAMERA = CameraSelector.DEFAULT_FRONT_CAMERA

@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
private fun supportsFixedRate(provider: ProcessCameraProvider, fps: Int): Boolean {
    val camera = CAMERA.filter(provider.availableCameraInfos).firstOrNull() ?: return false
    val ranges = Camera2CameraInfo.from(camera)
        .getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
    return ranges != null && Range(fps, fps) in ranges
}

/** The rate applies to the whole camera session, so one use case sets it. */
@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
private fun lockRate(builder: Preview.Builder, fps: Int) {
    Camera2Interop.Extender(builder)
        .setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(fps, fps))
}

// ---- Overlays ---------------------------------------------------------------

/** Gate state of each hand, the measured frame rate, and the Target FPS choice. */
@Composable
fun StatusBar(vm: GestureViewModel, modifier: Modifier = Modifier) {
    val openGates   by vm.openGates.collectAsState()
    val measuredFps by vm.measuredFps.collectAsState()
    val targetFps   by vm.targetFps.collectAsState()

    Column(
        modifier = modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .background(Color.Black.copy(alpha = 0.55f))
            .padding(horizontal = 12.dp, vertical = 4.dp)
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            openGates.forEachIndexed { slot, open ->
                Text("Hand $slot: ${if (open) "Open" else "Closed"}",
                     color = if (open) Color.Green else Color.White)
            }
            Text("%.1f fps".format(measuredFps), color = Color.White)
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Target FPS", color = Color.White)
            for (fps in listOf(null, 15, 24, 30)) {
                TextButton(onClick = { vm.targetFps.value = fps }) {
                    Text(fps?.toString() ?: "Auto",
                         color = if (fps == targetFps) Color.Green else Color.White)
                }
            }
        }
    }
}

@Composable
fun GestureOverlay(gesture: String?, modifier: Modifier = Modifier) {
    Box(
        modifier          = modifier
            .fillMaxWidth()
            .padding(bottom = 48.dp),
        contentAlignment  = Alignment.Center
    ) {
        val label = gesture ?: ""
        if (label.isNotEmpty()) {
            Text(
                text      = label,
                fontSize  = 36.sp,
                color     = Color.White,
                textAlign = TextAlign.Center,
                modifier  = Modifier
                    .background(Color.Black.copy(alpha = 0.55f), MaterialTheme.shapes.medium)
                    .padding(horizontal = 24.dp, vertical = 12.dp)
            )
        }
    }
}

@Composable
fun LoadingOverlay() {
    Box(
        modifier         = Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.6f)),
        contentAlignment = Alignment.Center
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            CircularProgressIndicator(color = Color.White)
            Spacer(Modifier.height(16.dp))
            Text("Loading gesture model…", color = Color.White)
        }
    }
}

@Composable
fun ErrorOverlay(message: String) {
    Box(
        modifier         = Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.8f))
            .padding(32.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text      = message,
            color     = Color(0xFFFF6B6B),
            fontSize  = 16.sp,
            textAlign = TextAlign.Center
        )
    }
}

@Composable
fun PermissionPlaceholder(showRationale: Boolean, onRequest: () -> Unit) {
    Column(
        modifier            = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .padding(32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text      = if (showRationale)
                "Camera access is required to detect hand gestures."
            else
                "Waiting for camera permission…",
            color     = Color.White,
            textAlign = TextAlign.Center
        )
        if (showRationale) {
            Spacer(Modifier.height(24.dp))
            Button(onClick = onRequest) { Text("Grant Permission") }
        }
    }
}
