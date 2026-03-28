package com.example.flutter_cam

import android.content.Context
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.common.util.concurrent.ListenableFuture
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException

class NativeCameraController(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
) {
    private val mainExecutor = ContextCompat.getMainExecutor(context)
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    @Volatile
    private var cameraProvider: ProcessCameraProvider? = null

    @Volatile
    private var camera: Camera? = null

    @Volatile
    private var previewUseCase: Preview? = null

    @Volatile
    private var imageCapture: ImageCapture? = null

    @Volatile
    private var imageAnalysis: ImageAnalysis? = null

    @Volatile
    private var previewView: PreviewView? = null

    @Volatile
    private var cameraStarted = false

    @Volatile
    private var captureQuality = 95

    @Volatile
    private var latestPreviewBytes: ByteArray? = null

    @Volatile
    private var latestPreviewWidth = 0

    @Volatile
    private var latestPreviewHeight = 0

    @Volatile
    private var focusLockedRequested = false

    @Volatile
    private var focusLockedConfirmed = false

    @Volatile
    private var focusSettled = false

    @Volatile
    private var focusState = "idle"

    @Volatile
    private var focusDistance: Double? = null

    @Volatile
    private var lockedFocusDistance: Float? = null

    @Volatile
    private var minimumFocusDistance: Float? = null

    @Volatile
    private var lastPreviewUpdateMs = 0L

    fun startCamera(
        onSuccess: () -> Unit,
        onError: (String) -> Unit,
    ) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener(
            {
                try {
                    cameraProvider = providerFuture.get()
                    bindUseCases()
                    cameraStarted = true
                    onSuccess()
                } catch (exc: Exception) {
                    onError("Native camera start failed: ${exc.message ?: exc.javaClass.simpleName}")
                }
            },
            mainExecutor,
        )
    }

    fun stopCamera() {
        cameraProvider?.unbindAll()
        camera = null
        previewUseCase = null
        imageCapture = null
        imageAnalysis = null
        cameraStarted = false
        focusLockedRequested = false
        focusLockedConfirmed = false
        focusSettled = false
        focusState = "stopped"
        lockedFocusDistance = null
        minimumFocusDistance = null
    }

    fun dispose() {
        stopCamera()
        cameraExecutor.shutdown()
        cameraExecutor.awaitTermination(1, TimeUnit.SECONDS)
    }

    fun obtainPreviewView(viewContext: Context): View {
        val view = previewView ?: PreviewView(viewContext).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }.also {
            previewView = it
            previewUseCase?.setSurfaceProvider(it.surfaceProvider)
        }

        val parent = view.parent
        if (parent is ViewGroup) {
            parent.removeView(view)
        }

        return FrameLayout(viewContext).apply {
            addView(
                view,
                FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                ),
            )
        }
    }

    fun getZoomState(): Map<String, Any?> {
        val zoomState = camera?.cameraInfo?.zoomState?.value
        val minZoom = zoomState?.minZoomRatio?.toDouble() ?: 1.0
        val maxZoom = zoomState?.maxZoomRatio?.toDouble() ?: 1.0
        val currentZoom = zoomState?.zoomRatio?.toDouble() ?: minZoom
        return mapOf(
            "ok" to cameraStarted,
            "supported" to cameraStarted,
            "min" to minZoom,
            "max" to maxZoom,
            "current" to currentZoom,
            "captureQuality" to captureQuality,
        )
    }

    fun setZoomRatio(
        ratio: Double,
        onSuccess: (Map<String, Any?>) -> Unit,
        onError: (String) -> Unit,
    ) {
        val currentCamera = camera
        if (currentCamera == null) {
            onError("Camera is not started.")
            return
        }
        val zoomState = currentCamera.cameraInfo.zoomState.value
        val minZoom = zoomState?.minZoomRatio?.toDouble() ?: 1.0
        val maxZoom = zoomState?.maxZoomRatio?.toDouble() ?: 1.0
        val clamped = ratio.coerceIn(minZoom, maxZoom)
        val future = currentCamera.cameraControl.setZoomRatio(clamped.toFloat())
        completeFuture(
            future = future,
            onSuccess = {
                onSuccess(
                    getZoomState() + mapOf(
                        "ok" to true,
                        "note" to "Zoom updated to ${"%.2f".format(clamped)}x.",
                    ),
                )
            },
            onError = onError,
        )
    }

    fun captureJpegBytes(
        onSuccess: (ByteArray) -> Unit,
        onError: (String) -> Unit,
    ) {
        val capture = imageCapture
        if (capture == null) {
            onError("ImageCapture is not ready.")
            return
        }
        capture.takePicture(
            mainExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    try {
                        val bytes = imageProxyToJpegBytes(image, captureQuality)
                        onSuccess(bytes)
                    } catch (exc: Exception) {
                        onError("Capture conversion failed: ${exc.message ?: exc.javaClass.simpleName}")
                    } finally {
                        image.close()
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    onError("Capture failed: ${exception.message ?: exception.javaClass.simpleName}")
                }
            },
        )
    }

    fun getPreviewJpegBytes(
        onSuccess: (ByteArray) -> Unit,
        onError: (String) -> Unit,
    ) {
        latestPreviewBytes?.let(onSuccess)
            ?: captureJpegBytes(
                onSuccess = onSuccess,
                onError = onError,
            )
    }

    fun applyCalibrationPreset(
        onSuccess: (Map<String, Any?>) -> Unit,
        onError: (String) -> Unit,
    ) {
        val zoomState = getZoomState()
        val minZoom = (zoomState["min"] as? Number)?.toDouble() ?: 1.0
        val maxZoom = (zoomState["max"] as? Number)?.toDouble() ?: 1.0
        val targetZoom = 0.6.coerceIn(minZoom, maxZoom)
        setZoomRatio(
            ratio = targetZoom,
            onSuccess = { state ->
                onSuccess(
                    state + mapOf(
                        "ok" to true,
                        "note" to if (targetZoom <= 0.61) {
                            "Calibration preset applied."
                        } else {
                            "Calibration preset applied with widest available zoom (${String.format("%.2f", targetZoom)}x)."
                        },
                    ),
                )
            },
            onError = onError,
        )
    }

    fun autoFocusOnce(
        xNorm: Float,
        yNorm: Float,
        onSuccess: () -> Unit,
        onError: (String) -> Unit,
    ) {
        val currentCamera = camera
        if (currentCamera == null) {
            onError("Camera is not started.")
            return
        }
        val factory = previewView?.meteringPointFactory
        val clampedX = xNorm.coerceIn(0f, 1f)
        val clampedY = yNorm.coerceIn(0f, 1f)
        val meteringPoint = if (factory != null) {
            factory.createPoint(clampedX, clampedY)
        } else {
            PreviewView(context).meteringPointFactory.createPoint(clampedX, clampedY)
        }
        focusState = "focusing"
        focusSettled = false
        val future = try {
            currentCamera.cameraControl.startFocusAndMetering(
                FocusMeteringAction.Builder(meteringPoint).build(),
            )
        } catch (exc: IllegalArgumentException) {
            // Some devices do not support explicit AF metering points through CameraX.
            // Fall back to the current continuous-AF preview state and allow focus lock
            // to freeze that state instead of failing the whole lock workflow.
            focusState = "focused"
            focusSettled = true
            onSuccess()
            return
        }
        completeFuture(
            future = future,
            onSuccess = {
                focusState = "focused"
                focusSettled = true
                onSuccess()
            },
            onError = { message ->
                val lowered = message.lowercase()
                if (lowered.contains("meteringpoint") || lowered.contains("metering point")) {
                    focusState = "focused"
                    focusSettled = true
                    onSuccess()
                    return@completeFuture
                }
                focusState = "focus_failed"
                focusSettled = false
                onError(message)
            },
        )
    }

    fun setFocusLocked(enabled: Boolean): Map<String, Any?> {
        if (!cameraStarted) {
            return mapOf("ok" to false, "focusLocked" to false, "message" to "Camera is not started.")
        }
        if (enabled) {
            val minFocus = minimumFocusDistance ?: 0f
            val candidateDistance = (focusDistance?.toFloat() ?: lockedFocusDistance ?: 0f).coerceIn(0f, maxOf(minFocus, 0f))
            if (minFocus <= 0f && candidateDistance <= 0f) {
                return mapOf(
                    "ok" to false,
                    "focusLocked" to false,
                    "message" to "Manual focus lock is not supported on this camera.",
                )
            }
            lockedFocusDistance = candidateDistance
        } else {
            lockedFocusDistance = null
        }
        focusLockedRequested = enabled
        focusLockedConfirmed = false
        focusState = if (enabled) "locked" else "auto"
        if (!enabled) {
            focusSettled = false
        }
        return try {
            camera?.cameraControl?.cancelFocusAndMetering()
            bindUseCases()
            focusLockedConfirmed = enabled == (lockedFocusDistance != null)
            mapOf(
                "ok" to true,
                "focusLocked" to enabled,
                "focusDistance" to focusDistance,
                "message" to if (enabled) {
                    "Focus lock applied at ${"%.4f".format(lockedFocusDistance ?: 0f)} diopters."
                } else {
                    "Focus returned to auto."
                },
            )
        } catch (exc: Exception) {
            focusLockedRequested = false
            focusLockedConfirmed = false
            lockedFocusDistance = null
            focusState = "focus_lock_failed"
            mapOf(
                "ok" to false,
                "focusLocked" to false,
                "message" to (exc.message ?: exc.javaClass.simpleName),
            )
        }
    }

    fun captureOpticsProfile(): Map<String, Any?> {
        if (!cameraStarted) {
            return mapOf("ok" to false, "message" to "Camera is not started.")
        }
        val minFocus = minimumFocusDistance ?: 0f
        val currentDistance = (focusDistance?.toFloat() ?: lockedFocusDistance)
        val manualSupported = minFocus > 0f
        if (manualSupported && currentDistance != null) {
            lockedFocusDistance = currentDistance.coerceIn(0f, minFocus)
            focusLockedRequested = true
            focusLockedConfirmed = false
            return try {
                bindUseCases()
                focusLockedConfirmed = true
                focusState = "locked"
                focusSettled = true
                mapOf(
                    "ok" to true,
                    "manualFocusEnabled" to true,
                    "manualFocusDistance" to lockedFocusDistance,
                    "focusDistance" to focusDistance,
                    "message" to "Optics profile captured from current focus state.",
                )
            } catch (exc: Exception) {
                focusLockedRequested = false
                focusLockedConfirmed = false
                lockedFocusDistance = null
                mapOf("ok" to false, "message" to (exc.message ?: exc.javaClass.simpleName))
            }
        }
        return mapOf(
            "ok" to true,
            "manualFocusEnabled" to false,
            "manualFocusDistance" to null,
            "focusDistance" to focusDistance,
            "message" to "Camera does not expose adjustable manual focus; profile captured without manual focus.",
        )
    }

    fun applyOpticsProfile(profile: Map<String, Any?>): Map<String, Any?> {
        if (!cameraStarted) {
            return mapOf("ok" to false, "message" to "Camera is not started.")
        }
        val enableManual = profile["manualFocusEnabled"] == true
        val requestedDistance = (profile["manualFocusDistance"] as? Number)?.toFloat()
        val minFocus = minimumFocusDistance ?: 0f
        if (enableManual && requestedDistance != null && minFocus > 0f) {
            lockedFocusDistance = requestedDistance.coerceIn(0f, minFocus)
            focusLockedRequested = true
        } else {
            lockedFocusDistance = null
            focusLockedRequested = false
        }
        focusLockedConfirmed = false
        return try {
            bindUseCases()
            focusLockedConfirmed = focusLockedRequested == (lockedFocusDistance != null)
            mapOf(
                "ok" to true,
                "manualFocusEnabled" to focusLockedRequested,
                "manualFocusDistance" to lockedFocusDistance,
                "message" to if (focusLockedRequested) "Saved optics profile applied." else "Saved optics profile applied without manual focus.",
            )
        } catch (exc: Exception) {
            mapOf("ok" to false, "message" to (exc.message ?: exc.javaClass.simpleName))
        }
    }

    fun getFocusStatus(): Map<String, Any?> {
        return mapOf(
            "focusSupported" to true,
            "exposureSupported" to false,
            "whiteBalanceSupported" to false,
            "focusLockedRequested" to focusLockedRequested,
            "focusLockedConfirmed" to focusLockedConfirmed,
            "focusLocked" to (focusLockedRequested && focusLockedConfirmed),
            "focusState" to focusState,
            "focusSettled" to focusSettled,
            "focusDistance" to focusDistance,
        )
    }

    fun setCaptureQuality(quality: Int): Map<String, Any?> {
        captureQuality = quality.coerceIn(50, 100)
        return mapOf(
            "ok" to true,
            "captureQuality" to captureQuality,
        )
    }

    private fun bindUseCases() {
        val provider = cameraProvider ?: error("CameraProvider unavailable.")
        provider.unbindAll()

        val previewBuilder = Preview.Builder()
        val captureBuilder = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
        val analysisBuilder = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        val useManualFocus = focusLockedRequested && lockedFocusDistance != null
        val afMode = if (useManualFocus) CaptureRequest.CONTROL_AF_MODE_OFF else CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
        Camera2Interop.Extender(previewBuilder).setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, afMode)
        Camera2Interop.Extender(captureBuilder).setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, afMode)
        Camera2Interop.Extender(analysisBuilder).setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, afMode)
        if (useManualFocus) {
            val lockedDistance = lockedFocusDistance ?: 0f
            Camera2Interop.Extender(previewBuilder).setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, lockedDistance)
            Camera2Interop.Extender(captureBuilder).setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, lockedDistance)
            Camera2Interop.Extender(analysisBuilder).setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, lockedDistance)
        }
        val captureCallback = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(
                session: CameraCaptureSession,
                request: CaptureRequest,
                result: TotalCaptureResult,
            ) {
                val distance = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
                if (distance != null) {
                    focusDistance = distance.toDouble()
                    if (!focusLockedRequested) {
                        lockedFocusDistance = distance
                    }
                }
                val afState = result.get(CaptureResult.CONTROL_AF_STATE)
                if (!focusLockedRequested) {
                    focusState = when (afState) {
                        CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN -> "focusing"
                        CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED,
                        CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED -> "focused"
                        CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED,
                        CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED -> "unfocused"
                        else -> focusState
                    }
                    focusSettled = afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                        afState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED
                }
            }
        }
        Camera2Interop.Extender(previewBuilder).setSessionCaptureCallback(captureCallback)
        Camera2Interop.Extender(captureBuilder).setSessionCaptureCallback(captureCallback)

        val preview = previewBuilder.build()
        val capture = captureBuilder.build()
        val analysis = analysisBuilder.build()

        analysis.setAnalyzer(cameraExecutor) { image ->
            analyzePreviewFrame(image)
        }

        val boundCamera = provider.bindToLifecycle(
            lifecycleOwner,
            CameraSelector.DEFAULT_BACK_CAMERA,
            preview,
            capture,
            analysis,
        )

        previewView?.let { preview.setSurfaceProvider(it.surfaceProvider) }

        camera = boundCamera
        previewUseCase = preview
        imageCapture = capture
        imageAnalysis = analysis
        minimumFocusDistance =
            Camera2CameraInfo.from(boundCamera.cameraInfo).getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)
        if (useManualFocus) {
            focusLockedConfirmed = true
            focusState = "locked"
            focusSettled = true
        } else {
            focusLockedConfirmed = false
            focusState = "ready"
            focusSettled = false
        }
    }

    private fun analyzePreviewFrame(image: ImageProxy) {
        try {
            val now = System.currentTimeMillis()
            if ((now - lastPreviewUpdateMs) < 180L) {
                return
            }
            val jpeg = imageProxyToJpegBytes(image, minOf(captureQuality, 80))
            latestPreviewBytes = jpeg
            latestPreviewWidth = image.width
            latestPreviewHeight = image.height
            lastPreviewUpdateMs = now
        } catch (_: Exception) {
            // Keep last preview image if conversion fails.
        } finally {
            image.close()
        }
    }

    private fun imageProxyToJpegBytes(
        image: ImageProxy,
        quality: Int,
    ): ByteArray {
        val plane = image.planes.firstOrNull()
        if (image.format == ImageFormat.JPEG && plane != null) {
            val bytes = ByteArray(plane.buffer.remaining())
            plane.buffer.get(bytes)
            return maybeReencodeJpeg(bytes, quality)
        }

        val nv21 = imageProxyToNv21(image)
        val out = ByteArrayOutputStream()
        YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
            .compressToJpeg(Rect(0, 0, image.width, image.height), quality, out)
        return out.toByteArray()
    }

    private fun imageProxyToNv21(image: ImageProxy): ByteArray {
        val width = image.width
        val height = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuffer = yPlane.buffer
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer

        val ySize = yBuffer.remaining()
        val uBytes = ByteArray(uBuffer.remaining()).also(uBuffer::get)
        val vBytes = ByteArray(vBuffer.remaining()).also(vBuffer::get)
        val output = ByteArray(ySize + uBytes.size + vBytes.size)

        yBuffer.rewind()
        yBuffer.get(output, 0, ySize)

        val chromaHeight = height / 2
        val chromaWidth = width / 2
        var outOffset = ySize
        for (row in 0 until chromaHeight) {
            val rowOffset = row * vPlane.rowStride
            for (col in 0 until chromaWidth) {
                val index = rowOffset + (col * vPlane.pixelStride)
                output[outOffset++] = vBytes[index]
                output[outOffset++] = uBytes[index]
            }
        }
        return output
    }

    private fun maybeReencodeJpeg(
        jpeg: ByteArray,
        quality: Int,
    ): ByteArray {
        if (quality >= 95) {
            return jpeg
        }
        val bitmap = android.graphics.BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: return jpeg
        val out = ByteArrayOutputStream()
        bitmap.compress(android.graphics.Bitmap.CompressFormat.JPEG, quality, out)
        bitmap.recycle()
        return out.toByteArray()
    }

    private fun <T> completeFuture(
        future: ListenableFuture<T>,
        onSuccess: (T?) -> Unit,
        onError: (String) -> Unit,
        timeoutMs: Long = 3000L,
    ) {
        cameraExecutor.execute {
            try {
                val value = future.get(timeoutMs, TimeUnit.MILLISECONDS)
                mainExecutor.execute { onSuccess(value) }
            } catch (exc: TimeoutException) {
                future.cancel(true)
                mainExecutor.execute { onError("Timed out waiting for camera operation.") }
            } catch (exc: Exception) {
                mainExecutor.execute { onError(exc.message ?: exc.javaClass.simpleName) }
            }
        }
    }
}

class NativePreviewFactory(
    private val controller: NativeCameraController,
) : PlatformViewFactory(StandardMessageCodec.INSTANCE) {
    override fun create(
        context: Context,
        viewId: Int,
        args: Any?,
    ): PlatformView {
        return NativePreviewPlatformView(context, controller)
    }
}

private class NativePreviewPlatformView(
    context: Context,
    controller: NativeCameraController,
) : PlatformView {
    private val view = controller.obtainPreviewView(context)

    override fun getView(): View = view

    override fun dispose() = Unit
}
