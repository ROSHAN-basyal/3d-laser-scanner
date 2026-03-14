package com.example.flutter_cam

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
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
    private var exposureLocked = false

    @Volatile
    private var whiteBalanceLocked = false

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
        exposureLocked = false
        whiteBalanceLocked = false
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
        onSuccess: () -> Unit,
        onError: (String) -> Unit,
    ) {
        val currentCamera = camera
        if (currentCamera == null) {
            onError("Camera is not started.")
            return
        }
        val factory = previewView?.meteringPointFactory
        val meteringPoint = if (factory != null) {
            factory.createPoint(0.5f, 0.5f)
        } else {
            PreviewView(context).meteringPointFactory.createPoint(0.5f, 0.5f)
        }
        focusState = "focusing"
        focusSettled = false
        val future = currentCamera.cameraControl.startFocusAndMetering(
            FocusMeteringAction.Builder(meteringPoint).build(),
        )
        completeFuture(
            future = future,
            onSuccess = {
                focusState = "focused"
                focusSettled = true
                onSuccess()
            },
            onError = { message ->
                focusState = "focus_failed"
                focusSettled = false
                onError(message)
            },
        )
    }

    fun setFocusLocked(enabled: Boolean): Map<String, Any?> {
        focusLockedRequested = enabled
        focusLockedConfirmed = false
        if (!enabled) {
            focusState = "auto"
            focusSettled = false
            return mapOf("ok" to true, "focusLocked" to false)
        }
        return mapOf(
            "ok" to false,
            "focusLocked" to false,
            "message" to "Native focus lock is not fully supported in this CameraX bridge yet.",
        )
    }

    fun setExposureLocked(enabled: Boolean): Map<String, Any?> {
        exposureLocked = false
        return mapOf(
            "ok" to false,
            "exposureLocked" to false,
            "message" to "Exposure lock is not wired in this CameraX bridge yet.",
        )
    }

    fun setWhiteBalanceLocked(enabled: Boolean): Map<String, Any?> {
        whiteBalanceLocked = false
        return mapOf(
            "ok" to false,
            "whiteBalanceLocked" to false,
            "message" to "White balance lock is not wired in this CameraX bridge yet.",
        )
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
            "exposureLocked" to exposureLocked,
            "whiteBalanceLocked" to whiteBalanceLocked,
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

        val preview = Preview.Builder().build()
        val capture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .build()
        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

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
        focusState = "ready"
        focusSettled = false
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
        if (quality >= 100) {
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
    ) {
        future.addListener(
            {
                try {
                    onSuccess(future.get())
                } catch (exc: Exception) {
                    onError(exc.message ?: exc.javaClass.simpleName)
                }
            },
            mainExecutor,
        )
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
