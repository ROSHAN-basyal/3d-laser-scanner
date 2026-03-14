package com.example.flutter_cam

import io.flutter.embedding.android.FlutterFragmentActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterFragmentActivity() {
    private lateinit var nativeCameraController: NativeCameraController

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        nativeCameraController = NativeCameraController(this, this)
        flutterEngine.platformViewsController.registry.registerViewFactory(
            "scanner_camera_native_preview",
            NativePreviewFactory(nativeCameraController),
        )

        MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            "scanner_camera_native",
        ).setMethodCallHandler { call, result ->
            handleNativeCameraMethod(call, result)
        }
    }

    private fun handleNativeCameraMethod(
        call: MethodCall,
        result: MethodChannel.Result,
    ) {
        when (call.method) {
            "startCamera" -> nativeCameraController.startCamera(
                onSuccess = { result.success(null) },
                onError = { message -> result.error("camera_start", message, null) },
            )

            "stopCamera" -> {
                nativeCameraController.stopCamera()
                result.success(null)
            }

            "getZoomState" -> result.success(nativeCameraController.getZoomState())

            "setZoomRatio" -> {
                val ratio = (call.argument<Number>("ratio") ?: 1.0).toDouble()
                nativeCameraController.setZoomRatio(
                    ratio = ratio,
                    onSuccess = { payload -> result.success(payload) },
                    onError = { message -> result.error("zoom", message, null) },
                )
            }

            "captureJpegBytes" -> nativeCameraController.captureJpegBytes(
                onSuccess = { bytes -> result.success(bytes) },
                onError = { message -> result.error("capture", message, null) },
            )

            "getPreviewJpegBytes" -> nativeCameraController.getPreviewJpegBytes(
                onSuccess = { bytes -> result.success(bytes) },
                onError = { message -> result.error("preview", message, null) },
            )

            "applyCalibrationPreset" -> nativeCameraController.applyCalibrationPreset(
                onSuccess = { payload -> result.success(payload) },
                onError = { message -> result.error("preset", message, null) },
            )

            "autoFocusOnce" -> nativeCameraController.autoFocusOnce(
                onSuccess = { result.success(null) },
                onError = { message -> result.error("focus", message, null) },
            )

            "setFocusLocked" -> {
                val enabled = call.argument<Boolean>("enabled") == true
                result.success(nativeCameraController.setFocusLocked(enabled))
            }

            "setExposureLocked" -> {
                val enabled = call.argument<Boolean>("enabled") == true
                result.success(nativeCameraController.setExposureLocked(enabled))
            }

            "setWhiteBalanceLocked" -> {
                val enabled = call.argument<Boolean>("enabled") == true
                result.success(nativeCameraController.setWhiteBalanceLocked(enabled))
            }

            "getFocusStatus" -> result.success(nativeCameraController.getFocusStatus())

            "setCaptureQuality" -> {
                val quality = (call.argument<Number>("quality") ?: 95).toInt()
                result.success(nativeCameraController.setCaptureQuality(quality))
            }

            else -> result.notImplemented()
        }
    }

    override fun onDestroy() {
        if (::nativeCameraController.isInitialized) {
            nativeCameraController.dispose()
        }
        super.onDestroy()
    }
}
