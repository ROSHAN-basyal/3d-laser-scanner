import 'dart:async';
import 'dart:io';
import 'dart:ui';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

import '../models/status.dart';
import 'native_camera_bridge.dart';

class CaptureBusyException implements Exception {
  CaptureBusyException(this.message);

  final String message;

  @override
  String toString() => message;
}

class CaptureResult {
  const CaptureResult({
    required this.captureId,
    required this.timestampMs,
    required this.jpegBytes,
    required this.width,
    required this.height,
    this.localPath,
  });

  final int captureId;
  final int timestampMs;
  final Uint8List jpegBytes;
  final int width;
  final int height;
  final String? localPath;
}

class PreviewFrameResult {
  const PreviewFrameResult({
    required this.jpegBytes,
    required this.width,
    required this.height,
    required this.timestampMs,
  });

  final Uint8List jpegBytes;
  final int width;
  final int height;
  final int timestampMs;
}

class CameraLensOption {
  const CameraLensOption({
    required this.id,
    required this.label,
    required this.isBack,
    required this.isUltraWideCandidate,
  });

  final String id;
  final String label;
  final bool isBack;
  final bool isUltraWideCandidate;
}

class ZoomControlResult {
  const ZoomControlResult({
    required this.ok,
    required this.zoom,
    required this.mode,
    required this.cameraId,
    required this.note,
  });

  final bool ok;
  final double zoom;
  final String mode;
  final String cameraId;
  final String note;
}

class CameraSwitchResult {
  const CameraSwitchResult({
    required this.ok,
    required this.cameraId,
    required this.note,
  });

  final bool ok;
  final String cameraId;
  final String note;
}

class CameraPresetSnapshot {
  const CameraPresetSnapshot({
    required this.zoom,
    required this.focusLocked,
    required this.exposureLocked,
    required this.exposureOffset,
    required this.whiteBalanceLocked,
    required this.captureQuality,
    required this.timestampMs,
  });

  final double zoom;
  final bool focusLocked;
  final bool exposureLocked;
  final double exposureOffset;
  final bool whiteBalanceLocked;
  final int captureQuality;
  final int timestampMs;
}

class CameraControllerService extends ChangeNotifier {
  CameraControllerService({NativeCameraBridge? bridge})
    : _native = bridge ?? NativeCameraBridge();

  final NativeCameraBridge _native;

  bool _cameraInitialized = false;
  bool _previewActive = false;
  bool _captureInProgress = false;
  bool _focusSupported = true;
  bool _exposureSupported = false;
  bool _whiteBalanceSupported = false;
  bool _zoomSupported = false;
  bool _permissionGranted = false;

  FocusMode _focusMode = FocusMode.auto;
  ExposureMode _exposureMode = ExposureMode.auto;
  bool _whiteBalanceLocked = false;
  String _focusState = 'unknown';
  bool _focusSettled = false;
  double? _focusDistance;
  bool _focusLockedRequested = false;
  bool _focusLockedConfirmed = false;
  Timer? _statusTimer;

  final double _minExposureOffset = 0.0;
  final double _maxExposureOffset = 0.0;
  double _exposureOffset = 0.0;

  double _minZoom = 1.0;
  double _maxZoom = 1.0;
  double _currentZoom = 1.0;
  int _captureJpegQuality = 95;

  bool _saveLocally = false;
  String? _lastError;
  CameraPresetSnapshot? _storedPreset;

  int _lastCaptureId = 0;
  int _lastCaptureTimestampMs = 0;
  int _latestPreviewTimestampMs = 0;
  int _latestPreviewWidth = 0;
  int _latestPreviewHeight = 0;

  ResolutionPreset _resolutionPreset = ResolutionPreset.high;
  String _activeCameraId = 'logical_back';
  String _activeCameraLabel = 'Back (Logical CameraX)';

  final List<CameraLensOption> _cameraOptions = const <CameraLensOption>[
    CameraLensOption(
      id: 'logical_back',
      label: 'Back (Logical CameraX)',
      isBack: true,
      isUltraWideCandidate: true,
    ),
  ];

  // Calibration requires the full checkerboard inner-corner pattern in-frame.
  // On some phones this needs an ultra-wide field of view near 0.6x.
  static const double calibrationPreferredZoom = 0.6;

  CameraController? get controller => null;
  bool get cameraInitialized => _cameraInitialized;
  bool get previewActive => _previewActive;
  bool get captureInProgress => _captureInProgress;
  bool get focusSupported => _focusSupported;
  bool get exposureSupported => _exposureSupported;
  bool get whiteBalanceSupported => _whiteBalanceSupported;
  bool get zoomSupported => _zoomSupported;
  bool get focusLocked => _focusMode == FocusMode.locked;
  String get focusState => _focusState;
  bool get focusSettled => _focusSettled;
  double? get focusDistance => _focusDistance;
  bool get focusLockedRequested => _focusLockedRequested;
  bool get focusLockedConfirmed => _focusLockedConfirmed;
  bool get exposureLocked => _exposureMode == ExposureMode.locked;
  bool get whiteBalanceLocked => _whiteBalanceLocked;
  double get minExposureOffset => _minExposureOffset;
  double get maxExposureOffset => _maxExposureOffset;
  double get exposureOffset => _exposureOffset;
  double get minZoom => _minZoom;
  double get maxZoom => _maxZoom;
  double get currentZoom => _currentZoom;
  int get captureJpegQuality => _captureJpegQuality;
  int get lastCaptureId => _lastCaptureId;
  int get lastCaptureTimestampMs => _lastCaptureTimestampMs;
  bool get saveLocally => _saveLocally;
  String? get lastError => _lastError;
  CameraPresetSnapshot? get storedPreset => _storedPreset;
  ResolutionPreset get resolutionPreset => _resolutionPreset;
  String get activeCameraId => _activeCameraId;
  String get activeCameraLabel => _activeCameraLabel;
  bool get canSelectUltraWide => _cameraOptions.length > 1;
  bool get permissionGranted => _permissionGranted;
  List<CameraLensOption> get cameraOptions =>
      List<CameraLensOption>.unmodifiable(_cameraOptions);

  String get currentResolutionText {
    if (_latestPreviewWidth <= 0 || _latestPreviewHeight <= 0) {
      return '-';
    }
    return '${_latestPreviewWidth}x$_latestPreviewHeight';
  }

  void setSaveLocally(bool value) {
    _saveLocally = value;
    notifyListeners();
  }

  Future<void> setResolutionPreset(ResolutionPreset preset) async {
    _resolutionPreset = preset;
    notifyListeners();
  }

  Future<int> setCaptureQuality(int quality) async {
    final int requested = quality.clamp(50, 100).toInt();
    final Map<String, dynamic> state = await _native.setCaptureQuality(requested);
    _captureJpegQuality = (state['captureQuality'] as num?)?.toInt() ?? requested;
    notifyListeners();
    return _captureJpegQuality;
  }

  Future<void> startCamera({
    ResolutionPreset? preset,
    String? preferredCameraId,
  }) async {
    if (preset != null) {
      _resolutionPreset = preset;
    }
    if (preferredCameraId != null && preferredCameraId.trim().isNotEmpty) {
      _activeCameraId = preferredCameraId.trim();
    }

    _lastError = null;
    try {
      await _native.startCamera();
      _permissionGranted = true;
      _cameraInitialized = true;
      _previewActive = true;
      _activeCameraId = 'logical_back';
      _activeCameraLabel = 'Back (Logical CameraX)';
      await _syncZoomState();
      await _refreshNativeStatus();
      _startStatusPolling();
      await _refreshPreviewStats();
      notifyListeners();
    } catch (error) {
      final String text = '$error';
      _permissionGranted = !text.toLowerCase().contains('permission');
      _cameraInitialized = false;
      _previewActive = false;
      _lastError = 'Native camera start failed: $error';
      notifyListeners();
      rethrow;
    }
  }

  Future<void> stopCamera() async {
    _stopStatusPolling();
    try {
      await _native.stopCamera();
    } catch (_) {
      // Ignore teardown errors; state is reset below.
    }
    _cameraInitialized = false;
    _previewActive = false;
    _captureInProgress = false;
    _focusMode = FocusMode.auto;
    _exposureMode = ExposureMode.auto;
    _whiteBalanceLocked = false;
    _latestPreviewTimestampMs = 0;
    _latestPreviewWidth = 0;
    _latestPreviewHeight = 0;
    notifyListeners();
  }

  Future<CameraSwitchResult> setActiveCameraById(String cameraId) async {
    final String id = cameraId.trim();
    if (id.isEmpty) {
      return const CameraSwitchResult(
        ok: false,
        cameraId: 'logical_back',
        note: 'Camera id is empty.',
      );
    }

    if (id == 'logical_back') {
      _activeCameraId = 'logical_back';
      _activeCameraLabel = 'Back (Logical CameraX)';
      notifyListeners();
      return const CameraSwitchResult(
        ok: true,
        cameraId: 'logical_back',
        note: 'Using logical back camera.',
      );
    }

    return const CameraSwitchResult(
      ok: false,
      cameraId: 'logical_back',
      note:
          'This native CameraX integration currently uses logical back camera only.',
    );
  }

  Future<CameraSwitchResult> selectWidestBackCamera() async {
    return const CameraSwitchResult(
      ok: false,
      cameraId: 'logical_back',
      note:
          'Lens switching is not exposed in this native path; logical back camera zoom ratio is used.',
    );
  }

  Future<void> autoFocusOnce({Offset point = const Offset(0.5, 0.5)}) async {
    if (!_cameraInitialized) {
      throw StateError('Camera is not initialized.');
    }
    try {
      await _native.autoFocusOnce();
      _focusMode = FocusMode.auto;
      await _refreshNativeStatus();
      notifyListeners();
    } catch (error) {
      throw StateError('AF once failed: $error');
    }
  }

  Future<bool> setFocusLocked(bool lock) async {
    if (!_cameraInitialized) {
      return false;
    }
    try {
      final Map<String, dynamic> result = await _native.setFocusLocked(lock);
      final bool ok = result['ok'] == true;
      await _refreshNativeStatus();
      _focusMode = lock ? FocusMode.locked : FocusMode.auto;
      notifyListeners();
      return ok;
    } catch (_) {
      return false;
    }
  }

  Future<bool> setExposureLocked(bool lock) async {
    if (!_cameraInitialized) {
      return false;
    }
    try {
      final Map<String, dynamic> result = await _native.setExposureLocked(lock);
      final bool ok = result['ok'] == true;
      _exposureMode = lock ? ExposureMode.locked : ExposureMode.auto;
      notifyListeners();
      return ok;
    } catch (_) {
      return false;
    }
  }

  Future<void> setExposureOffset(double value) async {
    _exposureOffset = value;
    notifyListeners();
    throw StateError(
      'Exposure offset control is not wired in this native CameraX bridge yet.',
    );
  }

  Future<bool> setWhiteBalanceLocked(bool lock) async {
    if (!_cameraInitialized) {
      return false;
    }
    try {
      final Map<String, dynamic> result = await _native.setWhiteBalanceLocked(lock);
      final bool ok = result['ok'] == true;
      _whiteBalanceLocked = lock && ok;
      notifyListeners();
      return ok;
    } catch (_) {
      return false;
    }
  }

  Future<void> applyLaserScanPreset() async {
    await applyCalibrationFovPreset();
  }

  Future<ZoomControlResult> applyCalibrationFovPreset() async {
    if (!_cameraInitialized) {
      throw StateError('Camera is not initialized.');
    }
    // Apply deterministic calibration defaults before capture so clipped boards
    // are avoided and corner detection remains valid.
    final Map<String, dynamic> result = await _native.applyCalibrationPreset();
    await _syncZoomState(result);
    final bool ok = result['ok'] == true;
    final String note =
        (result['note'] as String?) ?? 'Calibration preset applied.';
    return ZoomControlResult(
      ok: ok,
      zoom: _currentZoom,
      mode: 'ratio',
      cameraId: _activeCameraId,
      note: note,
    );
  }

  CameraPresetSnapshot snapshotPreset({int? timestampMs}) {
    return CameraPresetSnapshot(
      zoom: _currentZoom,
      focusLocked: focusLocked,
      exposureLocked: exposureLocked,
      exposureOffset: _exposureOffset,
      whiteBalanceLocked: _whiteBalanceLocked,
      captureQuality: _captureJpegQuality,
      timestampMs: timestampMs ?? DateTime.now().millisecondsSinceEpoch,
    );
  }

  CameraPresetSnapshot storeCurrentPreset({int? timestampMs}) {
    final CameraPresetSnapshot snapshot = snapshotPreset(timestampMs: timestampMs);
    _storedPreset = snapshot;
    notifyListeners();
    return snapshot;
  }

  Future<ZoomControlResult> setZoomWithFallback(double requestedZoom) async {
    if (!_cameraInitialized) {
      throw StateError('Camera is not initialized.');
    }

    final Map<String, dynamic> result = await _native.setZoomRatio(
      requestedZoom,
    );
    await _syncZoomState(result);
    final bool ok = result['ok'] == true;
    final String note =
        (result['note'] as String?) ??
        'Zoom updated to ${_currentZoom.toStringAsFixed(2)}x.';
    final String mode = (_minZoom < 1.0) ? 'ratio' : 'ratio_limited';
    return ZoomControlResult(
      ok: ok,
      zoom: _currentZoom,
      mode: mode,
      cameraId: _activeCameraId,
      note: note,
    );
  }

  Future<CaptureResult> captureJpeg() async {
    if (!_cameraInitialized) {
      throw StateError('Camera is not initialized.');
    }
    if (_captureInProgress) {
      throw CaptureBusyException('Capture already in progress.');
    }

    _captureInProgress = true;
    notifyListeners();
    try {
      final Uint8List bytes = await _native.captureJpegBytes();
      final img.Image? decoded = img.decodeJpg(bytes);
      final int width = decoded?.width ?? _latestPreviewWidth;
      final int height = decoded?.height ?? _latestPreviewHeight;
      final int timestamp = DateTime.now().millisecondsSinceEpoch;
      final int captureId = ++_lastCaptureId;
      _lastCaptureTimestampMs = timestamp;
      _latestPreviewWidth = width;
      _latestPreviewHeight = height;

      String? localPath;
      if (_saveLocally) {
        localPath = await _saveCaptureLocally(bytes, captureId);
      }

      return CaptureResult(
        captureId: captureId,
        timestampMs: timestamp,
        jpegBytes: bytes,
        width: width,
        height: height,
        localPath: localPath,
      );
    } finally {
      _captureInProgress = false;
      notifyListeners();
    }
  }

  Future<PreviewFrameResult> capturePreviewFrame() async {
    if (!_cameraInitialized) {
      throw StateError('Camera is not initialized.');
    }
    final Uint8List bytes = await _native.getPreviewJpegBytes();
    final img.Image? decoded = img.decodeJpg(bytes);
    _latestPreviewWidth = decoded?.width ?? _latestPreviewWidth;
    _latestPreviewHeight = decoded?.height ?? _latestPreviewHeight;
    _latestPreviewTimestampMs = DateTime.now().millisecondsSinceEpoch;
    return PreviewFrameResult(
      jpegBytes: bytes,
      width: _latestPreviewWidth,
      height: _latestPreviewHeight,
      timestampMs: _latestPreviewTimestampMs,
    );
  }

  ScannerStatus buildStatus({
    required bool serverRunning,
    required int serverPort,
  }) {
    return ScannerStatus(
      ready: serverRunning && _cameraInitialized && _previewActive,
      serverPort: serverPort,
      cameraInitialized: _cameraInitialized,
      previewActive: _previewActive,
      focus: FocusStatus(
        mode: _focusMode.name,
        locked: _focusMode == FocusMode.locked,
        lockedConfirmed: _focusLockedConfirmed,
        supported: _focusSupported,
        state: _focusState,
        isSettled: _focusSettled,
        focusDistance: _focusDistance,
        lockedRequested: _focusLockedRequested,
      ),
      exposure: ExposureStatus(
        mode: _exposureMode.name,
        locked: _exposureMode == ExposureMode.locked,
        offset: _exposureOffset,
        minOffset: _minExposureOffset,
        maxOffset: _maxExposureOffset,
        supported: _exposureSupported,
      ),
      whiteBalance: WhiteBalanceStatus(
        locked: _whiteBalanceLocked,
        supported: _whiteBalanceSupported,
        mode: _whiteBalanceLocked ? 'locked' : 'auto',
      ),
      resolution: ResolutionStatus(
        width: _latestPreviewWidth,
        height: _latestPreviewHeight,
      ),
      captureSettings: CaptureSettingsStatus(
        format: 'jpeg',
        quality: _captureJpegQuality,
      ),
      zoom: ZoomStatus(
        supported: _zoomSupported,
        min: _minZoom,
        max: _maxZoom,
        current: _currentZoom,
        preferredForCalibration: calibrationPreferredZoom,
        canSelectUltraWide: canSelectUltraWide,
        activeCameraLabel: _activeCameraLabel,
        activeCameraId: _activeCameraId,
      ),
      cameras: _cameraOptions
          .map(
            (CameraLensOption option) => CameraOptionStatus(
              id: option.id,
              label: option.label,
              lensDirection: option.isBack ? 'back' : 'unknown',
              isBack: option.isBack,
              isUltraWideCandidate: option.isUltraWideCandidate,
            ),
          )
          .toList(),
      storedPreset: _storedPreset == null
          ? null
          : CameraPresetStatus(
              zoom: _storedPreset!.zoom,
              focusLocked: _storedPreset!.focusLocked,
              exposureLocked: _storedPreset!.exposureLocked,
              exposureOffset: _storedPreset!.exposureOffset,
              whiteBalanceLocked: _storedPreset!.whiteBalanceLocked,
              captureQuality: _storedPreset!.captureQuality,
              timestampMs: _storedPreset!.timestampMs,
            ),
      lastCaptureId: _lastCaptureId,
      lastCaptureTimestampMs: _lastCaptureTimestampMs,
      permissionGranted: _permissionGranted,
      error: _lastError,
    );
  }

  void _startStatusPolling() {
    _statusTimer?.cancel();
    _statusTimer = Timer.periodic(const Duration(milliseconds: 700), (_) async {
      if (!_cameraInitialized) {
        return;
      }
      await _refreshNativeStatus();
    });
  }

  void _stopStatusPolling() {
    _statusTimer?.cancel();
    _statusTimer = null;
  }

  Future<void> _refreshNativeStatus() async {
    try {
      final Map<String, dynamic> data = await _native.getFocusStatus();
      _focusSupported = data['focusSupported'] == true;
      _exposureSupported = data['exposureSupported'] == true;
      _whiteBalanceSupported = data['whiteBalanceSupported'] == true;
      _focusLockedRequested = data['focusLockedRequested'] == true;
      _focusLockedConfirmed = data['focusLockedConfirmed'] == true;
      final bool locked = data['focusLocked'] == true;
      _focusMode = locked ? FocusMode.locked : FocusMode.auto;
      _focusState = (data['focusState'] ?? 'unknown').toString();
      _focusSettled = data['focusSettled'] == true;
      final dynamic distance = data['focusDistance'];
      _focusDistance = distance is num ? distance.toDouble() : null;
      if (data.containsKey('exposureLocked')) {
        _exposureMode = data['exposureLocked'] == true ? ExposureMode.locked : ExposureMode.auto;
      }
      if (data.containsKey('whiteBalanceLocked')) {
        _whiteBalanceLocked = data['whiteBalanceLocked'] == true;
      }
      notifyListeners();
    } catch (_) {
      // Ignore polling failures.
    }
  }

  Future<void> _refreshPreviewStats() async {
    try {
      final Uint8List bytes = await _native.getPreviewJpegBytes();
      final img.Image? decoded = img.decodeJpg(bytes);
      if (decoded != null) {
        _latestPreviewWidth = decoded.width;
        _latestPreviewHeight = decoded.height;
      }
    } catch (_) {
      // Ignore: preview may not be ready on first frame.
    }
  }

  Future<void> _syncZoomState([Map<String, dynamic>? map]) async {
    final Map<String, dynamic> state = map ?? await _native.getZoomState();
    _zoomSupported = state['supported'] == true;
    _minZoom = (state['min'] as num?)?.toDouble() ?? 1.0;
    _maxZoom = (state['max'] as num?)?.toDouble() ?? 1.0;
    _currentZoom = (state['current'] as num?)?.toDouble() ?? _minZoom;
    _captureJpegQuality = (state['captureQuality'] as num?)?.toInt() ?? _captureJpegQuality;
  }

  Future<String> _saveCaptureLocally(Uint8List bytes, int captureId) async {
    final Directory docsDir = await getApplicationDocumentsDirectory();
    final Directory outputDir = Directory(
      _joinPath(docsDir.path, 'LaserScannerCaptures'),
    );
    if (!outputDir.existsSync()) {
      await outputDir.create(recursive: true);
    }

    final String fileName = 'frame_${captureId.toString().padLeft(6, '0')}.jpg';
    final String filePath = _joinPath(outputDir.path, fileName);
    final File out = File(filePath);
    await out.writeAsBytes(bytes, flush: true);
    return filePath;
  }

  String _joinPath(String left, String right) {
    final String separator = Platform.pathSeparator;
    if (left.endsWith(separator)) {
      return '$left$right';
    }
    return '$left$separator$right';
  }
}
