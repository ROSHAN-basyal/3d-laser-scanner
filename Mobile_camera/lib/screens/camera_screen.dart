import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import '../models/status.dart';
import '../services/camera_controller_service.dart';
import '../services/http_server.dart';
import '../utils/network.dart';

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  final CameraControllerService _cameraService = CameraControllerService();
  late final HttpServerService _httpService;
  final TextEditingController _portController = TextEditingController(
    text: '8088',
  );

  bool _keepScreenAwake = true;
  bool _wasCameraActiveBeforePause = false;
  bool _wasServerActiveBeforePause = false;
  bool _zoomDragging = false;
  bool _exposureDragging = false;
  bool _qualityDragging = false;
  bool _showLivePreview = false;

  String? _deviceIp;
  String _message = 'Initializing...';
  ResolutionPreset _selectedPreset = ResolutionPreset.high;
  double? _pendingZoom;
  double? _pendingExposureOffset;
  int? _pendingCaptureQuality;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _httpService = HttpServerService(
      statusBuilder: _buildStatusJson,
      captureHandler: _cameraService.captureJpeg,
      previewHandler: _cameraService.capturePreviewFrame,
      controlHandler: _handleRemoteControl,
    );
    _cameraService.addListener(_onStateChanged);
    _httpService.addListener(_onStateChanged);
    unawaited(_initialize());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraService.removeListener(_onStateChanged);
    _httpService.removeListener(_onStateChanged);
    _portController.dispose();
    unawaited(_httpService.stop());
    unawaited(_cameraService.stopCamera());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    unawaited(_handleLifecycle(state));
  }

  Future<void> _handleLifecycle(AppLifecycleState state) async {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused ||
        state == AppLifecycleState.detached) {
      _wasCameraActiveBeforePause = _cameraService.cameraInitialized;
      _wasServerActiveBeforePause = _httpService.isRunning;
      await _httpService.stop();
      await _cameraService.stopCamera();
      _setMessage('Stopped camera/server while app is backgrounded.');
      return;
    }

    if (state == AppLifecycleState.resumed) {
      if (_wasCameraActiveBeforePause) {
        await _startCamera();
      }
      if (_wasServerActiveBeforePause) {
        await _startServer();
      }
      await _refreshIp();
      _setMessage('Resumed.');
    }
  }

  Future<void> _initialize() async {
    final PermissionStatus cameraPermission = await Permission.camera.request();
    if (!cameraPermission.isGranted) {
      _setMessage('Camera permission is required to start native camera.');
      return;
    }
    if (_keepScreenAwake) {
      await WakelockPlus.enable();
    }
    await _startCamera();
    await _startServer();
    await _refreshIp();
    _setMessage('Ready.');
  }

  void _onStateChanged() {
    if (!mounted) {
      return;
    }
    setState(() {
      _selectedPreset = _cameraService.resolutionPreset;
      if (!_zoomDragging) {
        _pendingZoom = _cameraService.currentZoom;
      }
      if (!_exposureDragging) {
        _pendingExposureOffset = _cameraService.exposureOffset;
      }
      if (!_qualityDragging) {
        _pendingCaptureQuality = _cameraService.captureJpegQuality;
      }
    });
  }

  Future<void> _refreshIp() async {
    final String? ip = await NetworkUtils.getLikelyDeviceIp();
    if (!mounted) {
      return;
    }
    setState(() {
      _deviceIp = ip;
    });
  }

  Future<void> _startCamera() async {
    final PermissionStatus cameraPermission = await Permission.camera.request();
    if (!cameraPermission.isGranted) {
      _setMessage('Camera permission denied.');
      return;
    }
    try {
      await _cameraService.startCamera(preset: _selectedPreset);
      _setMessage('Camera started (${_cameraService.activeCameraLabel}).');
    } catch (error) {
      _setMessage('Camera start failed: $error');
    }
  }

  Future<void> _stopCamera() async {
    await _cameraService.stopCamera();
    _setMessage('Camera stopped.');
  }

  Future<void> _switchCamera(String? cameraId) async {
    if (cameraId == null || cameraId.trim().isEmpty) {
      return;
    }
    try {
      final CameraSwitchResult result = await _cameraService
          .setActiveCameraById(cameraId);
      _setMessage(result.note);
    } catch (error) {
      _setMessage('Camera switch failed: $error');
    }
  }

  Future<void> _applyPreset(ResolutionPreset preset) async {
    try {
      await _cameraService.setResolutionPreset(preset);
      setState(() {
        _selectedPreset = preset;
      });
      _setMessage('Resolution preset switched to ${preset.name}.');
    } catch (error) {
      _setMessage('Failed to apply resolution preset: $error');
    }
  }

  Future<void> _setZoom(double value) async {
    try {
      final ZoomControlResult result = await _cameraService.setZoomWithFallback(
        value,
      );
      if (mounted) {
        setState(() {
          _pendingZoom = _cameraService.currentZoom;
        });
      }
      _setMessage(result.note);
    } catch (error) {
      _setMessage('Zoom failed: $error');
    }
  }

  Future<void> _applyZoomPreset(double value) async {
    await _setZoom(value);
  }

  Future<void> _applyCalibrationFovPreset() async {
    try {
      final ZoomControlResult result = await _cameraService
          .applyCalibrationFovPreset();
      if (mounted) {
        setState(() {
          _pendingZoom = _cameraService.currentZoom;
        });
      }
      _setMessage(result.note);
    } catch (error) {
      _setMessage('Calibration FOV preset failed: $error');
    }
  }

  Future<void> _selectWidestLens() async {
    try {
      final CameraSwitchResult result = await _cameraService
          .selectWidestBackCamera();
      if (mounted) {
        setState(() {
          _pendingZoom = _cameraService.currentZoom;
        });
      }
      _setMessage(result.note);
    } catch (error) {
      _setMessage('Widest lens selection failed: $error');
    }
  }

  Future<void> _startServer() async {
    final int? port = int.tryParse(_portController.text.trim());
    if (port == null || port <= 0 || port > 65535) {
      _setMessage('Invalid server port.');
      return;
    }

    try {
      await _httpService.start(port: port);
      await _refreshIp();
      _setMessage('HTTP server started on port $port.');
    } catch (error) {
      _setMessage('Server start failed: $error');
    }
  }

  Future<void> _stopServer() async {
    await _httpService.stop();
    _setMessage('HTTP server stopped.');
  }

  Future<void> _setKeepAwake(bool value) async {
    setState(() {
      _keepScreenAwake = value;
    });
    if (value) {
      await WakelockPlus.enable();
    } else {
      await WakelockPlus.disable();
    }
  }

  Future<void> _runAfOnce() async {
    try {
      await _cameraService.autoFocusOnce();
      _setMessage('AF once completed.');
    } catch (error) {
      _setMessage('AF once failed: $error');
    }
  }

  Future<void> _toggleFocusLock(bool value) async {
    try {
      final bool ok = await _cameraService.setFocusLocked(value);
      _setMessage(
        ok ? 'Focus ${value ? 'locked' : 'auto'}.' : 'Focus lock unsupported.',
      );
    } catch (error) {
      _setMessage('Focus toggle failed: $error');
    }
  }

  Future<void> _toggleExposureLock(bool value) async {
    try {
      final bool ok = await _cameraService.setExposureLocked(value);
      _setMessage(
        ok
            ? 'Exposure ${value ? 'locked' : 'auto'}.'
            : 'Exposure lock unsupported.',
      );
    } catch (error) {
      _setMessage('Exposure toggle failed: $error');
    }
  }

  Future<void> _toggleWhiteBalanceLock(bool value) async {
    try {
      final bool ok = await _cameraService.setWhiteBalanceLocked(value);
      _setMessage(
        ok
            ? 'White balance ${value ? 'locked' : 'auto'}.'
            : 'AWB lock is not exposed by the current Flutter camera plugin on this device.',
      );
    } catch (error) {
      _setMessage('White balance toggle failed: $error');
    }
  }

  Future<void> _changeExposureOffset(double value) async {
    try {
      await _cameraService.setExposureOffset(value);
      if (mounted) {
        setState(() {
          _pendingExposureOffset = _cameraService.exposureOffset;
        });
      }
      _setMessage(
        'Exposure offset set to ${_cameraService.exposureOffset.toStringAsFixed(2)}.',
      );
    } catch (error) {
      _setMessage('Exposure offset failed: $error');
    }
  }

  Future<void> _applyLaserPreset() async {
    try {
      await _cameraService.applyLaserScanPreset();
      _setMessage('Laser Scan Preset applied.');
    } catch (error) {
      _setMessage('Preset failed: $error');
    }
  }

  Future<void> _testCapture() async {
    try {
      final CaptureResult result = await _cameraService.captureJpeg();
      final String localSuffix = result.localPath == null
          ? ''
          : ' (saved locally: ${result.localPath})';
      _setMessage(
        'Captured #${result.captureId} at ${result.timestampMs}$localSuffix',
      );
    } catch (error) {
      _setMessage('Test capture failed: $error');
    }
  }

  Future<void> _setCaptureQuality(int quality) async {
    try {
      final int applied = await _cameraService.setCaptureQuality(quality);
      if (mounted) {
        setState(() {
          _pendingCaptureQuality = applied;
        });
      }
      _setMessage('Capture JPEG quality set to $applied.');
    } catch (error) {
      _setMessage('Capture quality update failed: $error');
    }
  }

  Future<void> _openLivePreviewScreen() async {
    if (!_cameraService.cameraInitialized) {
      _setMessage('Start camera first.');
      return;
    }
    setState(() {
      _showLivePreview = true;
    });
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        fullscreenDialog: true,
        builder: (BuildContext context) => LivePreviewScreen(
          cameraService: _cameraService,
          baseUrl: _baseUrl,
        ),
      ),
    );
    if (!mounted) {
      return;
    }
    setState(() {
      _showLivePreview = false;
    });
  }

  Future<Map<String, dynamic>> _handleRemoteControl(
    String command,
    Map<String, dynamic> payload,
  ) async {
    switch (command) {
      case 'af_once':
        await _cameraService.autoFocusOnce();
        return _okResult('AF once executed.');

      case 'focus_lock': {
        final bool lock = payload['enabled'] == true || payload['lock'] == true;
        final bool ok = await _cameraService.setFocusLocked(lock);
        return _okResult(
          ok ? 'Focus ${lock ? 'locked' : 'auto'}.' : 'Focus lock unsupported.',
        );
      }

      case 'wb_lock': {
        final bool lock = payload['enabled'] == true || payload['lock'] == true;
        final bool ok = await _cameraService.setWhiteBalanceLocked(lock);
        return _okResult(
          ok
              ? 'White balance ${lock ? 'locked' : 'auto'}.'
              : 'White balance unsupported.',
        );
      }

      case 'exposure_lock': {
        final bool lock = payload['enabled'] == true || payload['lock'] == true;
        final bool ok = await _cameraService.setExposureLocked(lock);
        return _okResult(
          ok
              ? 'Exposure ${lock ? 'locked' : 'auto'}.'
              : 'Exposure lock unsupported.',
        );
      }

      case 'preset': {
        final String name = (payload['name'] ?? 'calibration').toString();
        if (name == 'scan') {
          await _cameraService.applyLaserScanPreset();
        } else {
          await _cameraService.applyCalibrationFovPreset();
        }
        await _cameraService.setFocusLocked(true);
        await _cameraService.setExposureLocked(true);
        await _cameraService.setWhiteBalanceLocked(true);
        final preset = _cameraService.storeCurrentPreset();
        return <String, dynamic>{
          'ok': true,
          'message': '$name preset applied and stored.',
          'preset': <String, dynamic>{
            'zoom': preset.zoom,
            'focusLocked': preset.focusLocked,
            'exposureLocked': preset.exposureLocked,
            'exposureOffset': preset.exposureOffset,
            'whiteBalanceLocked': preset.whiteBalanceLocked,
            'captureQuality': preset.captureQuality,
            'timestampMs': preset.timestampMs,
          },
          'status': _buildStatusJson(),
        };
      }

      case 'focus':
        final String action = (payload['action'] ?? '').toString();
        if (action == 'af_once') {
          await _cameraService.autoFocusOnce();
          return _okResult('AF once executed.');
        }
        if (payload.containsKey('lock')) {
          final bool lock = payload['lock'] == true;
          final bool ok = await _cameraService.setFocusLocked(lock);
          return _okResult(
            ok ? 'Focus ${lock ? 'locked' : 'auto'}.' : 'Focus unsupported.',
          );
        }
        throw ArgumentError('Invalid focus command payload.');

      case 'exposure':
        if (payload.containsKey('lock')) {
          final bool lock = payload['lock'] == true;
          final bool ok = await _cameraService.setExposureLocked(lock);
          return _okResult(
            ok
                ? 'Exposure ${lock ? 'locked' : 'auto'}.'
                : 'Exposure lock unsupported.',
          );
        }
        if (payload.containsKey('offset')) {
          final num raw = payload['offset'] as num;
          await _cameraService.setExposureOffset(raw.toDouble());
          return _okResult(
            'Exposure offset set to ${_cameraService.exposureOffset.toStringAsFixed(2)}.',
          );
        }
        throw ArgumentError('Invalid exposure command payload.');

      case 'white-balance':
        if (!payload.containsKey('lock')) {
          throw ArgumentError('Missing white balance lock value.');
        }
        final bool lock = payload['lock'] == true;
        final bool ok = await _cameraService.setWhiteBalanceLocked(lock);
        return _okResult(
          ok
              ? 'White balance ${lock ? 'locked' : 'auto'}.'
              : 'White balance unsupported.',
        );

      case 'capture-quality':
        if (!payload.containsKey('quality')) {
          throw ArgumentError('Missing quality value.');
        }
        final int quality = (payload['quality'] as num).toInt();
        final int applied = await _cameraService.setCaptureQuality(quality);
        return _okResult('Capture quality set to $applied.');

      case 'zoom':
        if (!payload.containsKey('zoom')) {
          throw ArgumentError('Missing zoom value.');
        }
        final num raw = payload['zoom'] as num;
        final ZoomControlResult result = await _cameraService
            .setZoomWithFallback(raw.toDouble());
        return <String, dynamic>{
          'ok': result.ok,
          'zoom': result.zoom,
          'mode': result.mode,
          'cameraId': result.cameraId,
          'note': result.note,
          'status': _buildStatusJson(),
        };

      case 'camera':
        final String cameraId = (payload['cameraId'] ?? '').toString().trim();
        if (cameraId.isEmpty) {
          throw ArgumentError('Missing cameraId value.');
        }
        final CameraSwitchResult switched = await _cameraService
            .setActiveCameraById(cameraId);
        return <String, dynamic>{
          'ok': switched.ok,
          'cameraId': switched.cameraId,
          'note': switched.note,
          'status': _buildStatusJson(),
        };

      case 'apply-preset-values':
        if (payload.containsKey('zoom')) {
          final num rawZoom = payload['zoom'] as num;
          await _cameraService.setZoomWithFallback(rawZoom.toDouble());
        }
        if (payload.containsKey('captureQuality')) {
          final int quality = (payload['captureQuality'] as num).toInt();
          await _cameraService.setCaptureQuality(quality);
        }
        if (payload.containsKey('exposureOffset')) {
          final num offset = payload['exposureOffset'] as num;
          try {
            await _cameraService.setExposureOffset(offset.toDouble());
          } catch (_) {
            // Keep going for unsupported controls.
          }
        }
        if (payload.containsKey('focusLocked')) {
          await _cameraService.setFocusLocked(payload['focusLocked'] == true);
        }
        if (payload.containsKey('exposureLocked')) {
          await _cameraService.setExposureLocked(payload['exposureLocked'] == true);
        }
        if (payload.containsKey('whiteBalanceLocked')) {
          await _cameraService.setWhiteBalanceLocked(
            payload['whiteBalanceLocked'] == true,
          );
        }
        final preset = _cameraService.storeCurrentPreset();
        return <String, dynamic>{
          'ok': true,
          'message': 'Preset values applied.',
          'preset': <String, dynamic>{
            'zoom': preset.zoom,
            'focusLocked': preset.focusLocked,
            'exposureLocked': preset.exposureLocked,
            'exposureOffset': preset.exposureOffset,
            'whiteBalanceLocked': preset.whiteBalanceLocked,
            'captureQuality': preset.captureQuality,
            'timestampMs': preset.timestampMs,
          },
          'status': _buildStatusJson(),
        };

      default:
        throw ArgumentError('Unknown control command: $command');
    }
  }

  Map<String, dynamic> _okResult(String message) {
    return <String, dynamic>{
      'ok': true,
      'message': message,
      'status': _buildStatusJson(),
    };
  }

  Map<String, dynamic> _buildStatusJson() {
    final ScannerStatus status = _cameraService.buildStatus(
      serverRunning: _httpService.isRunning,
      serverPort: _httpService.port,
    );
    return status.toJson();
  }

  void _setMessage(String value) {
    if (!mounted) {
      return;
    }
    setState(() {
      _message = value;
    });
  }

  bool get _readyIndicator {
    final ScannerStatus status = _cameraService.buildStatus(
      serverRunning: _httpService.isRunning,
      serverPort: _httpService.port,
    );
    return status.ready;
  }

  String get _baseUrl {
    if (!_httpService.isRunning) {
      return 'Server offline';
    }
    final String host = _deviceIp ?? 'PHONE_IP';
    return 'http://$host:${_httpService.port}';
  }

  @override
  Widget build(BuildContext context) {
    final bool initialized = _cameraService.cameraInitialized;
    final bool focusSupported = _cameraService.focusSupported && initialized;
    final bool exposureSupported =
        _cameraService.exposureSupported && initialized;
    final bool wbSupported =
        _cameraService.whiteBalanceSupported && initialized;
    final bool zoomUsable =
        initialized &&
        (_cameraService.zoomSupported || _cameraService.canSelectUltraWide);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Laser Scanner Camera Module'),
        actions: <Widget>[
          IconButton(
            onPressed: _refreshIp,
            icon: const Icon(Icons.refresh),
            tooltip: 'Refresh IP',
          ),
        ],
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildReadyBanner(),
              const SizedBox(height: 10),
              _buildPreviewCard(initialized),
              const SizedBox(height: 10),
              _buildStatusCard(),
              const SizedBox(height: 10),
              _buildDiagnosticsPanel(),
              const SizedBox(height: 10),
              _buildServerControls(),
              const SizedBox(height: 10),
              _buildCameraControls(initialized, zoomUsable),
              const SizedBox(height: 10),
              _buildFocusPanel(focusSupported),
              const SizedBox(height: 10),
              _buildExposurePanel(exposureSupported),
              const SizedBox(height: 10),
              _buildWhiteBalancePanel(wbSupported),
              const SizedBox(height: 10),
              _buildReliabilityPanel(),
              const SizedBox(height: 10),
              _buildWiredHelpPanel(),
              const SizedBox(height: 10),
              Text(
                'Log: $_message',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildReadyBanner() {
    return AnimatedContainer(
      duration: const Duration(milliseconds: 200),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: _readyIndicator ? Colors.green.shade700 : Colors.orange.shade700,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Text(
        _readyIndicator ? 'READY' : 'NOT READY',
        textAlign: TextAlign.center,
        style: const TextStyle(
          color: Colors.white,
          fontWeight: FontWeight.w700,
          fontSize: 20,
          letterSpacing: 1.1,
        ),
      ),
    );
  }

  Widget _buildPreviewCard(bool initialized) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Text(
              'Live Preview',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            Text(
              initialized
                  ? 'Opens a dedicated preview screen with camera controls.'
                  : 'Camera preview inactive.',
            ),
            const SizedBox(height: 8),
            FilledButton.icon(
              onPressed: initialized ? _openLivePreviewScreen : null,
              icon: const Icon(Icons.open_in_new),
              label: Text(
                _showLivePreview ? 'Live Preview Open' : 'Open Live Preview',
              ),
            ),
            const SizedBox(height: 6),
            const Text(
              'Capture keeps running in background even when preview is hidden.',
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildDiagnosticsPanel() {
    final bool can06 = _cameraService.minZoom <= 0.61;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              'Zoom Diagnostics',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            Text('Permission granted: ${_cameraService.permissionGranted}'),
            Text('Zoom supported: ${_cameraService.zoomSupported}'),
            Text(
              'Min/Max/Current: ${_cameraService.minZoom.toStringAsFixed(2)}x / '
              '${_cameraService.maxZoom.toStringAsFixed(2)}x / '
              '${_cameraService.currentZoom.toStringAsFixed(2)}x',
            ),
            Text(
              can06
                  ? '0.6x achievable via logical back camera zoom ratio.'
                  : '0.6x NOT achievable via current logical camera path.',
            ),
            if (_cameraService.lastError != null)
              Text('Last error: ${_cameraService.lastError}'),
          ],
        ),
      ),
    );
  }

  Widget _buildStatusCard() {
    final String timestamp = _cameraService.lastCaptureTimestampMs == 0
        ? '-'
        : DateTime.fromMillisecondsSinceEpoch(
            _cameraService.lastCaptureTimestampMs,
          ).toIso8601String();

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text('Status', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            SelectableText('Base URL: $_baseUrl'),
            Text('Phone IP: ${_deviceIp ?? 'Unknown'}'),
            Text('Camera: ${_cameraService.activeCameraLabel}'),
            Text(
              'Zoom: ${_cameraService.currentZoom.toStringAsFixed(2)}x '
              '(min ${_cameraService.minZoom.toStringAsFixed(2)}x / '
              'max ${_cameraService.maxZoom.toStringAsFixed(2)}x)',
            ),
            Text('Capture quality: ${_cameraService.captureJpegQuality}'),
            Text('Resolution: ${_cameraService.currentResolutionText}'),
            const Text(
              'Endpoints: /status /preview /capture /control/focus /control/exposure '
              '/control/white-balance /control/preset /control/zoom /control/camera '
              '/control/capture-quality /control/apply-preset-values',
            ),
            Text('Server: ${_httpService.isRunning ? 'Running' : 'Stopped'}'),
            Text(
              'Camera Init: ${_cameraService.cameraInitialized ? 'Initialized' : 'Stopped'}',
            ),
            Text('Last capture ID: ${_cameraService.lastCaptureId}'),
            Text('Last capture time: $timestamp'),
          ],
        ),
      ),
    );
  }

  Widget _buildServerControls() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              'Server Controls',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            Row(
              children: <Widget>[
                Expanded(
                  child: TextField(
                    controller: _portController,
                    keyboardType: TextInputType.number,
                    decoration: const InputDecoration(
                      labelText: 'HTTP Port',
                      border: OutlineInputBorder(),
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                FilledButton(
                  onPressed: _startServer,
                  child: const Text('Apply'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: <Widget>[
                FilledButton.icon(
                  onPressed: _httpService.isRunning ? null : _startServer,
                  icon: const Icon(Icons.play_arrow),
                  label: const Text('Start Server'),
                ),
                FilledButton.tonalIcon(
                  onPressed: _httpService.isRunning ? _stopServer : null,
                  icon: const Icon(Icons.stop),
                  label: const Text('Stop Server'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCameraControls(bool initialized, bool zoomUsable) {
    final List<CameraLensOption> cameraOptions = _cameraService.cameraOptions;
    final String selectedCameraId = _cameraService.activeCameraId;

    final double minZoom = _cameraService.minZoom;
    final double maxZoom = _cameraService.maxZoom;
    final double currentZoom = _cameraService.currentZoom
        .clamp(minZoom, maxZoom)
        .toDouble();
    final double sliderZoom = (_pendingZoom ?? currentZoom)
        .clamp(minZoom, maxZoom)
        .toDouble();
    final bool hasZoomRange = (maxZoom - minZoom).abs() > 0.01;
    final int backCameraCount = cameraOptions
        .where((CameraLensOption option) => option.isBack)
        .length;
    final bool canAttempt06 =
        (minZoom <= 0.61) ||
        _cameraService.canSelectUltraWide ||
        backCameraCount > 1;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              'Camera Controls',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            if (cameraOptions.isNotEmpty)
              DropdownButtonFormField<String>(
                initialValue: selectedCameraId.isNotEmpty ? selectedCameraId : null,
                decoration: const InputDecoration(
                  labelText: 'Camera / Lens',
                  border: OutlineInputBorder(),
                ),
                items: cameraOptions.map((CameraLensOption option) {
                  return DropdownMenuItem<String>(
                    value: option.id,
                    child: Text(option.label),
                  );
                }).toList(),
                onChanged: initialized ? _switchCamera : null,
              )
            else
              const Text('No camera options discovered yet.'),
            const SizedBox(height: 8),
            Text(
              'Selected: ${_cameraService.activeCameraLabel}',
              style: const TextStyle(fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 8),
            Row(
              children: <Widget>[
                const Text('Resolution Preset: '),
                const SizedBox(width: 8),
                Expanded(
                  child: DropdownButton<ResolutionPreset>(
                    value: _selectedPreset,
                    isExpanded: true,
                    items: const <DropdownMenuItem<ResolutionPreset>>[
                      DropdownMenuItem(
                        value: ResolutionPreset.medium,
                        child: Text('medium'),
                      ),
                      DropdownMenuItem(
                        value: ResolutionPreset.high,
                        child: Text('high'),
                      ),
                      DropdownMenuItem(
                        value: ResolutionPreset.veryHigh,
                        child: Text('veryHigh'),
                      ),
                      DropdownMenuItem(
                        value: ResolutionPreset.max,
                        child: Text('max'),
                      ),
                    ],
                    onChanged: (ResolutionPreset? value) {
                      if (value == null) {
                        return;
                      }
                      _applyPreset(value);
                    },
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              'Zoom: ${currentZoom.toStringAsFixed(2)}x '
              '(min ${minZoom.toStringAsFixed(2)}x / max ${maxZoom.toStringAsFixed(2)}x)',
            ),
            Text(
              canAttempt06
                  ? '0.6x path available: quick preset + lens fallback'
                  : '0.6x path unavailable in current native logical-camera path.',
            ),
            const SizedBox(height: 4),
            Text(
              'Capture JPEG quality: ${(_pendingCaptureQuality ?? _cameraService.captureJpegQuality)}',
            ),
            Slider(
              value: ((_pendingCaptureQuality ?? _cameraService.captureJpegQuality)
                      .clamp(50, 100))
                  .toDouble(),
              min: 50,
              max: 100,
              divisions: 50,
              label: '${_pendingCaptureQuality ?? _cameraService.captureJpegQuality}',
              onChangeStart: initialized
                  ? (_) {
                      setState(() {
                        _qualityDragging = true;
                      });
                    }
                  : null,
              onChanged: initialized
                  ? (double v) {
                      setState(() {
                        _pendingCaptureQuality = v.round();
                      });
                    }
                  : null,
              onChangeEnd: initialized
                  ? (double v) async {
                      setState(() {
                        _qualityDragging = false;
                      });
                      await _setCaptureQuality(v.round());
                    }
                  : null,
            ),
            if (zoomUsable && hasZoomRange)
              Slider(
                value: sliderZoom,
                min: minZoom,
                max: maxZoom,
                divisions: 100,
                label: '${sliderZoom.toStringAsFixed(2)}x',
                onChangeStart: initialized
                    ? (_) {
                        setState(() {
                          _zoomDragging = true;
                        });
                      }
                    : null,
                onChanged: initialized
                    ? (double v) {
                        setState(() {
                          _pendingZoom = v;
                        });
                      }
                    : null,
                onChangeEnd: initialized
                    ? (double v) async {
                        setState(() {
                          _zoomDragging = false;
                        });
                        await _setZoom(v);
                      }
                    : null,
              )
            else
              const Text(
                'Zoom ratio slider unavailable. Use lens switching if ultra-wide exists.',
              ),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: <Widget>[
                FilledButton.tonal(
                  onPressed: initialized ? () => _applyZoomPreset(0.6) : null,
                  child: const Text('0.6x'),
                ),
                FilledButton.tonal(
                  onPressed: initialized ? () => _applyZoomPreset(1.0) : null,
                  child: const Text('1.0x'),
                ),
                FilledButton.tonal(
                  onPressed: initialized ? () => _applyZoomPreset(2.0) : null,
                  child: const Text('2.0x'),
                ),
                FilledButton(
                  onPressed: initialized ? _applyCalibrationFovPreset : null,
                  child: const Text('Calibration FOV Preset'),
                ),
                FilledButton.tonal(
                  onPressed: initialized ? _selectWidestLens : null,
                  child: const Text('Try Widest Lens'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            const Text(
              'If 0.6x is unsupported by zoom ratio, app will attempt ultra-wide camera selection.',
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: <Widget>[
                FilledButton.icon(
                  onPressed: initialized ? null : _startCamera,
                  icon: const Icon(Icons.videocam),
                  label: const Text('Start Camera'),
                ),
                FilledButton.tonalIcon(
                  onPressed: initialized ? _stopCamera : null,
                  icon: const Icon(Icons.videocam_off),
                  label: const Text('Stop Camera'),
                ),
                FilledButton.tonalIcon(
                  onPressed: initialized ? _testCapture : null,
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Test Capture'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            FilledButton.tonal(
              onPressed: initialized ? _applyLaserPreset : null,
              child: const Text('Laser Scan Preset'),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildFocusPanel(bool focusSupported) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text('Focus', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: <Widget>[
                FilledButton.tonal(
                  onPressed: focusSupported ? _runAfOnce : null,
                  child: const Text('AF Once (Center)'),
                ),
              ],
            ),
            SwitchListTile(
              value: _cameraService.focusLocked,
              onChanged: focusSupported ? _toggleFocusLock : null,
              title: const Text('Lock Focus'),
              subtitle: Text(
                focusSupported
                    ? 'Use AF once, then lock for stable captures.'
                    : 'Focus lock is not supported on this device/camera.',
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildExposurePanel(bool exposureSupported) {
    final double minExp = _cameraService.minExposureOffset;
    final double maxExp = _cameraService.maxExposureOffset;
    final double currentExp = _cameraService.exposureOffset;
    final double sliderExp = (_pendingExposureOffset ?? currentExp)
        .clamp(minExp, maxExp)
        .toDouble();
    final bool hasRange = (maxExp - minExp).abs() > 0.0001;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text('Exposure', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 6),
            SwitchListTile(
              value: _cameraService.exposureLocked,
              onChanged: exposureSupported ? _toggleExposureLock : null,
              title: const Text('Lock Exposure (AE Lock)'),
              subtitle: Text(
                exposureSupported
                    ? 'Recommended for deterministic laser-line intensity.'
                    : 'Exposure control is not supported on this device/camera.',
              ),
            ),
            if (exposureSupported && hasRange) ...<Widget>[
              Text(
                'Exposure Offset: ${sliderExp.toStringAsFixed(2)} '
                '(Range ${minExp.toStringAsFixed(1)} to ${maxExp.toStringAsFixed(1)})',
              ),
              Slider(
                value: sliderExp,
                min: minExp,
                max: maxExp,
                onChangeStart: (_) {
                  setState(() {
                    _exposureDragging = true;
                  });
                },
                onChanged: _cameraService.exposureLocked
                    ? null
                    : (double value) {
                        setState(() {
                          _pendingExposureOffset = value;
                        });
                      },
                onChangeEnd: _cameraService.exposureLocked
                    ? null
                    : (double value) async {
                        setState(() {
                          _exposureDragging = false;
                        });
                        await _changeExposureOffset(value);
                      },
              ),
              if (_cameraService.exposureLocked)
                const Text('Unlock exposure to adjust the offset slider.'),
            ] else
              const Text('Exposure offset slider unavailable on this device.'),
          ],
        ),
      ),
    );
  }

  Widget _buildWhiteBalancePanel(bool wbSupported) {
    final bool canToggle = _cameraService.cameraInitialized;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              'White Balance',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 6),
            SwitchListTile(
              value: _cameraService.whiteBalanceLocked,
              onChanged: canToggle ? _toggleWhiteBalanceLock : null,
              title: const Text('AWB Lock'),
              subtitle: Text(
                wbSupported
                    ? 'Lock for stable color response.'
                    : 'AWB lock is currently not exposed by Flutter camera APIs on many Android devices.',
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildReliabilityPanel() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text('Reliability', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 6),
            SwitchListTile(
              value: _cameraService.saveLocally,
              onChanged: (bool value) => _cameraService.setSaveLocally(value),
              title: const Text('Save Locally'),
              subtitle: const Text(
                'When enabled, captures are also saved to app documents folder.',
              ),
            ),
            SwitchListTile(
              value: _keepScreenAwake,
              onChanged: _setKeepAwake,
              title: const Text('Keep Screen Awake'),
              subtitle: const Text('Avoid sleep while scanning sequence runs.'),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildWiredHelpPanel() {
    return Card(
      child: ExpansionTile(
        title: const Text('Wired Mode Help'),
        childrenPadding: const EdgeInsets.fromLTRB(14, 0, 14, 12),
        children: const <Widget>[
          Align(
            alignment: Alignment.centerLeft,
            child: Text(
              'Option A (Recommended): USB Tethering\n'
              '1) Connect phone to PC via USB\n'
              '2) Enable USB tethering on phone\n'
              '3) Use phone IP shown above with /status, /preview and /capture\n\n'
              'Option B (Advanced): ADB reverse\n'
              'Run on PC:\n'
              'adb reverse tcp:8088 tcp:8088\n'
              'Then use from PC:\n'
              'http://127.0.0.1:8088/status\n'
              'http://127.0.0.1:8088/preview\n'
              'http://127.0.0.1:8088/capture',
            ),
          ),
        ],
      ),
    );
  }
}

class LivePreviewScreen extends StatefulWidget {
  const LivePreviewScreen({
    super.key,
    required this.cameraService,
    required this.baseUrl,
  });

  final CameraControllerService cameraService;
  final String baseUrl;

  @override
  State<LivePreviewScreen> createState() => _LivePreviewScreenState();
}

class _LivePreviewScreenState extends State<LivePreviewScreen> {
  bool _zoomDragging = false;
  double? _pendingZoom;

  @override
  void initState() {
    super.initState();
    _pendingZoom = widget.cameraService.currentZoom;
  }

  Future<void> _setZoom(double value) async {
    try {
      await widget.cameraService.setZoomWithFallback(value);
    } catch (_) {}
  }

  Future<void> _runAfOnce() async {
    try {
      await widget.cameraService.autoFocusOnce();
    } catch (_) {}
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: widget.cameraService,
      builder: (BuildContext context, Widget? child) {
        final camera = widget.cameraService;
        final focusLocked = camera.focusLocked;
        final exposureLocked = camera.exposureLocked;
        final wbLocked = camera.whiteBalanceLocked;
        final focusDistance = camera.focusDistance;
        final focusState = camera.focusState;

        if (!_zoomDragging) {
          _pendingZoom = camera.currentZoom;
        }

        return Scaffold(
          appBar: AppBar(
            title: const Text('Live Preview'),
            actions: <Widget>[
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 12),
                child: Center(
                  child: Text(
                    widget.baseUrl,
                    style: Theme.of(context).textTheme.bodySmall,
                  ),
                ),
              ),
            ],
          ),
          body: Stack(
            children: <Widget>[
              Positioned.fill(
                child: Platform.isAndroid
                    ? const AndroidView(
                        viewType: 'scanner_camera_native_preview',
                      )
                    : const Center(
                        child: Text('Native live preview is available on Android.'),
                      ),
              ),
              Positioned(
                left: 12,
                top: 12,
                child: Card(
                  color: Colors.black54,
                  child: Padding(
                    padding: const EdgeInsets.all(10),
                    child: DefaultTextStyle(
                      style: const TextStyle(color: Colors.white),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          Text('Focus: $focusState'),
                          Text('Focus locked: ${focusLocked ? 'YES' : 'NO'}'),
                          Text('WB locked: ${wbLocked ? 'YES' : 'NO'}'),
                          Text('Exposure locked: ${exposureLocked ? 'YES' : 'NO'}'),
                          Text(
                            'Focus distance: ${focusDistance == null ? '-' : focusDistance.toStringAsFixed(4)}',
                          ),
                          Text('Zoom: ${camera.currentZoom.toStringAsFixed(2)}x'),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
              Positioned(
                left: 12,
                right: 12,
                bottom: 12,
                child: Card(
                  color: Colors.black87,
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      children: <Widget>[
                        Wrap(
                          spacing: 12,
                          runSpacing: 8,
                          children: <Widget>[
                            ElevatedButton(
                              onPressed: _runAfOnce,
                              child: const Text('AF Once'),
                            ),
                            FilledButton(
                              style: FilledButton.styleFrom(
                                backgroundColor: focusLocked ? Colors.green.shade700 : null,
                              ),
                              onPressed: () async {
                                await widget.cameraService.setFocusLocked(!focusLocked);
                              },
                              child: Text(focusLocked ? 'Focus Locked' : 'Focus Lock'),
                            ),
                            FilterChip(
                              label: const Text('WB Lock'),
                              selected: wbLocked,
                              onSelected: (bool value) async {
                                await widget.cameraService.setWhiteBalanceLocked(value);
                              },
                            ),
                            FilterChip(
                              label: const Text('Exposure Lock'),
                              selected: exposureLocked,
                              onSelected: (bool value) async {
                                await widget.cameraService.setExposureLocked(value);
                              },
                            ),
                          ],
                        ),
                        const SizedBox(height: 10),
                        Row(
                          children: <Widget>[
                            const Text('Zoom', style: TextStyle(color: Colors.white)),
                            Expanded(
                              child: Slider(
                                value: (_pendingZoom ?? camera.currentZoom)
                                    .clamp(camera.minZoom, camera.maxZoom),
                                min: camera.minZoom,
                                max: camera.maxZoom,
                                divisions: 100,
                                onChangeStart: (_) {
                                  setState(() {
                                    _zoomDragging = true;
                                  });
                                },
                                onChanged: (double value) {
                                  setState(() {
                                    _pendingZoom = value;
                                  });
                                },
                                onChangeEnd: (double value) async {
                                  setState(() {
                                    _zoomDragging = false;
                                  });
                                  await _setZoom(value);
                                },
                              ),
                            ),
                            Text(
                              (_pendingZoom ?? camera.currentZoom).toStringAsFixed(2),
                              style: const TextStyle(color: Colors.white),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}
