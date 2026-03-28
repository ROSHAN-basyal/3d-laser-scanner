import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import '../models/status.dart';
import '../services/camera_controller_service.dart';
import '../services/http_server.dart';
import '../theme/scanner_theme.dart';
import '../utils/network.dart';

// ──────────────────────────────────────────────────────────────────────────────
//  CameraScreen — main control surface
// ──────────────────────────────────────────────────────────────────────────────
class CameraScreen extends StatefulWidget {
  const CameraScreen({
    super.key,
    required this.isDarkMode,
    required this.onDarkModeChanged,
    required this.onToggleTheme,
  });

  final bool isDarkMode;
  final ValueChanged<bool> onDarkModeChanged;
  final VoidCallback onToggleTheme;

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
  bool _qualityDragging = false;

  String? _deviceIp;
  String _message = 'Initializing…';
  ResolutionPreset _selectedPreset = ResolutionPreset.high;
  double? _pendingZoom;
  int? _pendingCaptureQuality;

  // ── Lifecycle ────────────────────────────────────────────────────────────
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
      _setMessage('Paused — camera & server stopped.');
      return;
    }
    if (state == AppLifecycleState.resumed) {
      if (_wasCameraActiveBeforePause) await _startCamera();
      if (_wasServerActiveBeforePause) await _startServer();
      await _refreshIp();
      _setMessage('Resumed.');
    }
  }

  Future<void> _initialize() async {
    final PermissionStatus p = await Permission.camera.request();
    if (!p.isGranted) {
      _setMessage('Camera permission required.');
      return;
    }
    if (_keepScreenAwake) await WakelockPlus.enable();
    await _startCamera();
    await _startServer();
    await _refreshIp();
    _setMessage('Ready.');
  }

  void _onStateChanged() {
    if (!mounted) return;
    setState(() {
      _selectedPreset = _cameraService.resolutionPreset;
      if (!_zoomDragging) _pendingZoom = _cameraService.currentZoom;
      if (!_qualityDragging) {
        _pendingCaptureQuality = _cameraService.captureJpegQuality;
      }
    });
  }

  // ── Camera / Server actions ─────────────────────────────────────────────
  Future<void> _refreshIp() async {
    final String? ip = await NetworkUtils.getLikelyDeviceIp();
    if (!mounted) return;
    setState(() => _deviceIp = ip);
  }

  Future<void> _startCamera() async {
    final PermissionStatus p = await Permission.camera.request();
    if (!p.isGranted) { _setMessage('Camera permission denied.'); return; }
    try {
      await _cameraService.startCamera(preset: _selectedPreset);
      _setMessage('Camera started (${_cameraService.activeCameraLabel}).');
    } catch (e) { _setMessage('Camera start failed: $e'); }
  }

  Future<void> _stopCamera() async {
    await _cameraService.stopCamera();
    _setMessage('Camera stopped.');
  }

  Future<void> _switchCamera(String? cameraId) async {
    if (cameraId == null || cameraId.trim().isEmpty) return;
    try {
      final CameraSwitchResult r = await _cameraService.setActiveCameraById(cameraId);
      _setMessage(r.note);
    } catch (e) { _setMessage('Camera switch failed: $e'); }
  }

  Future<void> _applyPreset(ResolutionPreset preset) async {
    try {
      await _cameraService.setResolutionPreset(preset);
      setState(() => _selectedPreset = preset);
      _setMessage('Resolution → ${preset.name}.');
    } catch (e) { _setMessage('Preset failed: $e'); }
  }

  Future<void> _setZoom(double value) async {
    try {
      final ZoomControlResult r = await _cameraService.setZoomWithFallback(value);
      if (mounted) setState(() => _pendingZoom = _cameraService.currentZoom);
      _setMessage(r.note);
    } catch (e) { _setMessage('Zoom failed: $e'); }
  }

  Future<void> _applyZoomPreset(double value) async => _setZoom(value);

  Future<void> _applyCalibrationFovPreset() async {
    try {
      final ZoomControlResult r = await _cameraService.applyCalibrationFovPreset();
      if (mounted) setState(() => _pendingZoom = _cameraService.currentZoom);
      _setMessage(r.note);
    } catch (e) { _setMessage('Calibration FOV failed: $e'); }
  }

  Future<void> _selectWidestLens() async {
    try {
      final CameraSwitchResult r = await _cameraService.selectWidestBackCamera();
      if (mounted) setState(() => _pendingZoom = _cameraService.currentZoom);
      _setMessage(r.note);
    } catch (e) { _setMessage('Widest lens failed: $e'); }
  }

  Future<void> _startServer() async {
    final int? port = int.tryParse(_portController.text.trim());
    if (port == null || port <= 0 || port > 65535) {
      _setMessage('Invalid port.'); return;
    }
    try {
      await _httpService.start(port: port);
      await _refreshIp();
      _setMessage('Server started on port $port.');
    } catch (e) { _setMessage('Server failed: $e'); }
  }

  Future<void> _stopServer() async {
    await _httpService.stop();
    _setMessage('Server stopped.');
  }

  Future<void> _setKeepAwake(bool value) async {
    setState(() => _keepScreenAwake = value);
    value ? await WakelockPlus.enable() : await WakelockPlus.disable();
  }

  Future<void> _runAfOnce() async {
    try {
      await _cameraService.autoFocusOnce();
      _setMessage('AF complete.');
    } catch (e) { _setMessage('AF failed: $e'); }
  }

  Future<void> _applyLaserPreset() async {
    try {
      await _cameraService.applyLaserScanPreset();
      _setMessage('Laser Scan Preset applied.');
    } catch (e) { _setMessage('Preset failed: $e'); }
  }

  Future<void> _testCapture() async {
    try {
      final CaptureResult r = await _cameraService.captureJpeg();
      _setMessage('Captured #${r.captureId}');
    } catch (e) { _setMessage('Capture failed: $e'); }
  }

  Future<void> _setCaptureQuality(int quality) async {
    try {
      final int applied = await _cameraService.setCaptureQuality(quality);
      if (mounted) setState(() => _pendingCaptureQuality = applied);
      _setMessage('JPEG quality → $applied.');
    } catch (e) { _setMessage('Quality update failed: $e'); }
  }

  Future<void> _openLivePreviewScreen() async {
    if (!_cameraService.cameraInitialized) {
      _setMessage('Start camera first.'); return;
    }
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        fullscreenDialog: true,
        builder: (_) => LivePreviewScreen(
          cameraService: _cameraService,
          baseUrl: _baseUrl,
        ),
      ),
    );
  }

  // ── Remote control handler (kept identical — it's server API) ───────────
  Future<Map<String, dynamic>> _handleRemoteControl(
    String command,
    Map<String, dynamic> payload,
  ) async {
    switch (command) {
      case 'af_once':
        await _cameraService.autoFocusOnce();
        return _okResult('AF once executed.');

      case 'focus_lock':
        return <String, dynamic>{
          'ok': false,
          'message': 'Use optics profile capture/apply instead.',
          'status': _buildStatusJson(),
        };

      case 'capture-optics-profile':
        final Map<String, dynamic> profile = await _cameraService.captureOpticsProfile();
        return <String, dynamic>{...profile, 'status': _buildStatusJson()};

      case 'capture-focus-reference':
        final Map<String, dynamic> profile = await _cameraService.captureOpticsProfile();
        return <String, dynamic>{...profile, 'status': _buildStatusJson()};

      case 'focus-point-lock':
        final double x = ((payload['x'] as num?) ?? 0.5).toDouble().clamp(0.0, 1.0);
        final double y = ((payload['y'] as num?) ?? 0.5).toDouble().clamp(0.0, 1.0);
        final Map<String, dynamic> profile = await _cameraService.focusAndLockAtPoint(Offset(x, y));
        return <String, dynamic>{...profile, 'status': _buildStatusJson()};

      case 'apply-optics-profile':
        final Map<String, dynamic> applied = await _cameraService.applyOpticsProfile(payload);
        return <String, dynamic>{...applied, 'status': _buildStatusJson()};

      case 'apply-session-optics':
        final Map<String, dynamic> applied = await _cameraService.applyOpticsProfile(payload);
        return <String, dynamic>{...applied, 'status': _buildStatusJson()};

      case 'preset':
        final String name = (payload['name'] ?? 'calibration').toString();
        if (name == 'scan') {
          await _cameraService.applyLaserScanPreset();
        } else {
          await _cameraService.applyCalibrationFovPreset();
        }
        final preset = _cameraService.storeCurrentPreset();
        return <String, dynamic>{
          'ok': true,
          'message': '$name preset applied.',
          'preset': <String, dynamic>{
            'zoom': preset.zoom,
            'focusLocked': preset.focusLocked,
            'exposureOffset': preset.exposureOffset,
            'captureQuality': preset.captureQuality,
            'timestampMs': preset.timestampMs,
          },
          'status': _buildStatusJson(),
        };

      case 'focus':
        final String action = (payload['action'] ?? '').toString();
        if (action == 'af_once') {
          await _cameraService.autoFocusOnce();
          return _okResult('AF once executed.');
        }
        if (payload.containsKey('lock')) {
          return <String, dynamic>{
            'ok': false,
            'message': 'Use optics profile capture/apply instead.',
            'status': _buildStatusJson(),
          };
        }
        throw ArgumentError('Invalid focus command.');

      case 'exposure':
        if (payload.containsKey('offset')) {
          final num raw = payload['offset'] as num;
          await _cameraService.setExposureOffset(raw.toDouble());
          return _okResult('Exposure offset set.');
        }
        throw ArgumentError('Invalid exposure command.');

      case 'capture-quality':
        if (!payload.containsKey('quality')) throw ArgumentError('Missing quality.');
        final int q = (payload['quality'] as num).toInt();
        final int applied = await _cameraService.setCaptureQuality(q);
        return _okResult('Quality → $applied.');

      case 'zoom':
        if (!payload.containsKey('zoom')) throw ArgumentError('Missing zoom.');
        final num raw = payload['zoom'] as num;
        final ZoomControlResult r = await _cameraService.setZoomWithFallback(raw.toDouble());
        return <String, dynamic>{
          'ok': r.ok, 'zoom': r.zoom, 'mode': r.mode,
          'cameraId': r.cameraId, 'note': r.note,
          'status': _buildStatusJson(),
        };

      case 'camera':
        final String cameraId = (payload['cameraId'] ?? '').toString().trim();
        if (cameraId.isEmpty) throw ArgumentError('Missing cameraId.');
        final CameraSwitchResult sw = await _cameraService.setActiveCameraById(cameraId);
        return <String, dynamic>{
          'ok': sw.ok, 'cameraId': sw.cameraId, 'note': sw.note,
          'status': _buildStatusJson(),
        };

      case 'apply-preset-values':
        if (payload.containsKey('zoom')) {
          await _cameraService.setZoomWithFallback((payload['zoom'] as num).toDouble());
        }
        if (payload.containsKey('captureQuality')) {
          await _cameraService.setCaptureQuality((payload['captureQuality'] as num).toInt());
        }
        if (payload.containsKey('exposureOffset')) {
          try { await _cameraService.setExposureOffset((payload['exposureOffset'] as num).toDouble()); } catch (_) {}
        }
        if (payload.containsKey('manualFocusDistance') || payload.containsKey('manualFocusEnabled')) {
          await _cameraService.applyOpticsProfile(payload);
        }
        final preset = _cameraService.storeCurrentPreset();
        return <String, dynamic>{
          'ok': true,
          'message': 'Preset values applied.',
          'preset': <String, dynamic>{
            'zoom': preset.zoom, 'focusLocked': preset.focusLocked,
            'exposureOffset': preset.exposureOffset,
            'captureQuality': preset.captureQuality,
            'timestampMs': preset.timestampMs,
          },
          'status': _buildStatusJson(),
        };

      default:
        throw ArgumentError('Unknown command: $command');
    }
  }

  Map<String, dynamic> _okResult(String message) => <String, dynamic>{
    'ok': true, 'message': message, 'status': _buildStatusJson(),
  };

  Map<String, dynamic> _buildStatusJson() {
    final ScannerStatus status = _cameraService.buildStatus(
      serverRunning: _httpService.isRunning,
      serverPort: _httpService.port,
    );
    return status.toJson();
  }

  void _setMessage(String value) {
    if (!mounted) return;
    setState(() => _message = value);
  }

  bool get _readyIndicator {
    final ScannerStatus s = _cameraService.buildStatus(
      serverRunning: _httpService.isRunning,
      serverPort: _httpService.port,
    );
    return s.ready;
  }

  String get _baseUrl {
    if (!_httpService.isRunning) return 'Server offline';
    return 'http://${_deviceIp ?? 'PHONE_IP'}:${_httpService.port}';
  }

  // ════════════════════════════════════════════════════════════════════════════
  //  BUILD
  // ════════════════════════════════════════════════════════════════════════════
  @override
  Widget build(BuildContext context) {
    final bool init = _cameraService.cameraInitialized;
    final bool focusOk = _cameraService.focusSupported && init;
    final bool zoomOk = init &&
        (_cameraService.zoomSupported || _cameraService.canSelectUltraWide);
    final ScannerPalette palette = context.scannerPalette;
    final ColorScheme scheme = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: const Text('CiCLOPS Scanner'),
        actions: <Widget>[
          _StatusChip(ready: _readyIndicator),
          const SizedBox(width: 8),
          IconButton(
            icon: Icon(
              widget.isDarkMode ? Icons.light_mode_rounded : Icons.dark_mode_rounded,
              size: 20,
            ),
            tooltip: widget.isDarkMode ? 'Switch to light theme' : 'Switch to dark theme',
            onPressed: widget.onToggleTheme,
          ),
          IconButton(
            icon: const Icon(Icons.refresh_rounded, size: 20),
            tooltip: 'Refresh IP',
            onPressed: _refreshIp,
          ),
          const SizedBox(width: 4),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(14, 8, 14, 24),
          children: <Widget>[
            _buildConnectionBar(palette, scheme),
            const SizedBox(height: 10),
            _buildPreviewCard(init, palette),
            const SizedBox(height: 6),
            _buildServerSection(palette),
            const SizedBox(height: 6),
            _buildCameraSection(init, zoomOk, palette),
            const SizedBox(height: 6),
            _buildFocusSection(focusOk, palette),
            const SizedBox(height: 6),
            _buildSettingsSection(palette),
            const SizedBox(height: 12),
            _buildLogBar(palette),
          ],
        ),
      ),
    );
  }

  // ── Connection bar ──────────────────────────────────────────────────────
  Widget _buildConnectionBar(ScannerPalette palette, ColorScheme scheme) {
    final bool serverOn = _httpService.isRunning;
    final bool cameraOn = _cameraService.cameraInitialized;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: <Color>[
            palette.cardSurface,
            palette.primary.withValues(alpha: 0.10),
          ],
        ),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: palette.border, width: 0.7),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: scheme.primary.withValues(alpha: 0.08),
            blurRadius: 18,
            offset: const Offset(0, 8),
          ),
        ],
      ),
      child: Row(
        children: <Widget>[
          _DotLabel(on: cameraOn, label: _cameraService.activeCameraLabel),
          const SizedBox(width: 16),
          _DotLabel(on: serverOn, label: serverOn ? _baseUrl : 'Server off'),
          const Spacer(),
          Text(
            _cameraService.currentResolutionText,
            style: TextStyle(color: palette.onSurfaceDim, fontSize: 11),
          ),
        ],
      ),
    );
  }

  // ── Preview card ────────────────────────────────────────────────────────
  Widget _buildPreviewCard(bool initialized, ScannerPalette palette) {
    return Card(
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: initialized ? _openLivePreviewScreen : null,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Row(
            children: <Widget>[
              Container(
                width: 48,
                height: 48,
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    colors: <Color>[
                      palette.primary.withValues(alpha: 0.14),
                      palette.secondary.withValues(alpha: 0.16),
                    ],
                  ),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Icon(
                  Icons.videocam_rounded,
                  color: initialized ? palette.primary : palette.onSurfaceDim,
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      'Live Preview',
                      style: Theme.of(context).textTheme.titleMedium,
                    ),
                    const SizedBox(height: 2),
                    Text(
                      initialized
                          ? 'Tap to open full-screen preview'
                          : 'Camera not started',
                      style: TextStyle(color: palette.onSurfaceDim, fontSize: 12),
                    ),
                  ],
                ),
              ),
              Icon(
                Icons.arrow_forward_ios_rounded,
                size: 16,
                color: initialized ? palette.onSurfaceDim : palette.border,
              ),
            ],
          ),
        ),
      ),
    );
  }

  // ── Server section ──────────────────────────────────────────────────────
  Widget _buildServerSection(ScannerPalette palette) {
    final bool running = _httpService.isRunning;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _SectionHeader(icon: Icons.dns_rounded, title: 'Server'),
            const SizedBox(height: 10),
            Row(
              children: <Widget>[
                SizedBox(
                  width: 100,
                  child: TextField(
                    controller: _portController,
                    keyboardType: TextInputType.number,
                    style: const TextStyle(fontSize: 13),
                    decoration: const InputDecoration(
                      labelText: 'Port',
                      isDense: true,
                      contentPadding: EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 10,
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: FilledButton.icon(
                    onPressed: running ? _stopServer : _startServer,
                    icon: Icon(
                      running ? Icons.stop_rounded : Icons.play_arrow_rounded,
                      size: 18,
                    ),
                    label: Text(running ? 'Stop' : 'Start'),
                    style: running
                        ? FilledButton.styleFrom(
                            backgroundColor: palette.error.withValues(alpha: 0.16),
                            foregroundColor: palette.error,
                          )
                        : null,
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  // ── Camera section ──────────────────────────────────────────────────────
  Widget _buildCameraSection(bool initialized, bool zoomUsable, ScannerPalette palette) {
    final List<CameraLensOption> cameras = _cameraService.cameraOptions;
    final String selectedId = _cameraService.activeCameraId;
    final double minZ = _cameraService.minZoom;
    final double maxZ = _cameraService.maxZoom;
    final double curZ = _cameraService.currentZoom.clamp(minZ, maxZ).toDouble();
    final double sliderZ = (_pendingZoom ?? curZ).clamp(minZ, maxZ).toDouble();
    final bool hasRange = (maxZ - minZ).abs() > 0.01;
    final int quality = _pendingCaptureQuality ?? _cameraService.captureJpegQuality;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _SectionHeader(icon: Icons.camera_alt_rounded, title: 'Camera'),
            const SizedBox(height: 10),

            // Lens picker
            if (cameras.isNotEmpty)
              DropdownButtonFormField<String>(
                initialValue: selectedId.isNotEmpty ? selectedId : null,
                decoration: const InputDecoration(
                  labelText: 'Lens',
                  isDense: true,
                  contentPadding: EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                ),
                items: cameras.map((CameraLensOption o) {
                  return DropdownMenuItem<String>(value: o.id, child: Text(o.label, style: const TextStyle(fontSize: 13)));
                }).toList(),
                onChanged: initialized ? _switchCamera : null,
              ),
            const SizedBox(height: 10),

            // Resolution
            Row(
              children: <Widget>[
                Text('Resolution', style: TextStyle(color: palette.onSurfaceDim, fontSize: 12)),
                const SizedBox(width: 10),
                Expanded(
                  child: DropdownButton<ResolutionPreset>(
                    value: _selectedPreset,
                    isExpanded: true,
                    underline: const SizedBox.shrink(),
                    style: TextStyle(color: palette.onSurface, fontSize: 13),
                    dropdownColor: palette.elevatedSurface,
                    items: const <DropdownMenuItem<ResolutionPreset>>[
                      DropdownMenuItem(value: ResolutionPreset.medium, child: Text('Medium')),
                      DropdownMenuItem(value: ResolutionPreset.high, child: Text('High')),
                      DropdownMenuItem(value: ResolutionPreset.veryHigh, child: Text('Very High')),
                      DropdownMenuItem(value: ResolutionPreset.max, child: Text('Max')),
                    ],
                    onChanged: (ResolutionPreset? v) { if (v != null) _applyPreset(v); },
                  ),
                ),
              ],
            ),
            const Divider(height: 20),

            // Zoom
            Row(
              children: <Widget>[
                Text('Zoom', style: TextStyle(color: palette.onSurfaceDim, fontSize: 12)),
                const SizedBox(width: 8),
                Text(
                  '${curZ.toStringAsFixed(1)}x',
                  style: TextStyle(color: palette.onSurface, fontWeight: FontWeight.w600, fontSize: 13),
                ),
              ],
            ),
            if (zoomUsable && hasRange)
              SliderTheme(
                data: SliderTheme.of(context).copyWith(
                  trackHeight: 3,
                  thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7),
                ),
                child: Slider(
                  value: sliderZ,
                  min: minZ,
                  max: maxZ,
                  onChangeStart: initialized ? (_) => setState(() => _zoomDragging = true) : null,
                  onChanged: initialized ? (double v) => setState(() => _pendingZoom = v) : null,
                  onChangeEnd: initialized
                      ? (double v) async {
                          setState(() => _zoomDragging = false);
                          await _setZoom(v);
                        }
                      : null,
                ),
              ),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: <Widget>[
                _MiniButton(label: '0.6x', onTap: initialized ? () => _applyZoomPreset(0.6) : null),
                _MiniButton(label: '1.0x', onTap: initialized ? () => _applyZoomPreset(1.0) : null),
                _MiniButton(label: '2.0x', onTap: initialized ? () => _applyZoomPreset(2.0) : null),
                _MiniButton(label: 'Cal FOV', onTap: initialized ? _applyCalibrationFovPreset : null),
                _MiniButton(label: 'Widest', onTap: initialized ? _selectWidestLens : null),
              ],
            ),
            const Divider(height: 20),

            // Quality
            Row(
              children: <Widget>[
                Text('JPEG Quality', style: TextStyle(color: palette.onSurfaceDim, fontSize: 12)),
                const SizedBox(width: 8),
                Text('$quality', style: TextStyle(color: palette.onSurface, fontWeight: FontWeight.w600, fontSize: 13)),
              ],
            ),
            SliderTheme(
              data: SliderTheme.of(context).copyWith(
                trackHeight: 3,
                thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7),
              ),
              child: Slider(
                value: quality.clamp(50, 100).toDouble(),
                min: 50,
                max: 100,
                divisions: 50,
                onChangeStart: initialized ? (_) => setState(() => _qualityDragging = true) : null,
                onChanged: initialized ? (double v) => setState(() => _pendingCaptureQuality = v.round()) : null,
                onChangeEnd: initialized
                    ? (double v) async {
                        setState(() => _qualityDragging = false);
                        await _setCaptureQuality(v.round());
                      }
                    : null,
              ),
            ),
            const Divider(height: 20),

            // Action buttons
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: <Widget>[
                FilledButton.icon(
                  onPressed: initialized ? null : _startCamera,
                  icon: const Icon(Icons.videocam_rounded, size: 16),
                  label: const Text('Start'),
                ),
                FilledButton.icon(
                  onPressed: initialized ? _stopCamera : null,
                  icon: const Icon(Icons.videocam_off_rounded, size: 16),
                  label: const Text('Stop'),
                  style: FilledButton.styleFrom(
                    backgroundColor: palette.elevatedSurface,
                    foregroundColor: palette.onSurface,
                  ),
                ),
                FilledButton.icon(
                  onPressed: initialized ? _testCapture : null,
                  icon: const Icon(Icons.camera_rounded, size: 16),
                  label: const Text('Test Capture'),
                ),
                FilledButton.icon(
                  onPressed: initialized ? _applyLaserPreset : null,
                  icon: const Icon(Icons.settings_suggest_rounded, size: 16),
                  label: const Text('Laser Preset'),
                  style: FilledButton.styleFrom(
                    backgroundColor: palette.elevatedSurface,
                    foregroundColor: palette.onSurface,
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  // ── Focus section ───────────────────────────────────────────────────────
  Widget _buildFocusSection(bool focusSupported, ScannerPalette palette) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        child: Row(
          children: <Widget>[
            Icon(Icons.center_focus_strong_rounded, size: 18, color: palette.onSurfaceDim),
            const SizedBox(width: 10),
            const Expanded(
              child: Text('Focus', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 14)),
            ),
            FilledButton(
              onPressed: focusSupported ? _runAfOnce : null,
              style: FilledButton.styleFrom(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                minimumSize: Size.zero,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              child: const Text('AF Once', style: TextStyle(fontSize: 12)),
            ),
          ],
        ),
      ),
    );
  }

  // ── Settings section ────────────────────────────────────────────────────
  Widget _buildSettingsSection(ScannerPalette palette) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
        child: Column(
          children: <Widget>[
            SwitchListTile(
              dense: true,
              value: widget.isDarkMode,
              onChanged: widget.onDarkModeChanged,
              title: const Text('Dark Theme', style: TextStyle(fontSize: 13)),
              secondary: Icon(
                widget.isDarkMode ? Icons.dark_mode_rounded : Icons.light_mode_rounded,
                size: 18,
                color: palette.onSurfaceDim,
              ),
            ),
            SwitchListTile(
              dense: true,
              value: _cameraService.saveLocally,
              onChanged: (bool v) => _cameraService.setSaveLocally(v),
              title: const Text('Save Locally', style: TextStyle(fontSize: 13)),
              secondary: Icon(Icons.save_alt_rounded, size: 18, color: palette.onSurfaceDim),
            ),
            SwitchListTile(
              dense: true,
              value: _keepScreenAwake,
              onChanged: _setKeepAwake,
              title: const Text('Keep Screen Awake', style: TextStyle(fontSize: 13)),
              secondary: Icon(Icons.visibility_rounded, size: 18, color: palette.onSurfaceDim),
            ),
          ],
        ),
      ),
    );
  }

  // ── Log bar ─────────────────────────────────────────────────────────────
  Widget _buildLogBar(ScannerPalette palette) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      decoration: BoxDecoration(
        color: palette.cardSurface,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: palette.border, width: 0.5),
      ),
      child: Row(
        children: <Widget>[
          Icon(Icons.terminal_rounded, size: 14, color: palette.onSurfaceDim),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              _message,
              style: TextStyle(color: palette.onSurfaceDim, fontSize: 11, fontFamily: 'monospace'),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }
}

// ══════════════════════════════════════════════════════════════════════════════
//  Small reusable widgets
// ══════════════════════════════════════════════════════════════════════════════

class _StatusChip extends StatelessWidget {
  const _StatusChip({required this.ready});
  final bool ready;

  @override
  Widget build(BuildContext context) {
    final ScannerPalette palette = context.scannerPalette;
    return AnimatedContainer(
      duration: const Duration(milliseconds: 250),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
      decoration: BoxDecoration(
        color: (ready ? palette.success : palette.warning).withValues(alpha: 0.15),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: (ready ? palette.success : palette.warning).withValues(alpha: 0.4),
        ),
      ),
      child: Text(
        ready ? 'READY' : 'NOT READY',
        style: TextStyle(
          color: ready ? palette.success : palette.warning,
          fontWeight: FontWeight.w700,
          fontSize: 11,
          letterSpacing: 0.8,
        ),
      ),
    );
  }
}

class _DotLabel extends StatelessWidget {
  const _DotLabel({required this.on, required this.label});
  final bool on;
  final String label;

  @override
  Widget build(BuildContext context) {
    final ScannerPalette palette = context.scannerPalette;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Container(
          width: 7,
          height: 7,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: on ? palette.success : palette.onSurfaceDim.withValues(alpha: 0.4),
          ),
        ),
        const SizedBox(width: 6),
        Text(label, style: TextStyle(color: palette.onSurface, fontSize: 11)),
      ],
    );
  }
}

class _SectionHeader extends StatelessWidget {
  const _SectionHeader({required this.icon, required this.title});
  final IconData icon;
  final String title;

  @override
  Widget build(BuildContext context) {
    final ScannerPalette palette = context.scannerPalette;
    return Row(
      children: <Widget>[
        Icon(icon, size: 16, color: palette.primary),
        const SizedBox(width: 8),
        Text(title, style: Theme.of(context).textTheme.titleMedium),
      ],
    );
  }
}

class _MiniButton extends StatelessWidget {
  const _MiniButton({required this.label, this.onTap});
  final String label;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final bool enabled = onTap != null;
    final ScannerPalette palette = context.scannerPalette;
    return GestureDetector(
      onTap: onTap,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 150),
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
        decoration: BoxDecoration(
          color: enabled ? palette.elevatedSurface : palette.canvas,
          borderRadius: BorderRadius.circular(8),
          border: Border.all(color: enabled ? palette.border : palette.border.withValues(alpha: 0.3)),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: enabled ? palette.onSurface : palette.onSurfaceDim.withValues(alpha: 0.5),
            fontSize: 12,
            fontWeight: FontWeight.w500,
          ),
        ),
      ),
    );
  }
}

// ══════════════════════════════════════════════════════════════════════════════
//  LivePreviewScreen — full-screen native camera preview
// ══════════════════════════════════════════════════════════════════════════════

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
    try { await widget.cameraService.setZoomWithFallback(value); } catch (_) {}
  }

  Future<void> _runAfOnce() async {
    try { await widget.cameraService.autoFocusOnce(); } catch (_) {}
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: widget.cameraService,
      builder: (BuildContext context, Widget? child) {
        final camera = widget.cameraService;
        final ScannerPalette palette = context.scannerPalette;
        if (!_zoomDragging) _pendingZoom = camera.currentZoom;

        return Scaffold(
          backgroundColor: Theme.of(context).scaffoldBackgroundColor,
          appBar: AppBar(
            title: const Text('Live Preview'),
            elevation: 0,
          ),
          body: Stack(
            children: <Widget>[
              // Native preview
              Positioned.fill(
                child: Platform.isAndroid
                    ? const AndroidView(viewType: 'scanner_camera_native_preview')
                    : const Center(child: Text('Preview available on Android.', style: TextStyle(color: Colors.white54))),
              ),
              // Info overlay
              Positioned(
                left: 12,
                top: 12,
                child: Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: palette.previewOverlay,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: palette.border.withValues(alpha: 0.7)),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Text('Focus: ${camera.focusState}', style: TextStyle(color: palette.onSurface, fontSize: 12)),
                      Text(
                        'Dist: ${camera.focusDistance == null ? '-' : camera.focusDistance!.toStringAsFixed(4)}',
                        style: TextStyle(color: palette.onSurface, fontSize: 12),
                      ),
                      Text(
                        'Zoom: ${camera.currentZoom.toStringAsFixed(2)}x',
                        style: TextStyle(color: palette.onSurface, fontSize: 12),
                      ),
                    ],
                  ),
                ),
              ),
              // Bottom controls
              Positioned(
                left: 0,
                right: 0,
                bottom: 0,
                child: Container(
                  padding: const EdgeInsets.fromLTRB(16, 12, 16, 24),
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: <Color>[Colors.transparent, palette.previewOverlay.withValues(alpha: 0.96)],
                    ),
                  ),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      // Zoom slider
                      Row(
                        children: <Widget>[
                          Text('Zoom', style: TextStyle(color: palette.onSurfaceDim, fontSize: 12)),
                          Expanded(
                            child: SliderTheme(
                              data: SliderTheme.of(context).copyWith(
                                trackHeight: 2,
                                thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 6),
                                activeTrackColor: palette.primary,
                                inactiveTrackColor: palette.border,
                                thumbColor: palette.primary,
                              ),
                              child: Slider(
                                value: (_pendingZoom ?? camera.currentZoom).clamp(camera.minZoom, camera.maxZoom),
                                min: camera.minZoom,
                                max: camera.maxZoom,
                                onChangeStart: (_) => setState(() => _zoomDragging = true),
                                onChanged: (double v) => setState(() => _pendingZoom = v),
                                onChangeEnd: (double v) async {
                                  setState(() => _zoomDragging = false);
                                  await _setZoom(v);
                                },
                              ),
                            ),
                          ),
                          Text(
                            (_pendingZoom ?? camera.currentZoom).toStringAsFixed(1),
                            style: TextStyle(color: palette.onSurface, fontSize: 12, fontWeight: FontWeight.w600),
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      // AF button
                      FilledButton.icon(
                        onPressed: _runAfOnce,
                        icon: const Icon(Icons.center_focus_strong_rounded, size: 16),
                        label: const Text('AF Once'),
                        style: FilledButton.styleFrom(
                          backgroundColor: palette.cardSurface.withValues(alpha: 0.92),
                          foregroundColor: palette.onSurface,
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                        ),
                      ),
                    ],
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
