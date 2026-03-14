import 'package:flutter/services.dart';

class NativeCameraBridge {
  static const MethodChannel _channel = MethodChannel('scanner_camera_native');

  Future<void> startCamera() async {
    await _channel.invokeMethod<dynamic>('startCamera');
  }

  Future<void> stopCamera() async {
    await _channel.invokeMethod<dynamic>('stopCamera');
  }

  Future<Map<String, dynamic>> getZoomState() async {
    final Map<dynamic, dynamic>? raw = await _channel
        .invokeMethod<Map<dynamic, dynamic>>('getZoomState');
    return _toStringMap(raw);
  }

  Future<Map<String, dynamic>> setZoomRatio(double ratio) async {
    final Map<dynamic, dynamic>? raw = await _channel
        .invokeMethod<Map<dynamic, dynamic>>('setZoomRatio', <String, dynamic>{
          'ratio': ratio,
        });
    return _toStringMap(raw);
  }

  Future<Uint8List> captureJpegBytes() async {
    final Uint8List? data = await _channel.invokeMethod<Uint8List>(
      'captureJpegBytes',
    );
    if (data == null || data.isEmpty) {
      throw StateError('Native capture returned empty bytes.');
    }
    return data;
  }

  Future<Uint8List> getPreviewJpegBytes() async {
    final Uint8List? data = await _channel.invokeMethod<Uint8List>(
      'getPreviewJpegBytes',
    );
    if (data == null || data.isEmpty) {
      throw StateError('Native preview returned empty bytes.');
    }
    return data;
  }

  Future<Map<String, dynamic>> applyCalibrationPreset() async {
    final Map<dynamic, dynamic>? raw = await _channel
        .invokeMethod<Map<dynamic, dynamic>>('applyCalibrationPreset');
    return _toStringMap(raw);
  }

  Future<void> autoFocusOnce() async {
    await _channel.invokeMethod<dynamic>('autoFocusOnce');
  }

  Future<Map<String, dynamic>> setFocusLocked(bool enabled) async {
    final Map<dynamic, dynamic>? raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
      'setFocusLocked',
      <String, dynamic>{'enabled': enabled},
    );
    return _toStringMap(raw);
  }

  Future<Map<String, dynamic>> setExposureLocked(bool enabled) async {
    final Map<dynamic, dynamic>? raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
      'setExposureLocked',
      <String, dynamic>{'enabled': enabled},
    );
    return _toStringMap(raw);
  }

  Future<Map<String, dynamic>> setWhiteBalanceLocked(bool enabled) async {
    final Map<dynamic, dynamic>? raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
      'setWhiteBalanceLocked',
      <String, dynamic>{'enabled': enabled},
    );
    return _toStringMap(raw);
  }

  Future<Map<String, dynamic>> getFocusStatus() async {
    final Map<dynamic, dynamic>? raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
      'getFocusStatus',
    );
    return _toStringMap(raw);
  }

  Future<Map<String, dynamic>> setCaptureQuality(int quality) async {
    final Map<dynamic, dynamic>? raw = await _channel
        .invokeMethod<Map<dynamic, dynamic>>('setCaptureQuality', <String, dynamic>{
          'quality': quality,
        });
    return _toStringMap(raw);
  }

  Map<String, dynamic> _toStringMap(Map<dynamic, dynamic>? source) {
    if (source == null) {
      return <String, dynamic>{};
    }
    return source.map(
      (dynamic key, dynamic value) =>
          MapEntry<String, dynamic>(key.toString(), value),
    );
  }
}
