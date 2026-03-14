import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:shelf/shelf.dart';
import 'package:shelf/shelf_io.dart' as shelf_io;

import 'camera_controller_service.dart';

class HttpServerService extends ChangeNotifier {
  HttpServerService({
    required this.statusBuilder,
    required this.captureHandler,
    required this.previewHandler,
    required this.controlHandler,
  });

  final Map<String, dynamic> Function() statusBuilder;
  final Future<CaptureResult> Function() captureHandler;
  final Future<PreviewFrameResult> Function() previewHandler;
  final Future<Map<String, dynamic>> Function(
    String command,
    Map<String, dynamic> payload,
  )
  controlHandler;

  HttpServer? _server;
  int _port = 8088;
  bool _captureInFlight = false;
  String? _lastError;

  bool get isRunning => _server != null;
  int get port => _port;
  String? get lastError => _lastError;

  Future<void> start({required int port}) async {
    if (isRunning && port == _port) {
      return;
    }

    await stop();
    _lastError = null;

    final Handler handler = const Pipeline().addHandler(_handleRequest);
    try {
      _server = await shelf_io.serve(handler, InternetAddress.anyIPv4, port);
      _port = port;
      notifyListeners();
    } catch (error) {
      _lastError = 'Failed to start HTTP server: $error';
      _server = null;
      notifyListeners();
      rethrow;
    }
  }

  Future<void> stop() async {
    if (_server != null) {
      await _server!.close(force: true);
    }
    _server = null;
    notifyListeners();
  }

  Future<Response> _handleRequest(Request request) async {
    if (request.method == 'GET' && request.url.path == 'status') {
      final String body = jsonEncode(statusBuilder());
      return Response.ok(
        body,
        headers: <String, String>{
          HttpHeaders.contentTypeHeader: 'application/json',
          HttpHeaders.cacheControlHeader: 'no-store',
        },
      );
    }

    if (request.method == 'GET' && request.url.path == 'preview') {
      try {
        final PreviewFrameResult result = await previewHandler();
        return Response.ok(
          result.jpegBytes,
          headers: <String, String>{
            HttpHeaders.contentTypeHeader: 'image/jpeg',
            HttpHeaders.cacheControlHeader: 'no-store',
            'X-Timestamp-Ms': result.timestampMs.toString(),
            'X-Resolution': '${result.width}x${result.height}',
          },
        );
      } on CaptureBusyException catch (error) {
        return _jsonError(
          statusCode: HttpStatus.conflict,
          message: error.message,
        );
      } catch (error) {
        return _jsonError(
          statusCode: HttpStatus.serviceUnavailable,
          message: 'Preview failed: $error',
        );
      }
    }

    if (request.method == 'POST' && request.url.path == 'capture') {
      if (_captureInFlight) {
        return _jsonError(
          statusCode: HttpStatus.conflict,
          message: 'Capture already in progress.',
        );
      }

      _captureInFlight = true;
      try {
        final CaptureResult result = await captureHandler();
        return Response.ok(
          result.jpegBytes,
          headers: <String, String>{
            HttpHeaders.contentTypeHeader: 'image/jpeg',
            HttpHeaders.cacheControlHeader: 'no-store',
            'X-Capture-Id': result.captureId.toString(),
            'X-Timestamp-Ms': result.timestampMs.toString(),
            'X-Resolution': '${result.width}x${result.height}',
          },
        );
      } on CaptureBusyException catch (error) {
        return _jsonError(
          statusCode: HttpStatus.conflict,
          message: error.message,
        );
      } catch (error) {
        return _jsonError(
          statusCode: HttpStatus.serviceUnavailable,
          message: 'Capture failed: $error',
        );
      } finally {
        _captureInFlight = false;
      }
    }

    if (request.method == 'POST' && request.url.path.startsWith('control/')) {
      final String command = request.url.path.substring('control/'.length);
      final Map<String, dynamic> payload = await _readJsonPayload(request);
      try {
        final Map<String, dynamic> result = await controlHandler(
          command,
          payload,
        );
        return Response.ok(
          jsonEncode(result),
          headers: <String, String>{
            HttpHeaders.contentTypeHeader: 'application/json',
            HttpHeaders.cacheControlHeader: 'no-store',
          },
        );
      } catch (error) {
        return _jsonError(statusCode: HttpStatus.badRequest, message: '$error');
      }
    }

    return _jsonError(
      statusCode: HttpStatus.notFound,
      message: 'Endpoint not found.',
    );
  }

  Future<Map<String, dynamic>> _readJsonPayload(Request request) async {
    final String body = await request.readAsString();
    if (body.trim().isEmpty) {
      return <String, dynamic>{};
    }
    final dynamic decoded = jsonDecode(body);
    if (decoded is Map<String, dynamic>) {
      return decoded;
    }
    throw const FormatException('JSON payload must be an object.');
  }

  Response _jsonError({required int statusCode, required String message}) {
    return Response(
      statusCode,
      body: jsonEncode(<String, dynamic>{'error': message}),
      headers: <String, String>{
        HttpHeaders.contentTypeHeader: 'application/json',
      },
    );
  }
}
