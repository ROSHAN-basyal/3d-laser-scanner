class FocusStatus {
  const FocusStatus({
    required this.mode,
    required this.locked,
    this.lockedConfirmed,
    required this.supported,
    this.state,
    this.isSettled,
    this.focusDistance,
    this.lockedRequested,
  });

  final String mode;
  final bool locked;
  final bool? lockedConfirmed;
  final bool supported;
  final String? state;
  final bool? isSettled;
  final double? focusDistance;
  final bool? lockedRequested;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'mode': mode,
      'locked': locked,
      if (lockedConfirmed != null) 'lockedConfirmed': lockedConfirmed,
      'supported': supported,
      if (state != null) 'state': state,
      if (isSettled != null) 'isSettled': isSettled,
      if (focusDistance != null) 'focusDistance': focusDistance,
      if (lockedRequested != null) 'lockedRequested': lockedRequested,
    };
  }
}

class ExposureStatus {
  const ExposureStatus({
    required this.mode,
    required this.locked,
    required this.offset,
    required this.minOffset,
    required this.maxOffset,
    required this.supported,
  });

  final String mode;
  final bool locked;
  final double offset;
  final double minOffset;
  final double maxOffset;
  final bool supported;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'mode': mode,
      'locked': locked,
      'offset': offset,
      'minOffset': minOffset,
      'maxOffset': maxOffset,
      'supported': supported,
    };
  }
}

class WhiteBalanceStatus {
  const WhiteBalanceStatus({
    required this.locked,
    required this.supported,
    this.mode,
  });

  final bool locked;
  final bool supported;
  final String? mode;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'locked': locked,
      'supported': supported,
      if (mode != null) 'mode': mode,
    };
  }
}

class ResolutionStatus {
  const ResolutionStatus({required this.width, required this.height});

  final int width;
  final int height;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{'width': width, 'height': height};
  }
}

class CaptureSettingsStatus {
  const CaptureSettingsStatus({
    required this.format,
    required this.quality,
  });

  final String format;
  final int quality;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'format': format,
      'quality': quality,
    };
  }
}

class CameraPresetStatus {
  const CameraPresetStatus({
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

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'zoom': zoom,
      'focusLocked': focusLocked,
      'exposureLocked': exposureLocked,
      'exposureOffset': exposureOffset,
      'whiteBalanceLocked': whiteBalanceLocked,
      'captureQuality': captureQuality,
      'timestampMs': timestampMs,
    };
  }
}

class CameraOptionStatus {
  const CameraOptionStatus({
    required this.id,
    required this.label,
    required this.lensDirection,
    required this.isBack,
    required this.isUltraWideCandidate,
  });

  final String id;
  final String label;
  final String lensDirection;
  final bool isBack;
  final bool isUltraWideCandidate;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'id': id,
      'label': label,
      'lensDirection': lensDirection,
      'isBack': isBack,
      'isUltraWideCandidate': isUltraWideCandidate,
    };
  }
}

class ZoomStatus {
  const ZoomStatus({
    required this.supported,
    required this.min,
    required this.max,
    required this.current,
    required this.preferredForCalibration,
    required this.canSelectUltraWide,
    required this.activeCameraLabel,
    required this.activeCameraId,
  });

  final bool supported;
  final double min;
  final double max;
  final double current;
  final double preferredForCalibration;
  final bool canSelectUltraWide;
  final String activeCameraLabel;
  final String activeCameraId;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'supported': supported,
      'min': min,
      'max': max,
      'current': current,
      'preferredForCalibration': preferredForCalibration,
      'canSelectUltraWide': canSelectUltraWide,
      'activeCameraLabel': activeCameraLabel,
      'activeCameraId': activeCameraId,
    };
  }
}

class ScannerStatus {
  const ScannerStatus({
    required this.ready,
    required this.serverPort,
    required this.cameraInitialized,
    required this.previewActive,
    required this.focus,
    required this.exposure,
    required this.whiteBalance,
    required this.resolution,
    required this.captureSettings,
    required this.zoom,
    required this.cameras,
    this.storedPreset,
    required this.lastCaptureId,
    required this.lastCaptureTimestampMs,
    this.permissionGranted = true,
    this.error,
  });

  final bool ready;
  final int serverPort;
  final bool cameraInitialized;
  final bool previewActive;
  final FocusStatus focus;
  final ExposureStatus exposure;
  final WhiteBalanceStatus whiteBalance;
  final ResolutionStatus resolution;
  final CaptureSettingsStatus captureSettings;
  final ZoomStatus zoom;
  final List<CameraOptionStatus> cameras;
  final CameraPresetStatus? storedPreset;
  final int lastCaptureId;
  final int lastCaptureTimestampMs;
  final bool permissionGranted;
  final String? error;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'ready': ready,
      'serverPort': serverPort,
      'cameraInitialized': cameraInitialized,
      'previewActive': previewActive,
      'focus': focus.toJson(),
      'exposure': exposure.toJson(),
      'whiteBalance': whiteBalance.toJson(),
      'resolution': resolution.toJson(),
      'capture': captureSettings.toJson(),
      'zoom': zoom.toJson(),
      'cameras': cameras.map((CameraOptionStatus c) => c.toJson()).toList(),
      if (storedPreset != null) 'storedPreset': storedPreset!.toJson(),
      'lastCaptureId': lastCaptureId,
      'lastCaptureTimestampMs': lastCaptureTimestampMs,
      'permissionGranted': permissionGranted,
      if (error != null) 'error': error,
    };
  }
}
