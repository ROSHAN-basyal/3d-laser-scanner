# Flutter Camera Module (Android, Native CameraX Zoom)

Deterministic phone camera module for the DIY laser-line scanner workflow.
This app serves live status/preview/capture over HTTP so the desktop app can orchestrate sessions.

## Why Native CameraX Bridge
The Flutter `camera` plugin path was not reliably giving sub-1.0 zoom (0.6x) on some devices, which clipped checkerboards and broke calibration.

To improve this, Android now uses a native CameraX controller through MethodChannel:
- Preview: native `PreviewView`
- Capture: native `ImageCapture` JPEG bytes
- Zoom: native `setZoomRatio()` with min/max/current reporting

If device logical camera does not support zoom-out below `1.0`, the app returns a clear fallback note.

## Features (MVP)
- Live camera preview (Android native preview surface)
- HTTP server (default `8088`)
- Deterministic remote `POST /capture` returning JPEG bytes
- Remote controls: focus/exposure/WB hooks, zoom control, calibration preset
- Zoom diagnostics and quick presets `[0.6x] [1.0x] [2.0x]`
- Save Locally (optional debug mode)
- Keep Screen Awake toggle

## HTTP API
Default port: `8088`

### `GET /status`
```bash
curl http://PHONE_IP:8088/status
```

Includes:
- readiness and camera/server flags
- focus/exposure/whiteBalance blocks
- resolution
- zoom block (`supported`, `min`, `max`, `current`, `preferredForCalibration`, `activeCamera...`)
- capture counters
- permission/error fields (`permissionGranted`, optional `error`)

### `GET /preview`
```bash
curl http://PHONE_IP:8088/preview --output preview.jpg
```
Returns latest preview JPEG snapshot for PC preview.

### `POST /capture`
```bash
curl -X POST http://PHONE_IP:8088/capture --output test.jpg
```
Returns JPEG bytes with headers:
- `X-Capture-Id`
- `X-Timestamp-Ms`
- `X-Resolution`

### `POST /control/zoom`
```bash
curl -X POST http://PHONE_IP:8088/control/zoom \
  -H "Content-Type: application/json" \
  -d "{\"zoom\":0.6}"
```

### `POST /control/camera`
```bash
curl -X POST http://PHONE_IP:8088/control/camera \
  -H "Content-Type: application/json" \
  -d "{\"cameraId\":\"logical_back\"}"
```

### Other control endpoints
```bash
curl -X POST http://PHONE_IP:8088/control/focus -H "Content-Type: application/json" -d "{\"action\":\"af_once\"}"
curl -X POST http://PHONE_IP:8088/control/exposure -H "Content-Type: application/json" -d "{\"lock\":true}"
curl -X POST http://PHONE_IP:8088/control/white-balance -H "Content-Type: application/json" -d "{\"lock\":true}"
curl -X POST http://PHONE_IP:8088/control/preset -H "Content-Type: application/json" -d "{}"
```

## Run
From `flutter_cam`:
```bash
../flutterw pub get
../flutterw run
```

Flutter/Linux host notes:
- Flutter does not use Python virtual environments.
- The repository root includes `../flutterw`, which bootstraps a local Flutter SDK in `../.tooling/flutter`.
- For Android builds on Linux, you still need an Android SDK plus a JDK on the host.
- For Linux desktop Flutter builds, install `clang++`, `cmake`, and `ninja` on the host.
- `android/local.properties` is machine-local and should be regenerated on each host instead of being shared across Windows/Linux systems.

Build debug APK:
```bash
../flutterw build apk --debug
```

## Wired Reliability Modes
### Option A (recommended): USB tethering
1. Connect phone to PC via USB
2. Enable USB tethering on phone
3. Use phone IP shown in app with `:8088`

### Option B (advanced): ADB reverse
```bash
adb reverse tcp:8088 tcp:8088
```
Then from PC:
```bash
curl http://127.0.0.1:8088/status
curl -X POST http://127.0.0.1:8088/capture --output test.jpg
```

## Notes / Limitations
- Device support varies for focus/exposure/white-balance lock.
- Some phones do not expose `<1.0` zoom on logical back camera.
- If `0.6x` cannot be achieved, app reports fallback:
  - move camera farther back, or
  - use a smaller checkerboard print.

## Permissions
Android manifest includes:
- `INTERNET`
- `CAMERA`
- `WAKE_LOCK`

Runtime camera permission is requested before starting the native camera.
