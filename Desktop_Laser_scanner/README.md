# Desktop_Laser_scanner

Desktop app for DIY laser-line 3D scanner **Step 1**:
- camera preview
- manual frame capture
- dataset/session pipeline
- internal camera calibration (intrinsics + distortion)
- ESP32 manual test-bench controls (serial)

> v1 intentionally excludes triangulation/point-cloud/mesh reconstruction.

## Tech Stack
- Python 3.10+
- PySide6 (Qt UI)
- OpenCV (camera + calibration)

## Project Structure
```text
Desktop_Laser_scanner/
  app/
  checkerboard_generator/
    generate_checkerboard.py
  assets/
    calibration/
  firmware/
    ESP32_ScannerController/
  Linux/
    README.md
    setup_linux.sh
  Windows/
    README.md
    setup_windows.ps1
  requirements.txt
  README.md
```

Shared folders:
- `app/`, `firmware/`, `checkerboard_generator/`, `requirements.txt` are cross-platform.
- `Linux/` contains Linux-specific bootstrap helpers.
- `Windows/` contains Windows-specific bootstrap helpers.

## Setup

### Linux
```bash
cd Desktop_Laser_scanner
./Linux/setup_linux.sh
```

### Windows PowerShell
```powershell
cd Desktop_Laser_scanner
.\Windows\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

Manual install on either OS:
```bash
cd Desktop_Laser_scanner
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.main
```

Linux host notes:
- Flutter does not use Python virtual environments. Only the desktop app uses `.venv`.
- Ensure your user can access camera and serial devices. Typical groups are `video` and `dialout`.
- On Linux, OpenCV webcam access prefers V4L2 automatically.

## Camera Sources
- **Local Webcam**: OpenCV `VideoCapture(0)`
- **IP Camera URL**: supports stream URL or Flutter camera module base URL.

Flutter camera module mode (HTTP API):
- Connect using base URL, e.g. `http://<phone-ip>:8088`
- Desktop app auto-detects `/status`, uses `/preview` for preview, `/capture` for deterministic capture.

## Session Pipeline
`Start Session` creates:
```text
<project_root>/LaserScannerDatasets/scan_sessions/<session_name_timestamp>/
  images/
  session.json
```

Notes:
- `session_name` comes from UI and is sanitized.
- Spaces are replaced with `_` (same rule for calibration session/output names).

Captured files:
- `frame_000000.png`, `frame_000001.png`, ... (auto-increment ON)
- `frame_manual.png` / `frame_manual.jpg` (auto-increment OFF)

## Latest UI Rework (Current Flow)

Tabs are now:
- `Camera`
- `Calibration`
- `ESP settings`
- `3D Scan`

Key changes:
- Auto-calibration automation trigger was removed from UI to avoid freeze-prone flow.
- `ESP settings` is now a manual test bench (motor, laser, buzzer, LED, serial).
- `Session Capture` was reworked into `3D Scan`.
- Scan can start only after loading a **FULL calibration output** (camera + laser).
- 3D Scan startup runs pre-flight test:
  1. laser test
  2. buzzer test
  3. 1 rev clockwise
  4. 1 second pause
  5. 1 rev anticlockwise
- After pre-flight confirmation + place-object prompt, scanning runs:
  - rotate -> laser on -> capture -> repeat

## Calibration (New Strategy)

### Why changed
The original 0.6x ultra-wide requirement was dropped for CMF Phone 2 Pro (Android 16) because forcing 0.6x is not reliable via current app API/driver path.

### Board to use now
- **Printed board**: `8 x 6` squares
- **OpenCV pattern size**: **inner corners = `(7, 5)`** (cols, rows)
- **Square size**: configurable in UI (default `28.0 mm`)

### Calibration tab workflow
1. Open **Calibration** tab.
2. Set board settings:
   - Pattern type: Chessboard
   - Inner corners: `7 x 5`
   - Square size (mm): e.g. `28.0`
3. Click **Start Calibration Session**.
   - If dataset session is missing, app auto-creates one.
   - In remote HTTP mode, app applies calibration lock preset (AF once + focus/exposure/WB lock best-effort + stable exposure offset).
4. Capture camera board frames until required count is reached.
5. Start laser capture stage and capture required laser frames (selected lasers stay ON during this stage).
6. Click **Run Calibration** (full output is solved in one flow).
7. Click **Validate / Report**.
8. Click **Save Full Calibration Output**.

Detection runs in background worker threads so UI remains responsive.

### Required capture quality
- Full expected inner-corner grid must be visible.
- Clipped/partial boards are invalid and logged as invalid.
- Take 25-35 frames; vary tilt, distance, and board position.
- Cover edges/corners of the frame; avoid blur.
- Keep laser **OFF** during camera calibration.

### Saved outputs
Under calibration session:
```text
<project_root>/LaserScannerDatasets/calibration_sessions/<calibration_session_name_timestamp>/
  camera/
    images/
    annotated/
    detect_log.csv
  laser/
    images/
  outputs/
    <calibration_output_name>.json
    <calibration_output_name>.npz
```
After **Save Full Calibration Output**, captured calibration images are cleaned up automatically.
Calibration matching uses camera source identity + resolution + orientation settings.

### Scan start checks
In **3D Scan** tab:
- Scanning is gated by a loaded **FULL calibration output** (camera + laser).
- App checks camera hash compatibility before scan start.
- Scan startup includes a pre-flight hardware sequence before final proceed prompt.
- `session.json` stores scan calibration flags and loaded calibration path.

## Remote Camera Controls (PC -> Flutter)
When connected in Flutter HTTP mode, desktop app can call:
- AF once / focus lock
- exposure lock / exposure offset
- white balance lock (if supported)
- laser scan preset
- zoom and camera selection endpoints
- calibration preset helper

## Keyboard Shortcut
- `Space`: Capture Frame (camera connected + session active)

## ESP32 Settings / Test Bench

The app supports serial control of ESP32 from the **ESP settings** tab for manual validation and hardware checks.

### Firmware (manual upload)
- Arduino sketch:
  - `firmware/ESP32_ScannerController/ESP32_ScannerController.ino`
- Upload this sketch to ESP32 from Arduino IDE first.
- Serial settings: `115200 baud`.

### ESP tab workflow
1. Open **ESP settings** tab.
2. Refresh/select COM port and click **Connect ESP**.
3. Test hardware manually:
   - microstep/direction/pulse/settle
   - STEP N
   - 1 rev CW / 1 rev CCW
   - motor enable/disable, sleep on/off, reset driver
   - laser1/laser2 on-off + blink test
   - buzzer + LED test

### Protocol summary (PC -> ESP)
- `PING`, `HELLO`, `STATUS`
- `SET_MICROSTEP <1|2|4|8|16>`
- `SET_DIR <0|1>`
- `STEP <n_steps> <pulse_us> <settle_ms>`
- `LASER <id> <0|1>`, `LASERS <mask> <0|1>`
- `BUZZ <ms>`, `LED <0|1>`
- `ENABLE_MOTOR <0|1>`, `SLEEP_MOTOR <0|1>`, `RESET_DRIVER`
- `ABORT`

### Safety behavior
- Lasers default OFF on boot.
- On ABORT or error path, app requests lasers OFF and motor disable.
- During camera intrinsics calibration, lasers are kept OFF.

## Checkerboard Generator
Generate board image from the included utility:
```bash
python checkerboard_generator/generate_checkerboard.py --inner-cols 7 --inner-rows 5 --square-mm 28
```

Default output:
- `assets/calibration/checkerboard_7x5_inner_28mm.png`
- matching `.json` metadata file

Print at **100% scale** (disable fit-to-page).
