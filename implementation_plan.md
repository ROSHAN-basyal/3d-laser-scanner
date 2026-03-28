# UI Overhaul & Code Debloat Plan

Complete visual redesign of the **Mobile (Flutter)** and **Desktop (PySide6)** apps. Remove bloated UI panels, clean up dead code, and apply modern dark themes with premium aesthetics.

## Mobile App — Bloat Identified

| Panel | Lines | Problem | Action |
|-------|-------|---------|--------|
| Zoom Diagnostics | 669–700 | Debug-only info (permission granted, min/max raw values) | **Remove entirely** |
| Exposure Panel | 1065–1113 | Permanently disabled: `const bool exposureSupported = false` | **Remove entirely** |
| Wired Help | 1145–1170 | Niche ADB instructions rarely needed | **Remove entirely** |
| Status Card | 702–742 | 13 Text lines including raw endpoint listing | **Condense to 4 key fields** |
| Server Controls | 744–796 | Redundant Start/Stop + Apply button for same action | **Merge Start/Port into one row** |
| Camera Controls | 798–1029 | 225+ lines with duplicate zoom info, verbose hints | **Simplify**, remove redundant text hints |
| Focus Panel | 1031–1063 | ListTile with long explanation text | **Compact to single row** |
| Reliability | 1116–1143 | Two switches that could be in settings | **Move to collapsible** |

**Estimated removal: ~400 lines of UI code**

## Desktop App — Bloat Identified

| Element | Location | Problem | Action |
|---------|----------|---------|--------|
| `calibration_delete_images_checkbox` | L516-518 | Hidden (`setVisible(False)`) — dead UI | **Remove widget + pref code** |
| Verbose hint labels | L525, 796 | Long instruction text cluttering forms | **Remove or shorten** |
| ESP test bench | L675–769 | 13 buttons (sleep on/off, enable/disable, reset, blink, buzz, LED, full test) — only ~3 are useful for normal operation | **Collapse advanced controls into expandable section** |
| Duplicate zoom display | Status group + Remote controls | Zoom info appears in both Stats and Remote groups | **Remove from one** |
| `Shortcut: Space` label | L433 | Obvious shortcut hint | **Remove** |

---

## Proposed Changes

### Mobile App — Theme

#### [MODIFY] [main.dart](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/main.dart)

Replace the basic `ThemeData` with a premium dark Material 3 theme using a cyan/teal color scheme, rounded corners, custom card elevation, and modern typography.

---

### Mobile App — Camera Screen

#### [MODIFY] [camera_screen.dart](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart)

**Remove entirely:**
- [_buildDiagnosticsPanel()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#669-701) (Zoom Diagnostics)
- [_buildExposurePanel()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#1065-1115) (always disabled)
- [_buildWiredHelpPanel()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#1145-1171) (niche help text)

**Condense:**
- [_buildStatusCard()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#702-743) → compact 4-field row (URL, Camera, Resolution, Server status)
- [_buildServerControls()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#744-797) → single row: port field + start/stop toggle
- [_buildCameraControls()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#798-1030) → remove verbose hints, keep functional controls only
- [_buildFocusPanel()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#1031-1064) → single button row, remove long explanation ListTile
- [_buildReliabilityPanel()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#1116-1144) → collapse into settings icon or bottom of page

**Modernize:**
- Replace [_buildReadyBanner()](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Mobile_camera/lib/screens/camera_screen.dart#613-633) with a glassmorphism-style status chip
- Use consistent card styling with subtle gradients
- Add section dividers instead of many separate cards
- Reduce excessive `const SizedBox(height: 10)` spacing

---

### Desktop App — Dark Theme

#### [MODIFY] [ui.py](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Desktop_Laser_scanner/app/ui.py)

Apply a comprehensive dark theme QSS stylesheet in [__init__](file:///home/rsnb/Desktop/Minor_project/ciclops/Code_base/Desktop_Laser_scanner/app/full_calibration.py#62-70) covering:
- Dark background (`#1a1b26`) with lighter surface cards (`#24283b`)
- Teal accent color (`#7dcfff`) for active states and buttons
- Rounded `QGroupBox`, `QPushButton`, `QTabWidget` styling
- Consistent 8px border-radius, subtle borders
- Modern font (system default sans-serif, slightly increased sizes)
- Styled scrollbars, spinboxes, comboboxes in dark palette

**Remove dead UI:**
- `calibration_delete_images_checkbox` (hidden, never shown)
- `Shortcut: Space` label
- Verbose calibration hint labels

**Compact ESP tab:**
- Group motor enable/disable/sleep/reset into a collapsible "Advanced Motor Controls" `QGroupBox` that starts collapsed

---

## User Review Required

> [!IMPORTANT]
> The ESP test bench has many controls (motor enable/disable/sleep/reset, blink test with L1/L2 checkboxes, buzzer test, LED toggle, full test). I plan to **keep all of them** but move the less-used ones (sleep on/off, reset driver, blink test options, buzzer test) into a collapsible "Advanced" section. The commonly-used controls (step N, 1 rev CW/CCW, laser toggles) stay visible. Let me know if you'd prefer a different split.

> [!WARNING]
> The Exposure panel in the mobile app is permanently disabled (`const bool exposureSupported = false`). Removing it entirely — if you plan to enable exposure control in the future, let me know and I'll keep it but hide it behind a toggle instead.

## Verification Plan

### Automated
1. `cd Desktop_Laser_scanner && source .venv/bin/activate && python -c "from app.ui import LaserScannerWindow; print('OK')"`
2. `cd Mobile_camera && flutter analyze --no-fatal-infos`

### Manual
- Launch desktop app and verify dark theme renders correctly on Linux 
- Build mobile app on Android device and verify new layout
