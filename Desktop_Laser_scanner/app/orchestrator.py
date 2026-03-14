import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from .esp import EspController, EspResult


@dataclass
class AutomationConfig:
    mode: str
    microstep: int = 16
    motor_steps_per_rev: int = 200
    pulse_us: int = 700
    settle_ms: int = 200
    step_per_capture: int = 25
    direction: int = 1
    total_rotation_deg: float = 360.0
    target_valid_frames: int = 25
    max_correction_attempts: int = 5
    correction_step_small: int = 8
    correction_step_large: int = 20
    expected_cols: int = 7
    expected_rows: int = 5
    use_laser1: bool = True
    use_laser2: bool = False
    output_dir: str = ""

    def laser_mask(self) -> int:
        return (1 if self.use_laser1 else 0) | (2 if self.use_laser2 else 0)

    @property
    def total_positions(self) -> int:
        total_steps = max(
            1,
            int(round((self.total_rotation_deg / 360.0) * self.motor_steps_per_rev * self.microstep)),
        )
        return max(1, int(np.ceil(total_steps / max(1, self.step_per_capture))))


class ScanOrchestrator(QObject):
    log = Signal(str)
    progress = Signal(int, str)
    state = Signal(str)
    finished = Signal(bool, str)

    def __init__(self, esp: EspController) -> None:
        super().__init__()
        self.esp = esp
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.capture_frame_callback: Optional[Callable[[], tuple[bool, Optional[np.ndarray], str]]] = None
        self.save_scan_frame_callback: Optional[Callable[[np.ndarray], tuple[bool, str]]] = None
        self.save_laser_frame_callback: Optional[Callable[[np.ndarray, int], tuple[bool, str]]] = None
        self.prepare_calibration_callback: Optional[Callable[[], tuple[bool, str]]] = None
        self.calibration_analyze_callback: Optional[Callable[[np.ndarray], tuple[bool, bool, str]]] = None
        self.apply_camera_preset_callback: Optional[Callable[[], str]] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, config: AutomationConfig) -> bool:
        if self.running:
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, args=(config,), daemon=True)
        self._thread.start()
        return True

    def abort(self) -> None:
        self._stop_event.set()
        try:
            self.esp.abort()
        except Exception:
            pass

    def _run(self, config: AutomationConfig) -> None:
        self.state.emit(f"running:{config.mode}")
        try:
            ok, message = self._prepare_common(config)
            if not ok:
                self.finished.emit(False, message)
                self.state.emit("idle")
                return

            if config.mode == "auto_camera_calibration":
                ok, message = self._run_auto_camera_calibration(config)
            elif config.mode == "auto_laser_capture":
                ok, message = self._run_auto_laser_capture(config)
            elif config.mode == "auto_scan":
                ok, message = self._run_auto_scan(config)
            else:
                ok, message = False, f"Unknown mode: {config.mode}"
        except Exception as exc:  # noqa: BLE001
            ok, message = False, f"Orchestrator error: {exc}"
        finally:
            self._safe_shutdown()
            self.state.emit("idle")
            self.finished.emit(ok, message)

    def _prepare_common(self, config: AutomationConfig) -> tuple[bool, str]:
        if self.capture_frame_callback is None:
            return False, "Capture callback is not set."
        if not self.esp.is_connected:
            return False, "ESP is not connected."

        self._log("Preparing ESP controller...")
        for command in [
            self.esp.ping(),
            self.esp.set_microstep(config.microstep),
            self.esp.set_dir(config.direction),
            self.esp.enable_motor(True),
            self.esp.sleep_motor(False),
            self.esp.lasers(3, False),
            self.esp.led(True),
        ]:
            if not command.success:
                return False, command.message
        return True, "Prepared."

    def _run_auto_camera_calibration(self, config: AutomationConfig) -> tuple[bool, str]:
        if self.prepare_calibration_callback is None or self.calibration_analyze_callback is None:
            return False, "Calibration callbacks are not configured."

        ok, message = self.prepare_calibration_callback()
        if not ok:
            return False, message

        if self.apply_camera_preset_callback is not None:
            self._log(self.apply_camera_preset_callback())

        self.esp.lasers(3, False)

        valid_count = 0
        pose_index = 0
        while valid_count < config.target_valid_frames and not self._stopped():
            if pose_index > 0:
                if not self._step(config.step_per_capture, config.pulse_us, config.settle_ms, config.direction):
                    return False, "Motor step failed while moving to next pose."

            accepted = False
            for attempt in range(config.max_correction_attempts):
                ok_cap, frame, cap_msg = self.capture_frame_callback()
                if not ok_cap or frame is None:
                    self._log(f"Capture failed: {cap_msg}")
                    self._nudge_reacquire(config, attempt)
                    continue

                ok_an, is_valid, analyze_msg = self.calibration_analyze_callback(frame)
                if not ok_an:
                    self._log(f"Calibration analysis failed: {analyze_msg}")
                    continue

                if is_valid:
                    accepted = True
                    valid_count += 1
                    self._log(f"VALID frame {valid_count}/{config.target_valid_frames} at pose {pose_index}.")
                    self._emit_progress(valid_count, config.target_valid_frames, "Auto camera calibration")
                    break

                self._log(f"INVALID frame pose={pose_index} attempt={attempt + 1}: {analyze_msg}")
                centroid = self._estimate_centroid(frame, config.expected_cols, config.expected_rows)
                if centroid is None:
                    self._nudge_reacquire(config, attempt)
                    continue

                frame_width = max(1, frame.shape[1])
                offset = (centroid[0] - (frame_width * 0.5)) / float(frame_width)
                if abs(offset) < 0.04:
                    self._nudge_reacquire(config, attempt)
                    continue

                correction_dir = config.direction if offset < 0 else (0 if config.direction else 1)
                self._step(config.correction_step_small, config.pulse_us, config.settle_ms, correction_dir)

            if not accepted:
                self._log(f"Pose {pose_index}: max correction attempts reached, skipping.")
            pose_index += 1

        if self._stopped():
            return False, "Auto camera calibration aborted."
        return True, f"Auto camera calibration completed with {valid_count} valid frames."

    def _run_auto_laser_capture(self, config: AutomationConfig) -> tuple[bool, str]:
        if self.save_laser_frame_callback is None:
            return False, "Laser-frame save callback is not configured."

        total = config.total_positions
        mask = config.laser_mask()
        if mask == 0:
            mask = 1

        self._log("Starting auto laser capture sequence.")
        for idx in range(total):
            if self._stopped():
                return False, "Auto laser capture aborted."

            if idx > 0:
                if not self._step(config.step_per_capture, config.pulse_us, config.settle_ms, config.direction):
                    return False, "Motor step failed in auto laser capture."

            if not self.esp.lasers(mask, True).success:
                return False, "Failed to turn lasers on."

            ok_cap, frame, cap_msg = self.capture_frame_callback()
            if not ok_cap or frame is None:
                self.esp.lasers(mask, False)
                return False, f"Capture failed: {cap_msg}"

            ok_save, save_msg = self.save_laser_frame_callback(frame, idx)
            self.esp.lasers(mask, False)
            if not ok_save:
                return False, save_msg

            self._log(save_msg)
            self._emit_progress(idx + 1, total, "Auto laser capture")
        return True, "Auto laser capture complete."

    def _run_auto_scan(self, config: AutomationConfig) -> tuple[bool, str]:
        if self.save_scan_frame_callback is None:
            return False, "Scan-frame save callback is not configured."

        total = config.total_positions
        mask = config.laser_mask()
        if mask == 0:
            mask = 1

        self._log("Starting auto scan capture sequence.")
        for idx in range(total):
            if self._stopped():
                return False, "Auto scan aborted."

            if not self.esp.lasers(mask, True).success:
                return False, "Failed to turn lasers on."

            ok_cap, frame, cap_msg = self.capture_frame_callback()
            if not ok_cap or frame is None:
                self.esp.lasers(mask, False)
                return False, f"Capture failed: {cap_msg}"

            ok_save, save_msg = self.save_scan_frame_callback(frame)
            self.esp.lasers(mask, False)
            if not ok_save:
                return False, save_msg

            self._log(save_msg)
            self._emit_progress(idx + 1, total, "Auto scan")

            if idx < total - 1:
                if not self._step(config.step_per_capture, config.pulse_us, config.settle_ms, config.direction):
                    return False, "Motor step failed in auto scan."
        return True, "Auto scan capture complete."

    def _step(self, steps: int, pulse_us: int, settle_ms: int, direction: int) -> bool:
        if self._stopped():
            return False
        if not self.esp.set_dir(direction).success:
            return False
        result = self.esp.step(steps, pulse_us, settle_ms, timeout=max(2.0, (steps * pulse_us * 2.5e-6) + (settle_ms / 1000.0) + 3.0))
        if not result.success:
            self._log(f"STEP failed: {result.message}")
            return False
        return True

    def _nudge_reacquire(self, config: AutomationConfig, attempt: int) -> None:
        direction = config.direction if attempt % 2 == 0 else (0 if config.direction else 1)
        self._step(config.correction_step_large, config.pulse_us, config.settle_ms, direction)

    @staticmethod
    def _estimate_centroid(frame: np.ndarray, expected_cols: int, expected_rows: int) -> Optional[tuple[float, float]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # Prefer exact expected pattern. If not found, try nearby patterns to infer drift.
        patterns = [
            (expected_cols, expected_rows),
            (max(3, expected_cols - 1), expected_rows),
            (expected_cols, max(3, expected_rows - 1)),
            (max(3, expected_cols - 1), max(3, expected_rows - 1)),
            (expected_cols + 1, expected_rows),
            (expected_cols, expected_rows + 1),
        ]
        for pattern in patterns:
            if hasattr(cv2, "findChessboardCornersSB"):
                found, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
            else:
                found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not found or corners is None:
                continue
            pts = corners.reshape(-1, 2)
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            return cx, cy
        return None

    def _emit_progress(self, current: int, total: int, label: str) -> None:
        pct = int(round((max(0, current) / max(1, total)) * 100.0))
        self.progress.emit(max(0, min(100, pct)), f"{label}: {current}/{total}")

    def _safe_shutdown(self) -> None:
        try:
            self.esp.lasers(3, False)
            self.esp.led(False)
            self.esp.enable_motor(False)
            self.esp.buzz(80)
        except Exception:
            pass

    def _log(self, message: str) -> None:
        self.log.emit(message)

    def _stopped(self) -> bool:
        return self._stop_event.is_set()

    def export_config_json(self, config: AutomationConfig, output_file: Path) -> None:
        payload = {
            "mode": config.mode,
            "microstep": config.microstep,
            "motor_steps_per_rev": config.motor_steps_per_rev,
            "pulse_us": config.pulse_us,
            "settle_ms": config.settle_ms,
            "step_per_capture": config.step_per_capture,
            "direction": config.direction,
            "total_rotation_deg": config.total_rotation_deg,
            "target_valid_frames": config.target_valid_frames,
            "max_correction_attempts": config.max_correction_attempts,
            "correction_step_small": config.correction_step_small,
            "correction_step_large": config.correction_step_large,
            "expected_cols": config.expected_cols,
            "expected_rows": config.expected_rows,
            "use_laser1": config.use_laser1,
            "use_laser2": config.use_laser2,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
