from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Optional, Callable

from .camera import CameraManager


@dataclass
class CameraLockOutcome:
    ok: bool
    message: str
    status: Optional[dict[str, Any]] = None
    warnings: list[str] = field(default_factory=list)
    preset_applied: Optional[str] = None


class CameraLockManager:
    def __init__(self, camera: CameraManager) -> None:
        self.camera = camera

    def lock_for_calibration(
        self,
        *,
        cancel_token=None,
        message_cb: Optional[Callable[[str], None]] = None,
        settle_timeout_sec: float = 6.0,
    ) -> CameraLockOutcome:
        return self._lock_sequence(
            preset_name="calibration",
            session_label="calibration",
            cancel_token=cancel_token,
            message_cb=message_cb,
            settle_timeout_sec=settle_timeout_sec,
        )

    def lock_for_scan(
        self,
        *,
        cancel_token=None,
        message_cb: Optional[Callable[[str], None]] = None,
        settle_timeout_sec: float = 6.0,
    ) -> CameraLockOutcome:
        return self._lock_sequence(
            preset_name="scan",
            session_label="scan",
            cancel_token=cancel_token,
            message_cb=message_cb,
            settle_timeout_sec=settle_timeout_sec,
        )

    def _lock_sequence(
        self,
        *,
        preset_name: str,
        session_label: str,
        cancel_token=None,
        message_cb: Optional[Callable[[str], None]] = None,
        settle_timeout_sec: float = 6.0,
    ) -> CameraLockOutcome:
        warnings: list[str] = []
        if not self.camera.uses_http_api:
            return CameraLockOutcome(
                ok=False,
                message="HTTP camera API not active. Cannot lock camera parameters.",
                warnings=["Camera locking is supported only for HTTP camera."],
            )

        if message_cb:
            message_cb(f"Applying {session_label} preset...")
        preset_res = self.camera.remote_apply_preset(preset_name)
        if not preset_res.success:
            warnings.append(f"Preset apply failed: {preset_res.message}")

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            return CameraLockOutcome(False, "Camera lock cancelled.", warnings=warnings)

        if message_cb:
            message_cb("Triggering AF once...")
        af_res = self.camera.remote_focus_af_once()
        if not af_res.success:
            warnings.append(f"AF once failed: {af_res.message}")

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            return CameraLockOutcome(False, "Camera lock cancelled.", warnings=warnings)

        if message_cb:
            message_cb("Waiting for focus to settle...")
        self._wait_focus_settle(timeout=settle_timeout_sec, cancel_token=cancel_token)

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            return CameraLockOutcome(False, "Camera lock cancelled.", warnings=warnings)

        if message_cb:
            message_cb("Locking focus/WB/exposure...")
        focus_res = self.camera.remote_set_focus_lock(True)
        if not focus_res.success:
            warnings.append(f"Focus lock failed: {focus_res.message}")
        wb_res = self.camera.remote_set_white_balance_lock(True)
        if not wb_res.success:
            warnings.append(f"White balance lock failed: {wb_res.message}")
        exp_res = self.camera.remote_set_exposure_lock(True)
        if not exp_res.success:
            warnings.append(f"Exposure lock failed: {exp_res.message}")

        ok, status, status_msg = self.camera.get_remote_status()
        if not ok or status is None:
            warnings.append(f"Status fetch failed: {status_msg}")
            return CameraLockOutcome(False, "Camera lock sequence incomplete.", warnings=warnings)

        focus = status.get("focus") or {}
        exposure = status.get("exposure") or {}
        wb = status.get("whiteBalance") or {}

        if focus.get("supported") is False:
            warnings.append("Focus lock not supported by device.")
        elif focus.get("locked") is False:
            warnings.append("Focus did not report locked state.")

        if exposure.get("supported") is False:
            warnings.append("Exposure lock not supported by device.")
        elif exposure.get("locked") is False:
            warnings.append("Exposure did not report locked state.")

        if wb.get("supported") is False:
            warnings.append("White balance lock not supported by device.")
        elif wb.get("locked") is False:
            warnings.append("White balance did not report locked state.")

        status["lock_timestamp_ms"] = int(time.time() * 1000)
        return CameraLockOutcome(
            ok=True,
            message="Camera parameters locked.",
            status=status,
            warnings=warnings,
            preset_applied=preset_name,
        )

    def _wait_focus_settle(self, *, timeout: float, cancel_token=None) -> None:
        deadline = time.monotonic() + max(0.1, float(timeout))
        while time.monotonic() < deadline:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                return
            ok, status, _ = self.camera.get_remote_status()
            if ok and status:
                focus = status.get("focus") or {}
                state = str(focus.get("state") or "").lower()
                if focus.get("isSettled") is True or state in {"focused", "locked"}:
                    return
            time.sleep(0.2)
        time.sleep(0.4)
