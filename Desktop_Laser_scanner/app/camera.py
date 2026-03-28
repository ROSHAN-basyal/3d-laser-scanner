import json
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple
from urllib import error, parse, request

import cv2
import numpy as np


@dataclass
class CameraConnectionResult:
    success: bool
    message: str


@dataclass
class CameraControlResult:
    success: bool
    message: str
    data: Optional[dict[str, Any]] = None


@dataclass
class RemoteCaptureResult:
    success: bool
    message: str
    frame: Optional[np.ndarray] = None


class CameraManager:
    def __init__(self) -> None:
        self._capture: Optional[cv2.VideoCapture] = None
        self._http_base_url: Optional[str] = None
        self._http_timeout_sec = 5.0
        self._http_capture_timeout_sec = 15.0
        self._last_status: dict[str, Any] | None = None

        self.source_type: str = ""
        self.source_value: str = ""

    @property
    def is_connected(self) -> bool:
        if self._capture is not None and self._capture.isOpened():
            return True
        return self._http_base_url is not None

    @property
    def uses_http_api(self) -> bool:
        return self._http_base_url is not None

    def connect(self, source_type: str, source_value: str = "") -> CameraConnectionResult:
        self.disconnect()

        if source_type == "Local Webcam":
            return self._connect_local_webcam()

        if source_type != "IP Camera URL":
            return CameraConnectionResult(False, f"Unknown source type: {source_type}")

        value = source_value.strip()
        if not value:
            return CameraConnectionResult(False, "IP camera URL is empty.")

        stream_result = self._connect_opencv_stream(value)
        if stream_result.success:
            self.source_type = source_type
            self.source_value = value
            return stream_result

        api_result = self._connect_http_camera_api(value)
        if api_result.success:
            self.source_type = source_type
            self.source_value = self._http_base_url or value
            return api_result

        return CameraConnectionResult(
            False,
            (
                "Could not open camera source. "
                "For Flutter camera module use base URL (for example http://<phone-ip>:8088)."
            ),
        )

    def disconnect(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._http_base_url = None
        self._last_status = None

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._capture is not None and self._capture.isOpened():
            ok, frame = self._capture.read()
            if not ok or frame is None:
                return False, None
            return True, frame

        if self._http_base_url is None:
            return False, None

        try:
            payload = self._http_get_bytes(f"{self._http_base_url}/preview")
        except Exception:
            return False, None
        return self._decode_jpeg(payload)

    def capture_remote_frame(self) -> RemoteCaptureResult:
        if self._http_base_url is None:
            return RemoteCaptureResult(False, "HTTP camera API is not connected.", None)

        started = time.monotonic()
        try:
            payload, headers = self._http_post_bytes(
                f"{self._http_base_url}/capture",
                timeout=self._http_capture_timeout_sec,
            )
        except error.HTTPError as exc:
            message = self._extract_http_error_message(exc)
            return RemoteCaptureResult(False, f"Remote capture failed: {message}", None)
        except Exception as exc:  # noqa: BLE001
            return RemoteCaptureResult(False, f"Remote capture failed: {exc}", None)

        ok, frame = self._decode_jpeg(payload)
        if not ok or frame is None:
            return RemoteCaptureResult(False, "Remote capture returned invalid JPEG payload.", None)

        capture_id = headers.get("X-Capture-Id", "?")
        remote_ts = headers.get("X-Timestamp-Ms", "?")
        resolution = headers.get("X-Resolution", "?")
        elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
        return RemoteCaptureResult(
            True,
            f"Remote capture #{capture_id} complete in {elapsed_ms} ms (remote_ts={remote_ts}, resolution={resolution}).",
            frame,
        )

    def get_resolution(self) -> Tuple[int, int]:
        if self._capture is not None and self._capture.isOpened():
            width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return width, height

        ok, status, _ = self.get_remote_status()
        if not ok or status is None:
            return 0, 0
        resolution = status.get("resolution") or {}
        width = int(resolution.get("width") or 0)
        height = int(resolution.get("height") or 0)
        return width, height

    def get_remote_status(self) -> Tuple[bool, Optional[dict[str, Any]], str]:
        if self._http_base_url is None:
            return False, None, "Remote status unavailable: HTTP mode not active."
        try:
            status = self._http_get_json(f"{self._http_base_url}/status")
            self._last_status = status
            return True, status, "Status fetched."
        except Exception as exc:  # noqa: BLE001
            return False, self._last_status, f"Status fetch failed: {exc}"

    def remote_focus_af_once(self) -> CameraControlResult:
        return self._post_control_with_fallback(
            primary="af_once",
            payload={},
            fallback="focus",
            fallback_payload={"action": "af_once"},
        )

    def remote_capture_optics_profile(self) -> CameraControlResult:
        return self._post_control("capture-optics-profile", {})

    def remote_apply_optics_profile(self, profile: dict[str, Any]) -> CameraControlResult:
        return self._post_control("apply-optics-profile", dict(profile))

    def remote_capture_focus_reference(self) -> CameraControlResult:
        return self._post_control_with_fallback(
            primary="capture-focus-reference",
            payload={},
            fallback="capture-optics-profile",
            fallback_payload={},
        )

    def remote_focus_point_lock(self, x_norm: float, y_norm: float) -> CameraControlResult:
        payload = {
            "x": min(1.0, max(0.0, float(x_norm))),
            "y": min(1.0, max(0.0, float(y_norm))),
        }
        return self._post_control("focus-point-lock", payload)

    def remote_apply_session_optics(self, profile: dict[str, Any]) -> CameraControlResult:
        return self._post_control_with_fallback(
            primary="apply-session-optics",
            payload=dict(profile),
            fallback="apply-optics-profile",
            fallback_payload=dict(profile),
        )

    def remote_set_exposure_offset(self, offset: float) -> CameraControlResult:
        return self._post_control("exposure", {"offset": float(offset)})

    def remote_apply_preset(self, name: str) -> CameraControlResult:
        payload = {"name": name} if name else {}
        return self._post_control_with_fallback(
            primary="preset",
            payload=payload,
            fallback="preset",
            fallback_payload={},
        )

    def remote_apply_laser_preset(self) -> CameraControlResult:
        return self.remote_apply_preset("calibration")

    def remote_set_capture_quality(self, quality: int) -> CameraControlResult:
        clamped = max(50, min(100, int(quality)))
        return self._post_control("capture-quality", {"quality": clamped})

    def remote_apply_preset_values(self, preset: dict[str, Any]) -> CameraControlResult:
        payload: dict[str, Any] = {}
        for key in (
            "zoom",
            "manualFocusEnabled",
            "manualFocusDistance",
            "exposureOffset",
            "captureQuality",
        ):
            if key in preset:
                payload[key] = preset[key]
        return self._post_control("apply-preset-values", payload)

    def remote_set_zoom(self, zoom: float) -> CameraControlResult:
        return self._post_control("zoom", {"zoom": float(zoom)})

    def remote_set_camera(self, camera_id: str) -> CameraControlResult:
        return self._post_control("camera", {"cameraId": str(camera_id)})

    def set_autofocus_lock(self, locked: bool) -> CameraControlResult:
        if not self.is_connected:
            return CameraControlResult(False, "Camera is not connected.")

        if self.source_type != "Local Webcam" or self.uses_http_api:
            return CameraControlResult(False, "Autofocus lock is supported only for local webcam.")

        target_value = 0.0 if locked else 1.0
        applied = bool(self._capture.set(cv2.CAP_PROP_AUTOFOCUS, target_value))
        if not applied:
            return CameraControlResult(False, "Camera driver does not support autofocus control.")

        return CameraControlResult(True, "Autofocus locked." if locked else "Autofocus unlocked.")

    def _connect_local_webcam(self) -> CameraConnectionResult:
        attempts = self._local_webcam_backends()
        for backend_name, backend in attempts:
            capture = cv2.VideoCapture(0, backend) if backend is not None else cv2.VideoCapture(0)
            if not capture.isOpened():
                capture.release()
                continue

            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._capture = capture
            self.source_type = "Local Webcam"
            self.source_value = "0"
            suffix = f" via {backend_name}" if backend_name != "default" else ""
            return CameraConnectionResult(True, f"Local webcam connected{suffix}.")

        return CameraConnectionResult(False, "Could not open local webcam.")

    def _connect_opencv_stream(self, source_url: str) -> CameraConnectionResult:
        capture = cv2.VideoCapture(source_url)
        if not capture.isOpened():
            capture.release()
            return CameraConnectionResult(False, "OpenCV stream open failed.")

        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._capture = capture
        return CameraConnectionResult(True, "IP camera stream connected.")

    def _connect_http_camera_api(self, value: str) -> CameraConnectionResult:
        base_url = self._normalize_base_url(value)
        try:
            status = self._http_get_json(f"{base_url}/status")
            self._last_status = status
        except Exception as exc:  # noqa: BLE001
            return CameraConnectionResult(False, f"HTTP camera API check failed: {exc}")

        self._http_base_url = base_url
        return CameraConnectionResult(True, "HTTP camera API connected.")

    def _post_control(self, command: str, payload: dict[str, Any]) -> CameraControlResult:
        if self._http_base_url is None:
            return CameraControlResult(False, "Remote controls require HTTP camera API connection.")

        try:
            data = self._http_post_json(f"{self._http_base_url}/control/{command}", payload)
        except error.HTTPError as exc:
            return CameraControlResult(False, self._extract_http_error_message(exc))
        except Exception as exc:  # noqa: BLE001
            return CameraControlResult(False, f"Remote command failed: {exc}")

        self._last_status = data.get("status") if isinstance(data.get("status"), dict) else self._last_status
        success = bool(data.get("ok", True))
        message = str(data.get("message") or data.get("note") or "Command applied.")
        return CameraControlResult(success, message, data=data)

    def _post_control_with_fallback(
        self,
        *,
        primary: str,
        payload: dict[str, Any],
        fallback: str,
        fallback_payload: dict[str, Any],
    ) -> CameraControlResult:
        result = self._post_control(primary, payload)
        if result.success:
            return result
        text = result.message.lower()
        if "endpoint not found" in text or "not found" in text or "unknown control command" in text:
            return self._post_control(fallback, fallback_payload)
        return result

    def _http_get_json(self, url: str) -> dict[str, Any]:
        payload = self._http_get_bytes(url)
        parsed = json.loads(payload.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Invalid JSON object.")
        return parsed

    def _http_post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url=url,
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with request.urlopen(req, timeout=self._http_timeout_sec) as response:  # noqa: S310
            body = response.read()
        decoded = json.loads(body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Invalid JSON object.")
        return decoded

    def _http_get_bytes(self, url: str) -> bytes:
        req = request.Request(url=url, method="GET")
        with request.urlopen(req, timeout=self._http_timeout_sec) as response:  # noqa: S310
            return response.read()

    def _http_post_bytes(self, url: str, *, timeout: Optional[float] = None) -> Tuple[bytes, Any]:
        req = request.Request(url=url, method="POST")
        effective_timeout = timeout if timeout is not None else self._http_timeout_sec
        with request.urlopen(req, timeout=effective_timeout) as response:  # noqa: S310
            return response.read(), response.headers

    @staticmethod
    def _decode_jpeg(payload: bytes) -> Tuple[bool, Optional[np.ndarray]]:
        if not payload:
            return False, None
        data = np.frombuffer(payload, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            return False, None
        return True, frame

    @staticmethod
    def _normalize_base_url(value: str) -> str:
        text = value.strip()
        if "://" not in text:
            text = f"http://{text}"

        parsed = parse.urlparse(text)
        path = parsed.path.rstrip("/")
        for suffix in ("/status", "/capture", "/preview"):
            if path.endswith(suffix):
                path = path[: -len(suffix)]
                break
        normalized = parse.urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))
        return normalized.rstrip("/")

    @staticmethod
    def _extract_http_error_message(exc: error.HTTPError) -> str:
        try:
            payload = exc.read().decode("utf-8")
            parsed = json.loads(payload)
            if isinstance(parsed, dict) and parsed.get("error"):
                return str(parsed.get("error"))
        except Exception:
            pass
        return f"HTTP {exc.code}"

    @staticmethod
    def _local_webcam_backends() -> list[tuple[str, Optional[int]]]:
        attempts: list[tuple[str, Optional[int]]] = []
        if sys.platform.startswith("win"):
            attempts.extend(
                [
                    ("DirectShow", getattr(cv2, "CAP_DSHOW", None)),
                    ("Media Foundation", getattr(cv2, "CAP_MSMF", None)),
                ]
            )
        elif sys.platform.startswith("linux"):
            attempts.append(("V4L2", getattr(cv2, "CAP_V4L2", None)))
        elif sys.platform == "darwin":
            attempts.append(("AVFoundation", getattr(cv2, "CAP_AVFOUNDATION", None)))

        attempts.append(("default", None))

        filtered: list[tuple[str, Optional[int]]] = []
        seen: set[tuple[str, Optional[int]]] = set()
        for name, backend in attempts:
            key = (name, backend)
            if backend is not None and key not in seen:
                filtered.append((name, backend))
                seen.add(key)
            elif backend is None and ("default", None) not in seen:
                filtered.append((name, backend))
                seen.add(("default", None))
        return filtered
