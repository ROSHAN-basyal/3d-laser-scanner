import queue
import threading
from dataclasses import dataclass
from typing import Any, Optional

from PySide6.QtCore import QObject, QThread

from .esp import EspController, EspResult


@dataclass
class _EspRequest:
    method: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    reply: "queue.Queue[Any]"


class _EspIoThread(QThread):
    def __init__(self) -> None:
        super().__init__()
        self._controller = EspController()
        self._queue: "queue.Queue[_EspRequest]" = queue.Queue()

    def submit(self, request: _EspRequest) -> None:
        self._queue.put(request)

    def run(self) -> None:
        while True:
            req = self._queue.get()
            if req.method == "__shutdown__":
                try:
                    self._controller.disconnect(safe=True)
                except Exception:
                    pass
                req.reply.put(EspResult(True, "ESP thread stopped."))
                break
            if req.method == "__is_connected__":
                req.reply.put(self._controller.is_connected)
                continue
            if req.method == "__is_busy__":
                req.reply.put(self._controller.is_busy)
                continue
            try:
                fn = getattr(self._controller, req.method)
            except AttributeError:
                req.reply.put(EspResult(False, f"Unknown ESP method: {req.method}"))
                continue
            try:
                result = fn(*req.args, **req.kwargs)
            except Exception as exc:  # noqa: BLE001
                result = EspResult(False, f"ESP command failed: {exc}")
            req.reply.put(result)


class EspThreadClient(QObject):
    def __init__(self) -> None:
        super().__init__()
        self._thread = _EspIoThread()
        self._thread.start()
        self._state_lock = threading.Lock()
        self._connected = False
        self._busy = False

    @staticmethod
    def list_ports() -> list[str]:
        return EspController.list_ports()

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._connected

    @property
    def is_busy(self) -> bool:
        with self._state_lock:
            return self._busy

    def shutdown(self) -> None:
        if not self._thread.isRunning():
            return
        self._request("__shutdown__", timeout=4.0)
        self._thread.wait(4000)

    def connect(self, port: str, baudrate: int = 115200) -> EspResult:
        res = self._request("connect", port, baudrate)
        with self._state_lock:
            self._connected = bool(res.success)
        return res

    def disconnect(self, safe: bool = True) -> None:
        self._request("disconnect", safe)
        with self._state_lock:
            self._connected = False
            self._busy = False

    def ping(self) -> EspResult:
        return self._request("ping")

    def hello(self) -> EspResult:
        return self._request("hello")

    def status(self) -> EspResult:
        res = self._request("status")
        self._sync_connected_flag(res)
        return res

    def set_microstep(self, mode: int) -> EspResult:
        res = self._request("set_microstep", mode)
        self._sync_connected_flag(res)
        return res

    def set_dir(self, direction: int) -> EspResult:
        res = self._request("set_dir", direction)
        self._sync_connected_flag(res)
        return res

    def step(self, n_steps: int, pulse_us: int, settle_ms: int, timeout: float = 20.0) -> EspResult:
        with self._state_lock:
            self._busy = True
        res = self._request("step", n_steps, pulse_us, settle_ms, timeout=timeout)
        with self._state_lock:
            self._busy = False
        self._sync_connected_flag(res)
        return res

    def orient_zero(self) -> EspResult:
        res = self._request("orient_zero")
        self._sync_connected_flag(res)
        return res

    def laser(self, laser_id: int, state: bool) -> EspResult:
        res = self._request("laser", laser_id, state)
        self._sync_connected_flag(res)
        return res

    def lasers(self, mask: int, state: bool) -> EspResult:
        res = self._request("lasers", mask, state)
        self._sync_connected_flag(res)
        return res

    def buzz(self, ms: int) -> EspResult:
        res = self._request("buzz", ms)
        self._sync_connected_flag(res)
        return res

    def led(self, state: bool) -> EspResult:
        res = self._request("led", state)
        self._sync_connected_flag(res)
        return res

    def enable_motor(self, enabled: bool) -> EspResult:
        res = self._request("enable_motor", enabled)
        self._sync_connected_flag(res)
        return res

    def sleep_motor(self, sleeping: bool) -> EspResult:
        res = self._request("sleep_motor", sleeping)
        self._sync_connected_flag(res)
        return res

    def reset_driver(self) -> EspResult:
        res = self._request("reset_driver")
        self._sync_connected_flag(res)
        return res

    def abort(self) -> EspResult:
        with self._state_lock:
            self._busy = False
        res = self._request("abort")
        self._sync_connected_flag(res)
        return res

    def _sync_connected_flag(self, res: EspResult) -> None:
        if res.success:
            return
        if "not connected" in res.message.lower():
            with self._state_lock:
                self._connected = False

    def _request(self, method: str, *args: Any, timeout: float = 20.0, **kwargs: Any) -> Any:
        if not self._thread.isRunning():
            if method in {"__is_connected__", "__is_busy__"}:
                return False
            return EspResult(False, "ESP worker thread is not running.")
        reply: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        self._thread.submit(
            _EspRequest(
                method=method,
                args=args,
                kwargs=kwargs,
                reply=reply,
            )
        )
        try:
            return reply.get(timeout=max(0.1, timeout))
        except queue.Empty:
            return EspResult(False, f"ESP command timeout: {method}")

