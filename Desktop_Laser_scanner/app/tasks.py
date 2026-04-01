import inspect
import os
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


class WorkerSignals(QObject):
    started = Signal()
    progress = Signal(object)
    message = Signal(str)
    result = Signal(object)
    error = Signal(str, str)
    finished = Signal()
    cancelled = Signal()


@dataclass
class TaskHandle:
    key: str
    token: CancellationToken
    signals: WorkerSignals


class IoWorker(QRunnable):
    def __init__(
        self,
        *,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: CancellationToken,
        signals: WorkerSignals,
        locks: tuple[threading.RLock, ...],
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._token = token
        self._signals = signals
        self._locks = locks

    def run(self) -> None:
        self._safe_emit(self._signals.started)
        if self._token.is_cancelled:
            self._safe_emit(self._signals.cancelled)
            self._safe_emit(self._signals.finished)
            return
        try:
            result = self._invoke()
            if self._token.is_cancelled:
                self._safe_emit(self._signals.cancelled)
            else:
                self._safe_emit(self._signals.result, result)
        except Exception as exc:  # noqa: BLE001
            self._safe_emit(self._signals.error, str(exc), traceback.format_exc())
        finally:
            self._safe_emit(self._signals.finished)

    def _invoke(self) -> Any:
        for lock in self._locks:
            lock.acquire()
        try:
            kwargs = dict(self._kwargs)
            self._inject_context_kwargs(kwargs)
            return self._fn(*self._args, **kwargs)
        finally:
            for lock in reversed(self._locks):
                lock.release()

    def _inject_context_kwargs(self, kwargs: dict[str, Any]) -> None:
        try:
            sig = inspect.signature(self._fn)
        except Exception:  # noqa: BLE001
            return
        params = sig.parameters
        def _progress_proxy(*payload: Any) -> None:
            if len(payload) == 1:
                self._safe_emit(self._signals.progress, payload[0])
            else:
                self._safe_emit(self._signals.progress, tuple(payload))
        if "cancel_token" in params:
            kwargs["cancel_token"] = self._token
        if "progress_cb" in params:
            kwargs["progress_cb"] = _progress_proxy
        if "message_cb" in params:
            kwargs["message_cb"] = lambda text: self._safe_emit(self._signals.message, text)

    @staticmethod
    def _safe_emit(signal: Signal, *args: Any) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            return


class TaskManager(QObject):
    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        cpu_count = os.cpu_count() or 4
        self._io_pool = QThreadPool(self)
        self._io_pool.setMaxThreadCount(max(4, min(12, cpu_count + 2)))
        self._io_pool.setExpiryTimeout(-1)
        self._cpu_pool: Optional[ProcessPoolExecutor] = None
        self._cpu_workers = max(1, cpu_count - 1)
        self._io_tasks: dict[str, TaskHandle] = {}
        self._cpu_tasks: dict[str, TaskHandle] = {}
        self._cpu_futures: dict[str, Any] = {}
        self._cpu_timers: dict[str, QTimer] = {}
        self._locks: dict[str, threading.RLock] = {}
        self._lock_guard = threading.Lock()

    def get_lock(self, name: str) -> threading.RLock:
        with self._lock_guard:
            lock = self._locks.get(name)
            if lock is None:
                lock = threading.RLock()
                self._locks[name] = lock
            return lock

    def is_running(self, key: str) -> bool:
        return key in self._io_tasks or key in self._cpu_tasks

    def cancel(self, key: str) -> bool:
        handle = self._io_tasks.get(key) or self._cpu_tasks.get(key)
        if handle is None:
            return False
        handle.token.cancel()
        return True

    def _ensure_cpu_pool(self) -> ProcessPoolExecutor:
        if self._cpu_pool is None:
            kwargs: dict[str, Any] = {"max_workers": self._cpu_workers}
            if os.name == "posix":
                kwargs["mp_context"] = get_context("fork")
            self._cpu_pool = ProcessPoolExecutor(**kwargs)
        return self._cpu_pool

    def submit_io(
        self,
        *,
        key: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
        lock_names: tuple[str, ...] = (),
        drop_if_running: bool = True,
        on_started: Optional[Callable[[], None]] = None,
        on_progress: Optional[Callable[[Any], None]] = None,
        on_message: Optional[Callable[[str], None]] = None,
        on_result: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str, str], None]] = None,
        on_finished: Optional[Callable[[], None]] = None,
        on_cancelled: Optional[Callable[[], None]] = None,
    ) -> Optional[TaskHandle]:
        if self.is_running(key):
            if drop_if_running:
                return None
            self.cancel(key)

        token = CancellationToken()
        signals = WorkerSignals()
        locks = tuple(self.get_lock(name) for name in lock_names)
        worker = IoWorker(
            fn=fn,
            args=args,
            kwargs=kwargs or {},
            token=token,
            signals=signals,
            locks=locks,
        )

        handle = TaskHandle(key=key, token=token, signals=signals)
        self._io_tasks[key] = handle

        def _cleanup() -> None:
            self._io_tasks.pop(key, None)

        if on_started is not None:
            signals.started.connect(on_started, Qt.ConnectionType.QueuedConnection)
        if on_progress is not None:
            signals.progress.connect(on_progress, Qt.ConnectionType.QueuedConnection)
        if on_message is not None:
            signals.message.connect(on_message, Qt.ConnectionType.QueuedConnection)
        if on_result is not None:
            signals.result.connect(on_result, Qt.ConnectionType.QueuedConnection)
        if on_error is not None:
            signals.error.connect(on_error, Qt.ConnectionType.QueuedConnection)
        if on_cancelled is not None:
            signals.cancelled.connect(on_cancelled, Qt.ConnectionType.QueuedConnection)
        # Cleanup must run before user finished-callbacks so is_running(key) is accurate in UI refresh logic.
        signals.finished.connect(_cleanup, Qt.ConnectionType.QueuedConnection)
        if on_finished is not None:
            signals.finished.connect(on_finished, Qt.ConnectionType.QueuedConnection)

        self._io_pool.start(worker)
        return handle

    def submit_cpu(
        self,
        *,
        key: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
        drop_if_running: bool = True,
        on_started: Optional[Callable[[], None]] = None,
        on_result: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str, str], None]] = None,
        on_finished: Optional[Callable[[], None]] = None,
        on_cancelled: Optional[Callable[[], None]] = None,
    ) -> Optional[TaskHandle]:
        if self.is_running(key):
            if drop_if_running:
                return None
            self.cancel(key)

        token = CancellationToken()
        signals = WorkerSignals()
        handle = TaskHandle(key=key, token=token, signals=signals)
        self._cpu_tasks[key] = handle
        future = self._ensure_cpu_pool().submit(fn, *(args or ()), **(kwargs or {}))
        self._cpu_futures[key] = future

        timer = QTimer(self)
        timer.setInterval(80)
        self._cpu_timers[key] = timer

        def _cleanup() -> None:
            timer.stop()
            self._cpu_tasks.pop(key, None)
            self._cpu_futures.pop(key, None)
            self._cpu_timers.pop(key, None)

        def _poll() -> None:
            if token.is_cancelled:
                if future.cancel():
                    signals.cancelled.emit()
                    _cleanup()
                    signals.finished.emit()
                    return
            if not future.done():
                return
            try:
                result = future.result()
                if token.is_cancelled:
                    signals.cancelled.emit()
                else:
                    signals.result.emit(result)
            except Exception as exc:  # noqa: BLE001
                signals.error.emit(str(exc), traceback.format_exc())
            finally:
                _cleanup()
                signals.finished.emit()

        timer.timeout.connect(_poll)
        timer.start()
        signals.started.emit()
        if on_started is not None:
            on_started()
        if on_result is not None:
            signals.result.connect(on_result, Qt.ConnectionType.QueuedConnection)
        if on_error is not None:
            signals.error.connect(on_error, Qt.ConnectionType.QueuedConnection)
        if on_cancelled is not None:
            signals.cancelled.connect(on_cancelled, Qt.ConnectionType.QueuedConnection)
        if on_finished is not None:
            signals.finished.connect(on_finished, Qt.ConnectionType.QueuedConnection)
        return handle

    def shutdown(self) -> None:
        for handle in list(self._io_tasks.values()) + list(self._cpu_tasks.values()):
            handle.token.cancel()
        for timer in list(self._cpu_timers.values()):
            timer.stop()
        if self._cpu_pool is not None:
            self._cpu_pool.shutdown(wait=False, cancel_futures=True)
        self._io_pool.waitForDone(3000)
