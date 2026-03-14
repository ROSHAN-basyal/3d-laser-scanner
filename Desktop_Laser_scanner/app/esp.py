import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import serial
from serial import SerialException
from serial.tools import list_ports


@dataclass
class EspResult:
    success: bool
    message: str
    line: str = ""
    data: Optional[dict[str, Any]] = None


class EspController:
    def __init__(self) -> None:
        self._serial: Optional[serial.Serial] = None
        self._io_lock = threading.Lock()
        self._busy = False
        self._last_status: dict[str, Any] = {}

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    @property
    def is_busy(self) -> bool:
        return self._busy

    @staticmethod
    def list_ports() -> list[str]:
        ports = [entry.device for entry in list_ports.comports()]
        return sorted(ports)

    def connect(self, port: str, baudrate: int = 115200) -> EspResult:
        self.disconnect(safe=False)
        try:
            ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.2, write_timeout=1.0)
        except SerialException as exc:
            return EspResult(False, f"ESP connect failed: {exc}")

        self._serial = ser
        time.sleep(0.25)
        self._flush_input()
        self._drain_boot_lines()

        hello = self.hello()
        if not hello.success:
            self.disconnect(safe=False)
            return EspResult(False, f"ESP handshake failed: {hello.message}")
        return EspResult(True, f"ESP connected on {port}.")

    def disconnect(self, safe: bool = True) -> None:
        if self._serial is None:
            return
        if safe and self._serial.is_open:
            try:
                self._safe_shutdown()
            except Exception:
                pass
        try:
            self._serial.close()
        except Exception:
            pass
        self._serial = None
        self._busy = False

    def ping(self) -> EspResult:
        return self._send("PING", expected_prefixes=("OK",))

    def hello(self) -> EspResult:
        return self._send("HELLO", expected_prefixes=("OK",))

    def status(self) -> EspResult:
        res = self._send("STATUS", expected_prefixes=("STATUS",))
        if not res.success:
            return res
        parsed = self._parse_status_line(res.line)
        self._last_status = parsed
        return EspResult(True, "Status received.", line=res.line, data=parsed)

    def set_microstep(self, mode: int) -> EspResult:
        if mode not in {1, 2, 4, 8, 16}:
            return EspResult(False, "Invalid microstep mode.")
        return self._send(f"SET_MICROSTEP {mode}", expected_prefixes=("OK", "DONE"))

    def set_dir(self, direction: int) -> EspResult:
        direction = 1 if int(direction) else 0
        return self._send(f"SET_DIR {direction}", expected_prefixes=("OK", "DONE"))

    def step(self, n_steps: int, pulse_us: int, settle_ms: int, timeout: float = 20.0) -> EspResult:
        n_steps = max(0, int(n_steps))
        pulse_us = max(1, int(pulse_us))
        settle_ms = max(0, int(settle_ms))
        self._busy = True
        try:
            result = self._send(
                f"STEP {n_steps} {pulse_us} {settle_ms}",
                expected_prefixes=("DONE STEP", "ERR"),
                timeout=timeout,
            )
            if result.success and result.line.startswith("DONE STEP"):
                return EspResult(True, f"Move done: {n_steps} steps.", line=result.line)
            return result
        finally:
            self._busy = False

    def orient_zero(self) -> EspResult:
        return self._send("ORIENT 0", expected_prefixes=("OK", "DONE"))

    def laser(self, laser_id: int, state: bool) -> EspResult:
        if laser_id not in {1, 2}:
            return EspResult(False, "Laser id must be 1 or 2.")
        return self._send(
            f"LASER {laser_id} {1 if state else 0}",
            expected_prefixes=("DONE LASER", "OK"),
        )

    def lasers(self, mask: int, state: bool) -> EspResult:
        mask = max(0, min(3, int(mask)))
        return self._send(
            f"LASERS {mask} {1 if state else 0}",
            expected_prefixes=("DONE", "OK"),
        )

    def buzz(self, ms: int) -> EspResult:
        ms = max(1, int(ms))
        return self._send(f"BUZZ {ms}", expected_prefixes=("DONE BUZZ", "OK"))

    def led(self, state: bool) -> EspResult:
        return self._send(f"LED {1 if state else 0}", expected_prefixes=("DONE", "OK"))

    def enable_motor(self, enabled: bool) -> EspResult:
        return self._send(f"ENABLE_MOTOR {1 if enabled else 0}", expected_prefixes=("OK", "DONE"))

    def sleep_motor(self, sleeping: bool) -> EspResult:
        return self._send(f"SLEEP_MOTOR {1 if sleeping else 0}", expected_prefixes=("OK", "DONE"))

    def reset_driver(self) -> EspResult:
        return self._send("RESET_DRIVER", expected_prefixes=("OK", "DONE"))

    def abort(self) -> EspResult:
        result = self._send("ABORT", expected_prefixes=("ABORTED", "OK", "ERR"), timeout=3.0)
        try:
            self.lasers(3, False)
            self.enable_motor(False)
        except Exception:
            pass
        self._busy = False
        return result

    def _safe_shutdown(self) -> None:
        self.lasers(3, False)
        self.led(False)
        self.enable_motor(False)
        self.sleep_motor(False)

    def _flush_input(self) -> None:
        if self._serial is None:
            return
        try:
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()
        except Exception:
            pass

    def _drain_boot_lines(self, duration: float = 0.4) -> None:
        if self._serial is None:
            return
        deadline = time.monotonic() + max(0.1, duration)
        while time.monotonic() < deadline:
            try:
                raw = self._serial.readline()
            except Exception:
                return
            if not raw:
                continue
            # Discard boot chatter
            try:
                decoded = raw.decode("utf-8", errors="ignore").strip()
            except Exception:
                decoded = ""
            if decoded:
                continue

    def _send(
        self,
        command: str,
        expected_prefixes: tuple[str, ...],
        timeout: float = 2.0,
    ) -> EspResult:
        if self._serial is None or not self._serial.is_open:
            return EspResult(False, "ESP serial is not connected.")

        with self._io_lock:
            try:
                line = f"{command.strip()}\n".encode("utf-8")
                self._serial.write(line)
                self._serial.flush()
            except Exception as exc:  # noqa: BLE001
                return EspResult(False, f"Serial write failed: {exc}")

            deadline = time.monotonic() + max(0.1, timeout)
            last_line = ""
            while time.monotonic() < deadline:
                try:
                    raw = self._serial.readline()
                except Exception as exc:  # noqa: BLE001
                    return EspResult(False, f"Serial read failed: {exc}")
                if not raw:
                    continue
                decoded = raw.decode("utf-8", errors="replace").strip()
                if not decoded:
                    continue
                last_line = decoded
                upper = decoded.upper()
                if upper.startswith("OK BOOT") or "BOOT READY" in upper:
                    continue
                if upper.startswith("ERR"):
                    return EspResult(False, decoded, line=decoded)
                if any(upper.startswith(prefix.upper()) for prefix in expected_prefixes):
                    return EspResult(True, decoded, line=decoded)
            return EspResult(False, f"Timeout waiting response for `{command}`. Last: {last_line}", line=last_line)

    @staticmethod
    def _parse_status_line(line: str) -> dict[str, Any]:
        text = line.strip()
        if not text.upper().startswith("STATUS"):
            return {}
        payload = text[6:].strip()
        if not payload:
            return {}
        if payload.startswith("{"):
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return {}
        out: dict[str, Any] = {}
        for token in payload.split():
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            out[key.strip()] = value.strip()
        return out
