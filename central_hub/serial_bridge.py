"""
Module 1: Contract B serial bridge (Central Hub -> ESP32).

``SERIAL_TARGET`` may be an ``rfc2217://host:port`` URL (Wokwi) or a COM port
name (physical ESP32). The connection is opened lazily and re-opened
automatically; state changes are logged once instead of every second.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

LOGGER = logging.getLogger("central_hub.serial")

RECONNECT_SECONDS = 3.0


class SerialBridge:
    """Blocking writer; call ``send`` through ``asyncio.to_thread``."""

    def __init__(self, target: str, baudrate: int) -> None:
        self.target = target
        self.baudrate = baudrate
        self._port: Any = None
        self._retry_at = 0.0
        self._lock = threading.Lock()
        self._warned = False
        self.last_line: Optional[str] = None

    @property
    def connected(self) -> bool:
        return self._port is not None

    def _open(self) -> bool:
        if time.monotonic() < self._retry_at:
            return False
        try:
            import serial

            if "://" in self.target:
                port = serial.serial_for_url(
                    self.target, baudrate=self.baudrate, timeout=1, write_timeout=2
                )
            else:
                port = serial.Serial(
                    self.target, baudrate=self.baudrate, timeout=1, write_timeout=2
                )
            self._port = port
            self._warned = False
            LOGGER.info("Serial connected: %s @ %d baud", self.target, self.baudrate)
            return True
        except Exception as exc:
            self._retry_at = time.monotonic() + RECONNECT_SECONDS
            if not self._warned:
                LOGGER.warning(
                    "Serial target %s not reachable (%s). Is Wokwi running / ESP32 plugged in? "
                    "Retrying every %ds.", self.target, exc, int(RECONNECT_SECONDS))
                self._warned = True
            return False

    def _close(self) -> None:
        try:
            if self._port is not None:
                self._port.close()
        except Exception:
            pass
        self._port = None

    def send(self, line: str) -> bool:
        """Write one Contract B line. Returns True when it was written."""
        with self._lock:
            self.last_line = line
            if self._port is None and not self._open():
                return False
            try:
                self._port.write(line.encode("ascii"))
                self._port.flush()
                return True
            except Exception as exc:
                LOGGER.warning("Serial write failed (%s); will reconnect", exc)
                self._close()
                self._retry_at = time.monotonic() + RECONNECT_SECONDS
                self._warned = True
                return False

    def close(self) -> None:
        with self._lock:
            self._close()
