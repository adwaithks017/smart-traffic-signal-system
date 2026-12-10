"""
Module 1: MySQL persistence with an always-on in-memory fallback.

Every record is kept in a bounded in-memory deque. When MySQL is reachable
(and the tables exist or can be created) rows are also written to
``traffic_logs`` / ``emergency_events`` and reads are served from MySQL.
When MySQL is down or misconfigured the hub keeps running on memory only
and retries the connection every ``RETRY_SECONDS``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

LOGGER = logging.getLogger("central_hub.storage")

RETRY_SECONDS = 10.0
MEMORY_LIMIT = 500

CREATE_TRAFFIC_LOGS = """
CREATE TABLE IF NOT EXISTS traffic_logs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    logged_at DATETIME(3) NOT NULL,
    phase VARCHAR(16) NOT NULL,
    mode VARCHAR(24) NOT NULL,
    remaining_s INT NOT NULL,
    n_count INT, n_queue_m DOUBLE, n_density DOUBLE,
    s_count INT, s_queue_m DOUBLE, s_density DOUBLE,
    e_count INT, e_queue_m DOUBLE, e_density DOUBLE,
    w_count INT, w_queue_m DOUBLE, w_density DOUBLE,
    emergency_lane CHAR(1) NULL,
    accident_lane CHAR(1) NULL,
    INDEX idx_traffic_logged_at (logged_at)
)
"""

CREATE_EMERGENCY_EVENTS = """
CREATE TABLE IF NOT EXISTS emergency_events (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    logged_at DATETIME(3) NOT NULL,
    event_type VARCHAR(32) NOT NULL,
    lane CHAR(1) NULL,
    detail VARCHAR(255) NOT NULL,
    INDEX idx_events_logged_at (logged_at)
)
"""

TRAFFIC_COLUMNS = (
    "logged_at", "phase", "mode", "remaining_s",
    "n_count", "n_queue_m", "n_density",
    "s_count", "s_queue_m", "s_density",
    "e_count", "e_queue_m", "e_density",
    "w_count", "w_queue_m", "w_density",
    "emergency_lane", "accident_lane",
)


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Storage:
    """Thread-safe store; call the blocking methods through ``asyncio.to_thread``."""

    def __init__(self, host: str, port: int, user: str, password: str, database: str) -> None:
        self._cfg = {"host": host, "port": port, "user": user, "password": password}
        self._database = database
        self._lock = threading.Lock()
        self._conn: Any = None
        self._retry_at = 0.0
        self._last_error: Optional[str] = None
        self._traffic: deque[dict[str, Any]] = deque(maxlen=MEMORY_LIMIT)
        self._events: deque[dict[str, Any]] = deque(maxlen=MEMORY_LIMIT)

    # ---------------------------------------------------------------- connection

    @property
    def backend(self) -> str:
        return "mysql" if self._conn is not None else "memory"

    def _connect(self) -> Any:
        """Return a live connection or None (never raises). Caller holds the lock."""
        if self._conn is not None:
            try:
                self._conn.ping(reconnect=True, attempts=1, delay=0)
                return self._conn
            except Exception:
                self._drop("connection lost")
        if time.monotonic() < self._retry_at:
            return None
        try:
            import mysql.connector

            try:
                conn = mysql.connector.connect(
                    database=self._database, connection_timeout=3, autocommit=True, **self._cfg
                )
            except mysql.connector.Error as exc:
                if getattr(exc, "errno", None) != 1049:  # unknown database
                    raise
                admin = mysql.connector.connect(connection_timeout=3, autocommit=True, **self._cfg)
                admin.cursor().execute(f"CREATE DATABASE IF NOT EXISTS `{self._database}`")
                admin.close()
                conn = mysql.connector.connect(
                    database=self._database, connection_timeout=3, autocommit=True, **self._cfg
                )
            cur = conn.cursor()
            cur.execute(CREATE_TRAFFIC_LOGS)
            cur.execute(CREATE_EMERGENCY_EVENTS)
            cur.close()
            self._conn = conn
            self._last_error = None
            LOGGER.info("MySQL connected: %s@%s:%s/%s",
                        self._cfg["user"], self._cfg["host"], self._cfg["port"], self._database)
            return conn
        except Exception as exc:
            self._retry_at = time.monotonic() + RETRY_SECONDS
            message = str(exc)
            if message != self._last_error:
                LOGGER.warning("MySQL unavailable (%s); using in-memory fallback, retrying every %ds",
                               message, int(RETRY_SECONDS))
                self._last_error = message
            return None

    def _drop(self, reason: str) -> None:
        LOGGER.warning("MySQL error (%s); falling back to memory", reason)
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        self._conn = None
        self._retry_at = time.monotonic() + RETRY_SECONDS

    def close(self) -> None:
        with self._lock:
            try:
                if self._conn is not None:
                    self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ---------------------------------------------------------------- writes

    def log_traffic(self, record: dict[str, Any]) -> None:
        """record keys: phase, mode, remaining_s, lanes{lane:{count,queue_m,density}}, emergency_lane, accident_lane"""
        now = _utc_now()
        flat: dict[str, Any] = {
            "logged_at": now, "phase": record["phase"], "mode": record["mode"],
            "remaining_s": record["remaining_s"],
            "emergency_lane": record.get("emergency_lane"),
            "accident_lane": record.get("accident_lane"),
        }
        for lane, m in record["lanes"].items():
            key = lane.lower()
            flat[f"{key}_count"] = m["count"]
            flat[f"{key}_queue_m"] = m["queue_m"]
            flat[f"{key}_density"] = m["density"]
        with self._lock:
            self._traffic.append(flat)
            conn = self._connect()
            if conn is None:
                return
            try:
                cur = conn.cursor()
                cur.execute(
                    f"INSERT INTO traffic_logs ({', '.join(TRAFFIC_COLUMNS)}) "
                    f"VALUES ({', '.join(['%s'] * len(TRAFFIC_COLUMNS))})",
                    tuple(flat.get(c) for c in TRAFFIC_COLUMNS),
                )
                cur.close()
            except Exception as exc:
                self._drop(str(exc))

    def log_event(self, event: dict[str, Any]) -> None:
        """event keys: event_type, lane, detail."""
        row = {
            "logged_at": _utc_now(), "event_type": event["event_type"],
            "lane": event.get("lane"), "detail": str(event["detail"])[:255],
        }
        with self._lock:
            self._events.append(row)
            conn = self._connect()
            if conn is None:
                return
            try:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO emergency_events (logged_at, event_type, lane, detail) "
                    "VALUES (%s, %s, %s, %s)",
                    (row["logged_at"], row["event_type"], row["lane"], row["detail"]),
                )
                cur.close()
            except Exception as exc:
                self._drop(str(exc))

    # ---------------------------------------------------------------- reads

    def _read(self, table: str, memory: deque, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            if conn is not None:
                try:
                    cur = conn.cursor(dictionary=True)
                    cur.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT %s", (int(limit),))
                    rows = cur.fetchall()
                    cur.close()
                    return [_jsonable(r) for r in rows]
                except Exception as exc:
                    self._drop(str(exc))
            return [_jsonable(r) for r in list(memory)[-limit:][::-1]]

    def latest_traffic(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._read("traffic_logs", self._traffic, limit)

    def latest_events(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._read("emergency_events", self._events, limit)
