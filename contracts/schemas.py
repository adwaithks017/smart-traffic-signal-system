"""
Frozen contracts shared by every module of the Smart Traffic Signal System.

Contract A (Vision -> Central Hub)
    HTTP POST every 1 s to http://localhost:8000/api/traffic-state
    {
      "timestamp": "ISO-8601",
      "lanes": {
        "N": {"count": int, "queue_m": float, "density": float},
        "S": {...}, "E": {...}, "W": {...}
      },
      "emergency": {"detected": bool, "lane": "N"|"S"|"E"|"W"|null},
      "accident":  {"detected": bool, "lane": "N"|"S"|"E"|"W"|null}
    }

Contract B (Central Hub -> ESP32)
    Serial ASCII, 115200 baud, via rfc2217://localhost:4000
    <PHASE:NORTH_GREEN,REM:18,EMG:0,ACC:0>\\n

Usage:
    from contracts.schemas import TrafficStatePayload, format_signal_command

    payload = TrafficStatePayload.model_validate(request_json)
    line = format_signal_command("NORTH_GREEN", 18, emg=False, acc=False)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

LaneId = Literal["N", "S", "E", "W"]
LANES: tuple[str, ...] = ("N", "S", "E", "W")

CONTRACT_A_URL = "http://localhost:8000/api/traffic-state"
CONTRACT_A_INTERVAL_S = 1.0

CONTRACT_B_PORT = "rfc2217://localhost:4000"
CONTRACT_B_BAUD = 115200
CONTRACT_B_ENCODING = "ascii"


# ---------------------------------------------------------------------------
# Contract A: Vision -> Central Hub
# ---------------------------------------------------------------------------


class _StrictModel(BaseModel):
    """Base model that rejects unknown keys so the contract stays frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LaneMetrics(_StrictModel):
    """Per-lane metrics produced by the vision module."""

    count: int = Field(..., ge=0, description="Number of vehicles detected in the lane.")
    queue_m: float = Field(..., ge=0.0, description="Estimated queue length in metres.")
    density: float = Field(
        ..., ge=0.0, le=1.0, description="Lane occupancy ratio between 0.0 and 1.0."
    )


class LanesState(_StrictModel):
    """Metrics for all four approaches. All four lanes are mandatory."""

    N: LaneMetrics
    S: LaneMetrics
    E: LaneMetrics
    W: LaneMetrics

    def get(self, lane: str) -> LaneMetrics:
        """Return the metrics for a lane id ('N', 'S', 'E' or 'W')."""
        if lane not in LANES:
            raise KeyError(f"Unknown lane {lane!r}; expected one of {LANES}")
        return getattr(self, lane)


class _FlaggedEvent(_StrictModel):
    """An event flag that must name a lane when detected and null otherwise."""

    detected: bool
    lane: Optional[LaneId] = None

    @model_validator(mode="after")
    def _lane_matches_flag(self) -> "_FlaggedEvent":
        if self.detected and self.lane is None:
            raise ValueError("lane must be one of N, S, E, W when detected is true")
        if not self.detected and self.lane is not None:
            raise ValueError("lane must be null when detected is false")
        return self


class EmergencyState(_FlaggedEvent):
    """Emergency vehicle detection (ambulance, fire engine, police)."""


class AccidentState(_FlaggedEvent):
    """Accident detection on an approach."""


class TrafficStatePayload(_StrictModel):
    """Contract A body posted by the vision module every second."""

    timestamp: datetime
    lanes: LanesState
    emergency: EmergencyState
    accident: AccidentState

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            text = value.strip()
            if text.endswith("Z") or text.endswith("z"):
                text = text[:-1] + "+00:00"
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError as exc:
                raise ValueError(f"timestamp is not valid ISO-8601: {value!r}") from exc
        else:
            raise ValueError("timestamp must be an ISO-8601 string")
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

    @field_serializer("timestamp")
    def _serialize_timestamp(self, value: datetime) -> str:
        return value.isoformat(timespec="milliseconds")

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict exactly matching Contract A."""
        return self.model_dump(mode="json")

    @classmethod
    def build(
        cls,
        lanes: dict[str, dict[str, Union[int, float]]],
        emergency_lane: Optional[str] = None,
        accident_lane: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> "TrafficStatePayload":
        """Convenience constructor used by producers and tests."""
        return cls.model_validate(
            {
                "timestamp": timestamp or datetime.now(timezone.utc),
                "lanes": lanes,
                "emergency": {
                    "detected": emergency_lane is not None,
                    "lane": emergency_lane,
                },
                "accident": {
                    "detected": accident_lane is not None,
                    "lane": accident_lane,
                },
            }
        )


# ---------------------------------------------------------------------------
# Contract B: Central Hub -> ESP32
# ---------------------------------------------------------------------------


class Phase(str, Enum):
    """Valid signal phases understood by the ESP32 firmware."""

    NORTH_GREEN = "NORTH_GREEN"
    NORTH_YELLOW = "NORTH_YELLOW"
    SOUTH_GREEN = "SOUTH_GREEN"
    SOUTH_YELLOW = "SOUTH_YELLOW"
    EAST_GREEN = "EAST_GREEN"
    EAST_YELLOW = "EAST_YELLOW"
    WEST_GREEN = "WEST_GREEN"
    WEST_YELLOW = "WEST_YELLOW"
    ALL_RED = "ALL_RED"


VALID_PHASES: tuple[str, ...] = tuple(p.value for p in Phase)

_COMMAND_RE = re.compile(
    r"^<PHASE:(?P<phase>[A-Z_]+),REM:(?P<rem>\d+),EMG:(?P<emg>[01]),ACC:(?P<acc>[01])>$"
)


class ContractBError(ValueError):
    """Raised when a Contract B serial line cannot be built or parsed."""


class SignalCommand(_StrictModel):
    """A single Contract B command sent to the ESP32."""

    phase: Phase
    rem: int = Field(..., ge=0, le=999, description="Seconds remaining in the phase.")
    emg: bool = False
    acc: bool = False

    def to_line(self) -> str:
        """Return the ASCII line including the trailing newline."""
        return (
            f"<PHASE:{self.phase.value},REM:{self.rem},"
            f"EMG:{int(self.emg)},ACC:{int(self.acc)}>\n"
        )

    def to_bytes(self) -> bytes:
        """Return the line encoded for the serial port."""
        return self.to_line().encode(CONTRACT_B_ENCODING)


def format_signal_command(
    phase: Union[Phase, str], rem: int, emg: bool = False, acc: bool = False
) -> str:
    """Build a Contract B line, e.g. '<PHASE:NORTH_GREEN,REM:18,EMG:0,ACC:0>\\n'."""
    try:
        command = SignalCommand(phase=phase, rem=rem, emg=emg, acc=acc)
    except ValidationError as exc:
        raise ContractBError(f"Invalid Contract B command: {exc}") from exc
    return command.to_line()


def encode_signal_command(
    phase: Union[Phase, str], rem: int, emg: bool = False, acc: bool = False
) -> bytes:
    """Build a Contract B line as ASCII bytes ready for serial.write()."""
    return format_signal_command(phase, rem, emg, acc).encode(CONTRACT_B_ENCODING)


def parse_signal_command(line: Union[str, bytes]) -> SignalCommand:
    """Parse a Contract B line (str or bytes, with or without newline)."""
    if isinstance(line, (bytes, bytearray)):
        try:
            line = bytes(line).decode(CONTRACT_B_ENCODING)
        except UnicodeDecodeError as exc:
            raise ContractBError("Contract B line is not ASCII") from exc
    text = line.strip()
    match = _COMMAND_RE.match(text)
    if match is None:
        raise ContractBError(f"Malformed Contract B line: {text!r}")
    phase = match.group("phase")
    if phase not in VALID_PHASES:
        raise ContractBError(f"Unknown phase {phase!r}; expected one of {VALID_PHASES}")
    try:
        return SignalCommand(
            phase=phase,
            rem=int(match.group("rem")),
            emg=match.group("emg") == "1",
            acc=match.group("acc") == "1",
        )
    except ValidationError as exc:
        raise ContractBError(f"Invalid Contract B values: {exc}") from exc


__all__ = [
    "CONTRACT_A_INTERVAL_S",
    "CONTRACT_A_URL",
    "CONTRACT_B_BAUD",
    "CONTRACT_B_ENCODING",
    "CONTRACT_B_PORT",
    "LANES",
    "VALID_PHASES",
    "AccidentState",
    "ContractBError",
    "EmergencyState",
    "LaneId",
    "LaneMetrics",
    "LanesState",
    "Phase",
    "SignalCommand",
    "TrafficStatePayload",
    "encode_signal_command",
    "format_signal_command",
    "parse_signal_command",
]
