"""Frozen inter-module contracts for the Smart Traffic Signal System."""

from contracts.schemas import (
    LANES,
    VALID_PHASES,
    AccidentState,
    ContractBError,
    EmergencyState,
    LaneMetrics,
    LanesState,
    Phase,
    SignalCommand,
    TrafficStatePayload,
    encode_signal_command,
    format_signal_command,
    parse_signal_command,
)

__all__ = [
    "LANES",
    "VALID_PHASES",
    "AccidentState",
    "ContractBError",
    "EmergencyState",
    "LaneMetrics",
    "LanesState",
    "Phase",
    "SignalCommand",
    "TrafficStatePayload",
    "encode_signal_command",
    "format_signal_command",
    "parse_signal_command",
]
