from __future__ import annotations

import json
import struct
import time
from contextlib import AbstractContextManager
from multiprocessing import shared_memory
from typing import Any


class JsonTelemetryChannel:
    """Small JSON shared-memory channel for model timing and metadata.

    Layout: uint64 payload length followed by UTF-8 JSON. This is intentionally
    independent of Unitree's command/state SHMs and does not alter robot control.
    """

    HEADER_SIZE = 8

    def __init__(self, name: str = "group2_vla_telemetry", size: int = 8192, create: bool = False):
        self.name = name
        self.size = size
        self.owner = False
        if create:
            try:
                self.shm = shared_memory.SharedMemory(name=name, create=True, size=size)
                self.owner = True
                self.shm.buf[: self.HEADER_SIZE] = struct.pack("<Q", 0)
            except FileExistsError:
                self.shm = shared_memory.SharedMemory(name=name, create=False)
        else:
            self.shm = shared_memory.SharedMemory(name=name, create=False)

    @classmethod
    def try_attach(cls, name: str = "group2_vla_telemetry", size: int = 8192) -> "JsonTelemetryChannel | None":
        try:
            return cls(name=name, size=size, create=False)
        except FileNotFoundError:
            return None

    def write(self, payload: dict[str, Any]) -> None:
        enriched = dict(payload)
        enriched.setdefault("wall_time_s", time.time())
        raw = json.dumps(enriched, allow_nan=False).encode("utf-8")
        if len(raw) > self.size - self.HEADER_SIZE:
            raise ValueError(f"Telemetry payload too large: {len(raw)} bytes")
        # Write payload first, length last, reducing the chance of partial reads.
        self.shm.buf[self.HEADER_SIZE : self.HEADER_SIZE + len(raw)] = raw
        self.shm.buf[: self.HEADER_SIZE] = struct.pack("<Q", len(raw))

    def read(self) -> dict[str, Any] | None:
        length = struct.unpack("<Q", bytes(self.shm.buf[: self.HEADER_SIZE]))[0]
        if length <= 0 or length > self.size - self.HEADER_SIZE:
            return None
        raw = bytes(self.shm.buf[self.HEADER_SIZE : self.HEADER_SIZE + length])
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def close(self, unlink: bool = False) -> None:
        self.shm.close()
        if unlink and self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


class InferenceTimer(AbstractContextManager["InferenceTimer"]):
    """Context manager added around ``model.predict_action`` in the VLA client."""

    def __init__(self, channel: JsonTelemetryChannel, model_name: str, instruction: str = ""):
        self.channel = channel
        self.model_name = model_name
        self.instruction = instruction
        self.start_s = 0.0
        self.latency_s: float | None = None
        self.metadata: dict[str, Any] = {}

    def __enter__(self) -> "InferenceTimer":
        self.start_s = time.perf_counter()
        return self

    def add(self, **metadata: Any) -> None:
        self.metadata.update(metadata)

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.latency_s = time.perf_counter() - self.start_s
        payload = {
            "model_name": self.model_name,
            "instruction": self.instruction,
            "inference_latency_s": self.latency_s,
            "ok": exc is None,
            **self.metadata,
        }
        if exc is not None:
            payload["error_type"] = exc_type.__name__ if exc_type else "unknown"
        self.channel.write(payload)
        return False
