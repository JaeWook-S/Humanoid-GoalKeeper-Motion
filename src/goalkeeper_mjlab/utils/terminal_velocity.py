"""Nonblocking, line-based velocity input for Play on Linux and macOS."""

from __future__ import annotations

import math
import os
import select
import sys
from typing import TextIO


class TerminalVelocityInput:
    """Read complete ``vx vy yaw_rate`` lines without blocking simulation.

    Like booster_deploy's MujocoController, poll stdin from the control loop.
    Reading bytes preserves partial/queued lines without readline() blocking or
    losing lines to Python's text buffering. This object never owns stdin.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        self._buffer = b""
        self._announced = False
        try:
            self._fd: int | None = (sys.stdin if stream is None else stream).fileno()
        except (AttributeError, OSError, ValueError):
            # Notebook/pytest stdin may have no file descriptor.
            self._fd = None

    def poll(self) -> tuple[float, float, float] | None:
        """Return the newest valid command, or None when there is no new input."""
        if self._fd is None:
            return None
        if not self._announced:
            print("\nEnter vx vy yaw_rate, then Enter (e.g. 1.5 0 0; 0 0 0 to stand).", flush=True)
            self._announced = True
        latest = None
        try:
            while select.select([self._fd], [], [], 0)[0]:
                chunk = os.read(self._fd, 4096)
                if not chunk:
                    self._fd = None  # EOF: stop polling, keep the last command.
                    if self._buffer:
                        command = self._parse(self._buffer)
                        if command is not None:
                            latest = command
                        self._buffer = b""
                    break
                self._buffer += chunk
                while b"\n" in self._buffer:
                    line, self._buffer = self._buffer.split(b"\n", 1)
                    command = self._parse(line)
                    if command is not None:
                        latest = command
        except (OSError, ValueError):
            self._fd = None
        return latest

    @staticmethod
    def _parse(line: bytes) -> tuple[float, float, float] | None:
        if not line.strip():
            return None
        try:
            values = tuple(float(part) for part in line.decode().split())
            if len(values) != 3 or not all(math.isfinite(value) for value in values):
                raise ValueError
        except (UnicodeError, ValueError):
            print("Invalid command. Enter three finite numbers: vx vy yaw_rate.", flush=True)
            return None
        vx, vy, yaw_rate = values
        print(f"Velocity command: vx={vx:g}, vy={vy:g}, yaw_rate={yaw_rate:g}", flush=True)
        return vx, vy, yaw_rate
