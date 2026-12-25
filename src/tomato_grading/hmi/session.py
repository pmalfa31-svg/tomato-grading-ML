"""Simulated belt behind the operator interface."""

from __future__ import annotations

import ctypes
import random
import threading
from collections.abc import Collection, Sequence
from typing import Any

from tomato_grading.data import ENCODER_MODULUS, GRADES
from tomato_grading.embedded import VALVE_DISTANCE, RecordedFruit, Sorter

PITCH = 400
"""Encoder counts between two fruits."""
VIEW = (-300, 400)
"""Part of the belt shown on the page, in counts from the sensor."""
MAX_COUNTS = 400
"""Largest movement in one request."""


class Session:
    """Moves the recorded fruits, in a fixed random order, past the compiled sorter."""

    def __init__(
        self,
        library: ctypes.CDLL,
        fruits: Sequence[RecordedFruit],
        thresholds: Sequence[float],
        accepted: Collection[int] = (3, 4),
    ) -> None:
        self._fruits = [f for f in fruits if f.assigned_grade is not None]
        random.Random(0).shuffle(self._fruits)
        self._thresholds = list(thresholds)
        self._accepted = set(accepted)
        self._sorter = Sorter(library, self._accepted)
        self._count = 0
        self._decided: dict[int, dict[str, Any]] = {}
        self._last: dict[str, Any] | None = None
        self._by_grade = [0] * len(GRADES)
        self._lock = threading.Lock()

    def _fruit(self, index: int) -> RecordedFruit:
        return self._fruits[index % len(self._fruits)]

    def _step(self) -> None:
        """Move the belt by one encoder count and deliver the readings taken there."""
        index, position = divmod(self._count, PITCH)
        encoder = self._count % ENCODER_MODULUS
        fruit = self._fruit(index)
        readings: list[tuple[int, ...] | None] = [
            r[1:] for r in fruit.readings if r[0] == position
        ]
        for reading in readings or [None]:
            decision = self._sorter.update(encoder, reading)
            if decision is None:
                continue
            self._last = self._decided[index] = {
                "number": index + 1,
                "grade": decision.grade,
                "redness": decision.redness,
                "eject": decision.eject,
                "assigned": fruit.assigned_grade,
            }
            if decision.grade >= 0:
                self._by_grade[decision.grade] += 1
        self._count += 1

    def _belt(self) -> list[dict[str, Any]]:
        """Return the visible fruits; ``position`` is that of the leading edge."""
        now = self._count - 1
        first = max(0, (now - VIEW[1]) // PITCH - 1)
        fruits = []
        for index in range(first, (now - VIEW[0]) // PITCH + 1):
            position = now - index * PITCH
            length = self._fruit(index).length
            if position - length > VIEW[1]:
                continue
            decision = self._decided.get(index)
            fruits.append(
                {
                    "number": index + 1,
                    "position": position,
                    "length": length,
                    "grade": decision["grade"] if decision else None,
                    "eject": decision["eject"] if decision else None,
                }
            )
        return fruits

    def _state(self) -> dict[str, Any]:
        return {
            "grades": list(GRADES),
            "thresholds": self._thresholds,
            "view": list(VIEW),
            "valve_distance": VALVE_DISTANCE,
            "encoder": max(0, self._count - 1) % ENCODER_MODULUS,
            "valve_open": self._sorter.valve_open,
            "belt": self._belt(),
            "last": self._last,
            "accepted": sorted(self._accepted),
            "counters": self._sorter.counters,
            "by_grade": self._by_grade,
        }

    def state(self) -> dict[str, Any]:
        """Return everything the page shows."""
        with self._lock:
            return self._state()

    def advance(self, counts: int) -> dict[str, Any]:
        """Move the belt by a number of encoder counts."""
        if not 1 <= counts <= MAX_COUNTS:
            raise ValueError(f"counts must be between 1 and {MAX_COUNTS}")
        with self._lock:
            for _ in range(counts):
                self._step()
            oldest = self._count // PITCH - 2
            self._decided = {i: d for i, d in self._decided.items() if i >= oldest}
            return self._state()

    def set_accepted(self, accepted: Collection[int]) -> dict[str, Any]:
        """Change the grades that stay on the belt; it applies to the next decisions."""
        with self._lock:
            self._sorter.set_accepted_grades(accepted)
            self._accepted = set(accepted)
            return self._state()

    def reset_counters(self) -> dict[str, Any]:
        """Set all counters to zero; the belt is not affected."""
        with self._lock:
            self._sorter.reset_counters()
            self._by_grade = [0] * len(GRADES)
            return self._state()
