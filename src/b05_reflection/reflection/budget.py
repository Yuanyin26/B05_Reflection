"""One per-task budget shared by model calls, verification and evaluation."""

from __future__ import annotations

import time
from typing import Callable

from ..config import ReflectionConfig


class BudgetExhausted(RuntimeError):
    pass


class Budget:
    def __init__(self, settings: ReflectionConfig, *, clock: Callable[[], float] = time.perf_counter, started: float | None = None):
        self.settings = settings
        self.clock = clock
        self.started = clock() if started is None else started
        self.limits = {"llm": settings.max_llm_calls, "tool": settings.max_tool_calls, "environment": settings.max_environment_calls}
        self.used = dict.fromkeys(self.limits, 0)

    @property
    def deadline(self) -> float:
        return self.started + self.settings.time_budget_seconds

    def remaining_time(self) -> float:
        return max(0.0, self.deadline - self.clock())

    def check_time(self) -> None:
        if self.remaining_time() <= 0:
            raise BudgetExhausted("time_budget")

    def consume(self, kind: str) -> None:
        self.check_time()
        if self.used[kind] >= self.limits[kind]:
            raise BudgetExhausted(f"{kind}_budget")
        self.used[kind] += 1  # Failed attempts also consume a call.

    def snapshot(self) -> dict:
        return {"used": self.used.copy(), "limits": self.limits.copy(),
                "remaining": {name: limit - self.used[name] for name, limit in self.limits.items()},
                "remaining_seconds": self.remaining_time()}
