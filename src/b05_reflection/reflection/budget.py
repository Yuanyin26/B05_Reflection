"""One per-task budget shared by model calls, verification and evaluation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable

from ..config import ReflectionConfig


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class TokenLedger:
    """Local admission accounting. The runner processes cases sequentially."""

    limit: int | None
    known: int = 0
    unreported: int = 0
    unknown_calls: int = 0

    def check(self, reserve, scope):
        if self.limit is not None and self.known + self.unreported + reserve > self.limit:
            raise BudgetExhausted(scope + "_token_budget")

    def record(self, usage, reserve):
        value = usage.get("total_tokens")
        if type(value) is not int and all(type(usage.get(k)) is int for k in ("prompt_tokens", "completion_tokens")):
            value = usage["prompt_tokens"] + usage["completion_tokens"]
        if type(value) is int and value > 0:
            self.known += value
        else:
            self.unreported += reserve
            self.unknown_calls += 1

    def snapshot(self):
        return {"limit": self.limit, "known": self.known, "unknown_calls": self.unknown_calls,
                "unreported_reserve": self.unreported,
                "remaining": None if self.limit is None else max(0, self.limit - self.known - self.unreported)}


class Budget:
    def __init__(self, settings: ReflectionConfig, *, clock: Callable[[], float] = time.perf_counter,
                 started: float | None = None, batch_tokens=None, output_limit=8192, send_schema=False):
        self.settings = settings
        self.clock = clock
        self.started = clock() if started is None else started
        self.limits = {"llm": settings.max_llm_calls, "tool": settings.max_tool_calls, "environment": settings.max_environment_calls}
        self.used = dict.fromkeys(self.limits, 0)
        self.tokens = TokenLedger(settings.max_case_tokens)
        self.batch_tokens = batch_tokens or TokenLedger(settings.max_batch_tokens)
        self.output_limit, self.send_schema = output_limit, send_schema

    def admit_model(self, messages, schema):
        # Conservative proxy without a vendor tokenizer. Account for the optional
        # second copy of the schema sent by strict-JSON providers and reply capacity.
        envelope = [messages, schema] if self.send_schema else messages
        reserve = len(json.dumps(envelope, ensure_ascii=False).encode("utf-8")) + 512 + self.output_limit
        self.tokens.check(reserve, "case")
        self.batch_tokens.check(reserve, "batch")
        self.consume("llm")
        return reserve

    def account_model(self, usage, reserve):
        self.tokens.record(usage, reserve)
        self.batch_tokens.record(usage, reserve)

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
                "remaining_seconds": self.remaining_time(), "case_tokens": self.tokens.snapshot(),
                "batch_tokens": self.batch_tokens.snapshot()}
