"""Boundary between reflection, initial decisions, environment and knowledge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .budget import Budget
from ..memory.reflections import GraphSession


@dataclass
class ReflectionInput:
    task: Any
    constraints: dict
    initial_solution: dict | None
    environment_feedback: dict | None = None
    evaluation_config: dict = field(default_factory=dict)
    external_knowledge: list[dict] = field(default_factory=list)
    budget: Budget | None = None
    baseline_reference: dict = field(default_factory=dict)
    graph: GraphSession | None = None
