"""Validate version 1 of the scenario JSON format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _require_object(value: object, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object")
    return value


def _require_array(value: object, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{location} must be an array")
    return value


def _require_id(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty string")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"{value} is not a valid JSON value")


def validate_scene(document: object) -> dict[str, Any]:
    scene = _require_object(document, "scene")
    version = scene.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("schema_version must be the integer 1")
    _require_id(scene.get("scenario_id"), "scenario_id")

    entity_ids: set[str] = set()
    for index, value in enumerate(_require_array(scene.get("entities"), "entities")):
        location = f"entities[{index}]"
        entity = _require_object(value, location)
        entity_id = _require_id(entity.get("id"), f"{location}.id")
        if entity_id in entity_ids:
            raise ValueError(f"{location}.id duplicates entity ID {entity_id!r}")
        entity_ids.add(entity_id)

    initial_state = _require_object(scene.get("initial_state"), "initial_state")
    for entity_id, attributes in initial_state.items():
        location = f"initial_state[{entity_id!r}]"
        if entity_id not in entity_ids:
            raise ValueError(f"{location} references an unknown entity")
        _require_object(attributes, location)
    missing_states = entity_ids - initial_state.keys()
    if missing_states:
        entity_id = min(missing_states)
        raise ValueError(f"initial_state[{entity_id!r}] is required")

    previous_step = 0
    for index, value in enumerate(_require_array(scene.get("events"), "events")):
        location = f"events[{index}]"
        event = _require_object(value, location)
        step = event.get("step")
        if type(step) is not int or step < 1:
            raise ValueError(f"{location}.step must be a positive integer")
        if step < previous_step:
            raise ValueError(f"{location}.step must be at least the previous step ({previous_step})")
        previous_step = step

        entity_id = _require_id(event.get("entity_id"), f"{location}.entity_id")
        if entity_id not in entity_ids:
            raise ValueError(f"{location}.entity_id references unknown entity {entity_id!r}")
        changes = _require_object(event.get("changes"), f"{location}.changes")
        if not changes:
            raise ValueError(f"{location}.changes must contain at least one field")

    return scene


def load_scene(path: str | Path) -> dict[str, Any]:
    """Read and validate a UTF-8 scene, raising ValueError for invalid data."""
    source = Path(path)
    try:
        with source.open(encoding="utf-8-sig") as handle:
            document = json.load(handle, parse_constant=_reject_constant)
        return validate_scene(document)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
