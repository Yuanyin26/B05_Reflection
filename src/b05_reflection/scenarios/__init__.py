"""Load and validate versioned scenario data."""

from .validate import load_scene

REMATCH_SCENARIO_SETS = ("public-beacon-command", "battlefield-command-exercise")

__all__ = ["load_scene", "REMATCH_SCENARIO_SETS"]
