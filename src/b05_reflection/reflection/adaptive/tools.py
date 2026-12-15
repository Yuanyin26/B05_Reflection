"""Task-neutral candidate probes, including context-dependent joint edits."""

from __future__ import annotations

import copy
import math

from ..budget import BudgetExhausted
from ...memory.reflections import COMPONENTS
from .evaluation import TaskEvaluator
from .protocol import TEXT, array, obj, validate


def segments(path: str) -> tuple[str, ...]:
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("Edits require a nonempty JSON Pointer path")
    values = path[1:].split("/")
    for value in values:
        if "~" in value.replace("~0", "").replace("~1", ""):
            raise ValueError("Invalid JSON Pointer escape")
    return tuple(value.replace("~1", "/").replace("~0", "~") for value in values)


def apply_edits(solution: dict, changes: list[dict]) -> dict:
    result = copy.deepcopy(solution)
    paths = [segments(change["path"]) for change in changes]
    for index, path in enumerate(paths):
        if any(path[:len(other)] == other or other[:len(path)] == path for other in paths[:index]):
            raise ValueError("Joint edits overlap; an unambiguous combination is required")
    for change, path in zip(changes, paths):
        parent = result
        for key in path[:-1]:
            parent = _read(parent, key)
        key = path[-1]
        _read(parent, key)  # Replacements cannot create fields or resize collections.
        if isinstance(parent, list):
            parent[int(key)] = copy.deepcopy(change["value"])
        else:
            parent[key] = copy.deepcopy(change["value"])
    return result


def _read(parent, key):
    if isinstance(parent, list):
        if not key.isdigit() or str(int(key)) != key or int(key) >= len(parent):
            raise ValueError("Edit index is out of range or noncanonical")
        return parent[int(key)]
    if not isinstance(parent, dict) or key not in parent:
        raise ValueError("Edit path does not exist")
    return parent[key]


def merge_solutions(base, variants):
    """Merge literal deltas relative to one base, refusing overlapping choices."""
    def differences(first, second, path=()):
        if type(first) is type(second) and isinstance(first, dict) and first.keys() == second.keys():
            return {p: v for key in first for p, v in differences(first[key], second[key], path + (key,)).items()}
        if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
            return {p: v for i, value in enumerate(first) for p, v in differences(value, second[i], path + (i,)).items()}
        return {} if type(first) is type(second) and first == second else {path: copy.deepcopy(second)}

    changes = {}
    for variant in variants:
        for path, value in differences(base, variant).items():
            for previous, old in changes.items():
                if path[:len(previous)] == previous or previous[:len(path)] == path:
                    if path != previous or type(value) is not type(old) or value != old:
                        raise ValueError("Conflicting candidate changes at /" + "/".join(map(str, path)))
            changes[path] = value
    result = copy.deepcopy(base)
    for path, value in changes.items():
        if not path:
            result = copy.deepcopy(value)
            continue
        parent = result
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = copy.deepcopy(value)
    return result


class Toolbox:
    def __init__(self, adapter, evaluator: TaskEvaluator, request, budget):
        self.adapter, self.evaluator, self.request, self.budget = adapter, evaluator, request, budget
        self.history = []
        # Values are arbitrary JSON; the environment still validates the resulting solution.
        edit = obj({"path": TEXT, "value": {}})
        self.catalog = {
            "report_missing_tool": {
                "description": "Record a capability needed for your planned verification but absent from the advertised catalog. This creates a pending implementation request only; it executes nothing and does not add a tool. Do not generate or run code as a substitute.",
                "arguments": obj({"capability": TEXT, "reason": TEXT, "inputs": TEXT, "expected_output": TEXT})},
            "merge_candidates": {
                "description": "Combine only the listed known candidate IDs by merging their literal differences relative to base_candidate_id (null means current committed base). Identical changes deduplicate; overlapping incompatible changes reject the whole merge. The complete merged solution is revalidated and scored. Individual gains do not imply joint gain. Does not enumerate combinations or select a candidate.",
                "arguments": obj({"candidate_ids": {"type": "array", "items": TEXT, "minItems": 2, "maxItems": 8}})},
            "evaluate_candidate": {"description": "Check and evaluate a hypothetical complete solution without applying it.",
                                   "arguments": obj({"solution": adapter.solution_schema(request.task)})},
            "check_constraints": {"description": "Check a complete solution against this task's declared constraints without applying or scoring it.",
                                  "arguments": obj({"solution": adapter.solution_schema(request.task)})},
            "compare_candidates": {"description": "Evaluate two complete solutions and report their differences and adapter-defined comparison. Does not choose either solution.",
                                   "arguments": obj({"first": adapter.solution_schema(request.task), "second": adapter.solution_schema(request.task)})},
            "calculate": {"description": "Perform bounded finite arithmetic; no arbitrary code execution.",
                          "arguments": obj({"operation": {"type": "string", "enum": ["sum", "product", "difference", "ratio"]},
                                            "values": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 128}})},
            "probe_interaction": {"description": "Test first edits, second edits, and their joint replacement against the same current solution. Paths use JSON Pointer. At most three uncached environment evaluations. The interaction is local to this base and metric, not a causal certificate.",
                                  "arguments": obj({"first_changes": array(edit, 8), "second_changes": array(edit, 8)})},
        }
        supports_joint = getattr(adapter, "supports_interaction_probe", lambda task: False)
        if not supports_joint(request.task):
            self.catalog.pop("probe_interaction")
        allowed = getattr(adapter, "builtin_tools", tuple(self.catalog))
        self.catalog = {name: item for name, item in self.catalog.items() if name in allowed}
        for name, item in self.catalog.items():
            item.update({"scope": "task_independent", "requires_base": name in {"probe_interaction", "merge_candidates"},
                         "applicability": "Requires an adapter-defined solution schema, constraints and evaluation; no universal correctness claim."})
        domain_tools = adapter.tools(request.task)
        if set(domain_tools).intersection(self.catalog):
            raise ValueError("Task tool names collide with built-in tools")
        for name, item in domain_tools.items():
            self.catalog[name] = {**copy.deepcopy(item), "scope": "task_specific", "namespace": adapter.namespace}
        initial_tools = getattr(adapter, "baseline_tools", None)
        self.baseline_catalog = initial_tools(request.task, self.catalog) if initial_tools else dict(self.catalog)
        if request.graph is not None:
            arguments = obj({"focus": {"type": "string", "enum": ["all", *COMPONENTS]}})
            description = "Retrieve past observations for this task family. Mixed outcomes require new tests. No automatic decisions."
            if request.graph.scenario:
                arguments = {"anyOf": [arguments, obj({"focus": {"type": "string", "enum": ["replay"]},
                                                       "step": {"type": "integer", "minimum": 1,
                                                                "maximum": len(request.task["frames"])}})]}
                description += " For replay supply step to inspect historical observations of this scenario."
            self.catalog["query_knowledge"] = {"scope": "task_independent", "description": description,
                                               "arguments": arguments}

    def run(self, tool: dict, best: dict | None, number: int, index: int, *, candidate_solutions=None) -> dict:
        self.budget.consume("tool")
        record = {"id": f"tool:{number}:{index}", "request": copy.deepcopy(tool), "status": "failed"}
        result = {"candidates": []}
        try:
            name, arguments = tool["name"], tool["arguments"]
            catalog = self.baseline_catalog if number == 0 else self.catalog
            if name not in catalog:
                raise ValueError("Unknown tool")
            validate(arguments, catalog[name]["arguments"], "arguments")
            if name not in self.catalog:
                result = self.adapter.invoke_baseline(self.request.task, self.request.constraints, name, arguments)
            elif name == "query_knowledge":
                result["observations"] = {"records": self.request.graph.query(**arguments)}
            elif name == "report_missing_tool":
                result["observations"] = {"request": copy.deepcopy(arguments), "status": "implementation_pending",
                                          "executed": False, "tool_added": False}
            elif name == "merge_candidates":
                identifiers = arguments["candidate_ids"]
                if best is None or len(set(identifiers)) != len(identifiers):
                    raise ValueError("A merge needs a complete base and distinct candidate IDs")
                if candidate_solutions is None or any(key not in candidate_solutions for key in identifiers):
                    raise ValueError("Merge cites an unknown candidate ID")
                variants = [candidate_solutions[key] for key in identifiers]
                for value in [best, *variants]:
                    violations = self.adapter.check_constraints(self.request.task, value, self.request.constraints)
                    if violations:
                        raise ValueError("Invalid merge input: " + "; ".join(violations))
                merged = merge_solutions(best, variants)
                evaluation = self.evaluator.evaluate(merged)
                result.update({"observations": {"merged_candidate_ids": identifiers,
                                                "scope": "Literal simultaneous merge, scored independently; no additive-gain assumption or automatic adoption."},
                               "evaluation": self.evaluator.compact(evaluation), "candidates": [merged]})
            elif name == "evaluate_candidate":
                evaluation = self.evaluator.evaluate(arguments["solution"])
                result.update({"evaluation": self.evaluator.compact(evaluation), "candidates": [evaluation["solution"]]})
            elif name == "check_constraints":
                result["observations"] = {"constraint_violations": self.adapter.check_constraints(
                    self.request.task, arguments["solution"], self.request.constraints)}
            elif name == "compare_candidates":
                first = self.evaluator.evaluate(arguments["first"])
                second = self.evaluator.evaluate(arguments["second"])
                result.update({"observations": {"first": self.evaluator.compact(first), "second": self.evaluator.compact(second),
                                                "changes": self.adapter.compare(self.request.task, arguments["first"], arguments["second"]),
                                                "assessment": self.evaluator.assess(first, second)},
                               "candidates": [arguments["first"], arguments["second"]]})
            elif name == "calculate":
                values, operation = arguments["values"], arguments["operation"]
                if any(not math.isfinite(value) for value in values):
                    raise ValueError("Arithmetic inputs must be finite")
                if operation in {"difference", "ratio"} and len(values) != 2:
                    raise ValueError("Difference and ratio require exactly two values")
                if operation == "sum":
                    value = math.fsum(values)
                elif operation == "product":
                    value = math.prod(values)
                elif operation == "difference":
                    value = values[0] - values[1]
                else:
                    value = values[0] / values[1]
                if not math.isfinite(value):
                    raise ValueError("Arithmetic result must be finite")
                result["observations"] = {"value": value}
            elif name == "probe_interaction":
                if best is None:
                    raise ValueError("An interaction probe requires a current or explicitly referenced candidate")
                first, second = arguments["first_changes"], arguments["second_changes"]
                if not first or not second:
                    raise ValueError("Interaction probes need two nonempty edit sets")
                combined = apply_edits(best, first + second)
                base = self.evaluator.evaluate(best)
                observations = {}
                for label, candidate in (("first", apply_edits(best, first)), ("second", apply_edits(best, second)), ("joint", combined)):
                    violations = self.adapter.check_constraints(self.request.task, candidate, self.request.constraints)
                    if violations:
                        observations[label] = {"constraint_violations": violations}
                    else:
                        value = self.evaluator.evaluate(candidate)
                        observations[label] = self.evaluator.compact(value)
                        result["candidates"].append(candidate)
                scores = [base.get("score")] + [observations[label].get("score") for label in ("first", "second", "joint")]
                interaction = scores[3] - scores[1] - scores[2] + scores[0] if all(type(v) in (int, float) for v in scores) else None
                result.update({"base": self.evaluator.compact(base), "observations": observations, "interaction": interaction,
                               "scope": "These edits at this base under the adapter's numerical metric; missing/invalid evaluations give no interaction estimate."})
            else:
                result = self.adapter.invoke(self.request.task, copy.deepcopy(best), name, copy.deepcopy(arguments), self.budget)
                if not isinstance(result, dict) or not isinstance(result.get("candidates", []), list):
                    raise ValueError("Task tools must return observations and optional candidate objects")
            record.update({"status": "succeeded", "result": result})
        except BudgetExhausted as exc:
            record.update({"error": str(exc), "partial_result": result})
            self.history.append(copy.deepcopy(record))
            raise
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
            record["error"] = str(exc)
        self.history.append(copy.deepcopy(record))
        return copy.deepcopy(record)
