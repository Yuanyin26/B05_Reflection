"""Two task families using the same adaptive reflection kernel."""

from __future__ import annotations

import ast
import copy
import math
import operator
from fractions import Fraction

from .reflection.adaptive.protocol import TEXT, array, obj
from .assignment_actions import apply_assignment_plan, assignment_plan_schema
from .baseline import greedy_portfolio
from .dispatch import dispatch, dispatch_tool
from .reflection.scheduling_adapter import SchedulingAdapter
from .scheduling import EPSILON, exact_assignment_value
from .upper_bounds import certify_upper_bound


class SchedulingTaskAdapter(SchedulingAdapter):
    namespace = "pv_assignment.v1"
    builtin_tools = ("evaluate_candidate", "check_constraints", "compare_candidates", "calculate",
                     "merge_candidates", "report_missing_tool")

    def upper_certificate(self, task):
        if getattr(self, "_bound_task", None) is not task:
            self._upper_certificate = certify_upper_bound(task)
            self._bound_task = task
        return copy.deepcopy(self._upper_certificate)

    def describe(self, task):
        upper = self.upper_certificate(task)["upper_bound"]
        return {**super().describe(task), "task_type": self.namespace,
                "instruction": "Maximize the given expected service value. Each resource has exactly one task; multiple resources may share a task. The complete, untruncated P matrix and v vector are provided in problem. Matrix rows/columns are in input order; resource and target IDs in actions/results start at 1. Assess the full problem together with the supplied baseline.",
                "problem": {"P": [list(row) for row in task.P], "v": list(task.v)},
                "objective": "sum_j v[j] * (1 - product_(i assigned j)(1 - P[i,j]))",
                "quality_reference": {"upper_bound": upper, "score": "F / U; if U=0 all feasible values are zero and score=1",
                                      "fixed_for_task": True, "scope": "F <= F* <= U. U need not be attainable; the gap is not promised improvement."},
                "reasoning_guidance": "先解构矩阵中的资源能力、目标价值、替代与共享关系。对选择同时考虑加入目标的边际增量、撤出原目标的价值减量。为不同子问题提出具体假设，保持划分直到证据否定它；联合修改需整批验证。评分器只返回F/U及差距，不提供下一步修改建议。",
                "evaluation_scope": "Exact decimal-rational objective, normalized by a fixed input-only certified upper bound; no claim that U is attainable."}

    def baseline_reference(self, task, solution, constraints, metadata):
        reference = copy.deepcopy(metadata)
        if "greedy_candidates" not in reference:
            reference["greedy_candidates"] = greedy_portfolio(task, constraints)
        reference.setdefault("construction_rule", "For each advertised resource order, assign to argmax v[j]*q[j]*P[i,j], updating q after every assignment.")
        upper = self.upper_certificate(task)["upper_bound"]
        for item in reference["greedy_candidates"]:
            item["score"] = item["objective_value"] / upper if upper else 1.0
        reference["actual_baseline_solution"] = copy.deepcopy(solution)
        reference["actual_baseline_value"] = float(exact_assignment_value(task, solution["results"]))
        reference["actual_baseline_score"] = reference["actual_baseline_value"] / upper if upper else 1.0
        reference["scope"] = "Read-only reference strategies and allocations. The actual initial baseline is fixed; no strategy selection or hidden search occurs during reflection."
        return reference

    def evaluate(self, task, solution, evaluation_config):
        raw = super().evaluate(task, solution, evaluation_config)
        value = float(exact_assignment_value(task, solution["results"]))
        upper = self.upper_certificate(task)["upper_bound"]
        if value > upper:
            raise ValueError("Candidate value exceeds the certified upper bound; evaluation rejected")
        score = value / upper if upper else 1.0
        metrics = {"objective_value": value, "upper_bound": upper, "fraction_upper": score,
                   "gap_upper": upper - value, "gap_fraction_upper": 1 - score,
                   "scope": "Scalar candidate quality only; no move ranking or optimization advice."}
        if evaluation_config.get("max_probability_drop") is not None:
            metrics["target_success_probabilities"] = raw["metrics"]["target_success_probabilities"]
        return {"score": score, "metrics": metrics}

    def solution_schema(self, task):
        n, m = task.shape
        return obj({"results": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": m}, "minItems": n, "maxItems": n}})

    def compare(self, task, first, second):
        result = super().compare(task, first, second)
        return result

    def diagnostics(self, task, solution):
        return {"scope": "Supplied objective and constraints only; no host-selected moves or optimization hints.",
                "global_optimality": "not_verified_by_candidate_scores"}

    def assess(self, task, before, after, evaluation_config):
        guard = evaluation_config.get("max_probability_drop")
        if guard is not None and any(a - b > guard for a, b in zip(before["metrics"]["target_success_probabilities"], after["metrics"]["target_success_probabilities"])):
            return {"verdict": "worse", "verified": True, "reason": "submetric_guard"}
        delta = after["metrics"]["objective_value"] - before["metrics"]["objective_value"]
        return {"verdict": "improved" if delta > EPSILON else "worse" if delta < -EPSILON else "equivalent",
                "verified": True, "reason": "given_objective_with_fixed_upper_normalization",
                "delta": after["score"] - before["score"], "objective_delta": delta}

    def target_reached(self, task, evaluation, target):
        return evaluation["score"] >= target

    def baseline_tools(self, task, catalog):
        return {**{k: catalog[k] for k in ("read_data", "calculate", "check_constraints")},
                "dispatch_by_keys": dispatch_tool(task)}

    def invoke_baseline(self, task, constraints, name, arguments):
        if name != "dispatch_by_keys":
            raise ValueError("Unknown initial dispatch tool")
        solution = dispatch(task, constraints, arguments)
        return {"candidates": [solution], "observations": {"rows_dispatched": len(solution["results"])}}

    def tools(self, task):
        n, m = task.shape
        return {
            "read_data": {
                "description": "Read P cells, values and base assignments by 1-based IDs. At most 256 pairs. Empty target_ids reads assignments only. Data retained in known_facts.",
                "persistent_fields": ["input_data"],
                "arguments": obj({"resource_ids": array({"type": "integer", "minimum": 1, "maximum": n}, n),
                                  "target_ids": array({"type": "integer", "minimum": 1, "maximum": m}, m)})},
            "evaluate_actions": {
                "description": "Declare your chosen resource->target assignments, each with expected_probability copied from that exact input P cell. IDs start at 1; list each resource at most once; unlisted resources keep their base assignment. Incorrect probability premises reject the entire request and report the actual cells, without scoring or editing. The executor mechanically compiles exactly these destinations into withdraw/assign primitives on a private copy, then validates and scores the complete joint result. Zero-probability destinations and jointly beneficial changes are allowed. Inspect assignment_checks and the exact candidate feedback, then commit a candidate ID separately. No search, destination selection, extra edits or adoption. Empty assignments copies the base.",
                "arguments": obj({"assignments": assignment_plan_schema(task)})},
            "measure_marginals": {
                "description": "For only the resource IDs and target IDs you specify (at most 256 resource/target pairs per request), calculate withdrawal loss from its current target and insertion gain at each specified destination after withdrawal. Also returns their difference for this single-resource counterfactual. No sorting, best-target selection or edits. Joint changes can interact and must be evaluated together. Oversized requests are rejected, never truncated.",
                "arguments": obj({"resource_ids": array({"type": "integer", "minimum": 1, "maximum": n}, n),
                                  "target_ids": array({"type": "integer", "minimum": 1, "maximum": m}, m)})},
        }

    def invoke(self, task, solution, name, arguments, budget):
        if name == "evaluate_actions":
            edited = apply_assignment_plan(task, solution, arguments["assignments"])
            return {"observations": {key: value for key, value in edited.items() if key != "solution"},
                    "candidates": [edited["solution"]]}
        if name == "read_data":
            resources, targets = arguments["resource_ids"], arguments["target_ids"]
            self._ids(resources, len(task.P), len(task.P))
            self._ids(targets, len(task.v), len(task.v))
            if len(resources) * len(targets) > 256:
                raise ValueError(f"Requested {len(resources)} x {len(targets)} cells. Select a smaller rectangle of at most 256 pairs.")
            return {"observations": {
                "input_data": {"v": {str(j): task.v[j - 1] for j in targets},
                               "P": {str(i): {str(j): task.P[i - 1][j - 1] for j in targets} for i in resources}},
                "base_assignments": {str(i): solution["results"][i - 1] if solution else None for i in resources}}, "candidates": []}
        if name == "measure_marginals":
            resources, targets = arguments["resource_ids"], arguments["target_ids"]
            self._ids(resources, len(task.P), len(task.P))
            self._ids(targets, len(task.v), len(task.v))
            if len(resources) * len(targets) > 256:
                raise ValueError(f"Requested {len(resources)} x {len(targets)} = {len(resources)*len(targets)} pairs. "
                                 "Limit 256. Choose a smaller subset, e.g. at most 8 resources and 8 targets. Nothing executed.")
            if solution is None or self.check_constraints(task, solution, {}):
                raise ValueError("Marginal measurement requires a valid complete base")
            failures = [Fraction(1) for _ in task.v]
            for row, target in zip(task.P, solution["results"]):
                failures[target - 1] *= 1 - Fraction(str(row[target - 1]))
            measured = []
            for resource in resources:
                i, origin = resource - 1, solution["results"][resource - 1] - 1
                without = math.prod((1 - Fraction(str(row[origin])) for k, row in enumerate(task.P)
                                     if k != i and solution["results"][k] == origin + 1), start=Fraction(1))
                loss = Fraction(str(task.v[origin])) * (without - failures[origin])
                destinations = []
                for target in targets:
                    j = target - 1
                    gain = Fraction(str(task.v[j])) * (without if j == origin else failures[j]) * Fraction(str(task.P[i][j]))
                    destinations.append({"target_id": target, "probability": task.P[i][j],
                                         "insertion_gain_after_withdrawal": float(gain), "net_single_reassignment_gain": float(gain - loss)})
                measured.append({"resource_id": resource, "current_target": origin + 1,
                                 "withdrawal_loss": float(loss), "destinations": destinations})
            return {"observations": {"measurements": measured,
                                     "scope": "Requested counterfactual data at this fixed base; gains cannot be added across interacting joint edits."}, "candidates": []}
        raise ValueError("Unknown scheduling tool")

    def supports_interaction_probe(self, task):
        return len(task.P) >= 2


BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
       ast.Eq: operator.eq, ast.NotEq: operator.ne}
CALLS = {"abs": abs, "min": min, "max": max}


def expression_tree(expression: str, variables: list[str]):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 2000:
        raise ValueError("Expression must be a nonempty string of at most 2000 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError("Invalid expression syntax") from None
    nodes = list(ast.walk(tree))
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.BoolOp,
               ast.Compare, ast.IfExp, ast.Call, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
               *BINOPS, *CMP)
    if len(nodes) > 100 or any(not isinstance(node, allowed) for node in nodes):
        raise ValueError("Expression contains unsupported syntax or is too large")
    for node in nodes:
        if isinstance(node, ast.Name) and node.id not in variables and node.id not in CALLS:
            raise ValueError("Expression references an unknown name")
        if isinstance(node, ast.Constant) and (type(node.value) not in (int, float, bool) or abs(node.value) > 1e9):
            raise ValueError("Only bounded numerical and boolean constants are supported")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in CALLS or node.keywords or not 1 <= len(node.args) <= 8):
            raise ValueError("Only bounded abs/min/max calls are supported")
    return tree.body


def interpret(node, inputs):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return inputs[node.id]
    if isinstance(node, ast.BinOp):
        return BINOPS[type(node.op)](interpret(node.left, inputs), interpret(node.right, inputs))
    if isinstance(node, ast.UnaryOp):
        function = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}[type(node.op)]
        return function(interpret(node.operand, inputs))
    if isinstance(node, ast.IfExp):
        return interpret(node.body if interpret(node.test, inputs) else node.orelse, inputs)
    if isinstance(node, ast.BoolOp):
        result = interpret(node.values[0], inputs)
        for child in node.values[1:]:
            if isinstance(node.op, ast.And) and not result or isinstance(node.op, ast.Or) and result:
                return result
            result = interpret(child, inputs)
        return result
    if isinstance(node, ast.Compare):
        left = interpret(node.left, inputs)
        for operation, child in zip(node.ops, node.comparators):
            right = interpret(child, inputs)
            if not CMP[type(operation)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Call):
        return CALLS[node.func.id](*(interpret(arg, inputs) for arg in node.args))
    raise ValueError("Unsupported expression node")


def check_expression(task, solution):
    tree = expression_tree(solution["expression"], task["variables"])
    outcomes = []
    for test in task["tests"]:
        try:
            actual = interpret(tree, test["inputs"])
            if type(actual) not in (int, float, bool) or not math.isfinite(actual):
                raise ValueError("Expression must return a finite number or boolean")
            expected = test["expected"]
            passed = (type(actual) is bool and actual == expected) if type(expected) is bool else type(actual) is not bool and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
            outcomes.append({"inputs": test["inputs"], "expected": expected, "actual": actual, "passed": passed})
        except (ArithmeticError, ValueError, TypeError, KeyError) as exc:
            outcomes.append({"inputs": test["inputs"], "expected": test["expected"], "passed": False, "error": str(exc)})
    return outcomes


class ExpressionRepairAdapter:
    namespace = "expression_repair.v1"

    def describe(self, task):
        return {"task_type": self.namespace, "instruction": task["instruction"], "variables": task["variables"],
                "examples": task["tests"], "language": "One Python expression: arithmetic + - * / // %, comparisons, and/or/not, conditional expressions, abs/min/max. No statements, attributes, indexing, imports or other calls.",
                "evaluation_scope": "Pass fraction of supplied examples, not proof of correctness on all inputs. Held-out tests are unavailable to this adapter."}

    def solution_schema(self, task):
        return obj({"expression": TEXT})

    def check_constraints(self, task, solution, constraints):
        try:
            if constraints:
                raise ValueError("This adapter accepts no additional constraints")
            if not isinstance(solution, dict) or set(solution) != {"expression"}:
                raise ValueError("Solution must contain only expression")
            expression_tree(solution["expression"], task["variables"])
        except (ValueError, TypeError, KeyError) as exc:
            return [str(exc)]
        return []

    def evaluate(self, task, solution, evaluation_config):
        if evaluation_config:
            raise ValueError("Unsupported expression evaluation configuration")
        outcomes = check_expression(task, solution)
        passed = sum(item["passed"] for item in outcomes)
        return {"score": passed / len(outcomes), "metrics": {"passed": passed, "total": len(outcomes), "tests": outcomes},
                "scope": "supplied_examples_only"}

    def diagnostics(self, task, solution):
        return {"evaluation_scope": "supplied_examples_only", "hint": "Use test failures to form hypotheses about boundaries, missing interactions or arithmetic. Do not equate fitting examples with universal correctness."}

    def compare(self, task, first, second):
        return {"expression_changed": first != second, "before": first["expression"], "after": second["expression"]}

    def assess(self, task, before, after, evaluation_config):
        delta = after["score"] - before["score"]
        return {"verdict": "improved" if delta > 0 else "worse" if delta < 0 else "equivalent", "verified": True,
                "reason": "provided_test_pass_count", "scope": "supplied_examples_only", "delta": delta}

    def tools(self, task):
        return {}

    def supports_interaction_probe(self, task):
        return False  # A single expression string has no two independent replacement fields.

    def target_reached(self, task, evaluation, target):
        return evaluation["score"] >= target

    def invoke(self, task, solution, name, arguments, budget):
        raise ValueError("No expression-specific tools are registered")
