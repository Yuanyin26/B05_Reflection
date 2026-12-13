from fractions import Fraction
import contextlib
import importlib.util
import io
import itertools
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

from helpers import ROOT, assignments, barrier, choose, model, plan, query, run
from b05_reflection.llm import Completion
from b05_reflection.adaptive_runner import load_task
from b05_reflection.scheduling import exact_assignment_value
from b05_reflection.upper_bounds import certify_upper_bound, verify_upper_bound
from b05_reflection.config import ReflectionConfig
from b05_reflection.reflection.adaptive import AdaptiveReflectionController
from b05_reflection.reflection.adaptive.agent import DecisionAgent
from b05_reflection.reflection.adaptive.tools import merge_solutions
from b05_reflection.reflection.budget import Budget
from b05_reflection.reflection.contracts import ReflectionInput
from verify_adaptive_run import independent_upper


class BoundChecks(unittest.TestCase):
    def test_upper_bound_covers_exhaustive_optima_with_zero_one_and_fractional_probabilities(self):
        generator = random.Random(17)
        for n in range(1, 5):
            for _ in range(8):
                data = {"P": [[generator.choice([0, .05, .5, .8, .99, 1]) for _ in range(3)] for _ in range(n)], "v": [10, 20, 30]}
                _, task, _, _, _ = load_task(data)
                witness = certify_upper_bound(task)
                optimum = max(exact_assignment_value(task, targets) for targets in itertools.product(range(1, 4), repeat=n))
                self.assertLessEqual(optimum, Fraction.from_float(witness["upper_bound"]))
                self.assertEqual(independent_upper(data, witness), witness["upper_bound"])

    def test_early_stopped_relaxation_and_numeric_extremes_remain_valid_bounds(self):
        for data in [{"P": [[.9999999999999999, 0], [1e-200, .7]], "v": [1e10, 1]},
                     {"P": [[0, 0], [0, 0]], "v": [1, 2]},
                     {"P": [[1, .4], [0, 1]], "v": [0, 100]}]:
            _, task, _, _, _ = load_task(data)
            witness = certify_upper_bound(task, iterations=0, seconds=0)
            self.assertEqual(verify_upper_bound(task, witness), independent_upper(data, witness))
            for targets in itertools.product(range(1, 3), repeat=2):
                self.assertLessEqual(exact_assignment_value(task, targets), Fraction.from_float(witness["upper_bound"]))

    def test_value_and_score_use_one_candidate_independent_bound_without_move_hints(self):
        out = run([model(), query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)])}), choose("candidate:2"), plan()])
        upper = out["upper_bound_certificate"]["upper_bound"]
        self.assertAlmostEqual(out["initial_score"], 161 / upper)
        self.assertAlmostEqual(out["final_score"], 176 / upper)
        self.assertAlmostEqual(out["score_improvement"], 15 / upper)
        for call in out["model_calls"]:
            content = json.loads(call["messages"][-1]["content"])
            self.assertEqual(content["task"]["quality_reference"]["upper_bound"], upper)
            self.assertNotIn("weights", content["task"]["quality_reference"])
        self.assertEqual(out["execution_statistics"]["numeric_neighbor_evaluations"], 0)


class WorkflowChecks(unittest.TestCase):
    def test_experiment_and_analysis_work_without_any_previous_local_run(self):
        spec = importlib.util.spec_from_file_location("portable_stress_runner", ROOT / "experiments/run_actions_stress.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        class ScriptedClient:
            def __init__(self, *args):
                self.responses = iter([model(), plan(selection={"candidate_id": None, "solution": {"results": [2, 2, 1, 3, 4]}}), plan(), plan()])
            def validate_configuration(self):
                pass
            def complete(self, messages, schema, *, timeout_seconds):
                return Completion(json.dumps(next(self.responses)), {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, model="scripted-test-no-network")
        with tempfile.TemporaryDirectory(prefix="b05-portable-test-") as directory:
            parent = Path(directory).resolve()
            self.assertTrue(parent.is_relative_to(Path(tempfile.gettempdir()).resolve()))
            output = parent / "experiment"
            with patch.object(runner, "ChatClient", ScriptedClient), patch.object(sys, "argv", ["run_actions_stress.py", "--out-dir", str(output), "--cases", "scene3_4_5_4.json"]), patch.dict(os.environ, {"LLM_MODEL": "qwen3.8-27b"}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 0)
                import analyze_actions_stress
                analyze_actions_stress.main(output)
            analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
            self.assertIsNone(analysis["summary"]["previous_mean_fraction_optimum"])
            self.assertIsNone(json.loads((output / "provenance/comparison.json").read_text(encoding="utf-8")))
            self.assertEqual(analysis["cases"][0]["final"], 176)

    def test_generic_merge_preserves_json_types_and_rejects_conflicting_typed_values(self):
        base = {"flag": True, "count": 0}
        merged = merge_solutions(base, [{"flag": 1, "count": 0}, {"flag": True, "count": 2}])
        self.assertIs(type(merged["flag"]), int)
        self.assertEqual(merged["count"], 2)
        with self.assertRaises(ValueError):
            merge_solutions(base, [{"flag": 1, "count": 0}, {"flag": 1.0, "count": 0}])

    def test_deadline_reserves_a_commit_and_stops_before_an_unfinishable_provider_call(self):
        for elapsed in [150, 170]:
            adapter, task, initial, constraints, evaluation = load_task(barrier())
            settings = ReflectionConfig.from_settings({"max_rounds": 3, "max_no_progress": 3, "time_budget_seconds": 180})
            now = [0.0]
            budget = Budget(settings, clock=lambda: now[0])
            requests = []
            def complete(stage, number, messages, schema, timeout):
                if stage == "task_analysis":
                    now[0] = elapsed
                    return json.dumps(model())
                payload = json.loads(messages[-1]["content"])
                self.assertEqual(payload["tools"], {})
                requests.append(payload)
                return json.dumps(choose("candidate:1"))
            with patch.object(DecisionAgent, "response_reserve", return_value=20):
                output = AdaptiveReflectionController(adapter, settings).run(
                    ReflectionInput(task, constraints, initial, evaluation_config=evaluation, budget=budget), complete)
            self.assertEqual(output["status"], "partial" if elapsed == 170 else "succeeded")
            self.assertEqual(output["final_value"], 161)
            self.assertEqual(output["execution_statistics"]["tool_calls"], 0)
            if elapsed == 170:
                self.assertEqual(output["reflection_execution"]["state"], "skipped")
                self.assertFalse(requests)
                self.assertEqual(output["termination_reason"], "time_budget_response_reserve")
            else:
                self.assertTrue(requests)

    def test_all_greedy_rules_orders_and_allocations_are_supplied_before_first_analysis(self):
        out = run([model(), plan()])
        reference = out["baseline_reference"]
        self.assertEqual([x["order"] for x in reference["greedy_candidates"]], ["regret_desc", "strength_desc", "input"])
        self.assertEqual([x["objective_value"] for x in reference["greedy_candidates"]], [161, 156.8, 149.04])
        self.assertTrue(all(x["ordering_rule"] and len(x["resource_order"]) == 5 for x in reference["greedy_candidates"]))
        for call in out["model_calls"]:
            self.assertEqual(json.loads(call["messages"][-1]["content"])["baseline_reference"], reference)

    def test_requested_marginals_measure_both_directions_without_changing_the_base(self):
        out = run([model(), query("measure_marginals", {"resource_ids": [4, 5], "target_ids": [3, 4]}), plan()])
        receipt = out["decision_history"][0]["steps"][0]["tools"][0]
        measured = receipt["result"]["observations"]["measurements"]
        self.assertAlmostEqual(measured[0]["withdrawal_loss"], 6.4)
        self.assertAlmostEqual(measured[0]["destinations"][0]["insertion_gain_after_withdrawal"], 2.97)
        self.assertAlmostEqual(measured[0]["destinations"][0]["net_single_reassignment_gain"], -3.43)
        self.assertAlmostEqual(measured[1]["withdrawal_loss"], 57)
        self.assertAlmostEqual(measured[1]["destinations"][1]["insertion_gain_after_withdrawal"], 19)
        self.assertEqual(out["final_solution"], barrier()["initial_solution"])
        self.assertEqual(out["execution_statistics"]["environment_calls"], 1)

    def test_two_losing_candidates_can_be_explicitly_merged_into_a_winning_candidate(self):
        separate = plan(verification_requests=[
            {"name": "evaluate_actions", "arguments": {"assignments": assignments([(4, 3)])}, "purpose": "first test"},
            {"name": "evaluate_actions", "arguments": {"assignments": assignments([(5, 4)])}, "purpose": "second test"}])
        out = run([model(), separate, query("merge_candidates", {"candidate_ids": ["candidate:2", "candidate:3"]}), choose("candidate:4"), plan()])
        self.assertEqual(out["final_value"], 176)
        self.assertEqual(out["final_solution"]["results"], [2, 2, 1, 3, 4])
        self.assertEqual(out["execution_statistics"]["environment_calls"], 4)

    def test_oversized_marginal_queries_are_rejected_without_silent_truncation(self):
        document = {"task_type": "scheduling", "problem": {"P": [[.5] * 17 for _ in range(17)], "v": [1] * 17},
                    "initial_solution": {"results": [1] * 17}}
        out = run([model(), query("measure_marginals", {"resource_ids": list(range(1, 18)), "target_ids": list(range(1, 18))}), plan()], document)
        tool = out["decision_history"][0]["steps"][0]["tools"][0]
        self.assertEqual(tool["status"], "failed")
        self.assertIn("256", tool["error"])
        self.assertEqual(out["final_solution"], document["initial_solution"])

    def test_individually_profitable_changes_are_rescored_and_inferior_merge_cannot_be_committed(self):
        document = {"task_type": "scheduling", "problem": {"P": [[.5, 0, .6], [0, .5, .6]], "v": [100] * 3}, "initial_solution": {"results": [1, 2]}}
        separate = plan(verification_requests=[
            {"name": "evaluate_actions", "arguments": {"assignments": assignments([(1, 3)], document)}, "purpose": "first"},
            {"name": "evaluate_actions", "arguments": {"assignments": assignments([(2, 3)], document)}, "purpose": "second"}])
        out = run([model(), separate, query("merge_candidates", {"candidate_ids": ["candidate:2", "candidate:3"]}),
                   choose("candidate:4"), choose("candidate:2"), plan()], document)
        self.assertEqual([x["evaluation"]["metrics"]["objective_value"] for x in out["candidate_registry"]], [100, 110, 110, 84])
        self.assertEqual(out["final_value"], 110)
        self.assertTrue(any("highest-scoring" in c.get("protocol_error", "") for c in out["model_calls"]))

    def test_conflicting_merges_fail_atomically_and_missing_capabilities_are_queued_only(self):
        separate = plan(verification_requests=[
            {"name": "evaluate_actions", "arguments": {"assignments": assignments([(4, 3)])}, "purpose": "a"},
            {"name": "evaluate_actions", "arguments": {"assignments": assignments([(4, 2)])}, "purpose": "b"}])
        missing = {"capability": "domain-specific certificate", "reason": "Cannot verify a proposed relation", "inputs": "relation and observations", "expected_output": "checked result"}
        out = run([model(), separate, query("merge_candidates", {"candidate_ids": ["candidate:2", "candidate:3"]}), choose("candidate:1"),
                   query("report_missing_tool", missing), choose("candidate:1"), plan()])
        tool = out["decision_history"][0]["steps"][1]["tools"][0]
        self.assertEqual(tool["status"], "failed")
        self.assertIn("Conflicting", tool["error"])
        self.assertEqual(out["final_value"], 161)
        self.assertEqual(out["missing_tool_requests"][0]["capability"], missing["capability"])
        self.assertEqual(out["execution_statistics"]["environment_calls"], 3)

    def test_prior_models_complete_plans_and_outcomes_remain_visible_in_the_next_round(self):
        changed_model = model()
        changed_model["decomposition"][0]["question"] = "Compare insertion gain and withdrawal loss"
        first = query("measure_marginals", {"resource_ids": [4], "target_ids": [3]})
        first["model_revision"] = changed_model
        out = run([model(), first, choose("candidate:1"), plan()], max_no_progress=3)
        later = next(json.loads(c["messages"][-1]["content"]) for c in out["model_calls"] if c["round"] == 2)
        self.assertEqual(len(later["task_model_history"]), 2)
        self.assertEqual(later["history"][0]["decision_refs"], [{"round": 1, "step": 1}, {"round": 1, "step": 2}])
        self.assertEqual(later["history"][0]["tool_ids"], ["tool:1:1"])
        self.assertNotIn("decision_event", later["history"][0])
        self.assertEqual({key: value for key, value in later["working_memory"]["decisions"][0].items() if key not in {"round", "step"}}, first)
        self.assertEqual(later["working_memory"]["decisions"][0]["verification_requests"], first["verification_requests"])
        self.assertIn("tool:1:1", later["working_memory"]["observations"])


if __name__ == "__main__":
    unittest.main()
