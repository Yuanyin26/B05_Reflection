"""Checks for the default P/v path, independent of any remote model."""

import copy
import json
import unittest
from unittest.mock import patch

from helpers import choose, model, plan, query, run, verifier
from b05_reflection.adaptive_runner import load_task
from b05_reflection.dispatch import dispatch


CASE = {"P": [[0.6, 0.9], [0.9, 0.6]], "v": [100, 100]}


def rule(*factors):
    return {"resource_priority": [{"weight": -1, "factors": ["resource_id"]}],
            "task_priority": [{"weight": 1, "factors": list(factors)}], "pins": []}


def batch(*factors):
    return {**query("dispatch_by_keys", rule(*factors)), "model_revision": model()}


class AgentBaselineTests(unittest.TestCase):
    def test_model_changes_the_initial_decision_through_arguments_alone(self):
        with patch("b05_reflection.baseline.build_baseline", side_effect=AssertionError), \
             patch("b05_reflection.adaptive_adapters.greedy_portfolio", side_effect=AssertionError):
            by_probability = run([batch("p"), choose("candidate:1")], CASE, max_rounds=0)
            by_column = run([batch("target_id"), choose("candidate:1")], CASE, max_rounds=0)
        self.assertEqual(by_probability["initial_solution"], {"results": [2, 1]})
        self.assertEqual(by_column["initial_solution"], {"results": [2, 2]})
        self.assertEqual(by_column["initial_source"], "agent_commit")
        self.assertFalse(by_column["reflection_history"])
        self.assertEqual(by_column["execution_statistics"]["baseline_llm_calls"], 2)
        verifier.verify_agent_commits(by_column, CASE)

    def test_replay_rejects_a_forged_decision_or_changed_tool_arguments(self):
        result = run([batch("p"), choose("candidate:1")], CASE, max_rounds=0)
        for key in ("phase", "tool", "rule"):
            modified = json.loads(json.dumps(result))
            if key == "phase":
                modified["initial_decision"]["phase"] = "reflection"
            elif key == "tool":
                modified["decision_history"][0]["steps"][0]["tools"][0]["request"]["arguments"] = rule("load")
            else:
                modified["baseline_reference"]["construction_request"]["arguments"] = rule("load")
            with self.assertRaises(ValueError):
                verifier.verify_agent_commits(modified, CASE)

    def test_missing_commit_does_not_adopt_the_materialized_plan(self):
        result = run([batch("p"), plan(), plan()], CASE, max_rounds=0)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["candidate_registry"]), 1)
        self.assertIsNone(result["initial_solution"])
        self.assertEqual(result["initial_source"], "uncommitted")

    def test_one_read_can_precede_batch_and_no_second_constructor_is_available(self):
        read = query("read_data", {"resource_ids": [1], "target_ids": [2]})
        result = run([{**read, "model_revision": model()}, batch("target_id"), choose("candidate:1"),
                      query("evaluate_actions", {"assignments": [{"resource_id": 2, "target_id": 1,
                                                                "expected_probability": 0.9}]}),
                      choose("candidate:2")], CASE, max_rounds=1)
        payloads = [json.loads(c["messages"][-1]["content"]) for c in result["model_calls"]]
        self.assertEqual(list(payloads[1]["tools"]), ["dispatch_by_keys"])
        self.assertFalse(payloads[2]["tools"])
        self.assertNotIn("dispatch_by_keys", payloads[3]["tools"])
        self.assertNotIn("greedy_candidates", payloads[3]["baseline_reference"])
        self.assertEqual(payloads[3]["baseline_solution"], {"results": [2, 2]})
        self.assertEqual(payloads[3]["baseline_reference"]["construction_request"]["arguments"], rule("target_id"))
        self.assertEqual(payloads[3]["task_model"], model())
        self.assertEqual(result["final_solution"], {"results": [2, 1]})
        feedback = result["working_memory"]["observations"]["tool:1:1"]["candidate_feedback"]["candidate:2"]
        self.assertAlmostEqual(feedback["score_delta_from_initial_baseline"], result["score_improvement"])
        verifier.verify_agent_commits(result, CASE)

    def test_invalid_arguments_and_pins_never_execute(self):
        _, task, *_ = load_task(CASE)
        valid = rule("p", "uncovered")
        pin = {"resource_id": 1, "target_id": 1}
        for args in (rule("missing"), rule(), {**valid, "task_priority": []},
                     {**valid, "pins": [pin, pin]}, {**valid, "pins": [{**pin, "resource_id": True}]},
                     {**valid, "pins": [{**pin, "target_id": 3}]},
                     {**valid, "task_priority": [{"weight": float("nan"), "factors": ["value"]}]}):
            with self.assertRaises(ValueError):
                dispatch(task, {}, args)
        with self.assertRaises(ValueError):
            dispatch(task, {"fixed_assignments": {"1": 2}}, {**valid, "pins": [pin]})
        self.assertEqual(dispatch(task, {"fixed_assignments": {"1": 1}}, valid), {"results": [1, 2]})

    def test_large_problem_uses_global_matrix_but_discloses_only_the_window(self):
        case = {"P": [[0.1] * 65 for _ in range(65)], "v": [1] * 65}
        case["P"][1][31] = 0.95  # Outside the sampled rows.
        original = copy.deepcopy(case)
        result = run([batch("p"), choose("candidate:1"), plan()], case, max_rounds=1)
        self.assertEqual(result["initial_solution"]["results"][1], 32)
        self.assertEqual(case, original)
        for call in result["model_calls"]:
            payload = json.loads(call["messages"][-1]["content"])
            self.assertIn("P_window", payload["task"]["problem"])
            self.assertNotIn("P", payload["task"]["problem"])
            self.assertNotIn("三种", call["messages"][-1]["content"])
        self.assertEqual(result["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
