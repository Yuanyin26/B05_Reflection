import json
import unittest
from unittest.mock import patch

from helpers import ROOT, assignments, barrier, choose, model, plan, query, run
from b05_reflection.adaptive_runner import load_task
from b05_reflection.llm import Completion, ModelRequestError
from b05_reflection.reflection.adaptive.agent import merge_facts


READ = {"resource_ids": [1, 2, 3, 4, 5], "target_ids": [1, 2, 3, 4]}


class RuntimeChecks(unittest.TestCase):
    def test_misnested_metadata_is_normalized_without_changing_actions(self):
        proposal = query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)])})
        request = proposal["verification_requests"][0]
        request["arguments"]["purpose"] = request.pop("purpose")
        request["arguments"]["base_candidate_id"] = request.pop("base_candidate_id")
        output = run([model(), proposal, choose("candidate:2"), plan()])
        self.assertEqual(output["final_value"], 176)
        self.assertIn("format_normalized", output["model_calls"][1])
        self.assertEqual(json.loads(output["model_calls"][1]["response_text"]), proposal)

    def test_conflicting_metadata_is_not_silently_overridden(self):
        proposal = query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)]), "base_candidate_id": "candidate:999"})
        output = run([model(), proposal, plan()])
        self.assertEqual(output["final_value"], 161)
        self.assertIn("protocol_error", output["model_calls"][1])
        self.assertEqual(output["execution_statistics"]["tool_calls"], 0)

    def test_truncated_response_text_and_usage_are_preserved_without_execution(self):
        partial = Completion('{"decision":', {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}, finish_reason="length")
        output = run([ModelRequestError("Token limit", completion=partial)])
        self.assertEqual(output["status"], "partial")
        self.assertEqual(output["model_calls"][0]["response_text"], partial.text)
        self.assertEqual(output["execution_statistics"]["token_usage"]["total_tokens"], 5)
        self.assertEqual(output["execution_statistics"]["tool_calls"], 0)

    def test_full_matrix_and_fixed_baseline_are_visible_before_any_tool_and_after_improvement(self):
        document = barrier()
        output = run([model(), query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)])}), choose("candidate:2"), plan()])
        for call in output["model_calls"]:
            payload = json.loads(call["messages"][-1]["content"])
            self.assertEqual(payload["task"]["problem"], document["problem"])
            self.assertEqual(payload["baseline_solution"], document["initial_solution"])
            self.assertEqual(payload["baseline_evaluation"]["metrics"]["objective_value"], 161)
        first = json.loads(output["model_calls"][0]["messages"][-1]["content"])
        self.assertFalse(first["working_memory"]["observations"])
        last = json.loads(output["model_calls"][-1]["messages"][-1]["content"])
        self.assertEqual(last["current_solution"]["results"], [2, 2, 1, 3, 4])
        self.assertNotEqual(last["current_solution"], last["baseline_solution"])

    def test_matrix_rows_columns_and_zero_entries_are_not_summarized_or_truncated(self):
        problem = {"P": [[.5 if i == j else 0 for j in range(17)] for i in range(25)], "v": list(range(1, 18))}
        document = {"task_type": "scheduling", "problem": problem, "initial_solution": {"results": [1] * 25}}
        output = run([model(), plan()], document)
        first = json.loads(output["model_calls"][0]["messages"][-1]["content"])
        self.assertEqual(first["task"]["problem"], problem)
        self.assertEqual(len(first["task"]["problem"]["P"]), 25)
        self.assertEqual(len(first["task"]["problem"]["P"][-1]), 17)

    def test_known_facts_and_failed_tests_survive_steps_and_rounds(self):
        output = run([model(), query("read_data", READ), query("evaluate_actions", {"assignments": assignments([(5, 4)])}), choose("candidate:1"),
                      query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)])}), choose("candidate:3"), plan()])
        self.assertEqual((output["initial_value"], output["final_value"]), (161, 176))
        self.assertEqual(output["execution_statistics"]["environment_calls"], 3)
        for call in output["model_calls"][2:]:
            payload = json.loads(call["messages"][-1]["content"])
            self.assertEqual(payload["working_memory"]["known_facts"]["input_data"]["P"]["5"]["4"], .95)
        later = json.loads(output["model_calls"][4]["messages"][-1]["content"])["working_memory"]
        self.assertEqual(later["observations"]["tool:1:2"]["candidate_feedback"]["candidate:2"]["evaluation"]["metrics"]["objective_value"], 123)
        self.assertGreaterEqual(len(later["decisions"]), 3)

    def test_duplicate_reads_merge_without_losing_provenance(self):
        output = run([model(), query("read_data", READ), query("read_data", READ), plan()])
        memory = output["working_memory"]
        self.assertEqual(len(memory["known_facts"]["input_data"]["P"]), 5)
        self.assertEqual(len(memory["observations"]), 2)

    def test_conflicting_immutable_facts_are_rejected(self):
        with self.assertRaises(ValueError):
            merge_facts({"P": {"1": {"1": .2}}}, {"P": {"1": {"1": .3}}})

    def test_uncommitted_candidate_does_not_automatically_replace_baseline(self):
        output = run([model(), query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)])}), plan()])
        self.assertEqual(output["final_value"], 161)
        self.assertEqual(output["status"], "partial")

    def test_worse_candidate_can_be_an_experimental_origin(self):
        output = run([model(), query("evaluate_actions", {"assignments": assignments([(5, 4)])}),
                      query("evaluate_actions", {"assignments": assignments([(4, 3)])}, "candidate:2"), choose("candidate:3"), plan()])
        self.assertEqual(output["final_value"], 176)

    def test_only_data_and_action_tools_are_exposed_and_no_optimizer_runs(self):
        with patch("b05_reflection.scheduling.improve_assignment", side_effect=AssertionError("Hidden optimizer")):
            output = run([model(), query("evaluate_actions", {"assignments": assignments([(4, 3), (5, 4)])}), choose("candidate:2"), plan()])
        self.assertEqual(set(output["tool_catalog"]), {"read_data", "evaluate_actions", "measure_marginals", "evaluate_candidate",
                                                     "check_constraints", "compare_candidates", "calculate", "merge_candidates", "report_missing_tool"})
        self.assertEqual(output["execution_statistics"]["numeric_neighbor_evaluations"], 0)

    def test_quality_feedback_contains_scalars_only_and_details_are_requested_explicitly(self):
        document = {"task_type": "scheduling", "problem": {"P": [[.5] * 20], "v": [1] * 20}, "initial_solution": {"results": [20]}}
        output = run([model(), plan()], document)
        payload = json.loads(output["model_calls"][1]["messages"][-1]["content"])
        metrics = payload["evaluation"]["metrics"]
        self.assertNotIn("target_expected_values", metrics)
        self.assertNotIn("target_success_probabilities", metrics)
        self.assertAlmostEqual(payload["evaluation"]["score"], .5 / metrics["upper_bound"])
        self.assertEqual(len(payload["task"]["problem"]["v"]), 20)

    def test_task_working_memory_does_not_leak_between_cases(self):
        first = run([model(), query("read_data", READ), plan()])
        second = run([model(), plan()])
        self.assertTrue(first["working_memory"]["known_facts"])
        self.assertFalse(second["working_memory"]["known_facts"])

    def test_three_round_cap_allows_three_complete_action_commits(self):
        document = {"task_type": "scheduling", "problem": {"P": [[.5 if i == j else 0 for j in range(4)] for i in range(4)], "v": [1] * 4}, "initial_solution": {"results": [1] * 4}}
        replies = [model()]
        for number in range(1, 4):
            replies += [query("evaluate_actions", {"assignments": assignments([(number + 1, number + 1)], document)}), choose(f"candidate:{number + 1}")]
        output = run(replies, document)
        self.assertEqual(len(output["reflection_history"]), 3)
        self.assertEqual(output["final_value"], 2)

    def test_failed_final_constraint_is_reported_without_adopting_candidate(self):
        document = {**barrier(), "constraints": {"fixed_assignments": {"1": 2}}}
        output = run([model(), query("evaluate_actions", {"assignments": assignments([(1, 3)])}), plan()], document)
        self.assertEqual(output["final_value"], 161)
        self.assertFalse(output["decision_history"][0]["steps"][0]["tools"][0]["candidate_ids"])

    def test_wrong_resource_probability_is_rejected_then_model_can_correct_it(self):
        document = {"task_type": "scheduling", "problem": {
            "P": [[.99, .98, 0], [.98, .97, .96], [.97, .96, 0]], "v": [100] * 3},
            "initial_solution": {"results": [1, 2, 2]}}
        wrong = {"assignments": [{"resource_id": 3, "target_id": 3, "expected_probability": .96}]}
        corrected = {"assignments": assignments([(2, 3)], document)}
        output = run([model(), query("evaluate_actions", wrong), query("evaluate_actions", corrected), choose("candidate:2"), plan()], document)
        tools = output["decision_history"][0]["steps"]
        self.assertEqual(tools[0]["tools"][0]["status"], "failed")
        self.assertIn("actual P=0", tools[0]["tools"][0]["error"])
        after_error = json.loads(output["model_calls"][2]["messages"][-1]["content"])
        self.assertEqual(after_error["current_solution"], document["initial_solution"])
        self.assertIn("Probability premise mismatch", after_error["working_memory"]["observations"]["tool:1:1"]["error"])
        self.assertEqual(output["final_solution"]["results"], [1, 3, 2])
        self.assertEqual(output["final_value"], 291)
        self.assertEqual(output["execution_statistics"]["environment_calls"], 2)

    def test_same_complete_candidate_is_marked_repeated_despite_different_plan_order(self):
        first = assignments([(4, 3), (5, 4)])
        repeated = assignments([(5, 4), (1, 2), (4, 3)])
        output = run([model(), query("evaluate_actions", {"assignments": first}),
                      query("evaluate_actions", {"assignments": repeated}), choose("candidate:2"), plan()])
        tools = [step["tools"][0] for step in output["decision_history"][0]["steps"] if step["tools"]]
        a, b = [item["candidate_feedback"]["candidate:2"] for item in tools]
        self.assertFalse(a["previously_evaluated"])
        self.assertTrue(b["previously_evaluated"])
        self.assertEqual(b["first_origin"], tools[0]["id"])
        self.assertEqual(a["evaluation"]["id"], b["evaluation"]["id"])
        self.assertEqual(output["execution_statistics"]["environment_calls"], 2)

    def test_same_kernel_transfers_to_expression_repair_without_assignment_tools(self):
        document = json.loads((ROOT / "data/adaptive_examples/03_clamp.json").read_text(encoding="utf-8"))
        output = run([model(), plan(selection={"candidate_id": None, "solution": {"expression": "min(max(x, low), high)"}}), plan()], document)
        self.assertEqual(output["final_score"], 1)
        self.assertNotIn("evaluate_actions", output["tool_catalog"])


if __name__ == "__main__":
    unittest.main()
