import copy
import itertools
import unittest

from helpers import actions, assignments, barrier
from b05_reflection.adaptive_runner import load_task
from b05_reflection.assignment_actions import apply_assignment_actions, apply_assignment_plan
from b05_reflection.scheduling import score_assignment


class PrimitiveChecks(unittest.TestCase):
    def setUp(self):
        self.adapter, self.task, self.base, _, _ = load_task(barrier())

    def test_two_losing_edits_can_be_evaluated_as_one_winning_batch(self):
        for changes, score in [([(4, 3)], 157.57), ([(5, 4)], 123), ([(4, 3), (5, 4)], 176)]:
            result = apply_assignment_actions(self.task, self.base, actions(changes))
            self.assertAlmostEqual(score_assignment(self.task, result["solution"]["results"]), score)
            self.assertFalse(result["adopted"])
            self.assertEqual(result["executor_objective_evaluations"], 0)

    def test_all_valid_assignments_are_reachable_with_the_two_primitives(self):
        for targets in itertools.product(range(1, 5), repeat=5):
            changes = [(i + 1, target) for i, target in enumerate(targets) if target != self.base["results"][i]]
            result = apply_assignment_actions(self.task, self.base, actions(changes))
            self.assertEqual(result["solution"]["results"], list(targets))
            declared = apply_assignment_plan(self.task, self.base, assignments(changes))
            self.assertEqual(declared["solution"], result["solution"])
            self.assertEqual(declared["executor_objective_evaluations"], 0)

    def test_inaccurate_probability_or_duplicate_resource_rejects_the_entire_plan(self):
        before = copy.deepcopy(self.base)
        wrong = assignments([(4, 3), (5, 4)])
        wrong[-1]["expected_probability"] = .1
        for proposal in [wrong, assignments([(4, 3), (4, 1)]),
                         [{"resource_id": True, "target_id": 1, "expected_probability": 0}],
                         [{"resource_id": 4, "target_id": 3, "expected_probability": float("nan")}]]:
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                apply_assignment_plan(self.task, self.base, proposal)
            self.assertEqual(self.base, before)

    def test_an_accurately_declared_zero_probability_destination_is_not_replaced(self):
        proposal = assignments([(4, 2)])
        result = apply_assignment_plan(self.task, self.base, proposal)
        self.assertEqual(result["solution"]["results"], [2, 2, 1, 2, 3])
        self.assertEqual(result["assignment_checks"][0]["probability"], 0)
        self.assertEqual(result["executed_actions"], actions([(4, 2)]))
        self.assertLess(score_assignment(self.task, result["solution"]["results"]), 161)

    def test_incomplete_duplicate_and_invalid_actions_do_not_change_inputs(self):
        before = copy.deepcopy((self.task, self.base))
        bad = [[{"op": "withdraw", "resource_id": 1}],
               [{"op": "assign", "resource_id": 1, "target_id": 3}],
               [{"op": "withdraw", "resource_id": 1}] * 2,
               [{"op": "withdraw", "resource_id": True}],
               actions([(1, 5)]), actions([(0, 1)]), [{"op": "search"}]]
        for values in bad:
            with self.subTest(actions=values), self.assertRaises(ValueError):
                apply_assignment_actions(self.task, self.base, values)
            self.assertEqual((self.task, self.base), before)

    def test_sequential_batches_can_restore_the_original_assignment(self):
        edited = apply_assignment_actions(self.task, self.base, actions([(4, 3), (5, 4)]))["solution"]
        restored = apply_assignment_actions(self.task, edited, actions([(4, 1), (5, 3)]))["solution"]
        self.assertEqual(restored, self.base)

    def test_more_than_fifty_resources_can_change_atomically(self):
        _, task, _, _, _ = load_task({"P": [[.4, .8]] * 70, "v": [1, 1]})
        result = apply_assignment_actions(task, {"results": [1] * 70}, actions([(i, 2) for i in range(1, 71)]))
        self.assertEqual(result["changed_count"], 70)
        declared = apply_assignment_plan(task, {"results": [1] * 70}, [
            {"resource_id": i, "target_id": 2, "expected_probability": .8} for i in range(1, 71)])
        self.assertEqual(declared["solution"], result["solution"])


if __name__ == "__main__":
    unittest.main()
