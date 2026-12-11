import json
import math
import random
import unittest

from helpers import ROOT
from b05_reflection.adaptive_runner import load_task
from b05_reflection.baseline import build_baseline
from b05_reflection.matrix_input import MatrixInput
from b05_reflection.scheduling import score_assignment, validate_problem
from verify_greedy_stress import independent_value, verify


class NumericChecks(unittest.TestCase):
    def test_known_exact_optima_and_frozen_inputs_verify_independently(self):
        self.assertTrue(verify(ROOT / "data/synthetic/greedy-stress-v1", write=False)["passed"])

    def test_default_baseline_exceeds_ninety_percent_on_all_six_known_cases(self):
        folder = ROOT / "data/synthetic/greedy-stress-v1"
        for path in sorted((folder / "inputs").glob("*.json")):
            _, task, _, _, _ = load_task(json.loads(path.read_text(encoding="utf-8")))
            solution, info = build_baseline(task)
            optimum = float(json.loads((folder / "certificates" / path.name).read_text(encoding="utf-8"))["exact_optimum"])
            self.assertGreaterEqual(score_assignment(task, solution["results"]) / optimum, .9)
            self.assertGreaterEqual(info["after_refinement"], info["before_refinement"])

    def test_float_objective_matches_exact_products_including_probability_one(self):
        generator = random.Random(40)
        for _ in range(25):
            document = {"P": [[generator.choice([0, .05, .4, .95, 1]) for _ in range(4)] for _ in range(6)], "v": [5, 10, 40, 80]}
            _, task, _, _, _ = load_task(document)
            assignment = [generator.randint(1, 4) for _ in range(6)]
            self.assertAlmostEqual(score_assignment(task, assignment), float(independent_value(document, assignment)))

    def test_fixed_baseline_assignments_are_respected(self):
        _, task, _, _, _ = load_task({"P": [[.99, .1], [.1, .99]], "v": [10, 10]})
        result, _ = build_baseline(task, {"fixed_assignments": {"1": 2}})
        self.assertEqual(result["results"][0], 2)

    def test_invalid_numbers_and_dimensions_are_rejected(self):
        for raw in ['{"P":[[true]],"v":[1]}', '{"P":[[0.5]],"v":[1,2]}', '{"P":[[NaN]],"v":[1]}']:
            with self.assertRaises(ValueError):
                MatrixInput.from_json(raw)
        for data in [{"P": [[1.1]], "v": [1]}, {"P": [[.5]], "v": [0]}]:
            with self.assertRaises(ValueError):
                load_task(data)
