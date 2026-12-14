"""Offline checks. No credentials or model required."""

from copy import deepcopy
from itertools import product
import json
import unittest

from run import Budget, DATA, ExperimentBudget, ReflectionInput, load_task, read, setup
from audit import replay_tools, verify_control
from verify_beacon import checker
from controls import controls
from generate import exact, distance
from report import paired, usage
from b05_reflection.baseline import build_baseline
from b05_reflection.config import BaselineConfig, ModelConfig, ReflectionConfig, RuntimeConfig
from b05_reflection.reflection.budget import BudgetExhausted
import time
from b05_reflection.llm import Completion
from b05_reflection.scheduling import exact_assignment_value


class TestComparison(unittest.TestCase):
    def test_shared_batch_reserves_concurrent_calls_and_keeps_unreported_usage(self):
        config = RuntimeConfig(DATA, DATA, ModelConfig("", "", ""), baseline=BaselineConfig(max_tokens=100),
                               reflection=ReflectionConfig(max_case_tokens=1500, max_batch_tokens=1400))
        key = object()
        a, b, c = [ExperimentBudget(key, config, time.perf_counter(), None, None, "C") for _ in range(3)]
        one, two = a.admit_model([], {}), b.admit_model([], {})
        with self.assertRaises(BudgetExhausted):
            c.admit_model([], {})
        a.account_model({"total_tokens": 50}, one)
        b.account_model({}, two)
        c.account_model({"total_tokens": 20}, c.admit_model([], {}))
        self.assertEqual(a.batch_tokens.known, 70)
        self.assertEqual(a.batch_tokens.unreported, two)
        self.assertEqual(a.batch_tokens.pending, 0)

    def test_control_separates_feedback_and_retains_best(self):
        settings = ReflectionConfig(max_rounds=1, max_tool_calls=3)
        for arm in "AB":
            ad, task, base, constraints, config = load_task(read(DATA/"adaptive_examples/01_joint.json"))
            req = ReflectionInput(task, constraints, base, evaluation_config=config, budget=Budget(settings))
            seen = []

            def reply(stage, number, messages, schema, timeout):
                seen.append(json.loads(messages[-1]["content"]))
                choice = [2, 1] if len(seen) == 1 else [1, 2]
                raw = {"requests": [{"name": "evaluate_candidate", "base_candidate_id": None,
                                     "arguments": {"solution": {"results": choice}}}]}
                return Completion(json.dumps(raw), {}, "stop", "test")

            result = controls(ad, req, reply, settings, arm)
            result["arm"] = arm
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(result["final_value"], 180)
            self.assertEqual(len(seen), 3)
            self.assertEqual(len(result["evaluation_history"]), 2)
            verify_control(result, base, False)
            replay_tools(result, read(DATA/"adaptive_examples/01_joint.json")["problem"])
            if arm == "A":
                self.assertTrue(all(s["current_solution"] == base and "last_feedback" not in s for s in seen))
            else:
                self.assertEqual(seen[-1]["current_solution"]["results"], [2, 1])
                self.assertEqual(len(seen[-1]["last_feedback"]), 1)
                self.assertEqual(seen[-1]["last_feedback"][0]["candidates"][0]["objective"], 120)
            changed = deepcopy(result)
            changed["model_calls"][1]["messages"][-1]["content"] = json.dumps({**seen[1], "history": [1]})
            with self.assertRaisesRegex(ValueError, "memory"):
                verify_control(changed, base, False)

    def test_oracle_against_enumeration(self):
        folder = DATA / "synthetic/reflection-abc-v1"
        paths = sorted((folder/"inputs").glob("*.json"))
        oracle = read(folder/"oracle.json")["records"]
        self.assertEqual({p.name for p in paths}, set(oracle))
        self.assertEqual(len(paths), 12)
        for path in paths:
            doc = read(path)
            self.assertEqual(set(doc), {"P", "v"})
            _, task, *_ = load_task(doc)
            n, m = task.shape
            if n != 5:
                continue
            optimum, witness = exact(task)
            base = build_baseline(task)[0]["results"]
            score = exact_assignment_value(task, base)
            values = {s: exact_assignment_value(task, list(s)) for s in product(range(1, m+1), repeat=n)}
            self.assertEqual(max(values.values()), optimum)
            k = min(sum(a != b for a, b in zip(base, s)) for s, value in values.items() if value > score)
            self.assertEqual(k, distance(task, base, score, witness))
            self.assertEqual(k, oracle[path.name]["distance_to_improvement"])

    def test_beacon_replay_and_reachable_optimum(self):
        paths = sorted((DATA / "beacon_race").rglob("scene_0_*.json"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            ad, task, initial, _, _ = setup({"group": "beacon"}, path)
            check, optimum, witness = checker(read(path))
            self.assertEqual(ad.evaluate(task, initial, {})["score"], check(initial))
            self.assertFalse(ad.check_constraints(task, witness, {}))
            self.assertEqual(ad.evaluate(task, witness, {})["score"], optimum)
            self.assertGreaterEqual(optimum, check(initial))
            invalid = deepcopy(witness)
            invalid["dispatch"][0][0] = 100
            self.assertTrue(ad.check_constraints(task, invalid, {}))
            with self.assertRaises(ValueError):
                check(invalid)

    def test_unknown_is_separate_and_sign_test_excludes_ties(self):
        counters = usage([{}, {"usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22}}])
        self.assertEqual((counters["calls"], counters["unknown"], counters["total_tokens"]), (2, 1, 22))
        rows = [{"A": {"f": 1}, "C": {"f": v}} for v in [1, 2, 2, 2, 0]]
        self.assertEqual(paired(rows, "C", "A"), {"wins": 3, "ties": 1, "losses": 1, "sign_p": 0.625})


if __name__ == "__main__":
    unittest.main()
