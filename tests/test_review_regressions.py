"""Regression cases for the six pre-submission review findings; no paid calls."""

import contextlib
import copy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from helpers import choose, model, plan, run, verifier
from b05_reflection.adaptive_runner import load_task, run_adaptive
from b05_reflection.config import ReflectionConfig, RuntimeConfig
from b05_reflection.llm import Completion
from b05_reflection.reflection.adaptive import AdaptiveReflectionController
from b05_reflection.reflection.budget import Budget
from b05_reflection.reflection.contracts import ReflectionInput


def guarded_document():
    return {"task_type": "scheduling", "problem": {"P": [[.9, .4], [.9, .4]], "v": [10, 100]},
            "initial_solution": {"results": [1, 1]}, "evaluation_config": {"max_probability_drop": .1}}


class ScriptedClient:
    def __init__(self, replies=()):
        self.replies = iter(replies)

    def validate_configuration(self):
        pass

    def complete(self, *args, **kwargs):
        return Completion(json.dumps(next(self.replies, plan())), {}, model="offline-regression")


class ReviewRegressions(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="b05-review-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs, self.output = self.root / "input", self.root / "output"
        self.inputs.mkdir()
        self.document = guarded_document()
        self.write_input(self.document)
        self.config = RuntimeConfig.load(str(self.inputs), str(self.output), env={})

    def write_input(self, document, name="case.json"):
        (self.inputs / name).write_text(json.dumps(document), encoding="utf-8")

    def execute(self, replies=(model(), plan()), *, reflection=True, config=None):
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_adaptive(config or self.config, client=ScriptedClient(replies), reflection=reflection)
        return code, json.loads((self.output / "adaptive_report.json").read_text(encoding="utf-8"))

    def assert_fallback_files(self):
        for directory in ("baseline", "norethink", "reflection", "rethink"):
            self.assertEqual(json.loads((self.output / directory / "case.json").read_text()), self.document["initial_solution"])

    def test_baseline_and_reflection_are_published_before_preparation_and_survive_interrupt(self):
        def interrupted(*args):
            self.assert_fallback_files()
            raise KeyboardInterrupt
        with patch("b05_reflection.adaptive_adapters.SchedulingTaskAdapter.describe", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.execute()
        self.assert_fallback_files()
        self.assertEqual(json.loads((self.output / "run_manifest.json").read_text())["planned_cases"], ["case.json"])

    def test_model_interruption_also_keeps_both_competition_answers(self):
        def interrupted(*args, **kwargs):
            self.assert_fallback_files()
            raise KeyboardInterrupt
        with patch.object(ScriptedClient, "complete", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.execute()
        self.assert_fallback_files()

    def test_preparation_expiry_retains_valid_initial_solution_without_claiming_evaluation(self):
        adapter, task, initial, constraints, evaluation = load_task(self.document)
        settings = ReflectionConfig.from_settings({"time_budget_seconds": 5})
        now = [0.0]
        budget = Budget(settings, clock=lambda: now[0])
        original = adapter.describe
        def preparation(task):
            description = original(task)
            now[0] = 6
            return description
        persisted = []
        with patch.object(adapter, "describe", side_effect=preparation):
            result = AdaptiveReflectionController(adapter, settings).run(
                ReflectionInput(task, constraints, initial, evaluation_config=evaluation, budget=budget),
                lambda *args: self.fail("Model call after preparation deadline"), on_best=persisted.append)
        self.assertEqual(result["initial_solution"], initial)
        self.assertEqual(result["final_solution"], initial)
        self.assertEqual(persisted, [initial])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["termination_reason"], "time_budget")
        self.assertIsNone(result["initial_evaluation"])
        self.assertEqual(result["reflection_execution"]["state"], "skipped")

    def test_invalid_initial_solution_is_never_published_as_fallback(self):
        self.document["constraints"] = {"fixed_assignments": {"1": 2}}
        self.write_input(self.document)
        code, report = self.execute()
        self.assertEqual(code, 1)
        self.assertEqual(report["cases"][0]["status"], "failed")
        self.assertFalse((self.output / "norethink/case.json").exists())
        self.assertFalse((self.output / "rethink/case.json").exists())

    def test_high_score_guard_failure_does_not_block_legal_improvement(self):
        trials = plan(verification_requests=[
            {"name": "evaluate_candidate", "arguments": {"solution": {"results": [2, 2]}}, "purpose": "test guard"},
            {"name": "evaluate_candidate", "arguments": {"solution": {"results": [1, 2]}}, "purpose": "test legal revision"}])
        result = run([model(), trials, choose("candidate:3"), plan()], self.document, max_rounds=1)
        self.assertEqual(result["status"], "succeeded")
        self.assertAlmostEqual(result["final_value"], 49)
        self.assertEqual(result["final_solution"], {"results": [1, 2]})
        self.assertEqual([item["evaluation"]["metrics"]["objective_value"] for item in result["candidate_registry"]], [9.9, 64, 49])
        self.assertTrue(result["reflection_history"][0]["accepted"])
        self.assertFalse(any(call.get("protocol_error") for call in result["model_calls"]))

    def test_guard_rejected_candidate_does_not_prevent_stop_or_become_a_commit(self):
        trial = plan(verification_requests=[{"name": "evaluate_candidate", "arguments": {"solution": {"results": [2, 2]}}, "purpose": "test guard"}])
        stopped = run([model(), trial, plan()], self.document, max_rounds=1)
        self.assertEqual(stopped["status"], "succeeded")
        self.assertEqual(stopped["final_solution"], self.document["initial_solution"])
        rejected = run([model(), trial, choose("candidate:2"), choose("candidate:2")], self.document, max_rounds=1)
        self.assertEqual(rejected["status"], "partial")
        self.assertTrue(any("acceptance policy" in call.get("protocol_error", "") for call in rejected["model_calls"]))
        self.assertEqual(rejected["final_solution"], self.document["initial_solution"])

    def test_skipped_reflection_is_partial_and_not_counted_as_success(self):
        config = replace(self.config, reflection=replace(self.config.reflection, time_budget_seconds=1.5))
        code, report = self.execute(config=config)
        result = report["cases"][0]["result"]
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"]["succeeded"], 0)
        self.assertEqual(report["summary"]["partial"], 1)
        self.assertEqual(result["execution_statistics"]["llm_calls"], 0)
        self.assertEqual(result["reflection_execution"], {"requested": True, "state": "skipped", "completed_rounds": 0})
        self.assert_fallback_files()
        code, report = self.execute(reflection=False)
        self.assertEqual(code, 0)
        self.assertEqual(report["cases"][0]["result"]["reflection_execution"]["state"], "disabled")

    def test_independent_verifier_rejects_fixed_assignment_violation_even_with_correct_scores(self):
        # All saved values/provenance are genuine for this solution. Only the
        # original input's additional constraint makes the final answer invalid.
        self.document.pop("evaluation_config")
        self.write_input(self.document)
        _, report = self.execute([model(), plan(selection={"candidate_id": None, "solution": {"results": [2, 2]}}), plan()])
        self.document["constraints"] = {"fixed_assignments": {"1": 1}}
        raw = json.dumps(self.document).encode()
        (self.inputs / "case.json").write_bytes(raw)
        (self.output / "inputs/case.json").write_bytes(raw)
        report["cases"][0]["input"] = self.document
        report["cases"][0]["input_sha256"] = hashlib.sha256(raw).hexdigest()
        (self.output / "adaptive_report.json").write_text(json.dumps(report), encoding="utf-8")
        check = verifier.verify(self.output, self.inputs)
        self.assertFalse(check["passed"])
        self.assertTrue(any("Fixed assignment" in error["error"] for error in check["errors"]))

    def test_independent_verifier_checks_acceptance_guard_but_allows_rejected_probes(self):
        trial = plan(verification_requests=[{"name": "evaluate_candidate", "arguments": {"solution": {"results": [2, 2]}}, "purpose": "test guard"}])
        self.execute([model(), trial, plan(), plan(), plan()])
        self.assertTrue(verifier.verify(self.output, self.inputs)["passed"])
        # The same genuine commit is unacceptable under the original policy.
        unguarded = copy.deepcopy(self.document)
        unguarded.pop("evaluation_config")
        self.write_input(unguarded)
        _, report = self.execute([model(), plan(selection={"candidate_id": None, "solution": {"results": [2, 2]}}), plan()])
        raw = json.dumps(self.document).encode()
        (self.inputs / "case.json").write_bytes(raw)
        (self.output / "inputs/case.json").write_bytes(raw)
        report["cases"][0]["input_sha256"] = hashlib.sha256(raw).hexdigest()
        (self.output / "adaptive_report.json").write_text(json.dumps(report), encoding="utf-8")
        check = verifier.verify(self.output, self.inputs)
        self.assertFalse(check["passed"])
        self.assertTrue(any("max_probability_drop" in error["error"] for error in check["errors"]))

    def test_case_coverage_rejects_empty_duplicate_and_missing_records(self):
        self.write_input(self.document, "second.json")
        _, original = self.execute(reflection=False)
        self.assertTrue(verifier.verify(self.output, self.inputs)["passed"])
        for cases in ([], [original["cases"][0]] * 2, [original["cases"][0]]):
            with self.subTest(case_count=len(cases)):
                report = {**original, "cases": cases}
                (self.output / "adaptive_report.json").write_text(json.dumps(report), encoding="utf-8")
                self.assertFalse(verifier.verify(self.output, self.inputs)["passed"])

    def test_explicit_subset_is_allowed_and_must_agree_with_frozen_manifest(self):
        self.execute(reflection=False)
        self.write_input(self.document, "not-selected.json")
        self.assertTrue(verifier.verify(self.output, self.inputs, expected_cases=["case.json"])["passed"])
        self.assertFalse(verifier.verify(self.output, self.inputs, expected_cases=["case.json", "not-selected.json"])["passed"])
        (self.output / "run_manifest.json").unlink()
        self.assertFalse(verifier.verify(self.output, self.inputs)["passed"])
        self.assertTrue(verifier.verify(self.output, self.inputs, expected_cases=["case.json"])["passed"])
        self.assertFalse(verifier.verify(self.output, self.inputs, expected_cases=[])["passed"])
        self.assertFalse(verifier.verify(self.output, self.inputs, expected_cases=["../case.json"])["passed"])
