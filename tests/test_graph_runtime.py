"""Regression checks for the submission path. No network use."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from helpers import ROOT, assignments, barrier, choose, model, plan, query, run, verifier
from b05_reflection.adaptive_runner import load_task, run_adaptive
from b05_reflection.config import ReflectionConfig, RuntimeConfig
from b05_reflection.llm import Completion
from b05_reflection.memory.ingest import ingest_replay
from b05_reflection.memory.reflections import GraphSession, query_lessons, replay_evidence
from b05_reflection.reflection.adaptive import AdaptiveReflectionController
from b05_reflection.reflection.budget import Budget, BudgetExhausted, TokenLedger
from b05_reflection.reflection.contracts import ReflectionInput
from b05_reflection.scenarios.simulate import simulate_directory


def read(path):
    return json.loads(path.read_bytes())


class OfflineModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.payloads = []

    def validate_configuration(self):
        pass

    def complete(self, messages, schema, *, timeout_seconds):
        self.payloads.append(json.loads(messages[-1]["content"]))
        return Completion(json.dumps(next(self.responses)), {"total_tokens": 100})


class BudgetTests(unittest.TestCase):
    def test_case_rejects_even_first_call_when_too_large(self):
        result = run([], max_case_tokens=100)
        self.assertEqual(result["termination_reason"], "case_token_budget")
        self.assertEqual(result["status"], "partial")
        self.assertFalse(result["model_calls"])
        self.assertEqual(result["initial_solution"], result["final_solution"])

    def test_batch_accounts_once_even_if_usage_missing(self):
        settings = ReflectionConfig.from_settings({"max_batch_tokens": 1300, "max_case_tokens": 1000})
        pool = TokenLedger(1300)
        first = Budget(settings, batch_tokens=pool, output_limit=100)
        second = Budget(settings, batch_tokens=pool, output_limit=100)
        first.account_model({"prompt_tokens": 290, "completion_tokens": 10}, first.admit_model([], {}))
        held = second.admit_model([], {})
        second.account_model({}, held)
        self.assertEqual(pool.unreported, held)
        self.assertEqual(pool.known, 300)
        self.assertEqual(pool.unknown_calls, 1)
        with self.assertRaisesRegex(BudgetExhausted, "batch_token_budget"):
            first.admit_model([], {})
        self.assertEqual(first.used["llm"], 1)

    def test_invalid_settings(self):
        for conf in ({"max_case_tokens": True}, {"max_batch_tokens": -1}, {"knowledge_graph": "yes"}):
            with self.assertRaises(ValueError):
                ReflectionConfig.from_settings(conf)

    def test_marginals_compacted_losslessly_without_mutating_record(self):
        result = run([model(), query("measure_marginals", {"resource_ids": [4, 5], "target_ids": [3, 4]}), plan()])
        call = json.loads(result["model_calls"][2]["messages"][-1]["content"])
        raw = result["working_memory"]["observations"]["tool:1:1"]["observations"]["observations"]
        view = call["working_memory"]["observations"]["tool:1:1"]["observations"]["observations"]
        for row, original in zip(view["measurements"], raw["measurements"], strict=True):
            self.assertEqual(row[:3], [original[k] for k in view["columns"][:3]])
            for pair, target in zip(row[3], original["destinations"], strict=True):
                self.assertEqual(pair, [target[k] for k in view["columns"][3]])
        self.assertNotIn("columns", raw)

    def test_failed_repeat_not_charged_twice_and_two_empty_batches_limit_queries(self):
        oversized = query("measure_marginals", {"resource_ids": list(range(1,18)), "target_ids": list(range(1,18))})
        doc = {"task_type": "scheduling", "problem": {"P": [[0.6]*17 for _ in range(17)], "v": [1]*17},
               "initial_solution": {"results": [1]*17}}
        result = run([model(), oversized, oversized, query("read_data", {"resource_ids": [1], "target_ids": [1]}),
                      plan(), plan()], doc)
        self.assertEqual(len(result["verification_history"]), 2)
        self.assertIn("Repeated failed", result["model_calls"][2]["protocol_error"])
        payload = json.loads(result["model_calls"][5]["messages"][-1]["content"])
        self.assertNotIn("read_data", payload["tools"])
        self.assertIn("evaluate_actions", payload["tools"])
        self.assertNotIn("tool:1:1", payload["available_evidence_ids"])

    def test_oversized_matrix_view_only_changes_prompt(self):
        doc = {"task_type": "scheduling", "problem": {"P": [[0.5]*70 for _ in range(70)], "v": [10]*70},
               "initial_solution": {"results": [1]*70}}
        result = run([model(), query("read_data", {"resource_ids": [70], "target_ids": [70]}),
                      query("evaluate_actions", {"assignments": assignments([(70, 70)], doc)}),
                      choose("candidate:2"), plan()], doc)
        payload = json.loads(result["model_calls"][0]["messages"][-1]["content"])
        problem = payload["task"]["problem"]
        self.assertNotIn("P", problem)
        self.assertEqual(len(problem["P_window"]), 16)
        self.assertEqual(problem["v"], doc["problem"]["v"])
        self.assertEqual(result["final_solution"]["results"][-1], 70)
        self.assertEqual(result["working_memory"]["known_facts"]["input_data"]["P"]["70"]["70"], .5)
        self.assertAlmostEqual(result["final_value"], verifier.independent_score(doc, result["final_solution"]))


class GraphTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "knowledge.sqlite3"
        self.sources = self.root / "inputs"
        self.sources.mkdir()
        self.scene_dir = next((ROOT/"data/beacon_race").rglob("B05_Scene"))

    def solve(self, document, responses):
        ad, task, initial, cons, evaluation = load_task(document)
        config = ReflectionConfig.from_settings({"max_rounds": 1})
        session = GraphSession(self.db, ad.namespace, task)
        req = ReflectionInput(task, cons, initial, evaluation_config=evaluation, graph=session)
        stream = iter(responses)
        return AdaptiveReflectionController(ad, config).run(req, lambda *args: json.dumps(next(stream)))

    def seed(self):
        action = query("evaluate_actions", {"assignments": assignments([(4,3), (5,4)])})
        lesson = {"scope": "task", "claim": "A joint edit may help", "conditions": ["overlap"]}
        select = choose("candidate:2")
        select["lessons"] = [lesson]
        return self.solve(barrier(), [model(), action, select]), lesson

    def test_ingest_cite_requery_isolate_and_detect_mixed_outcomes(self):
        first, lesson = self.seed()
        self.assertGreater(first["knowledge_graph"]["written"]["inserted_nodes"], 0)
        repeat, _ = self.seed()
        self.assertFalse(repeat["knowledge_graph"]["evidence"])
        self.assertEqual(repeat["knowledge_graph"]["written"]["inserted_nodes"], 0)
        record = query_lessons(self.db, "pv_assignment.v1")[0]
        self.assertEqual(record["improved_tasks"], 1)
        self.assertFalse(query_lessons(self.db, "beacon_rematch.v1"))
        other = barrier()
        other["problem"]["v"][3] += 1
        analysis = model()
        analysis["evaluation_criteria"][0]["evidence_ids"].append(record["id"])
        stop = plan(lessons=[lesson])
        output = self.solve(other, [analysis, query("query_knowledge", {"focus": "strategy"}),
                                   query("evaluate_actions", {"assignments": assignments([(5,4)], other)}), stop])
        self.assertEqual(output["status"], "succeeded")
        self.assertEqual(output["knowledge_graph"]["cited"], [record["id"]])
        self.assertEqual(output["verification_history"][0]["result"]["observations"]["records"][0]["id"], record["id"])
        mixed = query_lessons(self.db, "pv_assignment.v1")[0]
        self.assertEqual(mixed["status"], "mixed_retest_only")
        self.assertEqual(len(mixed["sources"]), 2)
        with closing(sqlite3.connect(self.db)) as db:
            for source in mixed["sources"]:
                self.assertTrue(db.execute("SELECT 1 FROM nodes WHERE id=?", (source,)).fetchone())

    def test_corrupt_graph_preserves_valid_result(self):
        self.db.write_bytes(b"not a graph")
        result, _ = self.seed()
        self.assertEqual(result["final_value"], 176)
        self.assertTrue(result["knowledge_graph"]["errors"])
        self.assertEqual(self.db.read_bytes(), b"not a graph")

    def test_beacon_replay_in_main_runner_is_scoped_and_verifiable(self):
        replay = self.root/"replay.json"
        replay.write_text(json.dumps(simulate_directory(self.scene_dir)), encoding="utf8")
        ingest_replay(replay, self.db)
        scene = read(self.scene_dir/"scene_0_0.json")
        (self.sources/"test.json").write_text(json.dumps(scene), encoding="utf8")
        client = OfflineModel(model(), query("query_knowledge", {"focus": "replay", "step": 3}), plan())
        cfg = RuntimeConfig.load(str(self.sources), str(self.root/"result"), env={})
        self.assertEqual(run_adaptive(cfg, client=client, graph_db=self.db), 0)
        initial = client.payloads[0]["graph_evidence"]
        self.assertEqual(initial[0]["scenario"], scene["scenario_id"])
        self.assertNotIn("source_path", json.dumps(client.payloads))
        obs = client.payloads[-1]["working_memory"]["observations"]["tool:1:1"]["observations"]["observations"]
        self.assertTrue(all(r["step"] == 3 and r["scenario"] == scene["scenario_id"] for r in obs["records"]))
        self.assertTrue(verifier.verify(cfg.out_dir, self.sources)["passed"])
        self.assertFalse((cfg.out_dir/"norethink").exists())

    def test_battlefield_replays_load_and_verify_in_main_runner(self):
        scenes = ROOT / "data" / "battlefield_command" / "B05_方案" / "B05_Scene"
        replay = self.root / "replays.json"
        replay.write_text(json.dumps(simulate_directory(scenes)), encoding="utf8")
        summary = ingest_replay(replay, self.db)
        self.assertEqual(summary["rounds"], 160)
        cfg = RuntimeConfig.load(str(scenes), str(self.root / "result"), env={})
        client = OfflineModel(*[reply for _ in range(10) for reply in (model(), plan())])
        self.assertEqual(run_adaptive(cfg, client=client, graph_db=self.db), 0)
        result = verifier.verify(cfg.out_dir, scenes)
        self.assertTrue(result["passed"], result)
        self.assertEqual(len(client.payloads), 20)
        for path, payload in zip(sorted(scenes.glob("*.json")), client.payloads[::2]):
            self.assertEqual(payload["graph_evidence"][0]["scenario"], read(path)["scenario_id"])

    def test_new_graph_conflict_withholds_disputed_mission(self):
        path = ROOT / "tests/fixtures/memory/conflicts"
        for file in ("reference.json", "same_context_opposite.json"):
            ingest_replay(path/file, self.db)
        scenario = read(path/"reference.json")["cases"][0]["scenario_id"]
        evidence = replay_evidence(self.db, scenario, 2)
        self.assertTrue(any(v["state"] == "conflict_withheld" for r in evidence for v in r["mission_progress"]))

    def test_no_graph_and_case_budget_preserve_both_competition_outputs(self):
        (self.sources/"test.json").write_text(json.dumps(barrier()), encoding="utf8")
        config = self.root / "budget.toml"
        config.write_text("[reflection]\nknowledge_graph=true\nmax_case_tokens=15\n", encoding="utf8")
        cfg = RuntimeConfig.load(str(self.sources), str(self.root/"result"), env={}, config_path=str(config))
        self.assertEqual(run_adaptive(cfg, client=OfflineModel(), no_graph=True), 1)
        self.assertFalse((cfg.out_dir/"knowledge.sqlite3").exists())
        for directory in ("norethink", "rethink"):
            self.assertEqual(read(cfg.out_dir/directory/"test.json"), barrier()["initial_solution"])

    def test_precise_bad_target_repair_and_no_execution_until_valid(self):
        invalid = query("evaluate_actions", {"assignments": [{"resource_id": 2, "target_id": 5,
                                                              "expected_probability": 0.87}]})
        res = self.solve(barrier(), [model(), invalid, query("evaluate_actions", {
            "assignments": assignments([(4,3), (5,4)])}), choose("candidate:2")])
        self.assertIn("target_id=5", res["model_calls"][1]["protocol_error"])
        self.assertIn("[1, 4]", res["model_calls"][1]["protocol_error"])
        self.assertEqual(len(res["verification_history"]), 1)
        self.assertEqual(res["final_value"], 176)

    def test_low_budget_final_call_still_requires_explicit_model_decision(self):
        (self.sources/"test.json").write_text(json.dumps(barrier()), encoding="utf8")
        config = self.root/"limits.toml"
        config.write_text("[reflection]\nmax_case_tokens=23500\n", encoding="utf8")
        cfg = RuntimeConfig.load(str(self.sources), str(self.root/"result"), env={}, config_path=str(config))
        reply = plan(selection={"candidate_id": None, "solution": {"results": [2, 2, 1, 3, 4]}})
        client = OfflineModel(model(), reply)
        self.assertEqual(run_adaptive(cfg, client=client), 0)
        result = read(cfg.out_dir/"case_records/test.json")["result"]
        self.assertEqual(result["termination_reason"], "token_budget_final_decision")
        self.assertFalse(client.payloads[1]["tools"])
        self.assertEqual(result["decision_audit"]["accepted_reflection_commits"], 1)
        self.assertEqual(result["final_value"], 176)
        self.assertTrue(verifier.verify(cfg.out_dir, self.sources)["passed"])


if __name__ == "__main__":
    unittest.main()
