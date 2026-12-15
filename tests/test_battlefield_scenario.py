"""Scenario contract, paired replays and round evidence for the command exercise."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCENES = ROOT / "data" / "battlefield_command" / "B05_方案" / "B05_Scene"
RED, BLUE = "red-command", "blue-command"
WATCH, SUPPLY, DEPTH = "joint-watch", "urgent-supply", "depth-command"
GUARD, LINK = "guard-post", "relay-guard-link"
OUTPOST, RIDGE = "radar-outpost", "relay-ridge"
CORE, HUB = "command-core", "logistics-hub"
sys.path.insert(0, str(SRC))
from b05_reflection.memory.graph import query_rounds
from b05_reflection.memory.ingest import ingest_replay
from b05_reflection.scenarios import load_scene
from b05_reflection.scenarios.beacon import MISSION_FIRST, REGION_FIRST, simulate_match
from b05_reflection.scenarios.simulate import simulate_directory


def scene_at(index):
    return load_scene(SCENES / f"scene_0_{index}.json")


class BattlefieldDataChecks(unittest.TestCase):
    def test_directory_cli_and_shared_topology(self):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "b05_reflection.scenarios", str(SCENES)],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True,
            encoding="utf-8", timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("10 passed, 0 failed", result.stdout)
        baseline = scene_at(0)
        self.assertEqual(baseline["events"], [])
        self.assertEqual(baseline["game"]["team_ids"], [RED, BLUE])
        self.assertEqual(baseline["game"]["round_limit"], 8)
        for index in range(10):
            with self.subTest(case=index):
                scene = scene_at(index)
                self.assertEqual(scene["scenario_set_id"], "battlefield-command-exercise")
                self.assertEqual(scene["case_type"], "dynamic" if index else "baseline")
                for key in ("entities", "initial_state", "game", "design"):
                    self.assertEqual(scene[key], baseline[key])
                self.assertTrue(scene["description"] and scene["capabilities"])

        state = baseline["initial_state"]
        self.assertEqual(state[RED], state[BLUE])
        self.assertEqual(state[RED], {"round_budget": 8, "score": 0})
        kinds = {entity["id"]: entity["kind"] for entity in baseline["entities"]}
        self.assertEqual(set(state), set(kinds))
        for kind, count in (("team", 2), ("region", 5), ("link", 6), ("mission", 3)):
            self.assertEqual(list(kinds.values()).count(kind), count)
        used_links = set()
        for mission in (WATCH, SUPPLY, DEPTH):
            self.assertEqual(kinds[mission], "mission")
            self.assertIs(state[mission]["active"], mission != SUPPLY)
            self.assertEqual(len(state[mission]["stages"]), 2)
            for stage in state[mission]["stages"]:
                link, = stage["required_links"]
                used_links.add(link)
                self.assertEqual(kinds[link], "link")
                self.assertIs(state[link]["available"], True)
                regions = stage["required_regions"]
                self.assertEqual(state[link]["regions"], regions)
                self.assertEqual(len(set(regions)), 2)
                for region in regions:
                    self.assertEqual(kinds[region], "region")
                    self.assertIs(state[region]["open"], True)
                self.assertIn(sum(state[r]["minimum_support"] for r in regions), (5, 6))
        self.assertEqual(len(used_links), 6)

    def test_loader_rejects_invalid_documents(self):
        original = scene_at(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for error, mutate in (
                ("integer 1", lambda s: s.update(schema_version=True)),
                ("previous step", lambda s: s["events"].reverse()),
                ("unknown entity", lambda s: s["events"][0].update(entity_id="unknown")),
                ("at least one field", lambda s: s["events"][0].update(changes={})),
                ("initial_state must be", lambda s: s.pop("initial_state")),
                ("is required", lambda s: s["initial_state"].pop(GUARD)),
            ):
                with self.subTest(error=error):
                    scene = deepcopy(original)
                    mutate(scene)
                    path.write_text(json.dumps(scene), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        load_scene(path)

    def test_simulator_rejects_event_after_round_limit(self):
        scene = scene_at(1)
        scene["events"][-1]["step"] = scene["game"]["round_limit"] + 1
        with self.assertRaisesRegex(ValueError, r"event step 9 exceeds game\.round_limit"):
            simulate_match(scene, {RED: REGION_FIRST, BLUE: MISSION_FIRST})


class BattlefieldReplayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = simulate_directory(SCENES)
        cls.cases = cls.report["cases"]

    def test_paired_scores_plans_and_accounting(self):
        first_scores = [
            (92, 94), (98, 81), (92, 97), (74, 64), (92, 81),
            (93, 87), (71, 94), (77, 78), (98, 81), (74, 65),
        ]
        # Only these cases bind unequal budgets to the team rather than the strategy.
        asymmetric_second = {6: (53, 116), 9: (67, 96)}
        self.assertEqual([c["file"] for c in self.cases], [f"scene_0_{i}.json" for i in range(10)])
        for index, case in enumerate(self.cases):
            scene = scene_at(index)
            self.assertEqual(len(case["matches"]), 2)
            first = first_scores[index]
            expected = (first, asymmetric_second.get(index, first[::-1]))

            for i, (region, mission) in enumerate(((RED, BLUE), (BLUE, RED))):
                with self.subTest(case=index, mission_first=mission):
                    match = case["matches"][i]
                    state = deepcopy(scene["initial_state"])
                    scores = dict(zip((RED, BLUE), expected[i]))
                    self.assertEqual(match["strategies"], {region: REGION_FIRST, mission: MISSION_FIRST})
                    self.assertEqual(match["final_scores"], scores)
                    self.assertEqual(match["winner"], max(scores, key=scores.get))
                    self.assertEqual([r["step"] for r in match["rounds"]], list(range(1, 9)))
                    totals = {RED: 0, BLUE: 0}
                    for record in match["rounds"]:
                        step = record["step"]
                        events = [e for e in scene["events"] if e["step"] == step]
                        self.assertEqual(record["events"], events)
                        for event in events:
                            state[event["entity_id"]].update(event["changes"])
                        providers = record["region_providers"]
                        self.assertEqual(set(providers), {key for key, s in state.items() if s.get("open")})
                        for node, owner in providers.items():
                            red, blue = (record["plans"][t].get(node, 0) for t in (RED, BLUE))
                            if red == blue or max(red, blue) < state[node]["minimum_support"]:
                                self.assertIsNone(owner)
                            else:
                                self.assertEqual(owner, RED if red > blue else BLUE)
                        for team in totals:
                            plan = record["plans"][team]
                            self.assertLessEqual(plan.keys(), providers.keys())
                            self.assertTrue(all(type(v) is int and v >= 0 for v in plan.values()))
                            self.assertEqual(record["budgets"][team], state[team]["round_budget"])
                            self.assertLessEqual(sum(plan.values()), record["budgets"][team])
                            points = sum(state[r]["round_points"] for r, owner in providers.items() if owner == team)
                            bonus = sum(state[mid]["completion_points"]
                                        for mid, p in record["mission_progress"][team].items()
                                        if p["completed_round"] == step)
                            self.assertEqual(record["round_scores"][team],
                                             {"region_points": points, "mission_points": bonus})
                            totals[team] += points + bonus
                        self.assertEqual(record["cumulative_scores"], totals)
                    self.assertEqual(match["final_scores"], totals)

    def test_baseline_distinct_control_and_two_completions(self):
        for match, team in zip(self.cases[0]["matches"], (BLUE, RED)):
            rounds = match["rounds"]
            self.assertEqual(set(rounds[0]["region_providers"].values()), {RED, BLUE})
            self.assertEqual(rounds[2]["mission_progress"][team][WATCH]["completed_round"], 3)
            self.assertEqual(rounds[2]["round_scores"][team]["mission_points"], 10)
            self.assertEqual(rounds[-1]["mission_progress"][team][DEPTH]["completed_round"], 8)

    def test_interruption_preserves_stage_and_restores_streak_once(self):
        for match, team in zip(self.cases[1]["matches"], (BLUE, RED)):
            rounds = match["rounds"]
            progress = [r["mission_progress"][team][WATCH] for r in rounds]
            for step, available in [(3, False), (5, True)]:
                self.assertEqual(rounds[step - 1]["events"], [
                    {"step": step, "entity_id": LINK, "changes": {"available": available}}
                ])
            self.assertEqual([p["completed_stages"] for p in progress], [1, 1, 1, 1, 1, 2, 2, 2])
            self.assertEqual([p["consecutive_rounds"] for p in progress], [0, 1, 0, 0, 1, 0, 0, 0])
            self.assertEqual(progress[5]["completed_round"], 6)
            self.assertEqual(progress[5]["status"], "completed")
            self.assertEqual([r["round_scores"][team]["mission_points"] for r in rounds],
                             [0, 0, 0, 0, 0, 10, 0, 0])

    def test_urgent_release_changes_only_current_and_future_plans(self):
        for i, team in enumerate((BLUE, RED)):
            baseline = self.cases[0]["matches"][i]["rounds"]
            rounds = self.cases[2]["matches"][i]["rounds"]
            self.assertEqual(rounds[:3], baseline[:3])
            self.assertEqual(rounds[2]["mission_progress"][team][SUPPLY]["status"], "unreleased")
            self.assertEqual(rounds[3]["events"], [{"step": 4, "entity_id": SUPPLY, "changes": {"active": True}}])
            self.assertNotEqual(rounds[3]["plans"][team], baseline[3]["plans"][team])
            self.assertEqual(rounds[3]["plans"][team], {"relay-ridge": 4, "logistics-hub": 4})
            self.assertEqual(rounds[3]["mission_progress"][team][SUPPLY]["completed_stages"], 1)
            self.assertEqual(rounds[4]["mission_progress"][team][SUPPLY]["completed_round"], 5)
            self.assertEqual(rounds[4]["round_scores"][team]["mission_points"], 13)

    def test_compound_budget_precedes_planning_and_costs_one_round(self):
        normal_budget = scene_at(3)
        normal_budget["events"] = [e for e in normal_budget["events"] if "round_budget" not in e["changes"]]
        for match, team in zip(self.cases[3]["matches"], (BLUE, RED)):
            rounds = match["rounds"]
            self.assertEqual([e["entity_id"] for e in rounds[2]["events"]], [RED, BLUE, LINK])
            self.assertEqual(rounds[2]["events"][-1]["changes"], {"available": False})
            for record in rounds[2:4]:
                self.assertEqual(record["budgets"], {RED: 5, BLUE: 5})
                for plan in record["plans"].values():
                    self.assertEqual(plan, {"command-core": 3, GUARD: 2})
                self.assertTrue(all(owner is None for owner in record["region_providers"].values()))
            self.assertEqual(rounds[3]["mission_progress"][team][SUPPLY]["status"], "active")
            self.assertEqual(rounds[4]["budgets"], {RED: 8, BLUE: 8})
            self.assertEqual(rounds[4]["events"][-1]["changes"], {"available": True})
            self.assertEqual(rounds[4]["plans"][team], {"relay-ridge": 4, "logistics-hub": 4})
            self.assertEqual(rounds[5]["mission_progress"][team][SUPPLY]["completed_round"], 6)
            self.assertEqual(rounds[5]["round_scores"][team]["mission_points"], 13)
            expired = rounds[6]["mission_progress"][team][WATCH]
            self.assertEqual(expired, {"status": "expired", "completed_stages": 1,
                                      "consecutive_rounds": 1, "completed_round": None})
            self.assertEqual(rounds[7]["mission_progress"][team][WATCH], expired)
            control = simulate_match(normal_budget, match["strategies"])["rounds"]
            final = control[-1]["mission_progress"][team]
            self.assertEqual(final[SUPPLY]["completed_round"], 5)
            self.assertEqual(final[WATCH]["completed_round"], 7)

    def test_closure_reopens_at_last_viable_round(self):
        late = scene_at(4)
        late["events"][-1]["step"] += 1
        for match, team in zip(self.cases[4]["matches"], (BLUE, RED)):
            rounds = match["rounds"]
            for step, opened in [(3, False), (6, True)]:
                self.assertEqual(rounds[step - 1]["events"], [
                    {"step": step, "entity_id": GUARD, "changes": {"open": opened}}
                ])
            for record in rounds[2:5]:
                self.assertNotIn(GUARD, record["region_providers"])
                for plan in record["plans"].values():
                    self.assertNotIn(GUARD, plan)
            self.assertEqual(rounds[5]["region_providers"][GUARD], team)
            self.assertEqual(rounds[5]["mission_progress"][team][WATCH]["consecutive_rounds"], 1)
            deadline = late["initial_state"][WATCH]["deadline_round"]
            self.assertEqual(deadline, 7)
            self.assertEqual(rounds[6]["mission_progress"][team][WATCH]["completed_round"], deadline)
            self.assertEqual(rounds[6]["round_scores"][team]["mission_points"], 10)
            delayed = simulate_match(late, match["strategies"])["rounds"]
            missed = delayed[6]["mission_progress"][team][WATCH]
            self.assertEqual((missed["status"], missed["consecutive_rounds"]), ("expired", 1))
            self.assertEqual(delayed[7]["mission_progress"][team][WATCH], missed)
            self.assertTrue(all(r["round_scores"][team]["mission_points"] == 0 for r in delayed))

    def test_fortification_and_value_shift_changes_feasibility_and_priority(self):
        scene = scene_at(5)
        self.assertEqual(scene["scenario_id"], "battlefield-command-fortification-shift")
        self.assertEqual(scene["events"], [
            {"step": 3, "entity_id": GUARD, "changes": {"minimum_support": 6}},
            {"step": 3, "entity_id": OUTPOST, "changes": {"round_points": 9}},
            {"step": 6, "entity_id": GUARD, "changes": {"minimum_support": 2}},
            {"step": 8, "entity_id": OUTPOST, "changes": {"round_points": 3}},
        ])
        # Isolate the two simultaneous changes without modifying the fixture.
        threshold_only = dict(scene, events=[e for e in scene["events"] if e["entity_id"] == GUARD])
        value_only = dict(scene, events=[e for e in scene["events"] if e["entity_id"] == OUTPOST])
        for i, (region, mission) in enumerate(((RED, BLUE), (BLUE, RED))):
            match = self.cases[5]["matches"][i]
            rounds = match["rounds"]
            self.assertEqual(rounds[:2], self.cases[0]["matches"][i]["rounds"][:2])
            changed = rounds[2]
            cost = scene["initial_state"][RIDGE]["minimum_support"]
            cost += changed["events"][0]["changes"]["minimum_support"]
            self.assertGreater(cost, changed["budgets"][mission])
            self.assertEqual(changed["plans"][mission], {RIDGE: 4, CORE: 4})
            self.assertEqual(list(changed["plans"][region]), [OUTPOST, CORE])
            self.assertEqual(changed["round_scores"][region]["region_points"], 9)
            watch = [r["mission_progress"][mission][WATCH] for r in rounds]
            self.assertEqual([p["consecutive_rounds"] for p in watch], [0, 1, 0, 0, 0, 1, 0, 0])
            self.assertEqual(watch[2]["completed_stages"], 1)
            self.assertEqual(rounds[3]["mission_progress"][mission][DEPTH]["completed_stages"], 1)
            self.assertEqual(rounds[4]["region_providers"][OUTPOST], mission)
            self.assertEqual(rounds[4]["round_scores"][mission]["region_points"], 17)
            self.assertEqual(rounds[5]["plans"][mission], {RIDGE: 4, GUARD: 3})
            self.assertEqual(watch[6]["completed_round"], 7)
            self.assertEqual(rounds[7]["plans"][region], rounds[0]["plans"][region])
            self.assertEqual(rounds[7]["mission_progress"][mission][DEPTH]["status"], "expired")

            no_shift = simulate_match(threshold_only, match["strategies"])["rounds"][2]
            self.assertEqual(list(no_shift["plans"][region]), [CORE, HUB])
            self.assertEqual(no_shift["plans"][mission], changed["plans"][mission])
            no_rise = simulate_match(value_only, match["strategies"])["rounds"][2]
            self.assertEqual(no_rise["plans"][mission], {RIDGE: 4, GUARD: 3})
            self.assertEqual(no_rise["mission_progress"][mission][WATCH]["completed_round"], 3)

    def test_asymmetric_surge_reveals_underdog_pressure_in_both_strategies(self):
        scene = scene_at(6)
        self.assertEqual(scene["scenario_id"], "battlefield-command-asymmetric-surge")
        self.assertEqual(scene["events"], [
            {"step": 3, "entity_id": RED, "changes": {"round_budget": 5}},
            {"step": 3, "entity_id": BLUE, "changes": {"round_budget": 10}},
            {"step": 6, "entity_id": RED, "changes": {"round_budget": 8}},
            {"step": 6, "entity_id": BLUE, "changes": {"round_budget": 8}},
        ])
        first, second = self.cases[6]["matches"]
        self.assertNotEqual(first["final_scores"][BLUE], second["final_scores"][RED])
        for i, match in enumerate((first, second)):
            self.assertEqual(match["winner"], BLUE)
            self.assertEqual(match["rounds"][:2], self.cases[0]["matches"][i]["rounds"][:2])
            for r in match["rounds"]:
                expected = {RED: 5, BLUE: 10} if 3 <= r["step"] <= 5 else {RED: 8, BLUE: 8}
                self.assertEqual(r["budgets"], expected)

        # Region-first loses the hub. Mission-first cannot spend all ten units.
        rounds = first["rounds"]
        for r in rounds[2:5]:
            self.assertEqual(r["plans"][RED], {CORE: 3, GUARD: 2})
            self.assertEqual(r["region_providers"][RIDGE], BLUE)
            baseline = self.cases[0]["matches"][0]["rounds"][r["step"] - 1]
            self.assertEqual(r["plans"][BLUE], baseline["plans"][BLUE])
        self.assertEqual([sum(r["plans"][BLUE].values()) for r in rounds[2:5]], [7, 8, 8])
        self.assertEqual([r["round_scores"][RED]["region_points"] for r in rounds[2:5]], [8, 2, 2])
        self.assertEqual(rounds[2]["mission_progress"][BLUE][WATCH]["completed_round"], 3)
        self.assertEqual(rounds[7]["mission_progress"][BLUE][DEPTH]["completed_round"], 8)

        # With strategies swapped, a 3:3 tie on the ridge blocks progress.
        rounds = second["rounds"]
        for r in rounds[2:5]:
            self.assertEqual(r["plans"][RED], {RIDGE: 3, GUARD: 2})
            self.assertEqual(r["plans"][BLUE], {CORE: 3, HUB: 3, RIDGE: 3})
            self.assertIsNone(r["region_providers"][RIDGE])
            self.assertEqual(r["mission_progress"][RED][WATCH]["consecutive_rounds"], 0)
            self.assertEqual(r["round_scores"][RED]["region_points"], 2)
            self.assertEqual(r["round_scores"][BLUE]["region_points"], 15)
        self.assertEqual(rounds[5]["region_providers"][RIDGE], RED)
        self.assertEqual(rounds[6]["mission_progress"][RED][WATCH]["completed_round"], 7)
        self.assertEqual(rounds[7]["mission_progress"][RED][DEPTH]["status"], "expired")
        no_surge = dict(scene, events=[e for e in scene["events"] if e["entity_id"] == RED])
        control = simulate_match(no_surge, second["strategies"])["rounds"][2]
        self.assertNotIn(RIDGE, control["plans"][BLUE])
        self.assertEqual(control["region_providers"][RIDGE], RED)
        self.assertIsNone(control["region_providers"][GUARD])

    def test_scene_identity_and_final_mission_records(self):
        suffixes = (
            "baseline", "interference", "urgent", "compound", "closure",
            "fortification-shift", "asymmetric-surge", "deadline-advance",
            "handover-review", "staggered-rotation",
        )
        for i, case in enumerate(self.cases):
            with self.subTest(case=i):
                scene = scene_at(i)
                self.assertEqual(case["scenario_id"], f"battlefield-command-{suffixes[i]}")
                self.assertEqual(case["scenario_id"], scene["scenario_id"])
                state = scene["initial_state"]
                for entity in scene["entities"]:
                    self.assertTrue(entity["name"].strip())
                    for stage in state[entity["id"]].get("stages", []):
                        self.assertTrue(stage["name"].strip())
                # Check the effective deadline and release state after all events.
                missions = deepcopy(state)
                for event in scene["events"]:
                    missions[event["entity_id"]].update(event["changes"])
                for match in case["matches"]:
                    for team in (RED, BLUE):
                        for mid in (WATCH, SUPPLY, DEPTH):
                            mission = missions[mid]
                            history = [r["mission_progress"][team][mid] for r in match["rounds"]]
                            last = history[-1]
                            if last["completed_round"] is not None:
                                self.assertEqual(last["status"], "completed")
                                self.assertLessEqual(last["completed_round"], mission["deadline_round"])
                                self.assertEqual(last["completed_stages"], len(mission["stages"]))
                            elif mission["active"]:
                                self.assertEqual(last["status"], "expired")
                                self.assertEqual(history[mission["deadline_round"] - 1], last)
                            else:
                                self.assertEqual(last["status"], "unreleased")

    def test_advanced_deadline_switches_priority_after_first_round(self):
        scene = scene_at(7)
        self.assertEqual(scene["initial_state"][DEPTH]["deadline_round"], 8)
        self.assertEqual(scene["events"], [
            {"step": 2, "entity_id": DEPTH, "changes": {"deadline_round": 6}},
        ])
        for i, team in enumerate((BLUE, RED)):
            rounds = self.cases[7]["matches"][i]["rounds"]
            baseline = self.cases[0]["matches"][i]["rounds"]
            self.assertEqual(rounds[0], baseline[0])
            self.assertNotEqual(rounds[1]["plans"][team], baseline[1]["plans"][team])
            self.assertEqual(rounds[1]["plans"][team], {RIDGE: 4, CORE: 4})
            self.assertEqual(rounds[5]["mission_progress"][team][DEPTH]["completed_round"], 6)
            self.assertEqual(rounds[5]["round_scores"][team]["mission_points"], 8)
            missed = rounds[6]["mission_progress"][team][WATCH]
            self.assertEqual((missed["status"], missed["completed_stages"], missed["consecutive_rounds"]),
                             ("expired", 1, 1))

    def test_stricter_handover_keeps_signed_stage_and_current_streak(self):
        scene = scene_at(8)
        stages = deepcopy(scene["initial_state"][WATCH]["stages"])
        self.assertEqual(stages[1]["consecutive_rounds"], 2)
        stages[1]["consecutive_rounds"] = 3
        self.assertEqual(scene["events"], [
            {"step": 3, "entity_id": WATCH, "changes": {"stages": stages}},
        ])
        for i, team in enumerate((BLUE, RED)):
            rounds = self.cases[8]["matches"][i]["rounds"]
            self.assertEqual(rounds[:2], self.cases[0]["matches"][i]["rounds"][:2])
            progress = [r["mission_progress"][team][WATCH] for r in rounds]
            self.assertEqual([p["completed_stages"] for p in progress[:4]], [1, 1, 1, 2])
            self.assertEqual([p["consecutive_rounds"] for p in progress[:4]], [0, 1, 2, 0])
            self.assertEqual(progress[3]["completed_round"], 4)
            self.assertEqual([r["round_scores"][team]["mission_points"] for r in rounds],
                             [0, 0, 0, 10, 0, 0, 0, 0])
            self.assertEqual(rounds[-1]["mission_progress"][team][DEPTH]["status"], "expired")

    def test_staggered_rotation_equal_total_budgets_and_same_strategy_matches(self):
        scene = scene_at(9)
        self.assertEqual(scene["events"], [
            {"step": 3, "entity_id": RED, "changes": {"round_budget": 5}},
            {"step": 5, "entity_id": RED, "changes": {"round_budget": 8}},
            {"step": 5, "entity_id": BLUE, "changes": {"round_budget": 5}},
            {"step": 7, "entity_id": BLUE, "changes": {"round_budget": 8}},
        ])
        for i, team in enumerate((BLUE, RED)):
            rounds = self.cases[9]["matches"][i]["rounds"]
            self.assertEqual(rounds[:2], self.cases[0]["matches"][i]["rounds"][:2])
            for side, start in ((RED, 3), (BLUE, 5)):
                budgets = [r["budgets"][side] for r in rounds]
                self.assertEqual(budgets, [5 if start <= step < start + 2 else 8 for step in range(1, 9)])
                self.assertEqual(sum(budgets), 58)
            final = rounds[-1]["mission_progress"][team]
            self.assertEqual(final[WATCH]["completed_round"], (3, 6)[i])
            self.assertEqual(final[DEPTH]["status"], "expired")
        for strategy, scores in ((REGION_FIRST, (14, 14)), (MISSION_FIRST, (31, 15))):
            match = simulate_match(scene, {RED: strategy, BLUE: strategy})
            self.assertEqual(match["final_scores"], {RED: scores[0], BLUE: scores[1]})
            self.assertEqual(match["winner"], None if strategy == REGION_FIRST else RED)

    def test_graph_idempotence_and_round_evidence(self):
        with tempfile.TemporaryDirectory(prefix="b05-command-") as directory:
            replay = Path(directory) / "replay.json"
            database = Path(directory) / "graph.sqlite"
            replay.write_text(json.dumps(self.report, ensure_ascii=False), encoding="utf-8")
            first = ingest_replay(replay, database)
            second = ingest_replay(replay, database)
            self.assertEqual(first["rounds"], 160)
            self.assertEqual(first["replay_id"], second["replay_id"])
            for key in ("inserted_nodes", "inserted_edges", "inserted_claims"):
                self.assertGreater(first[key], 0)
                self.assertEqual(second[key], 0)
            for key in ("total_nodes", "total_edges"):
                self.assertEqual(first[key], second[key])
            # Check all event positions, including nested stage replacements and
            # both updates at the round-five handover in the rotation case.
            for index in (7, 8, 9):
                case = self.cases[index]
                for i, match in enumerate(case["matches"]):
                    for j, original in enumerate(match["rounds"]):
                        for k, event in enumerate(original["events"]):
                            record, = query_rounds(
                                database, scenario=case["scenario_id"], match_index=i + 1,
                                entity=event["entity_id"], step=original["step"],
                            )
                            evidence, = record["events"]
                            pointer = f"/cases/{index}/matches/{i}/rounds/{j}/events/{k}"
                            self.assertEqual(evidence["source_pointer"], pointer)
                            self.assertEqual(evidence["changes"], event["changes"])

            for index, entity, event_index, changes in [
                (1, LINK, 0, {"available": False}),
                (4, GUARD, 0, {"open": False}),
                (5, GUARD, 0, {"minimum_support": 6}),
                (5, OUTPOST, 1, {"round_points": 9}),
                (6, RED, 0, {"round_budget": 5}),
                (6, BLUE, 1, {"round_budget": 10}),
            ]:
                case = self.cases[index]
                for i, team in enumerate((BLUE, RED)):
                    with self.subTest(case=index, entity=entity, match=i + 1):
                        filters = dict(scenario=case["scenario_id"], entity=entity, mission=WATCH, match_index=i + 1)
                        self.assertEqual(query_rounds(database, step=2, **filters), [])
                        record, = query_rounds(database, step=3, **filters)
                        self.assertEqual(Path(record["source_path"]), replay.resolve())
                        prefix = f"/cases/{index}/matches/{i}/rounds"
                        self.assertEqual(record["source_pointer"], f"{prefix}/2")
                        event, = record["events"]
                        self.assertEqual(event["source_pointer"], f"{prefix}/2/events/{event_index}")
                        self.assertEqual(event["entity_id"], entity)
                        self.assertEqual(event["changes"], changes)
                        original = case["matches"][i]["rounds"]
                        self.assertEqual(event["changes"], original[2]["events"][event_index]["changes"])
                        obs = next(o for o in record["mission_observations"] if o["team_id"] == team)
                        suffix = f"/mission_progress/{team}/{WATCH}"
                        self.assertEqual(obs["source_pointer"], f"{prefix}/2{suffix}")
                        self.assertEqual(obs["before_source_pointer"], f"{prefix}/1{suffix}")
                        self.assertEqual(obs["before"], original[1]["mission_progress"][team][WATCH])
                        self.assertEqual(obs["after"], original[2]["mission_progress"][team][WATCH])
                        self.assertEqual((obs["before"]["consecutive_rounds"], obs["after"]["consecutive_rounds"]), (1, 0))
                        expected = "completed" if index == 6 and team == BLUE else "active"
                        self.assertEqual(obs["after"]["status"], expected)


if __name__ == "__main__":
    unittest.main()
