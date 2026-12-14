"""Offline public-beacon rematch against a fixed replay, separate from P/v scoring."""

from collections import defaultdict
from copy import deepcopy

from b05_reflection.reflection.adaptive.protocol import obj
from b05_reflection.scenarios.beacon import (
    MISSION_FIRST, REGION_FIRST, MissionProgress, _advance_mission, _region_providers, simulate_match,
)


def prepare(scene):
    red, blue = scene["game"]["team_ids"]
    replay = simulate_match(scene, {red: MISSION_FIRST, blue: REGION_FIRST})
    kinds = defaultdict(list)
    for entity in scene["entities"]:
        kinds[entity["kind"]].append(entity["id"])
    order = kinds["region"]
    state = deepcopy(scene["initial_state"])
    frames, baseline = [], []
    for row in replay["rounds"]:
        for event in row["events"]:
            state[event["entity_id"]].update(deepcopy(event["changes"]))
        baseline.append([row["plans"][red].get(zone, 0) for zone in order])
        # REGION_FIRST has no dependence on opponents or progress. It can be
        # frozen even when the evaluated schedule changes mission outcomes.
        frames.append({"budget": row["budgets"][red], "blue": row["plans"][blue],
                       "open_regions": {z: deepcopy(state[z]) for z in order if state[z]["open"]},
                       "links": [k for k in kinds["link"] if state[k]["available"]],
                       "missions": {k: deepcopy(state[k]) for k in kinds["mission"] if state[k]["active"]}})
    task = {"scenario_id": scene["scenario_id"], "order": order, "frames": frames, "teams": [red, blue], "missions": kinds["mission"],
            "start": {k: scene["initial_state"][k]["score"] for k in (red, blue)}, "rules": scene["game"]["rules"]}
    initial = {"dispatch": baseline}
    adapter = BeaconAdapter()
    if adapter.evaluate(task, initial, {})["metrics"]["totals"] != replay["final_scores"]:
        raise ValueError("Replay disagrees with simulator on the original strategies")
    return adapter, task, initial, {}, {}


def settle(task, frame, step, dispatch, progress):
    red, blue = task["teams"]
    regions = frame["open_regions"]
    plans = {red: dict(zip(task["order"], dispatch)), blue: frame["blue"]}
    providers = _region_providers(regions, (red, blue), plans)
    delta = {}
    for team in (red, blue):
        owned = {z for z, owner in providers.items() if owner == team}
        delta[team] = sum(regions[z]["round_points"] for z in owned)
        for name in task["missions"]:
            if name in frame["missions"]:
                delta[team] += _advance_mission(progress[team][name], frame["missions"][name],
                                                owned, set(frame["links"]), step)
            else:
                progress[team][name].consecutive_rounds = 0
    return delta


class BeaconAdapter:
    namespace = "beacon_rematch.v1"

    def describe(self, task):
        return {"task_type": self.namespace,
                "instruction": "这是已结束对局的离线复盘。已知上次公开回放的各轮环境与固定蓝队区域优先投入。"
                "提交红队完整方案，最大化终局红队总分减蓝队总分。基线是红队任务优先。"
                "dispatch每行代表一轮，按order列出各区域投入，非负整数、关闭区域填0、行和不超过当轮budget。蓝队任务进度也随红队方案重新计算。",
                **task}

    def solution_schema(self, task):
        width = len(task["order"])
        n = len(task["frames"])
        return obj({"dispatch": {"type": "array", "minItems": n, "maxItems": n,
                                 "items": {"type": "array", "minItems": width, "maxItems": width,
                                           "items": {"type": "integer", "minimum": 0}}}})

    def check_constraints(self, task, solution, constraints):
        if constraints or not isinstance(solution, dict) or set(solution) != {"dispatch"}:
            return ["Expected dispatch only"]
        rows = solution["dispatch"]
        if not isinstance(rows, list) or len(rows) != len(task["frames"]):
            return ["Wrong number of rounds"]
        for i, (row, frame) in enumerate(zip(rows, task["frames"]), 1):
            if (not isinstance(row, list) or len(row) != len(task["order"])
                    or any(type(v) is not int or v < 0 for v in row) or sum(row) > frame["budget"]
                    or any(v and z not in frame["open_regions"] for z, v in zip(task["order"], row))):
                return [f"Invalid allocations or excess budget at round {i}"]
        return []

    def evaluate(self, task, solution, evaluation_config):
        red, blue = task["teams"]
        totals = task["start"].copy()
        progress = {t: {name: MissionProgress() for name in task["missions"]} for t in task["teams"]}
        for i, (frame, row) in enumerate(zip(task["frames"], solution["dispatch"]), 1):
            for team, points in settle(task, frame, i, row, progress).items():
                totals[team] += points
        return {"score": totals[red] - totals[blue], "metrics": {"totals": totals}}

    def assess(self, task, before, after, evaluation_config):
        delta = after["score"] - before["score"]
        return {"verdict": "improved" if delta > 0 else "worse" if delta < 0 else "equivalent",
                "verified": True, "delta": delta, "reason": "terminal red minus blue"}

    def target_reached(self, task, evaluation, target):
        return evaluation["score"] >= target

    def tools(self, task):
        return {}

    def diagnostics(self, task, solution):
        return {}

    def compare(self, task, first, second):
        return {"changed_rounds": [i for i, (a, b) in enumerate(zip(first["dispatch"], second["dispatch"]), 1) if a != b]}
