"""Independent beacon replay and exhaustive DP. No offline optimum enters the model."""

from copy import deepcopy
from functools import lru_cache
from itertools import product


def checker(scene, *, solve=True):
    initial = deepcopy(scene["initial_state"])
    teams = scene["game"]["team_ids"]
    red, blue = teams
    order = [e["id"] for e in scene["entities"] if e["kind"] == "region"]
    names = [e["id"] for e in scene["entities"] if e["kind"] == "mission"]
    frames = []
    for step in range(1, scene["game"]["round_limit"] + 1):
        for event in scene["events"]:
            if event["step"] == step:
                initial[event["entity_id"]].update(event["changes"])
        state = deepcopy(initial)
        remaining = state[blue]["round_budget"]
        opponent = [0] * len(order)
        for z in sorted(order, key=lambda z: (-state[z]["round_points"], state[z]["minimum_support"], z)):
            if state[z]["open"] and remaining >= state[z]["minimum_support"]:
                opponent[order.index(z)] = state[z]["minimum_support"]
                remaining -= state[z]["minimum_support"]
        frames.append((state, opponent))

    def control(i, row):
        state, opponent = frames[i]
        if (len(row) != len(order) or any(type(x) is not int or x < 0 for x in row)
                or sum(row) > state[red]["round_budget"]):
            raise ValueError("Invalid dispatch or budget")
        held = [set(), set()]
        for z, a, b in zip(order, row, opponent):
            if not state[z]["open"] and a:
                raise ValueError("Closed region")
            if a != b and max(a, b) >= state[z]["minimum_support"]:
                held[int(a < b)].add(z)
        return tuple(map(frozenset, held))

    def transition(i, owners, progress):
        state = frames[i][0]
        next_state, reward = [], 0
        for j, side in enumerate(owners):
            points = sum(state[z]["round_points"] for z in side)
            for k, name in enumerate(names):
                mission = state[name]
                phase, streak = progress[j * len(names) + k]
                if mission["active"] and phase < len(mission["stages"]) and i + 1 <= mission["deadline_round"]:
                    stage = mission["stages"][phase]
                    ok = (set(stage["required_regions"]) <= side and
                          all(state[link]["available"] for link in stage["required_links"]))
                    streak = streak + 1 if ok else 0
                    if streak >= stage["consecutive_rounds"]:
                        phase, streak = phase + 1, 0
                        if phase == len(mission["stages"]):
                            points += mission["completion_points"]
                else:
                    streak = 0
                next_state.append((phase, streak))
            reward += points if j == 0 else -points
        return tuple(next_state), reward

    start = ((0, 0),) * (len(names) * 2)
    base = scene["initial_state"][red]["score"] - scene["initial_state"][blue]["score"]

    def score(solution):
        if set(solution) != {"dispatch"} or len(solution["dispatch"]) != len(frames):
            raise ValueError("Incomplete schedule")
        progress, total = start, base
        for i, row in enumerate(solution["dispatch"]):
            progress, delta = transition(i, control(i, row), progress)
            total += delta
        return total

    if not solve:
        return score

    # No other history affects the next transition. Enumerate all feasible
    # dispatches, retaining a witness per ownership pattern for each round.
    actions = []
    for i, (state, _) in enumerate(frames):
        budget = state[red]["round_budget"]
        domains = [range(budget + 1) if state[z]["open"] else [0] for z in order]
        actions.append({control(i, row): row for row in product(*domains) if sum(row) <= budget})

    @lru_cache(None)
    def optimum(i, progress):
        if i == len(frames):
            return 0, ()
        candidates = []
        for owners, row in actions[i].items():
            new_progress, gain = transition(i, owners, progress)
            future, later = optimum(i + 1, new_progress)
            candidates.append((gain + future, (row,) + later))
        return max(candidates)

    value, path = optimum(0, start)
    witness = {"dispatch": [list(row) for row in path]}
    if score(witness) != value + base:
        raise ValueError("Beacon optimum witness failed")
    return score, value + base, witness
