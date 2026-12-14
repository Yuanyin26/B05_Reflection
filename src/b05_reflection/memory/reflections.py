"""Traceable reflection observations in the replay graph's nodes and edges."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .graph import query_rounds, store_graph
from .records import ReplayGraph


COMPONENTS = ("information", "representation", "evaluation", "strategy", "execution")
_STORAGE_ERRORS = (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError)


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def short(text, size=180):
    return " ".join(text.split())[:size]


def reflection_graph(namespace, fingerprint, label, rounds):
    """One immutable evidence node per round. A claim remains a hypothesis."""
    graph = ReplayGraph("reflection:" + fingerprint)
    task_node = graph.add_node("task:" + fingerprint, "reflection_task", namespace, fingerprint=fingerprint)
    for row in rounds:
        if "decision_event" not in row or "error" in row:
            continue
        steps = row["decision_event"]["steps"]
        plans = [s["plan"] for s in steps]
        hypotheses = [h for p in plans for h in p["hypotheses"]]
        tools = [t for s in steps for t in s["tools"]]
        trial_ids = {entry["evaluation"]["id"] for t in tools for entry in t["candidate_feedback"].values()
                     if not entry["previously_evaluated"]}
        trial_ids.update(v["evaluation"]["id"] for v in row["candidates"] if v["solution"] != row["before_solution"])
        outcome = "improved" if row["accepted"] else "no_gain" if trial_ids else "untested"
        proof = {"task": fingerprint, "case": label, "round": row["round"], "outcome": outcome,
                 "score_before": row["score_before"], "score_after": row["score_after"],
                 "evaluations": sorted(trial_ids), "diagnosis": short(row["plan"]["diagnosis"], 360),
                 "base_hash": digest(row["before_solution"]), "final_hash": digest(row["after_solution"]),
                 "trace_hash": digest(steps)}
        event = graph.add_node("reflection:" + digest(proof), "reflection_round", namespace, **proof)
        graph.edges.add((task_node, "has_reflection", event))
        for t in tools:
            probe = graph.add_node(event + "/" + t["id"], "reflection_test", t["request"]["name"],
                                   tool_id=t["id"], status=t["status"], request_hash=digest(t["request"]),
                                   evaluations=[item["evaluation"]["id"] for item in t["candidate_feedback"].values()])
            graph.edges.add((event, "tested_with", probe))
        for h in hypotheses:
            node = graph.add_node("hypothesis:" + digest([namespace, h]), "reflection_hypothesis", h["component"],
                                  claim=short(h["claim"]), expected=short(h["expected_observation"]),
                                  evidence=h["evidence_ids"])
            graph.edges.add((event, "considered", node))
        component = hypotheses[-1]["component"] if hypotheses else "strategy"
        lessons = [lesson for p in plans for lesson in p["lessons"] if lesson["claim"].strip()]
        if not lessons and hypotheses:
            lessons = [{"claim": hypotheses[-1]["claim"], "conditions": [], "scope": "task"}]
        for lesson in lessons:
            text = short(lesson["claim"])
            conditions = sorted({short(c, 80) for c in lesson["conditions"] if c.strip()})
            if not text:
                continue
            key = digest([namespace, lesson["scope"], " ".join(lesson["claim"].split()),
                          sorted({" ".join(c.split()) for c in lesson["conditions"] if c.strip()})])
            claim = graph.add_node("lesson:" + key, "reflection_lesson", namespace, claim=text,
                                   conditions=conditions[:4], scope=lesson["scope"])
            graph.edges.add((event, "reports_" + component, claim))
    return graph


def query_lessons(database, namespace, *, exclude="", focus="all", limit=3):
    """Aggregate both directions before limiting. Never select one side of a mixed observation."""
    if focus not in (*COMPONENTS, "all") or type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Invalid graph focus or limit")
    sql = """
    WITH observations AS (
        SELECT l.id, l.data, r.id AS source, r.rowid AS sequence, e.relation,
               json_extract(r.data, '$.outcome') AS outcome, json_extract(r.data, '$.task') AS task
        FROM nodes l JOIN edges e ON e.target=l.id JOIN nodes r ON r.id=e.source
        WHERE l.kind='reflection_lesson' AND l.lookup_key=:namespace
          AND r.kind='reflection_round' AND r.lookup_key=:namespace
          AND json_extract(r.data, '$.task')<>:exclude
          AND json_extract(r.data, '$.outcome') IN ('improved','no_gain')
    )
    SELECT id, data, count(DISTINCT CASE WHEN outcome='improved' THEN task END),
           count(DISTINCT CASE WHEN outcome='no_gain' THEN task END),
           min(CASE WHEN outcome='improved' THEN source END),
           min(CASE WHEN outcome='no_gain' THEN source END)
    FROM observations GROUP BY id
    HAVING :focus='all' OR max(relation='reports_' || :focus)
    ORDER BY max(sequence) DESC, id LIMIT :limit
    """
    result = []
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro", uri=True, timeout=1)) as db:
        for key, data, wins, misses, positive, negative in db.execute(
                sql, {"namespace": namespace, "exclude": exclude, "focus": focus, "limit": limit}):
            value = json.loads(data)
            result.append({"id": "graph:" + key[7:23], "kind": "reflection", "claim": short(value["claim"]),
                           "conditions": [short(c, 80) for c in value["conditions"][:4]],
                           "improved_tasks": wins, "no_gain_tasks": misses,
                           "status": ("mixed_retest_only" if wins and misses else
                                      "no_gain_retest_only" if misses else "conditional_observation"),
                           "sources": [s for s in (positive, negative) if s]})
    return result


def replay_evidence(database, scenario, step=None):
    """Project two observations without paths, raw documents or unreviewed conclusions."""
    rounds = query_rounds(database, scenario=scenario, step=step, limit=2)
    result = []
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro", uri=True, timeout=1)) as db:
        for row in rounds:
            ref = row["replay_id"] + row["source_pointer"]
            progress = []
            for obs in row["mission_observations"][:6]:
                node = row["replay_id"] + obs["source_pointer"]
                disputed = db.execute(
                    "SELECT 1 FROM conflicts WHERE status IN ('pending','confirmed') "
                    "AND (first_claim=? OR second_claim=?) LIMIT 1", (node, node)).fetchone()
                progress.append({"team": obs["team_id"], "mission": obs["mission_id"],
                                 "state": "conflict_withheld" if disputed else obs["after"]})
            result.append({"id": "graph:" + digest(ref)[:16], "kind": "beacon_replay",
                           "scenario": scenario, "step": row["step"], "match": row["match_index"],
                           "strategies": row["strategies"], "round_scores": row["round_scores"],
                           "mission_progress": progress, "sources": [ref]})
    return result


class GraphSession:
    """Task-scoped read view, followed by a single write after the model has finished."""

    def __init__(self, database, namespace, task):
        self.database = Path(database)
        self.namespace = namespace
        self.scenario = task.get("scenario_id") if namespace == "beacon_rematch.v1" else None
        content = [task.P, task.v] if namespace == "pv_assignment.v1" else task
        self.fingerprint = digest([namespace, content])
        self.visible = {}
        self.log = {"enabled": True, "namespace": namespace, "task": self.fingerprint, "queries": [],
                    "cited": [], "written": {}, "errors": []}

    def query(self, focus="all", step=None, *, automatic=False):
        records = []
        if self.database.exists():
            try:
                if focus != "replay":
                    records = query_lessons(self.database, self.namespace, exclude=self.fingerprint,
                                            focus=focus, limit=2 if automatic else 3)
                if self.scenario and (automatic or focus == "replay"):
                    records += replay_evidence(self.database, self.scenario, step)[:1 if automatic else 2]
            except _STORAGE_ERRORS as exc:
                self.log["errors"].append("read: " + type(exc).__name__)
                if not automatic:
                    raise ValueError("Graph unavailable. Continue using the current task.") from None
        for item in records:
            self.visible[item["id"]] = item
        self.log["queries"].append({"automatic": automatic, "focus": focus, "step": step,
                                    "ids": [r["id"] for r in records]})
        # Full graph pointers stay in the audit record.
        return [{k: v for k, v in r.items() if k != "sources"} for r in records]

    def finish(self, label, rounds, versions, notes):
        self.log["evidence"] = list(self.visible.values())
        refs = [h for p in notes for h in p["hypotheses"]]
        refs += [h for v in versions for h in v["model"]["relations"]+v["model"]["evaluation_criteria"]]
        self.log["cited"] = sorted({k for h in refs for k in h["evidence_ids"] if k in self.visible})
        if not any("decision_event" in r for r in rounds):
            return
        try:
            graph = reflection_graph(self.namespace, self.fingerprint, label, rounds)
            info = store_graph(self.database, graph)
            self.log["written"] = {k: info[k] for k in ("inserted_nodes", "inserted_edges")}
            self.log["written"]["rounds"] = [k for k, n in graph.nodes.items() if n.kind == "reflection_round"]
        except _STORAGE_ERRORS as exc:
            self.log["errors"].append("write: " + type(exc).__name__)
