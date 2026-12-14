"""SQLite persistence and round-evidence queries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .conflicts import CONFLICT_SCHEMA, store_claims
from .records import ReplayGraph


SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT NOT NULL PRIMARY KEY,
    kind TEXT NOT NULL,
    lookup_key TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    source TEXT NOT NULL REFERENCES nodes(id),
    relation TEXT NOT NULL,
    target TEXT NOT NULL REFERENCES nodes(id),
    PRIMARY KEY (source, relation, target)
);
CREATE INDEX IF NOT EXISTS nodes_by_kind ON nodes(kind, lookup_key);
CREATE INDEX IF NOT EXISTS edges_by_target ON edges(target, relation);
"""


def store_graph(database: Path, graph: ReplayGraph) -> dict:
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA + CONFLICT_SCHEMA)
        with connection:
            inserted_nodes = connection.executemany(
                "INSERT INTO nodes VALUES (?, ?, ?, ?) ON CONFLICT (id) DO NOTHING",
                ((node_id, node.kind, node.key, json.dumps(node.data)) for node_id, node in graph.nodes.items()),
            ).rowcount
            inserted_edges = connection.executemany(
                "INSERT INTO edges VALUES (?, ?, ?) ON CONFLICT (source, relation, target) DO NOTHING",
                sorted(graph.edges),
            ).rowcount
            inserted_claims, inserted_conflicts = store_claims(connection, graph)
            total_nodes = connection.execute("SELECT count(*) FROM nodes").fetchone()[0]
            total_edges = connection.execute("SELECT count(*) FROM edges").fetchone()[0]
            total_conflicts = connection.execute("SELECT count(*) FROM conflicts").fetchone()[0]
    return {
        "replay_id": graph.replay_id,
        "rounds": sum(node.kind == "round" for node in graph.nodes.values()),
        "inserted_nodes": inserted_nodes,
        "inserted_edges": inserted_edges,
        "inserted_claims": inserted_claims,
        "inserted_conflicts": inserted_conflicts,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "total_conflicts": total_conflicts,
    }


ROUND_QUERY = """
SELECT r.id, r.data
FROM nodes AS r
WHERE r.kind = 'round'
    AND (:scenario IS NULL OR json_extract(r.data, '$.scenario_id') = :scenario)
    AND (:match_index IS NULL OR json_extract(r.data, '$.match_index') = :match_index)
    AND (:step IS NULL OR r.lookup_key = CAST(:step AS TEXT))
    AND (:entity IS NULL OR EXISTS (
        SELECT 1 FROM edges AS e JOIN nodes AS n ON n.id = e.target
        WHERE e.source = r.id AND e.relation = 'observed_event' AND n.lookup_key = :entity
    ))
    AND (:mission IS NULL OR EXISTS (
        SELECT 1 FROM edges AS e JOIN nodes AS n ON n.id = e.target
        WHERE e.source = r.id AND e.relation = 'observed_mission' AND n.lookup_key = :mission
    ))
ORDER BY json_extract(r.data, '$.scenario_id'), json_extract(r.data, '$.replay_id'),
         json_extract(r.data, '$.match_index'), CAST(r.lookup_key AS INTEGER), r.id
LIMIT :limit
"""


def query_rounds(
    database: Path, *, scenario: str | None = None, match_index: int | None = None,
    step: int | None = None, entity: str | None = None, mission: str | None = None, limit: int = 50,
) -> list[dict]:
    """Return rounds matching all filters, with the related event and mission evidence."""
    for name, value in (("match_index", match_index), ("step", step), ("limit", limit)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    parameters = {
        "scenario": scenario, "match_index": match_index, "step": step, "entity": entity,
        "mission": mission, "limit": limit,
    }
    database_uri = database.resolve().as_uri() + "?mode=ro"
    result = []
    with closing(sqlite3.connect(database_uri, uri=True)) as connection, connection:
        for round_id, data in connection.execute(ROUND_QUERY, parameters):
            record = json.loads(data)
            events = []
            observations = []
            for relation, lookup_key, evidence in connection.execute(
                "SELECT e.relation, n.lookup_key, n.data "
                "FROM edges AS e JOIN nodes AS n ON n.id = e.target "
                "WHERE e.source = ? AND e.relation IN ('observed_event', 'observed_mission') "
                "ORDER BY n.id",
                (round_id,),
            ):
                if relation == "observed_event" and (entity is None or lookup_key == entity):
                    events.append(json.loads(evidence))
                if relation == "observed_mission" and (mission is None or lookup_key == mission):
                    observations.append(json.loads(evidence))
            record["events"] = sorted(events, key=lambda event: event["event_index"])
            record["mission_observations"] = observations
            result.append(record)
    return result
