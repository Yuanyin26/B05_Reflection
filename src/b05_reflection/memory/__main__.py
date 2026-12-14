"""Import and query public-beacon replay evidence from the command line."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from .conflicts import CONFLICT_STATUSES, REVIEW_VERDICTS, query_conflicts, review_conflict
from .graph import query_rounds
from .ingest import ingest_replay
from .reflections import COMPONENTS, query_lessons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import or query a SQLite replay evidence graph.")
    parser.add_argument("--db", type=Path, required=True, help="SQLite database path")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Extract and import one simulation replay JSON")
    ingest.add_argument("replay", type=Path)
    lessons = commands.add_parser("lessons", help="Inspect reflection observations and evidence pointers")
    lessons.add_argument("--namespace", default="pv_assignment.v1")
    lessons.add_argument("--focus", choices=["all", *COMPONENTS], default="all")
    lessons.add_argument("--limit", type=int, default=10)
    query = commands.add_parser("query", help="Find matching rounds and their evidence")
    query.add_argument("--scenario", help="Exact scenario ID")
    query.add_argument("--match", type=int, help="One-based match number in the scenario")
    query.add_argument("--round", type=int, help="Round number")
    query.add_argument("--entity", help="Entity ID mentioned by an event in the round")
    query.add_argument("--mission", help="Mission ID observed in the round")
    query.add_argument("--limit", type=int, default=50, help="Maximum number of matching rounds")
    conflicts = commands.add_parser("conflicts", help="List conflicting observations and original evidence")
    conflicts.add_argument("--id", type=int, help="Conflict ID")
    conflicts.add_argument("--status", choices=CONFLICT_STATUSES)
    conflicts.add_argument("--scenario", help="Exact scenario ID")
    conflicts.add_argument("--mission", help="Exact mission ID")
    conflicts.add_argument("--limit", type=int, default=50)
    review = commands.add_parser("review", help="Record a manual verdict on a conflict")
    review.add_argument("id", type=int, help="Conflict ID")
    review.add_argument("verdict", choices=REVIEW_VERDICTS)
    review.add_argument("--note", required=True, help="Reason for the verdict")
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            result = ingest_replay(args.replay, args.db)
        elif args.command == "lessons":
            records = query_lessons(args.db, args.namespace, focus=args.focus, limit=args.limit)
            result = {"count": len(records), "lessons": records}
        elif args.command == "query":
            rounds = query_rounds(
                args.db, scenario=args.scenario, match_index=args.match, step=args.round,
                entity=args.entity, mission=args.mission, limit=args.limit,
            )
            result = {"count": len(rounds), "rounds": rounds}
        elif args.command == "conflicts":
            findings = query_conflicts(
                args.db, conflict_id=args.id, status=args.status, scenario=args.scenario,
                mission=args.mission, limit=args.limit,
            )
            result = {"count": len(findings), "conflicts": findings}
        else:
            result = review_conflict(args.db, args.id, args.verdict, args.note)
        print(json.dumps(result, indent=2))
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
