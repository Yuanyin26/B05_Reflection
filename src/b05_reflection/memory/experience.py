"""Persistent observations; causal explanations and transfer remain hypotheses."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path


class ExperienceMemory:
    """One writer object per file; share that object between in-process workers."""

    def __init__(self, path: Path | None = None, *, limit: int = 200):
        self.path = Path(path).resolve() if path is not None else None
        self.limit = limit
        self.lock = threading.RLock()
        self.records = []
        if self.path is not None and self.path.exists():
            document = json.loads(self.path.read_text(encoding="utf-8"))
            if document.get("version") != 1 or not isinstance(document.get("records"), list):
                raise ValueError("Unsupported experience memory format")
            self.records = document["records"]
            for record in self.records:
                if not isinstance(record, dict) or not {"id", "namespace", "scope", "claim", "conditions", "outcomes"} <= record.keys():
                    raise ValueError("Malformed experience record")

    def retrieve(self, namespace: str, limit: int = 5) -> list[dict]:
        with self.lock:
            eligible = [record for record in reversed(self.records)
                        if record["namespace"] == namespace or record["scope"] == "process"]
            return copy.deepcopy(eligible[:limit])

    def remember(self, namespace: str, task_id: str, lesson: dict, outcome: str, evidence_ids: list[str]) -> dict:
        with self.lock:
            identity = {"namespace": namespace, **lesson}
            key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
            record = next((item for item in self.records if item["id"] == key), None)
            if record is None:
                record = {"id": key, **copy.deepcopy(identity), "outcomes": [],
                          "proof_status": "unproven_generalization"}
                self.records.append(record)
            observation = {"task_id": task_id, "outcome": outcome, "evidence_ids": list(evidence_ids)}
            if observation not in record["outcomes"]:
                record["outcomes"].append(observation)
            record["outcomes"] = record["outcomes"][-20:]
            kinds = {item["outcome"] for item in record["outcomes"]}
            record["status"] = "mixed_outcomes" if len(kinds) > 1 else next(iter(kinds))
            # Improvement supports the tested edit, not the truth of the explanation.
            record["interpretation"] = "Observed candidate outcomes only; recheck applicability and causal claims."
            self.records = self.records[-self.limit:]
            self._save()
            return copy.deepcopy(record)

    def _save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".experience-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write((json.dumps({"version": 1, "records": self.records}, ensure_ascii=False, indent=2) + "\n").encode())
        try:
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
