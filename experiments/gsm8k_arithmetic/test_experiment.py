import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment import SETTINGS, collect, compact, replay


class TestExperiment(unittest.TestCase):
    def test_collection_and_resume(self):
        seen = []
        raw = '{"answer":3,"equation":"2+2"}'

        def ask(messages):
            seen.append(messages)
            return dict(model=SETTINGS["config"]["model"], raw=raw, tokens=1)

        data = [dict(question="Two plus two?", answer="PRIVATE #### 4")]
        with tempfile.TemporaryDirectory() as temp, patch("experiment.samples", return_value=[[0]]):
            log = Path(temp) / "calls.jsonl"
            collect(data, log, ask)
            log.write_text(log.read_text().splitlines()[0] + "\n")
            collect(data, log, ask)
            collect(data, log, ask)
            self.assertEqual([len(m) for m in seen], [1, 3, 3])
            self.assertNotIn("PRIVATE", str(seen))
            self.assertEqual(seen[2][1]["content"], raw)
            self.assertEqual(replay(data, [log])[0]["gold"], "4")
            with self.assertRaises(ValueError):
                replay(data, [log, log])

    def test_missing(self):
        with self.assertRaises(ValueError):
            replay([], [])

    def test_redaction(self):
        self.assertIsNone(compact("A", 0, "4", "invalid")["answer"])
        self.assertIsNone(compact("A", 0, "4", '{"answer":4,"equation":"text"}')["equation"])
