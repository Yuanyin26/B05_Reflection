"""Offline regression checks for the new contrasts and graph snapshots."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ablation import settings, GraphSession
from ablation_audit import first_choice, validate_graph
from ablation_report import paired
from run import DATA, load_task, RuntimeConfig


class TestAblation(unittest.TestCase):
    def test_paired_signs_and_ties(self):
        data = [{"D":{"score":d}, "C":{"score":c}} for d,c in [(1,0),(1,0),(0,0),(1,1+1e-12)]]
        out = paired(data,"D","C")
        self.assertEqual((out["wins"],out["ties"],out["losses"]),(2,2,0))
        self.assertAlmostEqual(out["sign_p"],0.5)
        self.assertEqual(paired(data[2:],"C","D")["sign_p"],1)

    def test_first_means_first_response_even_on_invalid_json(self):
        row = {"f0":1, "upper":2}
        result = {"model_calls":[{"elapsed_seconds":2, "protocol_error":"missing item"},
                                 {"receipts":[{"candidates":[{"id":"trial:x"}]}]}],
                  "evaluation_history":[{"solution_id":"x","solution":2}], "initial_solution":1}
        first_choice(row,result,lambda x:x)
        self.assertEqual(row["first"]["score"],0.5)
        self.assertFalse(row["first"]["valid_response"])
        result["model_calls"][0].update(receipts=result["model_calls"][1]["receipts"])
        first_choice(row,result,lambda x:x)
        self.assertEqual(row["first"]["score"],1)

    def test_only_one_switch_changes(self):
        cfg = RuntimeConfig.load(str(DATA),str(DATA.parent/"outputs"/"offline"),
                                 config_path=str(DATA.parent/"configs/submission.toml"),env={})
        base = settings(cfg,"C")
        self.assertEqual(base,settings(cfg,"B"))
        for actual,key in [(settings(cfg,"D"),"knowledge_graph"),
                           (settings(replace(cfg,reflection=replace(cfg.reflection,active_verification=False)),"C"),
                            "active_verification")]:
            self.assertNotEqual(base["budget"][key],actual["budget"][key])
            actual["budget"][key] = base["budget"][key]
            self.assertEqual(actual,base)

    def test_prior_wave_is_replayed_and_tampering_detected(self):
        from b05_reflection.memory.graph import store_graph
        from b05_reflection.memory.records import ReplayGraph
        with TemporaryDirectory() as t:
            out = Path(t)
            db = out/"history"/"0.db"
            store_graph(db,ReplayGraph("empty"))
            case = {"id":"probe","wave":0}
            doc = json.loads((DATA/"adaptive_examples"/"01_joint.json").read_bytes())
            ad,task,*_ = load_task(doc)
            g = GraphSession(db,ad.namespace,task)
            g.query(automatic=True)
            g.finish(case["id"],[],[],[])
            result = {"knowledge_graph":g.log,"model_calls":[],"verification_history":[]}
            validate_graph(out,case,result,ad,task)
            changed = deepcopy(result)
            changed["knowledge_graph"]["queries"][0]["ids"] = ["made_up"]
            with self.assertRaises(ValueError):
                validate_graph(out,case,changed,ad,task)
