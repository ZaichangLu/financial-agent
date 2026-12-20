"""End-to-end exercises of the local research workflow, using no real market data."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from factorlab.agent import Lab, file_hash
from factorlab.demo import generate


class TestLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        base = Path(tmp.name)
        papers, cls.old = generate(base / "old", days=420)
        _, cls.new = generate(base / "new", days=500)
        cls.papers = sorted(papers.iterdir())

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lab = Lab(self.root, demo=True)

    def definition(self, index=0):
        return json.loads(self.papers[index].read_text(encoding="utf-8"))["claims"][0]

    def paper(self, *claims):
        path = self.root / "other.json"
        path.write_text(json.dumps({"title": "补充材料", "claims": claims}), encoding="utf-8")
        return path

    def test_demo_evidence_statuses_and_workspace_isolation(self):
        state = self.lab.run(self.papers, self.old)
        rows = state["rows"]
        self.assertEqual(
            [r["status"] for r in rows], ["accepted", "accepted", "rejected", "pending"]
        )
        self.assertEqual(rows[0]["reproduction"]["status"], "matched")
        self.assertEqual(rows[1]["reproduction"]["status"], "unavailable")
        self.assertTrue(rows[2]["reasons"])
        self.assertTrue(rows[3]["claim"]["review"])
        self.assertEqual(state["market"]["hash"], file_hash(self.old))
        self.assertEqual(state["market"]["days"], 420)
        self.assertEqual(state["config"]["trials"], 3)
        self.assertEqual(Lab(self.root, demo=True).read(), state)
        self.assertEqual(Lab(self.root).read()["rows"], [])
        self.assertTrue(state["demo"])
        self.assertEqual(self.lab.history()[0]["id"], state["id"])
        for source, row in zip(self.papers, rows):
            self.assertEqual(row["paper"]["hash"], file_hash(source))
        json.dumps(state, allow_nan=False)

    def test_proposal_is_frozen_then_checked_only_on_future_data(self):
        state = self.lab.run(self.papers, self.old)
        proposal = state["proposal"]
        self.assertTrue(proposal["ready"])
        self.assertEqual(set(proposal["inputs"]), {r["id"] for r in state["rows"][:2]})
        self.assertAlmostEqual(sum(proposal["weights"]), 1)
        self.assertTrue(all(0.25 <= w <= 0.75 for w in proposal["weights"]))
        self.assertEqual(proposal["cutoff"], state["market"]["end"])
        self.assertEqual(
            proposal["development"]["mix"]["end"], state["rows"][0]["validation"]["end"]
        )
        self.assertNotIn("forward", proposal)
        with self.assertRaises(ValueError):
            self.lab.verify(state["id"], self.old)
        lines = self.new.read_text(encoding="utf-8").splitlines()
        fields = lines[1].split(",")
        fields[2] = "123.456"  # revise one historical price
        lines[1] = ",".join(fields)
        altered = self.root / "restated.csv"
        altered.write_text("\n".join(lines), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.lab.verify(state["id"], altered)
        self.assertEqual(self.lab.read(), state)
        report = self.lab.verify(state["id"], self.new)
        self.assertEqual(report["hash"], file_hash(self.new))
        self.assertEqual(report["mix"]["days"], 500 - 420 - 2)
        self.assertGreater(report["mix"]["start"], proposal["cutoff"])
        self.assertEqual(report["mix"]["start"], report["baseline"]["start"])
        self.assertAlmostEqual(report["delta_ic"], report["mix"]["ic"] - report["baseline"]["ic"])
        self.assertAlmostEqual(
            report["delta_return"], report["mix"]["net_return"] - report["baseline"]["net_return"]
        )
        self.assertGreater(report["delta_ic"], 0)
        saved = self.lab.read(state["id"])
        self.assertEqual(saved["proposal"].pop("forward"), report)
        self.assertEqual(saved, state)
        with self.assertRaises(ValueError):
            self.lab.verify(state["id"], self.new)

    def test_reimport_counts_distinct_tests_and_retains_previous_batches(self):
        initial = self.lab.run(self.papers[:2])
        self.assertTrue(all(r["status"] == "pending" for r in initial["rows"]))
        repeated = self.paper(self.definition())
        seen = self.lab.run([*self.papers[:2], repeated, repeated], self.old)
        self.assertEqual([r["status"] for r in seen["rows"]], ["accepted"] * 3)
        self.assertEqual(seen["config"]["trials"], 2)
        self.assertFalse(seen["proposal"]["ready"])
        with self.assertRaises(ValueError):
            self.lab.verify(seen["id"], self.new)
        updated = self.lab.run(cfg={"cost_bps": 7, "trials": 10})
        self.assertEqual(updated["config"]["trials"], 10)
        self.assertEqual(updated["parent"], seen["id"])
        self.assertEqual(self.lab.read(initial["id"]), initial)
        self.assertEqual(self.lab.read(seen["id"]), seen)
        self.assertEqual(len(self.lab.history()), 3)

    def test_confirmation_direction_change_and_stale_edit(self):
        original = self.lab.run(self.papers[1:2], self.old)
        row = original["rows"][0]
        self.assertEqual(row["status"], "accepted")
        edit = dict(
            batch=original["id"],
            id=row["id"],
            confirmed=False,
            claim=dict(row["claim"], direction=1),
        )
        with self.assertRaises(ValueError):
            self.lab.run(edit=edit)
        edit["confirmed"] = True
        unsafe = deepcopy(edit)
        unsafe["claim"]["formula"] = "open('x')"
        with self.assertRaises(ValueError):
            self.lab.run(edit=unsafe)
        self.assertEqual(self.lab.read(), original)
        changed = self.lab.run(edit=edit)
        self.assertEqual(changed["rows"][0]["status"], "rejected")
        self.assertEqual(changed["rows"][0]["revision"], 1)
        self.assertEqual(changed["config"]["trials"], 2)
        self.assertEqual(self.lab.read(original["id"]), original)
        with self.assertRaises(ValueError):
            self.lab.run(edit=edit)
        self.assertEqual(len(self.lab.history()), 2)

    def test_reference_disagreement_and_unverified_protocol_block_admission(self):
        valid = self.definition()
        wrong = dict(valid, target=dict(valid["target"], value=-0.9))
        uncertain = dict(valid, target=dict(valid["target"], protocol_matched=False))
        state = self.lab.run([self.paper(wrong, uncertain, valid)], self.old)
        a, b, c = state["rows"]
        self.assertEqual([a["internal"], b["internal"], c["internal"]], ["accepted"] * 3)
        self.assertEqual(
            [a["status"], b["status"], c["status"]], ["pending", "pending", "accepted"]
        )
        self.assertEqual(a["reproduction"]["status"], "different")
        self.assertEqual(b["reproduction"]["status"], "unavailable")
        self.assertEqual(state["config"]["trials"], 1)

    def test_bad_record_does_not_abort_other_claims_and_correction_is_traced(self):
        valid = self.definition(1)
        unknown = dict(valid, formula="rank(missing)")
        invalid = dict(valid, direction=0)
        state = self.lab.run([self.paper(unknown, invalid, valid)], self.old)
        self.assertEqual([r["status"] for r in state["rows"]], ["pending", "pending", "accepted"])
        self.assertIn("missing", " ".join(state["rows"][0]["reasons"]))
        target = state["rows"][1]
        edit = dict(batch=state["id"], id=target["id"], confirmed=True, claim=valid)
        changed = self.lab.run(edit=edit)
        self.assertEqual(changed["rows"][1]["status"], "accepted")
        self.assertEqual(changed["rows"][1]["revision"], 1)
        self.assertEqual(self.lab.read(state["id"]), state)

    def test_no_pair_for_collinear_signals(self):
        quality = self.definition()
        duplicate = dict(quality, formula="quality", name="同一排名")
        state = self.lab.run([self.paper(quality, duplicate, self.definition(2))], self.old)
        self.assertEqual([r["status"] for r in state["rows"]], ["accepted", "accepted", "rejected"])
        self.assertFalse(state["proposal"]["ready"])

    def test_invalid_csv_or_tampered_snapshot_never_overwrites_results(self):
        original = self.lab.run(self.papers[1:2], self.old)
        corrupt = self.root / "invalid.csv"
        corrupt.write_text("date,symbol,close\n2021-01-01,A,1\n2021-01-01,A,2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.lab.run(data=corrupt)
        saved = self.lab.assets / (original["market"]["hash"] + ".csv")
        saved.write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.lab.run()
        self.assertEqual(self.lab.read(), original)
        self.assertEqual(len(self.lab.history()), 1)
        with self.assertRaises(ValueError):
            self.lab.read(999)
