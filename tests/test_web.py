import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from factorlab.demo import generate
from factorlab.web import create_app


class TestWeb(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.app = create_app(self.root)
        self.client = self.app.test_client()
        self.headers = {"X-FactorLab": "1", "Origin": "http://localhost"}

    def test_origin_and_host_protection(self):
        page = self.client.get("/")
        self.addCleanup(page.close)
        self.assertEqual(page.status_code, 200)
        self.assertEqual(
            self.client.get("/api/state", base_url="http://other.test").status_code, 400
        )
        self.assertEqual(self.client.post("/api/run").status_code, 403)
        bad = dict(self.headers, Origin="https://another.test")
        self.assertEqual(
            self.client.post("/api/chat", headers=bad, json={"question": "交易规则"}).status_code, 403
        )
        self.assertEqual(self.client.get("/snapshots/ledger.sqlite3").status_code, 404)
        self.assertIn("frame-ancestors 'none'", page.headers["Content-Security-Policy"])

    def test_research_import_chat_export_and_review(self):
        pp, cc = generate(self.root / "inputs", days=220)
        files = {
            "data": (io.BytesIO(cc.read_bytes()), "history.csv"),
            "papers": [(io.BytesIO(f.read_bytes()), f.name) for f in sorted(pp.iterdir())],
        }
        response = self.client.post("/api/run", headers=self.headers, data=files)
        self.assertEqual(response.json, {"id": 1})
        st = self.client.get("/api/state").json["state"]
        row = st["rows"][1]
        self.assertEqual(row["status"], "accepted")
        ans = self.client.post(
            "/api/chat",
            headers=self.headers,
            json={"question": "为什么这个因子是这个结论？", "selected": row["id"]},
        )
        self.assertIn(row["claim"]["name"], ans.json["reply"])
        report = self.client.get("/api/export/1?library=1").json
        self.assertTrue(report["factors"])
        self.assertTrue(all(r["status"] == "accepted" for r in report["factors"]))
        self.assertNotIn("rows", report)
        e = dict(claim=dict(row["claim"], direction=1), batch=1, confirmed=True, id=row["id"])
        self.assertEqual(
            self.client.post("/api/edit", json=e, headers=self.headers).json, {"id": 2}
        )
        self.assertEqual(self.client.get("/api/state?batch=1").json["state"], st)
        self.assertEqual(
            self.client.get("/api/state").json["state"]["rows"][1]["status"], "rejected"
        )

    def test_opt_in_retry_an_unparsed_paper(self):
        client = create_app(self.root, use_llm=True).test_client()

        def upload(prompt):
            return client.post(
                "/api/run",
                headers=self.headers,
                data={"model": prompt, "papers": (io.BytesIO(b"paper"), "paper.txt")},
            )

        with patch(
            "factorlab.papers._request",
            return_value={
                "claims": [
                    dict(
                        name="draft",
                        formula="close",
                        direction=1,
                        source="p1",
                        evidence="paper",
                        page=1,
                    )
                ]
            },
        ) as model:
            self.assertEqual(upload("0").status_code, 200)
            self.assertFalse(model.called)
            self.assertEqual(upload("1").status_code, 200)
            model.assert_called_once()
        result = client.get("/api/state").json["state"]
        self.assertEqual(result["rows"][0]["claim"]["name"], "draft")
        self.assertEqual(result["rows"][0]["status"], "pending")
        self.assertTrue(result["rows"][0]["claim"]["review"])

    def test_isolation(self):
        client = create_app(self.root, demo=True).test_client()
        banned = client.post(
            "/api/run", headers=self.headers, data={"papers": (io.BytesIO(b"hello"), "paper.txt")}
        )
        self.assertEqual(banned.status_code, 400)
        self.assertEqual(client.get("/api/state").json["state"]["id"], 0)
        resp = client.post(
            "/api/run", headers=self.headers, data={"config": json.dumps({"cost_bps": 10})}
        )
        self.assertEqual(resp.json, {"id": 1})
        self.assertEqual(self.client.get("/api/state").json["state"]["id"], 0)
