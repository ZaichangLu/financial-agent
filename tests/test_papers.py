import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from factorlab import papers

TARGET = dict(
    metric="ic",
    value=0.02,
    tolerance=0.005,
    start="2021-01-01",
    end="2022-01-01",
    protocol_matched=True,
)
CLAIM = dict(
    name="反转",
    formula="returns(close, 5)",
    direction=-1,
    source="表 1",
    evidence="过去五天的累计涨幅",
    target=TARGET,
)
CONFIG = {
    "FACTORLAB_LLM_MODEL": "mock",
    "FACTORLAB_LLM_BASE_URL": "https://example.org/v1",
    "FACTORLAB_LLM_API_KEY": "test-secret",
}


def response(**kwargs):
    body = {"claims": [{**CLAIM, "page": 1, **kwargs}]}
    msg = {"content": json.dumps(body)}
    return io.BytesIO(json.dumps({"choices": [{"message": msg}]}).encode())


class TestPapers(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def extract(self, content, ext=".json", online=False):
        path = self.root / ("private-name" + ext)
        if isinstance(content, bytes):
            path.write_bytes(content)
        elif isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content), encoding="utf-8")
        return papers.extract(path, ["close", "bad name"], online)

    @patch("factorlab.papers.build_opener")
    def test_structured_never_calls_model(self, opener):
        claims = [CLAIM, {**CLAIM, "name": "波动", "formula": "std(close, 5)", "target": None}]
        result = self.extract(dict(title="测试", claims=claims), online=True)
        self.assertEqual(result["title"], "测试")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["claims"], [{**c, "review": []} for c in claims])
        self.assertFalse(self.extract("普通文本", ".txt")["claims"])
        self.assertTrue(self.extract("普通文本", ".txt")["warnings"])
        self.assertFalse(self.extract("{", online=True)["claims"])
        opener.assert_not_called()

    @patch("factorlab.papers.build_opener")
    def test_mixed_blocks_and_partial_failure(self, opener):
        claim = json.dumps(CLAIM)
        body = f"# 标题\r\n```factor\r\n{claim}\r\n```\r\n[factor]\nBAD\n[/factor]\n[factor]\n{claim}\n[/factor]"
        result = self.extract(body, ".MD", True)
        self.assertEqual(len(result["claims"]), 2)
        self.assertFalse(result["claims"][0]["review"])
        self.assertIn("定义块 2", str(result["warnings"]))
        opener.assert_not_called()

    def test_invalid_fields_cannot_silently_pass(self):
        self.assertFalse(self.extract('{"name":"A", "name":"B"}')["claims"])
        for bad in [
            dict(direction=True),
            dict(direction=0),
            dict(source=None),
            dict(evidence=""),
            dict(formula=[]),
            dict(name=1),
        ]:
            with self.subTest(bad=bad):
                self.assertTrue(self.extract({**CLAIM, **bad})["claims"][0]["review"])
        for bad in [
            dict(value=True),
            dict(tolerance=-1),
            dict(value=float("inf")),
            dict(value=2),
            dict(metric="unknown"),
            dict(end="2021-02-29"),
            dict(start="2023-01-01"),
            dict(tolerance=None),
        ]:
            with self.subTest(bad=bad):
                c = self.extract({**CLAIM, "target": {**TARGET, **bad}})["claims"][0]
                self.assertTrue(c["review"])
                self.assertIn("202", str(c["review"]))
                self.assertIsNone(c["target"])
                self.assertEqual(c["evidence"], CLAIM["evidence"])
        data = {**CLAIM, "target": {**TARGET, "protocol_matched": "true"}}
        self.assertFalse(self.extract(data)["claims"][0]["target"]["protocol_matched"])

    def test_manual_review_preserves_outstanding_notes(self):
        result = papers.normalize_claim({**CLAIM, "review": ["证据未核对"]})
        self.assertEqual(result["review"], ["证据未核对"])
        self.assertTrue(papers.normalize_claim({**CLAIM, "source": ""})["review"])
        self.assertEqual(papers.normalize_claim(CLAIM), {**CLAIM, "review": []})
        with self.assertRaises(ValueError):
            papers.normalize_claim([])

    def test_pdf_text_layer_scan_and_corruption(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        page = writer.add_blank_page(612, 792)
        stream = DecodedStreamObject()
        content = json.dumps(CLAIM).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        text = f"BT /F1 12 Tf 10 750 Td ([factor]) Tj 0 -20 Td ({content}) Tj 0 -20 Td ([/factor]) Tj ET"
        stream.set_data(text.encode("ascii"))
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        page[NameObject("/Contents")] = stream
        writer.add_blank_page(612, 792)
        file = io.BytesIO()
        writer.write(file)
        result = self.extract(file.getvalue(), ".pdf")
        self.assertIn("OCR", str(result["warnings"]))
        claim = result["claims"][0]
        self.assertTrue(claim["review"])
        self.assertEqual(claim["evidence"], CLAIM["evidence"])
        self.assertFalse(claim["target"]["protocol_matched"])
        self.assertTrue(self.extract(b"%PDF-1.4\n%%EOF\n", ".pdf")["warnings"])

    @patch.dict(os.environ, CONFIG, clear=True)
    @patch("factorlab.papers.build_opener")
    def test_model_drafts_always_require_human_review(self, opener):
        session = opener.return_value
        session.open.return_value = response(review=[])
        result = self.extract(CLAIM["evidence"], ".txt", True)
        draft = result["claims"][0]
        self.assertTrue(draft["review"])
        self.assertFalse(draft["target"]["protocol_matched"])
        self.assertIn("文本第 1 段", draft["source"])
        request = session.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.org/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        user = json.loads(json.loads(request.data)["messages"][-1]["content"])
        self.assertEqual(user["fields"], ["close"])
        self.assertNotIn("private-name", str(user))
        self.assertNotIn("test-secret", str(user))
        self.assertIsNone(opener.call_args.args[0].redirect_request())
        session.open.return_value = response(evidence="伪造的摘录")
        self.assertIn("找不到", str(self.extract("论文", ".txt", True)["claims"][0]["review"]))
        session.open.return_value = response(page=99)
        self.assertIn("页码", str(self.extract("论文", ".txt", True)["claims"][0]["review"]))

    @patch("factorlab.papers.build_opener")
    def test_remote_failure_and_key_separation(self, opener):
        for base in [
            "http://example.org/v1",
            "https://user:pw@example.org/",
            "https://example.org/?key=x",
        ]:
            with patch.dict(os.environ, {**CONFIG, "FACTORLAB_LLM_BASE_URL": base}, clear=True):
                self.assertTrue(self.extract("论文", ".txt", True)["warnings"])
        with patch.dict(
            os.environ,
            {**CONFIG, "FACTORLAB_LLM_API_KEY": "", "OPENAI_API_KEY": "other"},
            clear=True,
        ):
            self.assertTrue(self.extract("论文", ".txt", True)["warnings"])
        opener.assert_not_called()
        with patch.dict(os.environ, CONFIG, clear=True):
            opener.return_value.open.side_effect = RuntimeError("test-secret")
            result = self.extract("论文", ".txt", True)
            self.assertNotIn("test-secret", str(result))
            self.assertTrue(result["warnings"])

    @patch("factorlab.papers._BUDGET", 10)
    @patch("factorlab.papers._MAX_REQUESTS", 2)
    @patch("factorlab.papers._request")
    def test_long_text_has_explicit_bounds(self, call):
        call.side_effect = [{"claims": [{**CLAIM, "page": 1}]}, {"claims": [{**CLAIM, "page": 2}]}]
        result = self.extract("a" * 25, ".md", True)
        self.assertEqual(call.call_count, 2)
        self.assertIn("请求上限", str(result["warnings"]))
        self.assertEqual(len(result["claims"]), 2)

    @patch.dict(os.environ, CONFIG, clear=True)
    @patch("factorlab.papers.build_opener")
    def test_question_is_text_only_and_does_not_accept_external_roles(self, opener):
        message = {"content": "  请核对缺失数据  "}
        session = opener.return_value
        session.open.return_value = io.BytesIO(
            json.dumps({"choices": [{"message": message}]}).encode()
        )
        history = [
            {"role": "system", "body": "bad-instruction"},
            {"role": "user", "body": "查看状态", "token": "hidden"},
            {"role": "assistant", "body": "待复核"},
        ]
        context = {"status": "pending"}
        answer = papers.answer_model("缺什么", context, history)
        self.assertEqual(answer, "请核对缺失数据")
        posted = json.loads(session.open.call_args.args[0].data)
        self.assertEqual(set(posted), {"messages", "model"})
        self.assertNotIn("bad-instruction", str(posted))
        self.assertNotIn("hidden", str(posted))
        self.assertEqual(
            [x["role"] for x in posted["messages"]], ["system", "user", "assistant", "user"]
        )
        final = json.loads(posted["messages"][-1]["content"])
        self.assertEqual(final, {"experiments": context, "question": "缺什么"})

    @patch.dict(os.environ, CONFIG, clear=True)
    @patch("factorlab.papers.build_opener")
    def test_question_does_not_expose_provider_errors_or_use_tool_output(self, opener):
        with self.assertRaises(ValueError):
            papers.answer_model("", {}, [])
        opener.assert_not_called()
        session = opener.return_value
        session.open.return_value = io.BytesIO(b'{"choices":[{"message":{"tool_calls":[]}}]}')
        with self.assertRaises(ValueError):
            papers.answer_model("状态", {}, [])
        session.open.side_effect = RuntimeError("test-secret")
        with self.assertRaises(ValueError) as error:
            papers.answer_model("状态", {}, [])
        self.assertNotIn("test-secret", str(error.exception))


if __name__ == "__main__":
    unittest.main()
