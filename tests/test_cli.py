"""Exercise the command-line entry point without opening a port or contacting a model."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

from factorlab.__main__ import main
from factorlab.agent import Lab
from factorlab.demo import generate


class TestCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "workspace"

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            status = main(["--root", str(self.root), *map(str, args)])
        self.assertEqual(status, 0)
        return out.getvalue()

    def invalid(self, *args):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.cli(*args)
        self.assertEqual(error.exception.code, 2)

    def test_demo_isolated_idempotent_and_exportable(self):
        self.assertIn("入库 2", self.cli("demo"))
        state = json.loads(self.cli("report", "--demo"))
        self.assertTrue(state["demo"])
        self.assertEqual(state["market"]["days"], 420)
        self.assertEqual(state["proposal"]["forward"]["mix"]["days"], 78)
        self.assertEqual(json.loads(self.cli("report"))["rows"], [])
        self.assertIn("质量得分", self.cli("chat", "--demo", "--ask", "推荐组合"))
        with patch("factorlab.web.serve") as serve, patch("factorlab.__main__.generate") as gen:
            self.cli("demo", "--serve", "--port", "9800")
            serve.assert_called_once_with(self.root, 9800, demo=True, use_llm=False, llm_chat=False)
            gen.assert_not_called()
        self.assertEqual(len(Lab(self.root, demo=True).history()), 1)
        dst = self.base / "exports" / "first.json"
        self.cli("report", "--batch", "1", "--demo", "--out", dst)
        self.assertEqual(json.loads(dst.read_text(encoding="utf-8")), state)
        self.invalid("report", "--out", dst)
        self.assertEqual(json.loads(dst.read_text(encoding="utf-8")), state)

    def test_recursive_and_single_import_then_verify(self):
        first = self.base / "first"
        papers, old = generate(first)
        _, extended = generate(self.base / "second", days=500)
        cfg = first / "config.json"
        cfg.write_text('{"trials": 8}', encoding="utf-8")
        (papers / ".skip.md").write_text("# hidden", encoding="utf-8")
        (papers / "ignore.bin").write_bytes(b"ignore")
        self.cli("run", "--papers", first, "--data", old, "--config", cfg)
        state = json.loads(self.cli("report", "--batch", "1"))
        self.assertFalse(state["demo"])
        self.assertEqual(len(state["rows"]), 4)
        self.assertEqual(state["config"]["trials"], 8)
        full = json.loads(self.cli("verify", "--batch", "1", "--data", extended))
        self.assertEqual(full["mix"]["days"], 78)
        self.assertEqual(json.loads(self.cli("report"))["proposal"]["forward"], full)
        self.invalid("verify", "--batch", "1", "--data", extended)
        single = self.base / "paper.TXT"
        single.write_text("公式待补", encoding="utf-8")
        self.cli("run", "--papers", single, "--data", old)
        self.assertEqual(len(json.loads(self.cli("report"))["rows"]), 5)
        self.assertEqual(len(json.loads(self.cli("report", "--batch", "1"))["rows"]), 4)

    def test_chat_interactive_and_explicit_model_flags(self):
        with patch.object(Lab, "chat", return_value="回答") as chat:
            self.assertIn("回答", self.cli("chat", "--ask", "入库结果"))
            with patch("sys.stdin", io.StringIO("组合\n\n复核\n退出\n")):
                self.assertEqual(self.cli("chat", "--demo"), "回答\n回答\n")
            self.cli("chat", "--llm-chat", "--ask", "原因")
            self.assertEqual(
                chat.call_args_list,
                [
                    call("入库结果", use_llm=False),
                    call("组合", use_llm=False),
                    call("复核", use_llm=False),
                    call("原因", use_llm=True),
                ],
            )
        with patch("factorlab.web.serve") as serve:
            self.cli("serve")
            serve.assert_called_once_with(
                self.root, 8765, demo=False, use_llm=False, llm_chat=False
            )
            self.cli("serve", "--llm", "--llm-chat")
            serve.assert_called_with(self.root, 8765, demo=False, use_llm=True, llm_chat=True)
            self.invalid("serve", "--ll")
            self.invalid("demo", "--serve", "--llm-chat")
            self.invalid("serve", "--port", 99999)
            self.assertEqual(serve.call_count, 2)

    def test_bad_inputs_do_not_run(self):
        data = self.base / "market.csv"
        data.write_text("date,symbol,close\n2025-01-01,A,1\n", encoding="utf-8")
        cfg = self.base / "config.json"
        with patch.object(Lab, "run") as run:
            self.invalid("run", "--papers", self.base, "--data", data)
            self.invalid("run", "--papers", data, "--data", data)
            for content in ("[]", '{"cost_bps":-1}', "{"):
                cfg.write_text(content, encoding="utf-8")
                self.invalid("run", "--papers", self.base, "--data", data, "--config", cfg)
            run.assert_not_called()
        self.invalid("report", "--batch", 0)
        self.invalid("verify", "--batch", 2, "--data", data)
