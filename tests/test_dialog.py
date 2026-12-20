"""Check the same experiment through local dialogue and mocked online answers."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from factorlab.agent import Lab
from factorlab.demo import generate
from factorlab.dialog import answer


class TestDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources, prices = generate(root / "examples")
            lab = Lab(root, demo=True)
            batch = lab.run(sorted(sources.iterdir()), prices)
            _, new = generate(root / "forward", 500)
            lab.verify(batch["id"], new)
            cls.state = lab.read()
            cls.rows = cls.state["rows"]

    def test_lists_do_not_inherit_current_selection(self):
        q = answer(self.state, "本批次概览")
        for part in ["模拟数据", "已入库 2 项", "已淘汰 1 项", "待复核 1 项", "420 个交易日"]:
            self.assertIn(part, q)
        selected = self.rows[0]["id"]
        self.assertIn("噪声对照", answer(self.state, "哪些因子被淘汰了？", selected))
        self.assertIn("待提取", answer(self.state, "待复核清单", selected))
        result = answer(self.state, "对比入库因子", selected)
        self.assertIn("质量得分", result)
        self.assertIn("压力反转", result)
        self.assertNotIn("噪声对照", result)

    def test_explicit_name_id_and_history(self):
        quality, pressure, noise, _ = self.rows
        result = answer(self.state, "为什么这个因子是这个结论？", quality["id"])
        self.assertIn("已入库", result)
        self.assertIn(format(quality["test"]["ic"], ".4f"), result)
        self.assertIn(format(quality["test"]["net_return"], ".2%"), result)
        self.assertIn("相符", result)
        result = answer(self.state, "为什么噪声对照没入库？", pressure["id"])
        self.assertIn("噪声对照", result)
        self.assertIn(noise["reasons"][0], result)
        self.assertNotIn("压力反转", result)
        self.assertIn("压力反转", answer(self.state, pressure["id"] + "怎么样"))
        history = [dict(role="user", body="看看压力反转"), dict(role="assistant", body="质量得分")]
        self.assertIn("原文无法对照", answer(self.state, "它复现了吗", history=history))
        self.assertIn("压力反转", answer(self.state, "它复现了吗", history=history))
        self.assertIn(self.rows[3]["reasons"][0], answer(self.state, "为什么待提取还没有结果？"))

    def test_ambiguous_names_and_id_prefixes(self):
        state = copy.deepcopy(self.state)
        for i, r in enumerate(state["rows"]):
            r["id"] = f"a-{[1, 10, 11, 12][i]}"
            r["claim"]["name"] = ["得分", "质量得分", "得分", "低波"][i]
        self.assertIn("a-10", answer(state, "对比得分和质量得分"))
        self.assertNotIn("a-1）", answer(state, "质量得分如何"))
        self.assertIn("a-11", answer(state, "得分如何"))
        self.assertNotIn("a-1）", answer(state, "a-10 怎么样"))

    def test_empty_unready_and_rules(self):
        self.assertIn("CSV", answer({"rows": []}, "如何导入论文和行情"))
        self.assertIn("没有因子", answer({"rows": []}, "看看"))
        self.assertIn("请补充研究", answer({"proposal": {"reason": "请补充研究"}}, "推荐一个组合"))
        rules = answer({"config": {"cost_bps": 15, "trials": 4}}, "交易规则是什么")
        self.assertIn("15 个基点", rules)
        self.assertIn("4 次", rules)
        self.assertIn("t+2", rules)

    def test_proposal_uses_forward_comparison_and_reports_units(self):
        p = self.state["proposal"]
        result = answer(self.state, "推荐一个组合")
        self.assertIn("冻结后前向验证", result)
        self.assertIn(format(p["weights"][0], ".2%"), result)
        self.assertIn(f"{100 * p['forward']['delta_return']:+.2f} 个百分点", result)
        pending = copy.deepcopy(self.state)
        del pending["proposal"]["forward"]
        self.assertIn("尚无前向验证", answer(pending, "组合表现"))

    @patch("factorlab.dialog.answer_model")
    def test_online_summary_omits_source_and_does_not_mutate(self, model):
        state = copy.deepcopy(self.state)
        selected = self.rows[0]["id"]
        row = state["rows"][0]
        row["paper"]["title"] = "private-title"
        row["reasons"] = ["private-reason"]
        row["claim"]["formula"] = "private-formula"
        row["claim"]["evidence"] = "private-evidence"
        state["market"]["name"] = "private-data.csv"
        unchanged = copy.deepcopy(state)
        history = [
            dict(role="user", body="分析 private-data.csv"),
            dict(role="assistant", body="private-text"),
        ]
        model.return_value = "F1 入库"
        answer(state, "为什么", selected)
        answer(state, "删除它", selected, use_llm=True)
        model.assert_not_called()
        result = answer(state, "质量得分表现如何？", selected, history=history, use_llm=True)
        self.assertIn("质量得分 入库", result)
        sent = str(model.call_args)
        for token in ("private-", "质量得分", selected, "demo1.json", "curve", "source"):
            self.assertNotIn(token, sent)
        self.assertEqual(state, unchanged)
        model.side_effect = ValueError("private-key")
        result = answer(state, "本批次概览", use_llm=True)
        self.assertNotIn("private-key", result)
        self.assertIn("已切换为本地回答", result)
        self.assertIn("已淘汰 1 项", result)

    def test_lab_chat_uses_latest_context_and_persists_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            lab = Lab(folder)
            result = lab.chat("如何导入论文")
            self.assertEqual(lab.messages()[-1], {"role": "assistant", "body": result})
            self.assertEqual(lab.history(), [])


if __name__ == "__main__":
    unittest.main()
