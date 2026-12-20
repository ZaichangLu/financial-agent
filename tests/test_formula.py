import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.formula import compute, load_panel, validate


class TestPanel(unittest.TestCase):
    def read(self, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.csv"
            path.write_text(content, encoding="utf-8-sig")
            return load_panel(path)

    def test_align_sort_and_preserve_missing(self):
        panel = self.read(
            "date,symbol,close,volume\n"
            "2025-03-04,NA,2,3\n"
            "2025-03-03,000012,1,\n"
            "2025-03-04,000012,4,0\n"
        )
        price = panel["close"]
        self.assertTrue(isinstance(price.index, pd.DatetimeIndex))
        self.assertTrue(price.index.is_monotonic_increasing)
        self.assertEqual(list(price.columns), ["000012", "NA"])
        self.assertTrue(price.index.equals(panel["volume"].index))
        self.assertTrue(price.columns.equals(panel["volume"].columns))
        np.testing.assert_allclose(price, [[1, np.nan], [4, 2]])
        np.testing.assert_allclose(panel["volume"], [[np.nan, np.nan], [0, 3]])

    def test_bad_rows_and_schema(self):
        bad = [
            "",
            "symbol,close\nA,2",
            "date,symbol,close\n",
            "date,symbol,close,close\n2025-02-01,A,2,3",
            "date,symbol,close,ret_fwd1d\n2025-02-01,A,2,3",
            "date,symbol,close,BAD\n2025-02-01,A,2,3",
            "date,symbol,close,x\n2025-02-01,A,2,abc",
            "date,symbol,close,x\n2025-02-01,A,2,-inf",
        ]
        bad += [
            "date,symbol,close\n" + line
            for line in (
                "2025-02-28,A,1\n2025-02-28, A,2",
                "20250201,A,2",
                "2025-02-30,A,2",
                "2025-02-01,,2",
                "2025-02-01,A,-1",
                "2025-02-01,A,0",
                "2025-02-01,A,inf",
                "2025-02-01,A,NaN",
                "2025-02-01,A,2,3",
            )
        ]
        for content in bad:
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.read(content)


class TestFormula(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2025-03-03", periods=5)
        self.panel = {
            "close": pd.DataFrame({"a": [2, 4, 6, 8, 10], "b": [8, 4, 3, 2, 1]}, index=dates),
            "volume": pd.DataFrame({"a": [8, 6, 4, 4, 4], "b": [0, 0, 0, 2, -1]}, index=dates),
        }

    def test_fields(self):
        result = validate(" -corr(volume, close, 3) + 0.5 * rank(close) ", list(self.panel))
        self.assertEqual(result, ["volume", "close"])

    def test_hand_calculations(self):
        # Third row, hand-computed separately for a and b.
        cases = {
            "delay(close,2)": [2, 8],
            "delta(close,1)": [2, -1],
            "returns(close,2)": [2, -0.625],
            "mean(close,3)": [4, 5],
            "sum(close,3)": [12, 15],
            "min(close,3)": [2, 3],
            "max(close,3)": [6, 8],
            "std(close,3)": [2, np.sqrt(7)],
            "-corr(close,volume,3)": [1, np.nan],
            "rank(close)": [1, 0.5],
            "zscore(close)": [1 / np.sqrt(2), -1 / np.sqrt(2)],
            "abs(-delta(close,1)) * (3 / 2) - 1": [2, 0.5],
            "log(close / 3)": [np.log(2), 0],
            "(1 / close) + +volume": [4 + 1 / 6, 1 / 3],
        }
        for formula, expected in cases.items():
            with self.subTest(formula=formula):
                np.testing.assert_allclose(compute(formula, self.panel).iloc[2], expected)

    def test_missing_points_and_ties(self):
        np.testing.assert_allclose(compute("rank(close)", self.panel).iloc[1], [0.75, 0.75])
        self.assertTrue(compute("zscore(close)", self.panel).iloc[1].isna().all())
        self.assertTrue(compute("mean(close,3)", self.panel).iloc[:2].isna().all().all())
        self.assertTrue(compute("log(volume)", self.panel).iloc[-1].isna()["b"])
        self.assertTrue(compute("rank(close / volume)", self.panel).iloc[0].isna()["b"])
        self.assertTrue(compute("corr(close, volume, 3)", self.panel).iloc[-1].isna()["a"])
        self.panel["close"].loc[self.panel["close"].index[1], "a"] = np.nan
        result = compute("returns(close,1)", self.panel)
        self.assertTrue(result.iloc[1:3]["a"].isna().all())
        self.assertTrue(result.iloc[1:3]["b"].notna().all())

    def test_future_invariance_and_no_aliasing(self):
        changed = {key: value.copy() for key, value in self.panel.items()}
        for frame in changed.values():
            frame.iloc[3:] = 9876
        for formula in (
            "rank(mean(close,2)) - delta(volume,1)",
            "corr(close,volume,3)",
            "returns(close,1)",
            "zscore(log(close))",
        ):
            with self.subTest(formula=formula):
                pd.testing.assert_frame_equal(
                    compute(formula, self.panel).iloc[:3], compute(formula, changed).iloc[:3]
                )
        score = compute("close", self.panel)
        score.iloc[0, 0] = 0
        self.assertEqual(self.panel["close"].iloc[0, 0], 2)

    def test_bad_frames(self):
        x = self.panel["close"]
        for y in (
            x.iloc[::-1],
            x.iloc[:, ::-1],
            x * np.inf,
            x.astype(str),
            pd.concat([x, x]),
            pd.concat([x, x], axis=1),
        ):
            with self.assertRaises(ValueError):
                compute("x+y", {"x": x, "y": y})

    def test_reject_executable_invalid_and_unbounded_expressions(self):
        forbidden = [
            "",
            "1",
            "log(-1)",
            "missing",
            "rank(close,2)",
            "sum(close)",
            "delay(close,-1)",
            "delay(close,0)",
            "std(close,1)",
            "mean(close,2.5)",
            "mean(close,1+2)",
            "delay(close,500000)",
            "corr(close,2,3)",
            "close/0",
            "close/(1-1)",
            "abs(1e309*close)",
            "close**2",
            "close // 2",
            "close.shift(-1)",
            "close.__class__",
            "close[0]",
            "rank(*close)",
            "rank(x=close)",
            "__import__('os')",
            "exec(close)",
            "eval(close)",
            "rank(close)(close)",
            "close and volume",
            "(close,close)",
            "ｃlose",
            "close * 1j",
            "-" * 25 + "close",
            "+".join(["close"] * 65),
            " " * 1024 + "close",
        ]
        for expr in forbidden:
            with self.subTest(expr=expr[:50]), self.assertRaises(ValueError):
                compute(expr, self.panel)
        for label in ("fwd_ret", "future_return", "target", "label_1d", "nextclose", "lead5"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                validate(label, [label])
