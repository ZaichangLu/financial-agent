"""Regression and boundary tests for the research backtester."""
import json
import math
import unittest

import numpy as np
import pandas as pd

from factorlab.backtest import _inference, evaluate, extra


def panel(n=350, m=22, strength=0.005):
    rng = np.random.default_rng(711)
    dates = pd.bdate_range("2020-01-01", periods=n)
    x = rng.normal(size=(n, m))
    daily = rng.normal(0, 0.01, size=(n, m))
    daily[2:] += strength * x[:-2]
    return pd.DataFrame(x, dates), pd.DataFrame(100 * np.cumprod(1 + daily, axis=0), dates)


class TestBacktest(unittest.TestCase):
    def test_direction_cost_and_reports(self):
        x, p = panel()
        good = evaluate(x, p)
        self.assertEqual(good["status"], "accepted")
        self.assertEqual(evaluate(-x, p)["status"], "rejected")
        expensive = evaluate(x, p, {"cost_bps": 100})
        self.assertEqual(expensive["status"], "rejected")
        self.assertEqual(expensive["test"]["ic"], good["test"]["ic"])
        self.assertTrue(good["validation"]["drawdown"] <= 0)
        self.assertEqual(len(good["curve"]), len(p) - 6)
        self.assertEqual(good["curve"][-1]["date"], p.index[-1].date().isoformat())
        json.dumps(good, allow_nan=False)

    def test_temporal_purge_isolates_future_and_research_mode(self):
        x, p = panel()
        full = evaluate(x, p)
        pre = evaluate(x, p, include_test=False)
        self.assertTrue(pre["test"] is None and pre["status"] == "pending")
        self.assertEqual(pre["train"], full["train"])
        self.assertEqual(pre["validation"], full["validation"])
        self.assertEqual(pre["curve"], [c for c in full["curve"] if c["split"] != "test"])
        # First holdout price is malformed. Development must not read it at all.
        bound = len(p) * 4 // 5
        p.iloc[bound:, :] = -1
        x.iloc[bound:, :] = np.nan
        self.assertEqual(evaluate(x, p, include_test=False), pre)
        # Changing validation prices must not change the last training label.
        p.iloc[len(p) * 3 // 5 :, :] = 1
        self.assertEqual(evaluate(x, p)["train"], full["train"])
        self.assertEqual(full["train"]["days"], len(p) * 3 // 5 - 2)

    def test_one_period_lag_ties_and_liquidation(self):
        dates = pd.bdate_range("2021-01-01", periods=3)
        x = pd.DataFrame([[0, 1, 2, 3, 3]] * 3, dates)
        # Day 0 -> 1 reverses the intended trade. Only day 1 -> 2 can be earned.
        p = pd.DataFrame([[1, 2, 3, 4, 5], [2] * 5, [1.8, 2, 2, 2.2, 2.6]], dates)
        params = {"min_assets": 5, "cost_bps": 10}
        result = extra(x, p, params)
        reverse = extra(x.iloc[:, ::-1], p.iloc[:, ::-1], params)
        for key in ("ic", "turnover", "net_return", "quintiles"):
            np.testing.assert_allclose(result[key], reverse[key])
        # Initial gross 1. End positions short 0.45, longs 0.275 and 0.325.
        np.testing.assert_allclose(result["turnover"], 2.05)
        np.testing.assert_allclose(result["net_return"], (0.15 - 2.05 * 0.001) * 252)
        np.testing.assert_allclose(result["quintiles"], [-0.1 * 252, 0, 0, 0.2 * 252, 0.2 * 252])

    def test_drift_cost_on_day_with_no_new_trade(self):
        x, p = panel(n=4, m=5)
        x.iloc[:, :] = [0, 1, 2, 3, 4]
        p.iloc[:, :] = [[100] * 5, [100] * 5, [100] * 4 + [120], [100] * 4 + [120]]
        zero = extra(x, p, {"min_assets": 5, "cost_bps": 0})
        np.testing.assert_allclose(zero["turnover"], (1 + 0.1 / 1.1 + 1) / 2)
        x.iloc[1] = np.nan
        flat = extra(x, p, {"min_assets": 5, "cost_bps": 0})
        np.testing.assert_allclose(flat["turnover"], 1.0)
        np.testing.assert_allclose(flat["net_return"], 0.1 * 252 / 2)

    def test_future_delisting_cannot_change_selection(self):
        x, p = panel()
        # Even a missing return outside the extreme quintiles affects full-profile IC.
        mid = x.iloc[-3].sort_values().index[x.shape[1] // 2]
        p.loc[p.index[-1], mid] = np.nan
        out = evaluate(x, p)
        self.assertEqual(out["status"], "pending")
        self.assertEqual(out["test"]["missing_labels"], 1)
        self.assertIsNone(out["test"]["net_return"])
        self.assertTrue(all(c["split"] != "test" for c in out["curve"]))
        json.dumps(out, allow_nan=False)

    def test_pending_for_low_coverage_constant_scores_or_short_history(self):
        x, p = panel()
        x.iloc[:, :7] = np.nan
        low = evaluate(x, p)
        self.assertTrue(low["status"] == "pending" and low["test"]["coverage"] == 1)
        self.assertTrue(low["test"]["asset_coverage"] < 0.8)
        for s in [x * 0, x.iloc[:20], x.iloc[:0], x * float("nan")]:
            result = evaluate(s, p.loc[s.index])
            self.assertEqual(result["status"], "pending")
            json.dumps(result, allow_nan=False)

    def test_extra_inclusive_dates(self):
        x, p = panel()
        start, end = p.index[9], p.index[139]
        result = extra(x, p, start=str(start.date()), end=str(end.date()))
        self.assertEqual(result, extra(x.iloc[9:140], p.iloc[9:140]))
        self.assertTrue(result["days"] == 129 and not result["problems"])
        self.assertTrue(extra(x, p, start="1900-01-01")["problems"])
        with self.assertRaises(ValueError):
            extra(x, p, start=end, end=start)

    def test_hac_with_gaps_and_multiple_comparisons(self):
        # Residuals [-1, 0 (missing), 0, 1] * 0.1. One-lag weighted product vanishes.
        raw = _inference(np.array([0.1, np.nan, 0.2, 0.3]), 1)
        np.testing.assert_allclose(raw["t_stat"], 0.2 / math.sqrt(0.02 / 6))
        self.assertEqual(raw["days"], 3)
        adjusted = _inference(np.array([0.1, np.nan, 0.2, 0.3]), 3)
        np.testing.assert_allclose(adjusted["p_adjusted"], 3 * raw["p_value"])
        # At T=4 the Bartlett weight of the first lag equals 1/2.
        corr = _inference(np.array([0.1, 0.1, 0.3, 0.3]), 1)
        np.testing.assert_allclose(corr["t_stat"], 0.2 / math.sqrt(0.05 / 12))
        self.assertIsNone(_inference(np.ones(100), 1)["p_adjusted"])

    def test_invalid_parameters_raise(self):
        x, p = panel(n=5, m=3)
        for bad in [
            {"min_days": 1},
            {"trials": 0},
            {"trials": 1.5},
            {"alpha": 1},
            {"min_ic": float("nan")},
            {"cost_bps": -1},
            {"min_coverage": 1.1},
            {"min_assets": True},
            {"typo": 1},
            {"trials": 10**400},
            [],
        ]:
            with self.subTest(params=bad), self.assertRaises(ValueError):
                evaluate(x, p, bad)

    def test_invalid_input_rejected(self):
        x, p = panel(n=5, m=3)
        with self.assertRaises(ValueError):
            evaluate(x.iloc[:, ::-1], p)
        with self.assertRaises(ValueError):
            evaluate(x.iloc[::-1], p.iloc[::-1])
        p.iloc[1, 2] = 0
        with self.assertRaises(ValueError):
            evaluate(x, p)

    def test_trial_budget_changes_gate_without_touching_returns(self):
        x, p = panel(strength=0.001)
        one = evaluate(x, p, {"cost_bps": 0})
        many = evaluate(x, p, {"cost_bps": 0, "trials": 10})
        self.assertEqual(one["status"], "accepted")
        self.assertEqual(many["status"], "rejected")
        self.assertEqual(one["curve"], many["curve"])
        self.assertTrue(one["test"]["p_adjusted"] <= 0.05 < many["test"]["p_adjusted"])
