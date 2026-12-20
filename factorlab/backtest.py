"""Daily cross-sectional tests on already oriented scores. See docs/backtest.md."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import stdtr


DEFAULTS = {
    "cost_bps": 5.0,
    "trials": 1,
    "min_assets": 10,
    "min_days": 30,
    "min_ic": 0.02,
    "alpha": 0.05,
    "min_coverage": 0.8,
}
_LABELS = {"train": "训练期", "validation": "验证期", "test": "留出期"}


def validate_config(cfg: dict | None = None) -> dict:
    """Validate all parameters before touching the data."""
    if cfg is not None and not isinstance(cfg, dict):
        raise ValueError("回测参数须为 JSON 对象")
    params = {**DEFAULTS, **(cfg or {})}
    for key, val in params.items():
        if key not in DEFAULTS:
            raise ValueError(f"未知回测参数 {key}")
        if type(val) not in (float, int) or not -1e308 <= val <= 1e308:
            raise ValueError(f"{key} 必须是有限数值")
    for key, minimum in (("trials", 1), ("min_assets", 2), ("min_days", 2)):
        if type(params[key]) is not int or params[key] < minimum:
            raise ValueError(f"{key} 必须是至少为 {minimum} 的整数")
    if not 0 <= params["cost_bps"] < 10000:
        raise ValueError("cost_bps 应在 [0, 10000) 内")
    if not 0 < params["alpha"] < 1:
        raise ValueError("alpha 应在 (0, 1) 内")
    if not 0 <= params["min_ic"] <= 1 or not 0 <= params["min_coverage"] <= 1:
        raise ValueError("min_ic 与 min_coverage 应在 [0, 1] 内")
    return params


def _check_axes(scores, close):
    dates = close.index
    if not (
        isinstance(dates, pd.DatetimeIndex)
        and dates.is_monotonic_increasing
        and dates.normalize().is_unique
        and not dates.hasnans
    ):
        raise ValueError("行情日期须为递增的 DatetimeIndex，每个交易日一行")
    if not (
        close.columns.is_unique
        and scores.index.equals(dates)
        and scores.columns.equals(close.columns)
    ):
        raise ValueError("信号和价格表须有相同的日期、证券及顺序，证券不能重复")


def _inference(ic, trials):
    """Two-sided HAC test of mean Rank IC, retaining gaps in the trading calendar."""
    n = int(np.isfinite(ic).sum())
    mean = float(np.nanmean(ic)) if n else None
    stats = dict(ic=mean, days=n, t_stat=None, p_value=None, p_adjusted=None)
    if n < 2:
        return stats
    residual = np.nan_to_num(ic - mean)
    lags = min(len(ic) - 1, int(4 * (len(ic) / 100) ** (2 / 9)))
    variance = residual @ residual
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (residual[k:] @ residual[:-k])
    # n/(n-1) correction for the intercept-only regression.
    se = math.sqrt(max(variance, 0) / (n * (n - 1)))
    if se > 1e-12:
        t = mean / se
        p = float(2 * stdtr(n - 1, -abs(t)))
        stats.update(t_stat=t, p_value=p, p_adjusted=min(1.0, p * trials))
    return stats


def _ranks(x):
    """Zero-based midranks and tie blocks [left, right)."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    right = counts.cumsum()[inverse]
    left = right - counts[inverse]
    return (left + right - 1) / 2, left, right


def _groups(x):
    # Split a boundary tie equally among its members, independent of symbol order.
    ranks, left, right = _ranks(x)
    edges = np.linspace(0, len(x), 6)[:, None]
    overlap = np.minimum(right, edges[1:]) - np.maximum(left, edges[:-1])
    weights = np.maximum(overlap, 0) / (right - left) / (len(x) / 5)
    return ranks, weights


def _period(scores, close, cfg):
    """Each segment starts in cash and liquidates at its last close."""
    dates = close.index
    x = scores.to_numpy(dtype=float, na_value=np.nan)
    prices = close.to_numpy(dtype=float, na_value=np.nan)
    if np.any(prices <= 0) or np.any(np.isinf(prices)):
        raise ValueError("价格须为正数，缺失用空值表示")
    size = max(0, len(dates) - 2)
    ic = np.full(size, np.nan)
    quintiles = np.full((size, 5), np.nan)
    net, turnover = np.zeros(size), np.zeros(size)
    positions = np.zeros(prices.shape[1])
    fee = cfg["cost_bps"] / 10000
    covered = 0
    missing = 0
    insolvent = False
    for i in range(size):
        # Freeze holdings using only information available at the signal close.
        valid = np.isfinite(prices[i]) & np.isfinite(x[i])
        count = int(valid.sum())
        covered += count
        target = np.zeros_like(positions)
        gross = 0.0
        if count >= cfg["min_assets"]:
            ranks, groups = _groups(x[i, valid])
            target[valid] = (groups[4] - groups[0]) / 2
            with np.errstate(over="ignore"):
                ret = prices[i + 2, valid] / prices[i + 1, valid] - 1
            if not np.isfinite(ret).all():
                # Never re-rank after excluding an unavailable entry/exit.
                missing += int((~np.isfinite(ret)).sum())
                continue
            forward_ranks, _, _ = _ranks(ret)
            a, b = ranks - ranks.mean(), forward_ranks - forward_ranks.mean()
            scale = math.sqrt((a @ a) * (b @ b))
            if scale:
                ic[i] = np.clip(a @ b / scale, -1, 1)
            quintiles[i] = groups @ ret
            gross = target[valid] @ ret

        turnover[i] = np.abs(target - positions).sum()
        # At the next rebalance holdings have drifted with realized returns.
        positions = target
        if count >= cfg["min_assets"]:
            positions[valid] *= 1 + ret
        if i == size - 1:
            turnover[i] += np.abs(positions).sum()
        net[i] = gross - fee * turnover[i]
        if net[i] <= -1 or not math.isfinite(net[i]):
            insolvent = True
            positions.fill(0)
        else:
            positions /= 1 + net[i]

    stats = _inference(ic, cfg["trials"])
    total = int(np.isfinite(prices[:-2]).sum())
    stats.update(
        start=dates[0].date().isoformat() if len(dates) else None,
        end=dates[-1].date().isoformat() if len(dates) else None,
        periods=size,
        coverage=stats["days"] / max(1, size),
        asset_coverage=covered / max(1, total),
        missing_labels=missing,
        net_return=None,
        sharpe=None,
        drawdown=None,
        turnover=None,
        quintiles=None,
    )
    problems = []
    stats["problems"] = problems
    if stats["days"] < cfg["min_days"]:
        problems.append(f"有效 IC 仅 {stats['days']} 日，要求至少 {cfg['min_days']} 日")
    if min(stats["coverage"], stats["asset_coverage"]) < cfg["min_coverage"]:
        problems.append(f"有效日期或因子覆盖率低于 {cfg['min_coverage']:.0%}")
    if stats["t_stat"] is None and stats["days"] >= cfg["min_days"]:
        problems.append("IC 无有效波动，无法估计稳健标准误")
    if missing:
        problems.append(f"{missing} 个可选证券日缺少成交或退出价格，无法完整估值")
    if insolvent:
        problems.append("净值耗尽或超出计算范围，需核对行情与交易假设")
    if not size or missing or insolvent or not np.isfinite(quintiles).any():
        return stats, None

    with np.errstate(over="ignore", invalid="ignore"):
        path = np.cumprod(1 + net)
        peak = np.maximum.accumulate(np.maximum(path, 1.0))
        volatility = float(net.std(ddof=1)) if size > 1 else 0.0
        metrics = {
            "net_return": float(net.mean() * 252),
            "drawdown": float(np.min(path / peak - 1)),
            "turnover": float(turnover.mean()),
            "sharpe": float(net.mean() * np.sqrt(252) / volatility) if volatility > 1e-12 else None,
            "quintiles": (np.nanmean(quintiles, axis=0) * 252).tolist(),
        }
    if not np.all(np.isfinite(path) & (path > 0)) or not all(
        np.isfinite(v).all() for v in metrics.values() if v is not None
    ):
        problems.append("指标超出计算范围，需核对行情")
        return stats, None
    stats.update(metrics)
    return stats, path


def extra(
    scores: pd.DataFrame, close: pd.DataFrame, cfg: dict | None = None, *, start=None, end=None
) -> dict:
    """Report one inclusive calendar interval under the same portfolio convention."""
    params = validate_config(cfg)
    _check_axes(scores, close)
    if start is not None and end is not None and pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("起始日期不能晚于结束日期")
    section = slice(start, end)
    stats, _ = _period(scores.loc[section], close.loc[section], params)
    if len(close) and (
        (start is not None and pd.Timestamp(start).date() < close.index[0].date())
        or (end is not None and pd.Timestamp(end).date() > close.index[-1].date())
    ):
        stats["problems"].append("行情未覆盖请求的完整日期范围")
    return stats


def evaluate(
    scores: pd.DataFrame, close: pd.DataFrame, cfg: dict | None = None, *, include_test: bool = True
) -> dict:
    """Split by dates before constructing labels. Research mode never grants admission."""
    params = validate_config(cfg)
    _check_axes(scores, close)
    n = len(close)
    cuts = (0, 3 * n // 5, 4 * n // 5, n)
    out = dict(status="pending", reasons=[], curve=[], test=None, config=params)
    problems, failed = [], []
    level = 1.0
    for i, (name, label) in enumerate(_LABELS.items()):
        if name == "test" and not include_test:
            break
        sl = slice(cuts[i], cuts[i + 1])
        data = close.iloc[sl]
        stats, path = _period(scores.iloc[sl], data, params)
        out[name] = stats
        problems.extend(label + msg for msg in stats["problems"])
        if level is None or path is None:
            level = None
        else:
            for date, value in zip(data.index[2:], path):
                nav = level * float(value)
                if not math.isfinite(nav) or nav <= 0:
                    problems.append("累计净值超出计算范围")
                    level = None
                    break
                out["curve"].append(dict(date=date.date().isoformat(), value=nav, split=name))
            if level is not None:
                level = out["curve"][-1]["value"]
        if stats["problems"]:
            continue
        if stats["ic"] <= 0:
            failed.append(f"{label} Rank IC 不为正，未支持预设方向")
        elif name != "train" and stats["ic"] < params["min_ic"]:
            failed.append(f"{label} Rank IC 低于 {params['min_ic']:.4f}")
        if name != "train" and stats["net_return"] <= 0:
            failed.append(f"{label}扣费后收益不为正")
        if name == "test" and stats["p_adjusted"] > params["alpha"]:
            failed.append(f"留出期校正后 p 值超过 {params['alpha']:.4g}")
    if not include_test:
        problems.append("仅评估训练期和验证期，留出期尚未检验")
    if problems:
        out["reasons"] = problems + failed
    elif failed:
        out.update(status="rejected", reasons=failed)
    else:
        out.update(status="accepted", reasons=["分期方向一致，验证期和留出期扣费后盈利，留出期通过多重检验"])
    return out
