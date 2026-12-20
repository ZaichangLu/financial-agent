"""Freeze one interpretable pair using the evidence available at proposal time."""
from itertools import combinations

import numpy as np

from .backtest import extra
from .formula import compute


def _score(c, panel):
    return (compute(c["formula"], panel) * c["direction"]).rank(axis=1, pct=True)


def _portfolio(proposal, panel):
    a, b = [_score(c, panel) for c in proposal["components"]]
    w = proposal["weights"][0]
    mix = w * a + (1 - w) * b
    baseline = a if proposal["baseline"] == 0 else b
    return mix, baseline.where(mix.notna())


def _compare(proposal, panel, cfg, start, end=None):
    x, base = _portfolio(proposal, panel)

    def metrics(signal):
        return extra(signal, panel["close"], cfg, start=start, end=end)

    new, old = metrics(x), metrics(base)
    ok = not (new["problems"] or old["problems"])
    return dict(
        mix=new,
        baseline=old,
        delta_ic=new["ic"] - old["ic"] if ok else None,
        delta_return=new["net_return"] - old["net_return"] if ok else None,
    )


def propose(rows, panel, cfg, min_experience=3):
    done = [r for r in rows if r["status"] != "pending"]
    passed = list(
        {
            (r["claim"]["formula"], r["claim"]["direction"]): r
            for r in done
            if r["status"] == "accepted"
        }.values()
    )
    distinct = {(r["claim"]["formula"], r["claim"]["direction"]) for r in done}
    if len(distinct) < min_experience or len(passed) < 2:
        return dict(
            ready=False,
            reason=f"需完成至少 {min_experience} 个不同信号的检验，且有 2 个入库。当前完成 {len(distinct)} 个，入库 {len(passed)} 个。",
        )
    # Limit memory: compute each series on just the development slice, at most
    # two matrices at once. Limit search by train IC, never by test ranking.
    passed.sort(key=lambda r: -r["train"]["ic"])
    train = {key: v.iloc[: 3 * len(v) // 5] for key, v in panel.items()}
    best, count = None, 0
    for a, b in combinations(passed[:8], 2):
        count += 1
        x, y = _score(a["claim"], train), _score(b["claim"], train)
        corr = x.corrwith(y, axis=1)
        rho = corr.abs().mean()
        if not np.isfinite(rho) or rho >= 0.75 or corr.count() < cfg["min_days"]:
            continue
        strength = [r["train"]["ic"] for r in (a, b)]
        quality = sum(strength) * (1 - rho)
        if best is None or quality > best[0]:
            best = quality, a, b, rho, strength
    if best is None:
        return dict(ready=False, reason="训练段内没有满足相关性和共同样本要求的组合。")
    _, a, b, rho, strength = best
    w = round(float(np.clip(strength[0] / sum(strength), 0.25, 0.75)), 4)
    val = a["validation"]
    out = dict(
        ready=True,
        components=[r["claim"] for r in (a, b)],
        inputs=[a["id"], b["id"]],
        weights=[w, round(1 - w, 4)],
        baseline=0,
        mean_abs_corr=float(rho),
        searched=count,
        cutoff=panel["close"].index[-1].date().isoformat(),
        reason="在入库因子中按训练期 IC 和互补性选一对，权重按训练期 IC 比例分配，各限 25% 至 75%。对照为训练期 IC 较高的成员。",
    )
    out["development"] = _compare(out, panel, cfg, val["start"], val["end"])
    return out


def forward(proposal, old, new, cfg):
    """Use only dates after the freeze. Fail closed on restatements."""
    if not proposal.get("ready"):
        raise ValueError("尚无冻结组合")
    cutoff = proposal["cutoff"]
    if set(old) != set(new) or any(not old[k].equals(new[k].loc[:cutoff]) for k in old):
        raise ValueError("追加行情必须保留全部原始字段、证券和历史观测，不能改写历史")
    added = new["close"].index[new["close"].index > cutoff]
    if len(added) < cfg["min_days"] + 2:
        raise ValueError(f"冻结后至少需要 {cfg['min_days']+2} 个新交易日")
    return _compare(proposal, new, dict(cfg, trials=cfg["trials"] + proposal["searched"]), added[0])
