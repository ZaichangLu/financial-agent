"""Artificial data with two independent predictors and one negative control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(folder: Path, days: int = 420) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    papers = folder / "papers"
    papers.mkdir(exist_ok=True)
    csv = folder / "synthetic.csv"
    rng = np.random.default_rng(118)
    n = 48
    t = pd.bdate_range("2023-01-03", periods=days)
    # Keep earlier rows identical when adding dates for a forward test.
    x, y, u, noise = rng.normal(size=(days, 4, n)).transpose(1, 0, 2)
    r = 0.012 * noise
    r[2:] += 0.0023 * x[:-2] - 0.0019 * y[:-2]
    close = 100 * (1 + r).cumprod(axis=0)
    pd.DataFrame(
        {
            "date": t.repeat(n),
            "symbol": np.tile([f"S{i:03d}" for i in range(n)], days),
            "close": close.ravel(),
            "quality": x.ravel(),
            "pressure": y.ravel(),
            "noise": u.ravel(),
        }
    ).to_csv(csv, index=False, float_format="%.9f")
    for idx, (title, name, field, sign) in enumerate(
        [
            ("企业质量与相对收益", "质量得分", "quality", 1),
            ("交易压力与短期反转", "压力反转", "pressure", -1),
            ("独立随机序列对照", "噪声对照", "noise", 1),
        ],
        1,
    ):
        claim = dict(
            name=name,
            formula=f"rank({field})",
            direction=sign,
            source=f"模拟材料 {idx} · 公式 1",
            evidence=f"按 {field} 的截面排名，预测方向为 {sign:+d}。",
        )
        if idx == 1:
            claim["target"] = dict(
                metric="ic",
                value=0.17,
                tolerance=0.05,
                start="2023-01-03",
                end="2023-11-30",
                protocol_matched=True,
            )
        payload = dict(title=f"模拟研究 · {title}", claims=[claim])
        (papers / f"demo{idx}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    (papers / "demo4.md").write_text("# 模拟研究 · 未披露的变量\n\n作者未提供可核对的计算公式。", encoding="utf-8")
    return papers, csv
