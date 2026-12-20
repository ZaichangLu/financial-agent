"""Read-only, state-grounded answers. Only the explicit model path uses the network."""
from __future__ import annotations

import re
from collections import Counter

from .backtest import DEFAULTS
from .papers import answer_model

_STATUS = {"accepted": "已入库", "rejected": "已淘汰", "pending": "待复核"}
_REF = {"matched": "相符", "different": "超出容差", "unavailable": "无法对照"}
_METRIC = {"ic": "Rank IC", "sharpe": "夏普", "net_return": "年化净收益"}
_HELP = "可以问「本批次概览」「为什么这个因子是这个结论？」「对比入库因子」" "「原文复现了吗？」「推荐一个组合」「交易规则是什么？」。可用因子名或完整 ID 指定对象。"
_IMPORT = (
    "将论文 PDF、TXT、MD 或 JSON 和历史行情 CSV 导入同一研究空间。"
    "CSV 至少含 date、symbol、close，各证券每个交易日一行，日期用 YYYY-MM-DD，"
    "其他字段按当时可见时间对齐。离线可用 JSON 声明或 factor 定义块。"
    "普通论文可显式开启模型抽取。请核对公式、方向、原文证据及交易口径后再确认。"
)


def _fmt(value, spec=".4f"):
    return "暂无" if value is None else format(value, spec)


def _name(row):
    return row["claim"]["name"]


def _find(rows, text):
    """Prefer longer names over their substrings, retaining duplicate declarations."""
    matches = []
    for row in rows:
        for token in (row["id"], _name(row)):
            if not token:
                continue
            pattern = re.escape(token)
            if token.isascii():
                pattern = r"(?<![A-Za-z0-9_])" + pattern + r"(?![A-Za-z0-9_])"
            hit = re.search(pattern, text, re.I)
            if hit:
                matches.append((hit.start(), -len(token), row))
    found, span = {}, (-1, 0)
    for start, width, row in sorted(matches, key=lambda x: x[:2]):
        if start >= span[1] or span == (start, start - width):
            found[row["id"]] = row
            span = (start, start - width)
    return list(found.values())


def _reference(row):
    ref = row.get("reproduction", {})
    kind = ref.get("status", "unavailable")
    if kind == "unavailable":
        return "原文无法对照，" + (ref.get("reason") or "缺少可比结果") + "。"
    metric = ref["metric"]
    fmt = ".3%" if metric == "net_return" else ".5g"
    return (
        f"原文单项指标{_REF[kind]}。{_METRIC[metric]} 原值 {_fmt(ref['expected'], fmt)}，"
        f"复算 {_fmt(ref['actual'], fmt)}，差值 {_fmt(ref['difference'], fmt)}，"
        f"预设容差 {_fmt(ref['tolerance'], fmt)}。"
    )


def _metrics(row):
    test = row.get("test") or {}
    if not test:
        return "暂无留出期检验。"
    periods = " / ".join(
        _fmt((row.get(k) or {}).get("ic")) for k in ("train", "validation", "test")
    )
    if test.get("problems"):
        return f"训练 / 验证 / 留出期 Rank IC 为 {periods}。留出期数据不足，指标仅供核查。"
    return (
        f"训练 / 验证 / 留出期 Rank IC 为 {periods}。"
        f"留出期有效 {_fmt(test.get('days'), 'g')} 日，校正 p 值 {_fmt(test.get('p_adjusted'), '.4g')}，"
        f"年化净收益 {_fmt(test.get('net_return'), '.2%')}，夏普 {_fmt(test.get('sharpe'), '.2f')}，"
        f"最大回撤 {_fmt(test.get('drawdown'), '.2%')}。"
    )


def _detail(row):
    reasons = "。".join(row.get("reasons", [])[:6]).rstrip("。")
    reason = reasons + "。" if reasons else ""
    note = ""
    if row["status"] == "pending":
        note = "请先核对待办项，证据不足时不作有效性判断。"
    elif row["status"] == "rejected":
        note = "已排除出因子库，保留本次实验记录。"
    return (
        f"{_name(row)}（{row['id']}）{_STATUS[row['status']]}。{reason}\n"
        f"{_metrics(row)}\n{_reference(row)}{note}"
    )


def _rules(cfg):
    return (
        f"t 日收盘后形成信号，t+1 收盘成交，持有至 t+2 收盘。"
        f"按定向信号分五组，最高组做多、最低组做空，各占 50%，按成交额单边扣 {cfg['cost_bps']:g} 个基点。\n"
        f"时间顺序按 60% / 20% / 20% 划为训练、验证和留出期，各段独立计算。"
        f"每日最少 {cfg['min_assets']} 只证券，每段至少 {cfg['min_days']} 个有效日，日期和证券覆盖率均需达到 {cfg['min_coverage']:.2%}。\n"
        f"三段 Rank IC 均须为正，验证和留出期 IC 至少 {cfg['min_ic']:g} 且扣费后盈利。"
        f"留出期 p 值按 {cfg['trials']} 次检验校正，须不高于 {cfg['alpha']:g}。"
        "有论文目标时还需核实原文口径及复算差异。"
    )


def _proposal(p):
    if not p.get("ready"):
        return "暂无冻结组合。" + p.get("reason", "请先完成因子检验。")
    parts = [f"{c['name']} {w:.2%}" for c, w in zip(p["components"], p["weights"])]
    base = p["components"][p["baseline"]]["name"]
    lines = [
        f"候选组合（{p['cutoff']} 冻结）为 " + " + ".join(parts) + "，按定向后的截面排名加权。",
        f"{p['reason']} 训练期日均绝对相关系数为 {p['mean_abs_corr']:.4f}。",
    ]
    for key, label in [("development", "开发阶段"), ("forward", "冻结后前向验证")]:
        report = p.get(key)
        if not report:
            continue
        if report.get("delta_ic") is None or report.get("delta_return") is None:
            lines.append(f"{label}没有足够的可比数据。")
        else:
            lines.append(
                f"{label}相对{base}，Rank IC 差值 {report['delta_ic']:+.4f}，"
                f"年化净收益差值 {report['delta_return'] * 100:+.2f} 个百分点。"
            )
    if not p.get("forward"):
        lines.append("尚无前向验证。请保留历史数据，追加冻结后的新交易日验证组合。")
    return "\n".join(lines)


def _filter(q):
    for key, pattern in [
        ("pending", "待核|待复|待确认|待审|证据不足|未提取|待处理"),
        ("rejected", "淘汰|失败|无效|未通过|没通过|未入库|没入库|丢弃|拒绝|剔除"),
        ("accepted", "入库|因子库|通过|有效|保留"),
    ]:
        if re.search(pattern, q):
            return key
    return None


def _overview(state, counts):
    market = state.get("market")
    data = (
        f"行情覆盖 {market['start']} 至 {market['end']}，共 {market['days']} 个交易日、"
        f"{market['assets']} 只证券。"
        if market
        else "尚未导入行情。"
    )
    statuses = "，".join(f"{label} {counts[key]} 项" for key, label in _STATUS.items())
    pair = "已有冻结的候选组合。" if state.get("proposal", {}).get("ready") else "暂无冻结组合。"
    return f"批次 {state.get('id', 0)} 共 {sum(counts.values())} 条记录，{statuses}。\n{data}{pair}"


def _local(state, q, focus, explicit, counts):
    rows = state.get("rows", [])
    cfg = {**DEFAULTS, **state.get("config", {})}
    if re.search("上传|行情格式|论文格式|csv|怎么开始|如何开始|如何添加|接入|导入", q):
        return _IMPORT
    if re.search("交易规则|交易成本|手续费|回测规则|怎么回测|如何回测|入库标准|阈值|筛选标准|检验规则|持有期|交易时点|交易假设|入库规则|怎么判断|判定标准", q):
        return _rules(cfg)
    if re.search("组合|搭配|前向|配权|权重|配比|互补", q):
        return _proposal(state.get("proposal", {}))
    if re.search("帮助|能做什么|怎么用|help", q):
        return _HELP
    if not rows:
        return "还没有因子记录。" + _IMPORT
    if re.search("概览|总览|概况|进展|整体|总结|汇总|批次|全局", q):
        return _overview(state, counts)

    status = _filter(q)
    listing = re.search("哪些|所有|列表|清单|几个|多少|列出|都有谁|全部", q)
    comparison = re.search("对比|比较|区别|哪个好|哪个更", q)
    why = re.search("原因|为什么|为何|怎么回事|理由|哪里|缺什么", q)
    ref = re.search("原文|复现|复算|相符|论文对照|容差", q)
    specific = re.search("这个|它|当前|该因子", q)
    wrong_status = status and focus and all(r["status"] != status for r in focus)
    if not explicit and (
        listing or comparison or (status and not specific and (wrong_status or not (why or ref)))
    ):
        focus = []
    if not focus:
        pool = [r for r in rows if not status or r["status"] == status]
    else:
        pool = focus
    if not pool:
        return f"本批次没有{_STATUS[status]}的记录。"
    if ref:
        lines = [f"{_name(r)}（{r['id']}）{_reference(r)}" for r in pool[:8]]
        if len(pool) > 8:
            lines.append(f"共 {len(pool)} 项，以上列出前 8 项。可按 ID 追问。")
        return "\n".join(lines)
    if comparison or (explicit and len(pool) > 1):
        if len(pool) < 2:
            return "当前范围不足两项，请给出两个因子名称或 ID。"
        lines = [f"{_name(r)}（{r['id']}）{_STATUS[r['status']]}。{_metrics(r)}" for r in pool[:6]]
        if len(pool) > 6:
            lines.append(f"仅比较前 6 项，共 {len(pool)} 项。可指定两个名称。")
        return "\n".join(lines)
    if focus or why or (len(pool) == 1 and not listing):
        lines = [_detail(r) for r in pool[:3]]
        if len(pool) > 3:
            lines.append(f"共 {len(pool)} 项，仅列出前 3 项原因。可按 ID 追问。")
        return "\n".join(lines)
    if listing or status or "因子" in q:
        lines = [f"{_STATUS.get(status, '全部')}记录共 {len(pool)} 项。"]
        lines += [f"{_name(r)}（{r['id']}）{_STATUS[r['status']]}" for r in pool[:12]]
        if len(pool) > 12:
            lines.append("以上列出前 12 项。")
        return "\n".join(lines)
    return _overview(state, counts) + "\n" + _HELP


def _summary(state, focus, counts):
    """Allowlist numeric fields and internal status codes only. No free-form notes."""
    rows = state.get("rows", [])
    p = state.get("proposal", {})
    aliases = {r["id"]: f"F{i}" for i, r in enumerate(rows, 1)}
    context = dict(
        demo=state.get("demo", False),
        counts={key: counts[key] for key in _STATUS},
        config={k: state["config"][k] for k in DEFAULTS if k in state.get("config", {})},
        factors=[],
        total=len(rows),
        selected=[aliases[r["id"]] for r in focus[:8]],
    )
    order = {r["id"]: r for r in focus + rows}
    for r in list(order.values())[:8]:
        info = dict(
            code=aliases[r["id"]],
            status=r["status"],
            internal=r.get("internal"),
            reference=r.get("reproduction", {}).get("status", "unavailable"),
        )
        for period in ("train", "validation", "test"):
            stats = r.get(period) or {}
            keys = ("ic", "days", "p_adjusted", "net_return", "sharpe", "drawdown")
            info[period] = {k: stats[k] for k in keys if k in stats}
        context["factors"].append(info)
    if p.get("ready"):
        proposal = dict(
            components=[aliases.get(i) for i in p["inputs"]],
            weights=p["weights"],
            mean_abs_corr=p["mean_abs_corr"],
            baseline=aliases.get(p["inputs"][p["baseline"]]),
        )
        for phase in ("development", "forward"):
            if p.get(phase):
                proposal[phase] = {k: p[phase].get(k) for k in ("delta_ic", "delta_return")}
        context["proposal"] = proposal
    return context, aliases


def _mask(state, text, aliases):
    """Use the same short identifiers in requests and in the experiment summary."""
    files = {(state.get("market") or {}).get("name")}
    files.update(r.get("paper", {}).get("name") for r in state.get("rows", []))
    for name in files:
        if name:
            text = text.replace(name, "[文件]")
    for row in _find(state.get("rows", []), text):
        for name in (_name(row), row["id"]):
            text = re.sub(re.escape(name), aliases[row["id"]], text, flags=re.I)
    return text


def answer(
    state: dict,
    question: str,
    selected: str | None = None,
    *,
    use_llm: bool = False,
    history: list | None = None,
) -> str:
    """Answer about one immutable experiment snapshot without executing commands."""
    rows = state.get("rows", [])
    counts = Counter(r["status"] for r in rows)
    q = question.strip().lower()
    prefix = "模拟数据 · " if state.get("demo") else ""
    if re.search("清空|删除|下单|执行交易|直接入库|强制入库|重新运行|帮我改|帮我买|帮我卖", q):
        return prefix + "对话只读，未执行操作。请在研究工作区核对并提交变更。"
    explicit = _find(rows, q)
    focus = explicit or [r for r in rows if r["id"] == selected]
    if not focus and re.search("它|这个|刚才|该因子|为什么|为何|复现|回撤|收益|夏普|ic", q):
        for msg in reversed((history or [])[-12:]):
            if msg.get("role") == "user":
                focus = _find(rows, msg.get("body", ""))
                if focus:
                    break
    if use_llm is True:
        context, aliases = _summary(state, focus, counts)
        # Local answers may quote arbitrary review notes. Keep only user questions.
        previous = [
            dict(role="user", body=_mask(state, m["body"], aliases))
            for m in (history or [])[-12:]
            if m.get("role") == "user"
        ]
        try:
            reply = answer_model(_mask(state, question, aliases), context, previous)
            labels = {aliases[r["id"]]: _name(r) for r in rows}
            return prefix + re.sub(
                r"(?<![A-Za-z0-9_])F\d+(?![A-Za-z0-9_])",
                lambda m: labels.get(m.group(), m.group()),
                reply,
            )
        except ValueError:
            prefix += "模型问答未成功，已切换为本地回答。\n"
    return prefix + _local(state, q, focus, explicit, counts)
