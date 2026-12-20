"""Load point-in-time panels and interpret a bounded, non-executable factor DSL."""
from __future__ import annotations

import ast
import csv
import keyword
import math
import operator
import re
from pathlib import Path

import numpy as np
import pandas as pd


_FIELD = re.compile(r"[a-z][a-z0-9_]{0,62}")
_FUTURE = re.compile(
    r"(?:^|_)(?:future|forward|fwd|lead|next|target|labels?|look_?ahead|"
    r"tomorrow|ahead|t_?plus|y_true)(?:open|close|high|low|price|returns?|ret)?"
    r"(?:\d+[dhwm]?)?(?:_|$)"
)
_MAX_CELLS = 50_000_000  # Bound expansion of sparse long-form data.
_MAX_WINDOW = 4096


def _check_field(name: str) -> None:
    if not _FIELD.fullmatch(name) or keyword.iskeyword(name):
        raise ValueError(f"字段名须为小写英文开头的标识符，最长 63 字符：{name!r}")
    if _FUTURE.search(name):
        raise ValueError(f"疑似未来信息或标签字段，请移出因子数据：{name}")


def load_panel(path: Path) -> dict[str, pd.DataFrame]:
    """Read a UTF-8 long CSV into aligned, date-sorted wide float frames."""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle, strict=True), [])
            if len(header) != len(set(header)):
                raise ValueError("CSV 中存在重名列")
            if not {"date", "symbol", "close"}.issubset(header):
                raise ValueError("行情 CSV 至少需要 date、symbol、close 三列")
            fields = [name for name in header if name not in ("date", "symbol")]
            for name in fields:
                _check_field(name)
            # Keep tickers like 000001 and NA intact, including on small reads.
            missing = ["", "NA", "NaN", "nan", "N/A", "NULL", "null"]
            frame = pd.read_csv(
                handle,
                names=header,
                dtype={"date": str, "symbol": str},
                keep_default_na=False,
                na_values={name: missing for name in fields},
                float_precision="round_trip",
            )
    except (OSError, csv.Error, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"无法读取 UTF-8 行情 CSV：{exc}") from exc

    if frame.empty or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("行情为空或行列数与表头不一致")
    if not frame["date"].str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError("date 须使用 YYYY-MM-DD")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("date 包含无效日期")
    frame["symbol"] = frame["symbol"].str.strip()
    if not frame["symbol"].str.fullmatch(r"[\w.\-][\w.:/\-]{0,63}", na=False).all():
        raise ValueError("symbol 为空或包含非法字符")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("行情中有重复的 (date, symbol)，请先核对数据版本")
    if frame["date"].nunique() * frame["symbol"].nunique() * len(fields) > _MAX_CELLS:
        raise ValueError("展开后的行情过大，请缩小时间区间、股票池或字段范围")
    for name in fields:
        values = frame[name]
        if values.dtype.kind == "b":
            raise ValueError(f"{name} 须为数值列")
        numeric = pd.to_numeric(values, errors="coerce").astype(float)
        if (numeric.isna() & values.notna()).any() or np.isinf(numeric).any():
            raise ValueError(f"{name} 包含非数值或无穷值")
        frame[name] = numeric
    if frame["close"].isna().all() or (frame["close"] <= 0).any():
        raise ValueError("close 须有有效观测，且所有非缺失价格均应为正")
    wide = frame.set_index(["date", "symbol"]).unstack("symbol")
    return {name: wide[name] for name in fields}


def _zscore(x):
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1, ddof=1), axis=0)


def _corr(x, y, n):
    raw = x.rolling(n, min_periods=n).corr(y, pairwise=False)
    # Undefined correlations can be infinite for (nearly) constant inputs.
    return raw.where(raw.abs() <= 1 + 1e-8).clip(-1, 1)


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_POINT = {
    "rank": lambda x: x.rank(axis=1, method="average", pct=True),
    "zscore": _zscore,
    "abs": operator.abs,
    "log": lambda x: np.log(x.where(x > 0)),
}
_WINDOW = {
    "delay": lambda x, n: x.shift(n),
    "delta": lambda x, n: x.diff(n),
    "returns": lambda x, n: x / x.shift(n) - 1,
    "mean": lambda x, n: x.rolling(n).mean(),
    "std": lambda x, n: x.rolling(n).std(ddof=1),
    "sum": lambda x, n: x.rolling(n).sum(),
    "min": lambda x, n: x.rolling(n).min(),
    "max": lambda x, n: x.rolling(n).max(),
    "corr": _corr,
}


def _number(value) -> float:
    if type(value) not in (int, float) or abs(value) > 1e12 or not math.isfinite(value):
        raise ValueError("只允许绝对值不超过 1e12 的有限实数常量")
    return float(value)


def _compile(formula: str, fields: list[str]):
    """Lower only approved syntax to tuples of trusted functions and arguments."""
    if (
        not isinstance(formula, str)
        or len(formula) > 1024
        or not re.fullmatch(r"[a-z0-9_.,()+*/ \t-]+", formula)
    ):
        raise ValueError("公式为空、超过 1024 字符或包含非法字符")
    try:
        root = ast.parse(formula.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("公式语法错误") from exc
    if sum(1 for _ in ast.walk(root)) > 160:
        raise ValueError("公式过于复杂")
    available = set(fields)
    used = {}

    def visit(node, depth=0):
        if depth > 24:
            raise ValueError("公式嵌套过深")
        if isinstance(node, ast.Name):
            _check_field(node.id)
            if node.id not in available:
                raise ValueError(f"行情缺少字段：{node.id}")
            used[node.id] = None
            return node.id
        if isinstance(node, ast.Constant):
            return _number(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            fn = _UNARY[type(node.op)]
            arg = visit(node.operand, depth + 1)
            return _number(fn(arg)) if isinstance(arg, float) else (fn, arg)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            fn = _BINARY[type(node.op)]
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if fn is operator.truediv and isinstance(right, float) and right == 0:
                raise ValueError("公式中常量分母为零")
            if isinstance(left, float) and isinstance(right, float):
                return _number(fn(left, right))
            return (fn, left, right)
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("公式仅允许白名单函数与四则运算")
        name = node.func.id
        fn = _POINT.get(name) or _WINDOW.get(name)
        if fn is None:
            raise ValueError(f"不支持的因子算子：{name}")
        expected = 1 if name in _POINT else (3 if name == "corr" else 2)
        if len(node.args) != expected:
            raise ValueError(f"{name} 需要 {expected} 个位置参数")
        inputs = node.args if name in _POINT else node.args[:-1]
        args = [visit(arg, depth + 1) for arg in inputs]
        if any(isinstance(arg, float) for arg in args):
            raise ValueError(f"{name} 的数据参数必须引用行情字段")
        if name in _WINDOW:
            window = node.args[-1]
            minimum = 2 if name in {"std", "corr"} else 1
            if (
                not isinstance(window, ast.Constant)
                or type(window.value) is not int
                or not minimum <= window.value <= _MAX_WINDOW
            ):
                raise ValueError(f"{name} 的窗口须为 {minimum} 至 {_MAX_WINDOW} 的整数字面量")
            args.append(window.value)
        return (fn, *args)

    plan = visit(root)
    if not used:
        raise ValueError("因子须至少引用一个行情字段")
    return plan, list(used)


def validate(formula: str, fields: list[str]) -> list[str]:
    """Return distinct referenced fields in first-use order, or raise ValueError."""
    return _compile(formula, fields)[1]


def compute(formula: str, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Validate the whole expression before evaluating any panel operation."""
    plan, used = _compile(formula, list(panel))
    data = {}
    base = panel[used[0]]
    for field in used:
        frame = panel[field]
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or not isinstance(frame.index, pd.DatetimeIndex)
            or not frame.index.is_monotonic_increasing
            or frame.index.hasnans
            or not frame.index.normalize().is_unique
            or not frame.columns.is_unique
            or not frame.index.equals(base.index)
            or not frame.columns.equals(base.columns)
        ):
            raise ValueError(f"{field} 面板为空、日期无序、键重复或未对齐")
        if any(dtype.kind not in "iuf" for dtype in frame.dtypes):
            raise ValueError(f"{field} 需要实数类型面板")
        data[field] = frame.astype(float, copy=False)
        if np.isinf(data[field].to_numpy()).any():
            raise ValueError(f"{field} 含无穷值")

    def run(expr):
        if isinstance(expr, str):
            return data[expr]
        if not isinstance(expr, tuple):
            return expr
        fn, *args = expr
        value = fn(*(run(arg) for arg in args))
        # A later rank/rolling operation must never consume +/- infinity.
        return value.replace([np.inf, -np.inf], np.nan)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return run(plan).copy()
