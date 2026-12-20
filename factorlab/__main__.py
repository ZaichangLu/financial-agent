"""Command line entry point for the local research workspace."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .agent import Lab, PAPER_TYPES
from .backtest import validate_config
from .demo import generate


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m factorlab",
        description="导入论文，检验因子，查询本地实验。",
        allow_abbrev=False,
    )
    parser.add_argument("--root", type=Path, default=Path(".factorlab"), help="本地实验目录")
    commands = parser.add_subparsers(dest="action", required=True)

    def command(name, help_text):
        return commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)

    demo = command("demo", "初始化或读取独立的模拟实验")
    demo.add_argument("--serve", action="store_true", help="启动模拟工作台")
    serve = command("serve", "启动真实数据工作台")
    for sub in (demo, serve):
        sub.add_argument("--port", type=int, default=8765, help="本地端口，默认 8765")

    run = command("run", "导入论文和行情，运行验证并生成组合建议")
    run.add_argument("--papers", type=Path, required=True, help="单篇论文或递归扫描的论文目录")
    run.add_argument("--data", type=Path, required=True, help="完整行情 CSV")
    run.add_argument("--config", type=Path, help="验证参数 JSON 文件")

    report = command("report", "打印或导出一个完整实验批次的 JSON")
    report.add_argument("--batch", type=int, help="批次编号，默认最新")
    report.add_argument("--out", type=Path, help="新建报告文件，省略时输出到终端")
    chat = command("chat", "向研究助手提问")
    chat.add_argument("--ask", help="仅提问一次，省略时进入连续对话")
    for sub in (report, chat):
        sub.add_argument("--demo", action="store_true", help="访问模拟实验")
    for sub in (run, serve):
        sub.add_argument("--llm", action="store_true", help="允许向模型服务发送论文正文及字段名")
    for sub in (chat, serve):
        sub.add_argument("--llm-chat", action="store_true", help="允许向模型服务发送问题、历史对话及实验摘要")

    verify = command("verify", "用冻结日期后的新交易日验证指定批次的组合")
    verify.add_argument("--batch", type=int, required=True, help="冻结组合的批次编号")
    verify.add_argument("--data", type=Path, required=True, help="含完整原历史与新增日期的行情 CSV")
    return parser


def _papers(path, root, config):
    if path.is_file() and path.suffix.lower() in PAPER_TYPES:
        return [path]
    if not path.is_dir():
        raise ValueError("请指定论文目录或单个 PDF、TXT、MD、JSON 文件")
    excluded = {(root / part).resolve() for part in ("demo", "research")}
    if config:
        excluded.add(config.resolve())

    def permitted(p):
        return not p.name.startswith(".") and not p.is_symlink() and p.resolve() not in excluded

    def fail(exc):
        raise exc

    files = []
    for directory, subdirs, names in os.walk(path, onerror=fail):
        folder = Path(directory)
        subdirs[:] = [d for d in subdirs if permitted(folder / d)]
        for name in names:
            p = folder / name
            if p.suffix.lower() in PAPER_TYPES and permitted(p) and p.is_file():
                files.append(p)
    if not files:
        raise ValueError("目录中未找到可读取的 PDF、TXT、MD、JSON 论文")
    return sorted(files)


def _demo(root):
    lab = Lab(root, demo=True)
    state = lab.read()
    if state["id"]:
        return state
    with tempfile.TemporaryDirectory(prefix="factorlab-") as tmp:
        papers, data = generate(Path(tmp) / "initial", days=420)
        state = lab.run(sorted(papers.iterdir()), data)
        _, full = generate(Path(tmp) / "extended", days=500)
        lab.verify(state["id"], full)
    return lab.read(state["id"])


def _terminal(text):
    # Never send control sequences from an imported paper or model to a terminal.
    return "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")


def _summary(state):
    counts = Counter(row["status"] for row in state["rows"])
    label = "模拟数据" if state["demo"] else "研究数据"
    print(
        f"{label} · 批次 {state['id']} · 入库 {counts['accepted']} · "
        f"未通过 {counts['rejected']} · 待复核 {counts['pending']}"
    )
    proposal = state["proposal"]
    if proposal.get("ready"):
        parts = [
            f"{c['name']} {w:.2%}" for c, w in zip(proposal["components"], proposal["weights"])
        ]
        print("冻结组合  " + _terminal(" + ".join(parts)))
        if "forward" in proposal:
            print(f"已记录前向验证，有效 IC 天数 {proposal['forward']['mix']['days']}")
    else:
        print(proposal["reason"])


def _chat(lab, args):
    if args.ask is not None:
        print(_terminal(lab.chat(args.ask, use_llm=args.llm_chat)))
        return
    while True:
        try:
            question = input("提问（输入退出结束）> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            return
        if question.lower() in {"退出", "exit", "quit", "/quit"}:
            return
        if question:
            print(_terminal(lab.chat(question, use_llm=args.llm_chat)))


def _dispatch(args):
    root = args.root.expanduser()
    if args.action == "demo":
        _summary(_demo(root))
        if not args.serve:
            return
    if args.action in {"serve", "demo"}:
        from .web import serve

        serve(
            root,
            args.port,
            demo=args.action == "demo",
            use_llm=getattr(args, "llm", False),
            llm_chat=getattr(args, "llm_chat", False),
        )
        return

    lab = Lab(root, demo=getattr(args, "demo", False))
    if args.action in {"run", "verify"}:
        if not args.data.is_file() or args.data.suffix.lower() != ".csv":
            raise ValueError("--data 须指向存在的行情 CSV 文件")
    if args.action == "run":
        cfg = None
        if args.config:
            cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
            if not isinstance(cfg, dict):
                raise ValueError("配置 JSON 的顶层须为对象")
            validate_config(cfg)
        sources = _papers(args.papers, root, args.config)
        _summary(lab.run(sources, args.data, cfg, use_llm=args.llm))
    elif args.action == "chat":
        _chat(lab, args)
    elif args.action == "report":
        report = json.dumps(lab.read(args.batch), ensure_ascii=False, indent=2, allow_nan=False)
        if args.out is None:
            print(report)
        else:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            with args.out.open("x", encoding="utf-8") as output:
                output.write(report + "\n")
            print(_terminal(f"已导出 {args.out}"))
    elif args.action == "verify":
        result = lab.verify(args.batch, args.data)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if hasattr(args, "port") and not 1 <= args.port <= 65535:
        parser.error("端口应在 1 到 65535 之间")
    if (
        args.action in {"verify", "report"}
        and args.batch is not None
        and not 1 <= args.batch < 2**63
    ):
        parser.error("无效的批次编号")
    try:
        _dispatch(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, ArithmeticError, OSError, sqlite3.Error) as exc:
        parser.error(_terminal(str(exc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
