"""Local, append-only experiment history. One workspace per data universe."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .backtest import evaluate, extra, validate_config
from .combine import forward, propose
from .formula import compute, load_panel, validate
from .papers import extract, normalize_claim

PAPER_TYPES = {".txt", ".md", ".json", ".pdf"}


def encode(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(v):
    return hashlib.sha256(encode(v).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def reproduce(claim, scores, close, cfg):
    target = claim.get("target")
    if not target:
        return dict(status="unavailable", reason="没有可比的原文单因子目标")
    if not target["protocol_matched"]:
        return dict(status="unavailable", reason="尚未确认与原文样本、交易和指标口径一致")
    m = extra(scores, close, cfg, start=target["start"], end=target["end"])
    actual = m[target["metric"]]
    if m["problems"] or actual is None:
        return dict(status="unavailable", reason="，".join(m["problems"]) or "指标不可估")
    diff = actual - target["value"]
    return dict(
        status="matched" if abs(diff) <= target["tolerance"] else "different",
        metric=target["metric"],
        expected=target["value"],
        actual=actual,
        difference=diff,
        tolerance=target["tolerance"],
    )


def assess(item, panel, cfg):
    c = item["claim"]
    row = dict(
        item,
        status="pending",
        reasons=list(c["review"]),
        curve=[],
        reproduction=dict(status="unavailable", reason="尚未完成公式核验"),
    )
    if not panel:
        row["reasons"].append("请导入历史行情 CSV")
    if row["reasons"]:
        return row
    try:
        row["fields"] = validate(c["formula"], list(panel))
        scores = compute(c["formula"], panel) * c["direction"]
        report = evaluate(scores, panel["close"], cfg)
        row.update(report)
        row["internal"] = report["status"]
        ref = reproduce(c, scores, panel["close"], cfg)
        row["reproduction"] = ref
        if ref["status"] == "different":
            row.update(status="pending", reasons=["指定指标与原文差异超出容差，请核对样本和公式"] + report["reasons"])
        elif c.get("target") and ref["status"] == "unavailable":
            row.update(status="pending", reasons=[ref["reason"]] + report["reasons"])
    except (ValueError, TypeError, ArithmeticError, KeyError) as e:
        row.update(status="pending", reasons=[str(e)])
    return row


class Lab:
    def __init__(self, root, demo=False):
        self.root = Path(root) / ("demo" if demo else "research")
        self.demo = demo
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "ledger.sqlite3"
        self.assets = self.root / "snapshots"
        self.assets.mkdir(exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches(
                    id INTEGER PRIMARY KEY, created TEXT, data TEXT, payload TEXT);
                CREATE TABLE IF NOT EXISTS attempts(
                    data TEXT, key TEXT, PRIMARY KEY(data,key));
                CREATE TABLE IF NOT EXISTS checks(
                    batch INTEGER PRIMARY KEY, payload TEXT);
                CREATE TABLE IF NOT EXISTS messages(
                    id INTEGER PRIMARY KEY, role TEXT, body TEXT);
            """
            )

    def connect(self):
        return sqlite3.connect(self.db, timeout=20)

    def store(self, source):
        source = Path(source)
        suffix = source.suffix.lower()
        if suffix not in PAPER_TYPES | {".csv"}:
            raise ValueError("仅支持 PDF、MD、TXT、JSON 论文和 CSV 行情")
        with tempfile.NamedTemporaryFile(dir=self.assets, delete=False) as temp:
            with source.open("rb") as f:
                shutil.copyfileobj(f, temp)
        staged = Path(temp.name)
        key = file_hash(staged)
        path = self.assets / (key + suffix)
        staged.replace(path)
        return key, path

    def history(self):
        with closing(self.connect()) as db:
            return [
                dict(id=i, created=t, data=d)
                for i, t, d in db.execute("SELECT id, created, data FROM batches ORDER BY id DESC")
            ]

    def read(self, batch=None):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT id,payload FROM batches WHERE id=COALESCE(?,(SELECT MAX(id) FROM batches))",
                (batch,),
            ).fetchone()
            if not row:
                if batch is not None:
                    raise ValueError("找不到实验批次")
                return dict(
                    id=0,
                    demo=self.demo,
                    rows=[],
                    market=None,
                    proposal={},
                    config=validate_config(),
                )
            info = json.loads(row[1])
            info["id"] = row[0]
            saved = db.execute("SELECT payload FROM checks WHERE batch=?", (row[0],)).fetchone()
            if saved:
                info["proposal"]["forward"] = json.loads(saved[0])
            return info

    def market(self, key):
        if not key:
            return {}
        path = self.assets / (key + ".csv")
        if file_hash(path) != key:
            raise ValueError("行情快照已被修改")
        return load_panel(path)

    def run(self, papers=(), data=None, cfg=None, *, use_llm=False, edit=None):
        prev = self.read()
        market = prev["market"]
        if data:
            key, _ = self.store(data)
            market = dict(hash=key, name=Path(data).name)
        key = market["hash"] if market else ""
        panel = self.market(key)
        if panel:
            close = panel["close"]
            market.update(
                days=len(close),
                assets=len(close.columns),
                fields=list(panel),
                start=str(close.index[0].date()),
                end=str(close.index[-1].date()),
            )
        params = validate_config(cfg if cfg is not None else prev.get("requested"))
        # Each distinct source version is retained. Re-import is idempotent.
        items = {
            r["id"]: {k: r[k] for k in ("id", "paper", "claim", "revision")} for r in prev["rows"]
        }
        known = {r["paper"]["hash"] for r in items.values()}
        retry = {
            r["paper"]["hash"]
            for r in items.values()
            if use_llm
            and r["paper"].get("unparsed")
            and r["revision"] == 0
            and r["claim"]["name"] == "待提取"
            and not r["claim"]["formula"]
            and not r["claim"]["source"]
        }
        for path in papers:
            path = Path(path)
            sha, frozen = self.store(path)
            if sha in known and sha not in retry:
                continue
            retry.discard(sha)
            doc = extract(frozen, list(panel), use_llm)
            title = doc["title"] if doc["title"] != sha else path.stem
            paper = dict(
                hash=sha,
                name=path.name,
                title=title,
                warnings=doc["warnings"],
                unparsed=not doc["claims"],
            )
            claims = doc["claims"] or [
                dict(
                    name="待提取",
                    formula="",
                    direction=1,
                    evidence="",
                    source="",
                    target=None,
                    review=doc["warnings"] or ["请补充定义"],
                )
            ]
            for i, c in enumerate(claims):
                uid = f"{sha[:12]}-{i+1}"
                items[uid] = dict(id=uid, paper=paper, claim=c, revision=0)
            known.add(sha)
        if edit:
            if edit.get("batch") != prev["id"] or edit.get("id") not in items:
                raise ValueError("记录已有更新，请刷新")
            it = items[edit["id"]]
            if edit.get("confirmed") is not True:
                raise ValueError("请先核对原文和交易规则")
            claim = edit["claim"]
            if not isinstance(claim, dict):
                raise ValueError("因子定义应为对象")
            c = normalize_claim(claim)
            if c["review"]:
                raise ValueError("，".join(c["review"]))
            if panel:
                validate(c["formula"], list(panel))
            it.update(claim=c, revision=it["revision"] + 1)
        base = {k: v for k, v in params.items() if k != "trials"}
        attempts = {
            digest([r["claim"]["formula"], r["claim"]["direction"], base])
            for r in items.values()
            if panel and not r["claim"]["review"]
        }
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COALESCE(MAX(id),0) FROM batches").fetchone()[0] != prev["id"]:
                raise ValueError("实验已更新，请重试")
            db.executemany(
                "INSERT OR IGNORE INTO attempts VALUES (?,?)", [(key, a) for a in attempts]
            )
            # Count all different specifications tried in this research space,
            # including ones evaluated before a data refresh or a re-export.
            n = db.execute("SELECT count(DISTINCT key) FROM attempts").fetchone()[0]
            used = dict(params, trials=max(n, params["trials"]))
            rows = [assess(it, panel, used) for it in items.values()]
            proposal = propose(rows, panel, used)
            state = dict(
                created=now(),
                demo=self.demo,
                version=__version__,
                parent=prev["id"],
                market=market,
                requested=params,
                config=used,
                rows=rows,
                proposal=proposal,
            )
            cur = db.execute(
                "INSERT INTO batches(created,data,payload) VALUES (?,?,?)",
                (state["created"], key, encode(state)),
            )
            state["id"] = cur.lastrowid
        return state

    def verify(self, batch, data):
        state = self.read(batch)
        if not state["proposal"].get("ready"):
            raise ValueError("没有可验证的组合")
        if "forward" in state["proposal"]:
            raise ValueError("本批次组合已有前向验证记录")
        h, _ = self.store(data)
        report = forward(
            state["proposal"], self.market(state["market"]["hash"]), self.market(h), state["config"]
        )
        report.update(hash=h, created=now())
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO checks VALUES (?,?)", (state["id"], encode(report)))
        return report

    def messages(self):
        with closing(self.connect()) as db:
            res = db.execute("SELECT role,body FROM messages ORDER BY id DESC LIMIT 40").fetchall()
        return [dict(role=r, body=b) for r, b in reversed(res)]

    def chat(self, question, selected=None, *, use_llm=False):
        from .dialog import answer

        if not isinstance(question, str) or not 0 < len(question.strip()) <= 1500:
            raise ValueError("请输入 1–1500 字的问题")
        result = answer(self.read(), question, selected, use_llm=use_llm, history=self.messages())
        with closing(self.connect()) as db, db:
            db.executemany(
                "INSERT INTO messages(role,body) VALUES (?,?)",
                [("user", question), ("assistant", result)],
            )
        return result
