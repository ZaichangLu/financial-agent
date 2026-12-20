"""Single-user workbench. Bind only to loopback, never serve user files."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from threading import Lock

from flask import Flask, abort, jsonify, request
from werkzeug.exceptions import HTTPException
from werkzeug.serving import make_server

from .agent import Lab, PAPER_TYPES, encode


def create_app(root, demo=False, use_llm=False, llm_chat=False):
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=256 * 1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"]
    )
    lab = Lab(root, demo=demo)
    writer = Lock()

    @app.before_request
    def local_only():
        if request.host.split(":", 1)[0] not in {"127.0.0.1", "localhost"}:
            abort(403)
        if request.method == "POST":
            if request.headers.get("X-FactorLab") != "1":
                abort(403)
            if request.origin and request.origin != request.host_url.rstrip("/"):
                abort(403)

    @app.after_request
    def harden(response):
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
            }
        )
        return response

    @app.errorhandler(ValueError)
    def invalid(e):
        return jsonify(error=str(e)), 400

    @app.errorhandler(HTTPException)
    def http_error(e):
        return jsonify(error="请求过大，请改用命令行导入" if e.code == 413 else e.description), e.code

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/state")
    def state():
        return jsonify(
            state=lab.read(request.args.get("batch", type=int)),
            history=lab.history(),
            messages=lab.messages(),
            llm=use_llm,
            llm_chat=llm_chat,
        )

    @app.get("/api/export/<int:batch>")
    def export(batch):
        data = lab.read(batch)
        if request.args.get("library") == "1":
            data = {
                "demo": demo,
                "batch": batch,
                "market": data["market"],
                "config": data["config"],
                "factors": [r for r in data["rows"] if r["status"] == "accepted"],
            }
        name = f"factorlab-{'demo' if demo else 'research'}-{batch}.json"
        return app.response_class(
            encode(data),
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    def save(upload, directory, allowed, index):
        name = Path(upload.filename or "").name
        if len(name.encode("utf-8")) > 240 or Path(name).suffix.lower() not in allowed:
            raise ValueError("无效的文件名或格式")
        folder = Path(directory) / str(index)
        folder.mkdir()
        path = folder / name
        upload.save(path)
        return path

    @app.post("/api/run")
    def run():
        with writer, tempfile.TemporaryDirectory() as tmp:
            files = request.files.getlist("papers")
            if demo and (files or request.files.get("data")):
                raise ValueError("演示空间禁止导入真实资料，请从 serve 打开研究空间")
            paths = [save(f, tmp, PAPER_TYPES, i) for i, f in enumerate(files) if f.filename]
            data = request.files.get("data")
            csv = save(data, tmp, {".csv"}, "market") if data else None
            params = json.loads(request.form["config"]) if request.form.get("config") else None
            if params is not None and not isinstance(params, dict):
                raise ValueError("参数必须是 JSON 对象")
            use = use_llm and request.form.get("model") == "1"
            res = lab.run(paths, csv, params, use_llm=use)
            return jsonify(id=res["id"])

    @app.post("/api/edit")
    def edit():
        body = request.get_json()
        if not isinstance(body, dict) or not isinstance(body.get("claim"), dict):
            raise ValueError("缺少因子定义")
        with writer:
            return jsonify(id=lab.run(edit=body)["id"])

    @app.post("/api/verify/<int:batch>")
    def verify(batch):
        with writer, tempfile.TemporaryDirectory() as tmp:
            if demo:
                from .demo import generate

                _, data = generate(Path(tmp), days=500)
            else:
                if not request.files.get("data"):
                    raise ValueError("请上传追加新日期后的完整行情 CSV")
                data = save(request.files["data"], tmp, {".csv"}, 0)
            return jsonify(lab.verify(batch, data))

    @app.post("/api/chat")
    def chat():
        body = request.get_json()
        if not isinstance(body, dict):
            raise ValueError("缺少问题")
        return jsonify(reply=lab.chat(body.get("question"), body.get("selected"), use_llm=llm_chat))

    return app


def serve(root, port=8765, demo=False, use_llm=False, llm_chat=False):
    app = create_app(root, demo, use_llm, llm_chat)
    with make_server("127.0.0.1", port, app, threaded=True) as server:
        print(
            f"FactorLab · {'模拟研究' if demo else '本地研究'}  http://127.0.0.1:{server.server_port}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
