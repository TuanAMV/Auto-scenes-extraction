"""Local model inventory and resumable downloads. Run with 启动模型检查.bat."""
import argparse
import json
import os
import threading
import webbrowser
from urllib.request import urlopen
from uuid import uuid4

from flask import Flask, jsonify, render_template, request
from werkzeug.serving import make_server

from A_coreUtils.manga_studio.model_download import install
from A_coreUtils.manga_studio.model_registry import MANIFEST, MODELS, inventory
from A_coreUtils.path_resolver import STATIC_DIR, TEMPLATES_DIR


class TaskStopped(Exception):
    pass


class ModelTasks:
    def __init__(self, model_root):
        self.root = model_root
        self.lock = threading.Lock()
        self.state = {}
        self.stop_event = threading.Event()

    def snapshot(self):
        with self.lock:
            return self.state.copy()

    def start(self, action, keys):
        with self.lock:
            if self.state.get("status") == "running":
                raise RuntimeError("请等待当前任务完成，或先停止任务。")
            self.stop_event.clear()
            self.state = dict(id=uuid4().hex, status="running", action=action,
                              percent=0, message="正在准备", results=[])
            worker = threading.Thread(target=self._run, args=(keys, action), daemon=True)
            worker.start()
            return self.state.copy()

    def stop(self, task_id):
        with self.lock:
            if self.state.get("id") != task_id or self.state.get("status") != "running":
                raise RuntimeError("任务已结束。")
            self.stop_event.set()
            self.state["message"] = "正在停止，已下载的部分将保留。"

    def _run(self, keys, action):
        results = []
        try:
            for index, key in enumerate(keys):
                model = MANIFEST[key]
                size = model.get("archive", {}).get(
                    "size", sum(f["size"] for f in model["files"])
                )

                def progress(count, name):
                    if self.stop_event.is_set():
                        raise TaskStopped()
                    percent = 100 * (index + min(count / size, 0.99)) / len(keys)
                    with self.lock:
                        self.state.update(percent=percent, message=f"{model['label']} · {name}")

                progress(0, "正在校验文件")
                if action == "install":
                    install(key, self.root, progress)
                result = inventory(key, self.root, deep=True)
                if self.stop_event.is_set():
                    raise TaskStopped()
                results.append(result)
            passed = sum(row["ready"] for row in results)
            status, msg = "complete", f"完整校验结束，{passed} / {len(keys)} 组通过。"
        except TaskStopped:
            status, msg = "stopped", "任务已停止。再次下载会从已保存的位置继续。"
        except Exception as exc:
            status, msg = "error", str(exc)
        with self.lock:
            self.state.update(status=status, message=msg, results=results)
            if status == "complete":
                self.state["percent"] = 100


def create_app(model_root=MODELS):
    app = Flask(__name__, template_folder=str(TEMPLATES_DIR),
                static_folder=str(STATIC_DIR / "model_check"), static_url_path="/assets")
    tasks = ModelTasks(model_root)

    @app.get("/")
    def page():
        return render_template("model_check.html")

    @app.get("/api/instance")
    def instance():
        return jsonify(model_root=str(model_root.resolve()))

    @app.get("/api/models")
    def status():
        return jsonify(models=[inventory(key, model_root) for key in MANIFEST])

    @app.get("/api/task")
    def task_status():
        return jsonify(task=tasks.snapshot())

    @app.post("/api/task")
    def start():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or data.get("action") not in ("verify", "install"):
            return jsonify(error="请选择完整校验或下载修复。"), 400
        keys = data.get("keys")
        if not isinstance(keys, list) or not keys or any(not isinstance(k, str) or k not in MANIFEST for k in keys):
            return jsonify(error="请勾选清单中的模型。"), 400
        try:
            return jsonify(task=tasks.start(data["action"], list(dict.fromkeys(keys)))), 202
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 409

    @app.post("/api/task/<task_id>/stop")
    def stop(task_id):
        try:
            tasks.stop(task_id)
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 409
        return jsonify(task=tasks.snapshot())

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.environ.get("MODEL_CHECK_PORT", "7866")))
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    if args.open_browser:
        try:
            with urlopen(url + "api/instance", timeout=0.6) as response:
                existing_root = json.load(response).get("model_root")
        except (OSError, ValueError):
            existing_root = None
        if existing_root == str(MODELS.resolve()):
            webbrowser.open(url)
            raise SystemExit(0)
    server = make_server("127.0.0.1", args.port, create_app(), threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"模型检查与下载  {url}", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    server.serve_forever()

