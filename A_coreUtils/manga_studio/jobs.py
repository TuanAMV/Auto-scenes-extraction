"""单任务队列、SSE 日志和停止控制。"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .config import JOB_ROOT
from .storage import atomic_write_json, read_json


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._job: dict | None = None
        self._process = None
        self._stop_event = None

    def _new_id(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]

    def current(self) -> dict | None:
        with self._lock:
            process = self._process
            job = dict(self._job) if self._job else None
            if process is None:
                return None
            if process.is_alive():
                status = read_json(Path(job["status_path"]), {}) if job else {}
                if status.get("status") in {"complete", "error", "stopped"}:
                    process.join(timeout=0.5)
                    if not process.is_alive():
                        self._process = None
                        self._job = None
                        return None
                return job
            process.join(timeout=0.1)
            self._process = None
            self._job = None
            return None

    def start(self, job_type: str, config: dict) -> dict:
        with self._lock:
            if self._process is not None and self._process.is_alive():
                previous = read_json(Path(self._job["status_path"]), {})
                if previous.get("status") in {"complete", "stopped", "error"}:
                    # GPU workers write their result before CUDA / DLL teardown completes.
                    self._process.join(timeout=8)
                if self._process.is_alive():
                    raise RuntimeError("上一任务仍在运行或释放资源，请稍后再试")
            job_id = self._new_id()
            job_dir = JOB_ROOT / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            log_path = job_dir / "job.log"
            status_path = job_dir / "status.json"
            config_path = job_dir / "config.json"
            atomic_write_json(config_path, config)
            started = time.strftime("%Y-%m-%d %H:%M:%S")
            atomic_write_json(
                status_path,
                {
                    "job_id": job_id,
                    "job_type": job_type,
                    "status": "running",
                    "percent": 0,
                    "message": "任务已启动",
                    "started_at": started,
                    "finished_at": None,
                    "result": None,
                },
            )
            ctx = mp.get_context("spawn")
            stop_event = ctx.Event()
            from .workers import worker_entry

            process = ctx.Process(
                target=worker_entry,
                args=(job_id, job_type, config, str(log_path), str(status_path), stop_event),
                daemon=False,
            )
            process.start()
            self._process = process
            self._stop_event = stop_event
            self._job = {
                "job_id": job_id,
                "job_type": job_type,
                "pid": process.pid,
                "log_path": str(log_path),
                "status_path": str(status_path),
                "config": config,
                "started_at": started,
            }
            threading.Thread(target=self._pump_console, args=(job_id, process), daemon=True).start()
            return dict(self._job)

    def _pump_console(self, job_id: str, process) -> None:
        console_path = JOB_ROOT / job_id / "console.log"
        status_path = JOB_ROOT / job_id / "status.json"
        offset = 0
        idle = 0
        while True:
            if console_path.exists():
                try:
                    with console_path.open("r", encoding="utf-8", errors="replace") as handle:
                        handle.seek(offset)
                        chunk = handle.read()
                        offset = handle.tell()
                    if chunk:
                        print(chunk, end="" if chunk.endswith("\n") else "\n", flush=True)
                        idle = 0
                    else:
                        idle += 1
                except OSError:
                    idle += 1
            status = read_json(status_path, {}) or {}
            terminal = status.get("status") in {"complete", "error", "stopped"}
            if terminal and (not console_path.exists() or offset >= console_path.stat().st_size):
                break
            if not process.is_alive() and idle > 5:
                break
            time.sleep(0.2)

    def status(self, job_id: str) -> dict:
        status_path = JOB_ROOT / job_id / "status.json"
        status = read_json(status_path, None)
        if status is None:
            raise FileNotFoundError(f"任务不存在: {job_id}")
        with self._lock:
            process = self._process
            job = dict(self._job) if self._job else None
        if (
            status.get("status") == "running"
            and job
            and job.get("job_id") == job_id
            and process is not None
            and not process.is_alive()
        ):
            status["status"] = "error"
            status["message"] = status.get("message") or "任务进程已退出"
            status["finished_at"] = status.get("finished_at") or time.strftime("%Y-%m-%d %H:%M:%S")
            atomic_write_json(status_path, status)
        return status

    def stop(self, job_id: str) -> dict:
        with self._lock:
            if not self._job or self._job.get("job_id") != job_id or self._stop_event is None:
                raise FileNotFoundError(f"任务不存在或已结束: {job_id}")
            process = self._process
            status_path = Path(self._job["status_path"])
            self._stop_event.set()
            if process is not None and process.is_alive():
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/pid", str(process.pid), "/t", "/f"],
                        capture_output=True,
                        check=False,
                    )
                else:
                    process.terminate()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1)
            status = read_json(status_path, {}) or {
                "job_id": job_id,
                "job_type": self._job.get("job_type", ""),
                "started_at": self._job.get("started_at", ""),
            }
            status.update(
                {
                    "status": "stopped",
                    "message": "已停止",
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            atomic_write_json(status_path, status)
            self._process = None
            self._job = None
            self._stop_event = None
            return {"success": True, "message": "任务已立即停止"}

    def stream(self, job_id: str):
        log_path = JOB_ROOT / job_id / "job.log"
        status_path = JOB_ROOT / job_id / "status.json"
        if not status_path.exists():
            raise FileNotFoundError(f"任务不存在: {job_id}")
        offset = 0
        last_status = None
        while True:
            if log_path.exists():
                with log_path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(offset)
                    chunk = handle.read()
                    offset = handle.tell()
                for line in chunk.splitlines():
                    if line.strip():
                        yield f"data: {line}\n\n"
            status = self.status(job_id) if status_path.exists() else {}
            snapshot = json.dumps(status, ensure_ascii=False, sort_keys=True)
            if snapshot != last_status:
                yield "data: " + json.dumps({"type": "status", "status": status}, ensure_ascii=False) + "\n\n"
                last_status = snapshot
            if status.get("status") in {"complete", "error", "stopped"}:
                break
            yield ": keep-alive\n\n"
            time.sleep(0.5)


_manager = JobManager()


def get_job_manager() -> JobManager:
    return _manager
