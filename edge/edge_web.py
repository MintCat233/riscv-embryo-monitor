"""Local WebUI with real PyTorch and SSH-connected K230 simulator backends."""
from __future__ import annotations

import argparse
import atexit
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import queue
import secrets
import sqlite3
import subprocess
import threading
import time
import uuid

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from edge_export import load_inputs
from embryo.data import sha256_file
from embryo.finetune import load_finetuned
from embryo.sampling import collate


class RemoteSimulator:
    def __init__(self, settings):
        self.settings = settings
        self.process = None
        self.lock = threading.Lock()
        self.messages = queue.Queue()
        self.log = deque(maxlen=30)

    def close(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None

    def _read(self, process, messages):
        for line in process.stdout:
            if line.startswith("EDGE_RESULT "):
                try:
                    messages.put(json.loads(line[len("EDGE_RESULT "):]))
                except ValueError:
                    self.log.append(line.strip()[:300])
            else:
                self.log.append(line.strip()[:300])
        messages.put({"error": "Windows SSH simulator disconnected"})

    def _next(self):
        try:
            return self.messages.get(timeout=float(self.settings.get("timeout_seconds", 120)))
        except queue.Empty:
            self.close()
            raise RuntimeError("Windows simulator timed out; check that Windows is awake and SSH is reachable")

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        s = self.settings or {}
        required = ("host", "identity", "known_hosts", "python", "worker", "root", "dotnet")
        if not all(s.get(key) for key in required):
            raise RuntimeError("Windows SSH simulator is not configured in web-config.json")
        def quote(value):
            return "'" + str(value).replace("'", "''") + "'"
        command = "& " + quote(s["python"]) + " -u " + quote(s["worker"]) + " serve --root " + quote(s["root"])
        command += " --dotnet " + quote(s["dotnet"])
        encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
        args = ["ssh", "-i", s["identity"], "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                "-o", "UserKnownHostsFile=" + s["known_hosts"], s["host"],
                "powershell -NoProfile -EncodedCommand " + encoded]
        self.messages = queue.Queue()
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                        errors="replace", bufsize=1)
        threading.Thread(target=self._read, args=(self.process, self.messages), daemon=True).start()
        result = self._next()
        if not result.get("ready"):
            self.close()
            raise RuntimeError(result.get("error", "Simulator did not start") + "; " + " | ".join(self.log)[-1000:])

    def infer(self, model, arrays, manifest, report):
        with self.lock:
            self.start()
            request_id = uuid.uuid4().hex
            payload = {"request_id": request_id, "model": model,
                       "variant": report["quant_type"],
                       "checkpoint_sha256": manifest["checkpoint_sha256"],
                       "kmodel_sha256": report["kmodel_sha256"],
                       "inputs": [base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
                                  for a in arrays]}
            try:
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
                result = self._next()
            except (BrokenPipeError, OSError) as exc:
                self.close()
                raise RuntimeError("Windows simulator disconnected; retry after reconnecting") from exc
            if result.get("error"):
                raise RuntimeError(result["error"])
            if result.get("request_id") != request_id:
                self.close()
                raise RuntimeError("Simulator response does not match this request")
            return result


class PredictRequest(BaseModel):
    sample_id: str
    model: str = "gru_dt"
    backend: str = "compare"


class NoteRequest(BaseModel):
    note: str = Field(max_length=2000)


class Workspace:
    def __init__(self, config):
        self.config = config
        self.data_root = Path(config["catalog"]).resolve().parent
        catalog = json.loads(Path(config["catalog"]).read_text(encoding="utf-8"))
        self.catalog = catalog
        external_catalog = config.get("inference_catalog_sha256")
        if external_catalog:
            if (sha256_file(config["catalog"]) != external_catalog
                    or catalog.get("purpose") != "official_test_demo_only"
                    or not catalog.get("not_for_calibration")):
                raise ValueError("Official test inference catalog identity or purpose mismatch")
        self.samples = {s["id"]: s for s in catalog["samples"]
                        if s["split"] == ("test" if external_catalog else "validation")}
        if not self.samples:
            raise ValueError("No development validation examples")
        self.root = Path(config["models"]).resolve()
        self.output = Path(config["history"]).resolve()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.remote_config = config.get("remote") or {}
        self.remote = RemoteSimulator(self.remote_config)
        self.loaded = {}
        self.jobs = {}
        self.job_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.token = secrets.token_urlsafe(32)
        self.manifests, self.reports = {}, {}
        for name in ("single", "gru_dt"):
            d = self.root / name
            m = json.loads((d / "manifest.json").read_text())
            if not external_catalog and m.get("catalog_sha256") and sha256_file(config["catalog"]) != m["catalog_sha256"]:
                raise ValueError("Development catalog differs from exported model")
            checkpoint = Path(config["checkpoints"][name])
            if sha256_file(checkpoint) != m["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {name}")
            self.manifests[name] = m
            report_path = d / "conversion_report.json"
            if report_path.exists():
                r = json.loads(report_path.read_text())
                if (r["checkpoint_sha256"] != m["checkpoint_sha256"]
                        or r["onnx_sha256"] != m["onnx_sha256"]
                        or not r["complete"]):
                    raise ValueError("Conversion report identity mismatch")
                if sha256_file(d / "model.kmodel") != r["kmodel_sha256"]:
                    raise ValueError("Local kmodel changed")
                self.reports[name] = r
        # Verify images, timestamps, and the exact selection used for conversion.
        for sample in self.samples.values():
            frames = sample["frames"]
            times = np.array([r["relative_time_s"] for r in frames])
            allowed = sample.get("available_models", ["single", "gru_dt"])
            if (not allowed or not set(allowed) <= {"single", "gru_dt"}
                    or len(frames) != (4 if "gru_dt" in allowed else 1)
                    or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
                raise ValueError("Invalid causal sequence")
            if times[0] < 0 or times[-1] != sample["relative_time_s"]:
                raise ValueError("Wrong current time")
            for row in frames:
                path = (self.data_root / row["path"]).resolve()
                if not path.is_relative_to(self.data_root) or sha256_file(path) != row["sha256"]:
                    raise ValueError("Crop identity mismatch")
        with self.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, created TEXT, payload TEXT, note TEXT DEFAULT '')")
        torch.set_num_threads(4)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.remote.close()

    def db(self):
        return sqlite3.connect(self.output, timeout=10)

    def reference(self, name, args, sample):
        if name not in self.loaded:
            if sha256_file(self.config["checkpoints"][name]) != self.manifests[name]["checkpoint_sha256"]:
                raise ValueError("Reference checkpoint changed since startup")
            self.loaded[name] = load_finetuned(self.config["checkpoints"][name], "cpu")[:2]
        backbone, head = self.loaded[name]
        with torch.inference_mode():
            features = backbone(args[0]).numpy()
            frames = sample["frames"][-1:] if name == "single" else sample["frames"]
            batch = collate(features, [{"indices": list(range(len(frames))),
                                       "selected_times_s": [f["relative_time_s"] for f in frames],
                                       "time_s": sample["relative_time_s"]}], "cpu", 4)
            return head(*batch[:4])[0].tolist()

    def run(self, job_id, request):
        with self.job_lock:
            self.jobs[job_id] = {"state": "running", "id": job_id}
        try:
            sample = self.samples[request.sample_id]
            name = request.model
            started = time.perf_counter()
            args = load_inputs(sample, self.data_root, name)
            values = []
            for backend in (["pytorch", "simulator"] if request.backend == "compare" else [request.backend]):
                start = time.perf_counter()
                details = {}
                if backend == "pytorch":
                    logits = self.reference(name, args, sample)
                    details["execution"] = "Mac CPU · PyTorch"
                else:
                    details = self.remote.infer(name, [v.numpy() for v in args],
                                                self.manifests[name], self.reports[name])
                    logits = details.pop("logits")
                    details["execution"] = "Windows · nncase K230 PC Simulator"
                    details["execution_scope"] = self.reports[name].get("execution_scope")
                    details["quant_type"] = self.reports[name].get("quant_type")
                a = np.array(logits, dtype=np.float64)
                if a.shape != (2,) or not np.isfinite(a).all():
                    raise ValueError("Nonfinite or malformed result")
                scores = np.exp(a-a.max())
                scores /= scores.sum()
                values.append({"backend": backend, "logits": logits,
                               "scores": {"NORMAL": float(scores[0]), "NODAL": float(scores[1])},
                               "predicted_class": "NODAL" if scores[1] >= scores[0] else "NORMAL",
                               "elapsed_seconds": time.perf_counter()-start, **details})
            result = {"id": job_id, "created": datetime.now(timezone.utc).isoformat(),
                      "sample_id": sample["id"], "track_id": sample["track_id"],
                      "relative_time_s": sample["relative_time_s"], "model": name,
                      "checkpoint_sha256": self.manifests[name]["checkpoint_sha256"],
                      "selected_frames": sample["frames"][-1:] if name == "single" else sample["frames"],
                      "label": sample["label"], "split": sample["split"],
                      "annotation_source": self.catalog.get("annotation_source", "matvey_relabel_json"),
                      "label_definition": self.catalog.get("label_definition", "official manual/time-rule-derived relabel"),
                      "catalog_sha256": sha256_file(self.config["catalog"]),
                      "time_definition": "elapsed since original well acquisition, not hpf",
                      "time_normalization": self.manifests[name].get("time_definition"),
                      "sequence_metadata": self.manifests[name].get("metadata") if name == "gru_dt" else None,
                      "preprocess": self.manifests[name].get("preprocess"),
                      "input_window_s": [sample["frames"][-1 if name == "single" else 0]["relative_time_s"],
                                         sample["relative_time_s"]],
                      "score_interpretation": "NORMAL/NODAL class scores, not hatch probability",
                      "elapsed_seconds": time.perf_counter()-started, "results": values}
            if len(values) == 2:
                result["absolute_nodal_score_difference"] = abs(values[0]["scores"]["NODAL"]-values[1]["scores"]["NODAL"])
            with self.db() as db:
                db.execute("INSERT INTO predictions(id,created,payload) VALUES (?,?,?)",
                           (job_id, result["created"], json.dumps(result, ensure_ascii=False)))
            status = {"state": "complete", "id": job_id, "result": result}
        except Exception as exc:
            status = {"state": "failed", "id": job_id, "error": str(exc)}
        with self.job_lock:
            self.jobs[job_id] = status

    def history(self):
        with self.db() as db:
            rows = db.execute("SELECT payload,note FROM predictions ORDER BY created DESC").fetchall()
        return [dict(json.loads(payload), note=note) for payload, note in rows]


def create_app(config):
    workspace = Workspace(config)
    @asynccontextmanager
    async def lifespan(app):
        yield
        workspace.close()
    app = FastAPI(lifespan=lifespan)
    app.state.workspace = workspace
    web_out = (Path(__file__).parent / "web" / "out").resolve()
    app.mount("/_next", StaticFiles(directory=web_out / "_next", check_dir=False), name="next-static")

    def authorize(request):
        if not secrets.compare_digest(request.headers.get("x-session-token", ""), workspace.token):
            raise HTTPException(403, "Refresh the page to establish a local session")

    @app.get("/")
    def index():
        entry = web_out / "index.html"
        if not entry.is_file():
            raise HTTPException(503, "Next.js frontend build missing. Run 'npm --prefix edge/web run build' first.")
        return FileResponse(entry)

    @app.get("/api/config")
    def info():
        return {"token": workspace.token,
                "samples": list(workspace.samples.values()),
                "dataset": {k:workspace.catalog.get(k) for k in
                            ("source", "source_doi", "annotation_source", "label_definition", "purpose")},
                "reports": workspace.reports,
                "remote_host": workspace.remote_config.get("host", ""),
                "quantized_reports": config.get("quantized_reports", {}),
                "models": list(workspace.manifests)}

    @app.get("/api/image/{sample_id}/{index}")
    def image(sample_id: str, index: int):
        sample = workspace.samples.get(sample_id)
        if sample is None or not 0 <= index < len(sample["frames"]):
            raise HTTPException(404, "Image not found")
        return FileResponse(workspace.data_root / sample["frames"][index]["path"])

    @app.post("/api/predict", status_code=202)
    def predict(data: PredictRequest, request: Request):
        authorize(request)
        if data.sample_id not in workspace.samples or data.model not in workspace.manifests:
            raise HTTPException(400, "Unknown sample or model")
        if data.model not in workspace.samples[data.sample_id].get("available_models", ["single", "gru_dt"]):
            raise HTTPException(400, "The selected frame has insufficient history for this model")
        if data.backend not in ("pytorch", "simulator", "compare"):
            raise HTTPException(400, "Unknown backend")
        if data.backend != "pytorch" and data.model not in workspace.reports:
            raise HTTPException(409, "This model has no verified simulator artifact")
        with workspace.job_lock:
            if sum(j["state"] in ("queued", "running") for j in workspace.jobs.values()) >= 4:
                raise HTTPException(429, "The inference queue is full")
            job_id = uuid.uuid4().hex
            workspace.jobs[job_id] = {"id": job_id, "state": "queued"}
        workspace.executor.submit(workspace.run, job_id, data)
        return {"id": job_id, "state": "queued"}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        with workspace.job_lock:
            result = workspace.jobs.get(job_id)
        if result is None:
            raise HTTPException(404, "Unknown job")
        return result

    @app.get("/api/history")
    def history():
        return workspace.history()

    @app.put("/api/history/{prediction_id}/note")
    def note(prediction_id: str, data: NoteRequest, request: Request):
        authorize(request)
        with workspace.db() as db:
            cursor = db.execute("UPDATE predictions SET note=? WHERE id=?", (data.note, prediction_id))
            if cursor.rowcount != 1:
                raise HTTPException(404, "Prediction not found")
        return {"saved": True}

    @app.get("/api/export.json")
    def export_json():
        return Response(json.dumps(workspace.history(), ensure_ascii=False, indent=2),
                        media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="embryo-results.json"'})

    @app.get("/api/export.csv")
    def export_csv():
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["id", "created", "track_id", "relative_time_s", "model",
                         "backend", "prediction", "normal_score", "nodal_score", "seconds", "note",
                         "execution", "checkpoint_sha256", "kmodel_sha256", "quant_type",
                         "time_definition", "time_normalization", "input_window_s", "selected_frames",
                         "reference_label", "annotation_source", "inference_catalog_sha256"])
        for row in workspace.history():
            # Avoid spreadsheet formulas when a human-written note is exported.
            note = row["note"]
            if note.lstrip().startswith(("=", "+", "-", "@")):
                note = "'" + note
            for r in row["results"]:
                writer.writerow([row["id"], row["created"], row["track_id"], row["relative_time_s"],
                                 row["model"], r["backend"], r["predicted_class"], r["scores"]["NORMAL"],
                                 r["scores"]["NODAL"], r["elapsed_seconds"], note,
                                 r["execution"], row["checkpoint_sha256"], r.get("kmodel_sha256", ""),
                                 r.get("quant_type", ""), row["time_definition"],
                                 row.get("time_normalization", ""),
                                 json.dumps(row.get("input_window_s"), ensure_ascii=False),
                                 json.dumps(row["selected_frames"], ensure_ascii=False),
                                 {0: "NORMAL", 1: "NODAL"}.get(row.get("label"), ""),
                                 row.get("annotation_source", ""), row.get("catalog_sha256", "")])
        return Response("\ufeff"+stream.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="embryo-results.csv"'})

    @app.get("/{asset_path:path}")
    def frontend_asset(asset_path: str):
        if asset_path == "api" or asset_path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = (web_out / asset_path).resolve()
        if candidate.is_relative_to(web_out) and candidate.is_file():
            return FileResponse(candidate)
        raise HTTPException(404, "Not found")

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default=8766, type=int)
    args = p.parse_args()
    app = create_app(json.loads(Path(args.config).read_text()))
    atexit.register(app.state.workspace.close)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
