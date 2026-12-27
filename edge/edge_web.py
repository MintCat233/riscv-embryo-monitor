"""Local WebUI with dynamic model registry, live CanMV K230 board sync/logs, PyTorch/ONNX, and simulator."""
from __future__ import annotations

import argparse
import atexit
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import ipaddress
import json
from pathlib import Path
import queue
import re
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

from dual_track import DualTrackEngine, describe_screening, has_thermal_clock, scope_diagnosis
from edge_export import load_inputs
from edge_worker import audit_modules
from embryo.data import sha256_file
from embryo.finetune import load_finetuned
from embryo.sampling import collate

VALID_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DEFAULT_TITLES = {
    "gru_dt": "多帧 · MobileNetV2 + Δt-GRU",
    "single": "单帧 · MobileNetV2 + 时间",
}


class RemoteSimulator:
    def __init__(self, settings):
        self.settings = settings or {}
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
            return self.messages.get(timeout=float((self.settings or {}).get("timeout_seconds", 120)))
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

    def infer(self, model, arrays, manifest, report, remote_dir=None):
        with self.lock:
            self.start()
            request_id = uuid.uuid4().hex
            payload = {"request_id": request_id, "model": model,
                       "variant": report["quant_type"],
                       "checkpoint_sha256": manifest.get("checkpoint_sha256", ""),
                       "kmodel_sha256": report["kmodel_sha256"],
                       "inputs": [base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
                                  for a in arrays]}
            if remote_dir:
                payload["remote_dir"] = remote_dir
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


class DualTrackAnalyzeRequest(BaseModel):
    sample_id: str
    temp_c: float | None = Field(default=None, ge=18., le=36.)
    backend: str = "pytorch"


class BoardModelItem(BaseModel):
    id: str
    title: str | None = None
    input_contract: str
    kmodel_bytes: int | None = None
    kmodel_sha256: str | None = None
    quant_type: str | None = "float32"
    notes: str | None = ""


class BoardRegisterRequest(BaseModel):
    board_name: str = "k230_canmv_v3p0"
    firmware: str = ""
    nncase: str = ""
    transport: str = "wifi"
    ip: str = ""
    gc_free_bytes: int | None = None
    models: list[BoardModelItem] = Field(default_factory=list)


class BoardLogRequest(BaseModel):
    line: str = Field(max_length=1000)
    level: str = "info"
    request_id: str | None = None


class BoardResultRequest(BaseModel):
    request_id: str
    model_id: str | None = None
    logits: list[float] | None = None
    load_ms: float | None = None
    preprocess_ms: float | None = None
    infer_ms: float | None = None
    gc_free_bytes: int | None = None
    quant_type: str | None = None
    kmodel_sha256: str | None = None
    kmodel_bytes: int | None = None
    multimodal: dict[str, object] | None = None
    error: str | None = None


def _resolve_artifact(base_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def _catalog_sha256_matches(path: str | Path, expected: str) -> bool:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True
    normalized = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest() == expected


class Workspace:
    def __init__(self, config):
        self.config = config
        self.data_root = Path(config["catalog"]).resolve().parent
        catalog = json.loads(Path(config["catalog"]).read_text(encoding="utf-8"))
        self.catalog = catalog
        self.external_catalog = config.get("inference_catalog_sha256")
        if self.external_catalog:
            if (not _catalog_sha256_matches(config["catalog"], self.external_catalog)
                    or catalog.get("purpose") != "official_test_demo_only"
                    or not catalog.get("not_for_calibration")):
                raise ValueError("Official test inference catalog identity or purpose mismatch")
        self.samples = {}
        for s in catalog["samples"]:
            if s["split"] == ("test" if self.external_catalog else "validation"):
                s.setdefault("dataset_kind", "phenotype")
                self.samples[s["id"]] = s
        if not self.samples:
            raise ValueError("No development validation examples")
        self.multimodal_data_root: Path | None = None
        self.multimodal_early_frames: dict[str, list[str]] = {}
        mm_cat_path = Path(__file__).resolve().parent / "multimodal_demo_samples" / "catalog.json"
        if mm_cat_path.exists():
            mm_cat = json.loads(mm_cat_path.read_text(encoding="utf-8"))
            self.multimodal_data_root = mm_cat_path.parent
            self.multimodal_early_frames = mm_cat.get("early_frames", {})
            for s in mm_cat.get("samples", []):
                s.setdefault("dataset_kind", "multimodal")
                if s["id"] not in self.samples:
                    self.samples[s["id"]] = s
        self.root = Path(config["models"]).resolve()
        self.registry_root = Path(config.get("models_registry", self.root / "registry")).resolve()
        self.output = Path(config["history"]).resolve()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.remote_config = config.get("remote") or {}
        self.remote = RemoteSimulator(self.remote_config)
        self.model_lock = threading.Lock()
        self.loaded = {}
        self.onnx_sessions = {}
        self.jobs = {}
        self.job_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.token = secrets.token_urlsafe(32)

        # Live CanMV K230 board state, reported models, task queue, and log buffer
        self.board_lock = threading.RLock()
        self.board_reported_models: dict[str, dict] = {}
        self.board_info: dict = {"online": False, "last_seen": None, "models": []}
        self.board_logs = deque(maxlen=250)
        self.board_log_seq = 0
        self.board_task_queue: queue.Queue = queue.Queue()
        self.board_pending: dict[str, dict] = {}
        self.dual_track = DualTrackEngine(config=config)
        self.dual_track_lock = threading.Lock()

        self.manifests, self.reports, self.model_specs = {}, {}, {}
        self.reload_models(initial=True)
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
            sroot = self.sample_root_for(sample)
            for row in frames:
                path = (sroot / row["path"]).resolve()
                if not path.is_relative_to(sroot) or sha256_file(path) != row["sha256"]:
                    raise ValueError("Crop identity mismatch")
        with self.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, created TEXT, payload TEXT, note TEXT DEFAULT '')")
        torch.set_num_threads(4)

    def append_board_log(self, line: str, level: str = "info", request_id: str | None = None):
        with self.board_lock:
            self.board_log_seq += 1
            entry = {
                "seq": self.board_log_seq,
                "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                "level": level,
                "request_id": request_id,
                "line": line.strip()[:1000],
            }
            self.board_logs.append(entry)
            if self.board_info.get("last_seen") is not None:
                self.board_info["last_seen"] = time.time()
            return entry

    def is_board_online(self) -> bool:
        with self.board_lock:
            last = self.board_info.get("last_seen")
            has_pending = bool(self.board_pending)
        if last is None:
            return False
        ttl = float(self.config.get("board_ttl_seconds", 90))
        if has_pending:
            timeout_s = float(self.config.get("board_timeout_seconds", 240))
            ttl = max(ttl, timeout_s + 30.0)
        return (time.time() - last) <= ttl

    def _load_builtin_model(self, name: str):
        d = self.root / name
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if not self.external_catalog and m.get("catalog_sha256") and sha256_file(self.config["catalog"]) != m["catalog_sha256"]:
            raise ValueError("Development catalog differs from exported model")
        checkpoint = Path(self.config["checkpoints"][name]).resolve()
        if sha256_file(checkpoint) != m["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {name}")
        onnx_path = d / "model.onnx"
        has_onnx = onnx_path.exists()
        if has_onnx and m.get("onnx_sha256") and sha256_file(onnx_path) != m["onnx_sha256"]:
            raise ValueError(f"ONNX changed: {name}")
        report = None
        report_path = d / "conversion_report.json"
        if report_path.exists():
            r = json.loads(report_path.read_text(encoding="utf-8"))
            if (r["checkpoint_sha256"] != m["checkpoint_sha256"]
                    or r["onnx_sha256"] != m["onnx_sha256"]
                    or not r["complete"]):
                raise ValueError("Conversion report identity mismatch")
            if sha256_file(d / "model.kmodel") != r["kmodel_sha256"]:
                raise ValueError("Local kmodel changed")
            report = r
        backends = ["pytorch"]
        if has_onnx:
            backends.append("onnx")
        if report is not None:
            backends.extend(["simulator", "compare"])
        spec = {
            "id": name,
            "title": DEFAULT_TITLES.get(name, name),
            "source": "builtin",
            "input_contract": name,
            "directory": str(d),
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": m["checkpoint_sha256"],
            "onnx_path": str(onnx_path) if has_onnx else None,
            "onnx_sha256": m.get("onnx_sha256"),
            "kmodel_path": str(d / "model.kmodel") if (d / "model.kmodel").exists() else None,
            "kmodel_sha256": report["kmodel_sha256"] if report else None,
            "kmodel_bytes": report.get("kmodel_bytes") if report else None,
            "quant_type": report.get("quant_type", "float32") if report else None,
            "remote_dir": None,
            "supported_backends": backends,
            "on_board": False,
            "notes": "保留基准模型",
        }
        return m, report, spec

    def _load_card_model(self, directory: Path):
        card_path = directory / "model_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8"))
        model_id = card.get("id", directory.name)
        if model_id != directory.name or not VALID_MODEL_ID.match(model_id):
            raise ValueError(f"Invalid model id in {card_path}: {model_id}")
        if model_id in ("single", "gru_dt"):
            raise ValueError(f"Model id {model_id} is reserved for baseline models")
        contract = card.get("input_contract")
        if contract not in ("single", "gru_dt"):
            raise ValueError(f"Unsupported input_contract in {card_path}: {contract}")

        ckpt_path = _resolve_artifact(directory, card.get("checkpoint"))
        ckpt_sha = None
        if ckpt_path is not None:
            if not ckpt_path.exists():
                if card.get("optional_checkpoint", False):
                    ckpt_path = None
                else:
                    raise ValueError(f"Missing checkpoint for {model_id}: {ckpt_path}")
            else:
                ckpt_sha = sha256_file(ckpt_path)
                if card.get("checkpoint_sha256") and card["checkpoint_sha256"] != ckpt_sha:
                    raise ValueError(f"Checkpoint hash mismatch for {model_id}")

        onnx_default = "model.onnx" if (directory / "model.onnx").exists() else None
        onnx_path = _resolve_artifact(directory, card.get("onnx", onnx_default))
        onnx_sha = None
        if onnx_path is not None:
            if not onnx_path.exists():
                raise ValueError(f"Missing ONNX file for {model_id}: {onnx_path}")
            onnx_sha = sha256_file(onnx_path)
            if card.get("onnx_sha256") and card["onnx_sha256"] != onnx_sha:
                raise ValueError(f"ONNX hash mismatch for {model_id}")

        kmodel_default = "model.kmodel" if (directory / "model.kmodel").exists() else None
        kmodel_path = _resolve_artifact(directory, card.get("kmodel", kmodel_default))
        kmodel_sha, kmodel_bytes, mod_audit = None, None, None
        if kmodel_path is not None:
            if not kmodel_path.exists():
                raise ValueError(f"Missing kmodel file for {model_id}: {kmodel_path}")
            raw_kmodel = kmodel_path.read_bytes()
            kmodel_sha = sha256_file(kmodel_path)
            kmodel_bytes = len(raw_kmodel)
            if card.get("kmodel_sha256") and card["kmodel_sha256"] != kmodel_sha:
                raise ValueError(f"kmodel hash mismatch for {model_id}")
            try:
                mod_audit = audit_modules(raw_kmodel)
            except ValueError:
                mod_audit = None

        report = None
        rep_default = "conversion_report.json" if (directory / "conversion_report.json").exists() else None
        rep_path = _resolve_artifact(directory, card.get("conversion_report", rep_default))
        if rep_path is not None and rep_path.exists():
            r = json.loads(rep_path.read_text(encoding="utf-8"))
            if kmodel_sha and r.get("kmodel_sha256") and r["kmodel_sha256"] != kmodel_sha:
                raise ValueError(f"Conversion report kmodel hash mismatch for {model_id}")
            report = r
        elif kmodel_sha is not None and card.get("remote_dir"):
            report = {
                "complete": True,
                "target": "k230",
                "quant_type": card.get("quant_type", "float32"),
                "w_quant_type": card.get("w_quant_type"),
                "kmodel_sha256": kmodel_sha,
                "kmodel_bytes": kmodel_bytes,
                "module_audit": mod_audit,
                "execution_scope": card.get("execution_scope", "Dynamic registered K230 kmodel"),
            }

        remote_dir = card.get("remote_dir")
        if remote_dir is not None and not VALID_MODEL_ID.match(remote_dir):
            raise ValueError(f"Invalid remote_dir for {model_id}: {remote_dir}")

        has_local_ref = (ckpt_path is not None) or (onnx_path is not None)
        has_sim = (report is not None) and bool(remote_dir or report.get("kmodel_sha256"))
        backends = []
        if ckpt_path is not None:
            backends.append("pytorch")
        if onnx_path is not None:
            backends.append("onnx")
        if has_sim and remote_dir:
            backends.append("simulator")
            if has_local_ref:
                backends.append("compare")
        if not backends and kmodel_sha is None:
            raise ValueError(f"Model {model_id} has no runnable artifact (checkpoint, onnx, or kmodel)")

        base_manifest = self.manifests.get(contract, {})
        manifest = {
            "model": model_id,
            "input_contract": contract,
            "checkpoint_sha256": ckpt_sha or (f"onnx:{onnx_sha}" if onnx_sha else f"kmodel:{kmodel_sha}"),
            "onnx_sha256": onnx_sha,
            "kmodel_sha256": kmodel_sha,
            "time_definition": card.get("time_definition", base_manifest.get("time_definition")),
            "metadata": card.get("metadata", base_manifest.get("metadata")) if contract == "gru_dt" else None,
            "preprocess": card.get("preprocess", base_manifest.get("preprocess")),
        }
        spec = {
            "id": model_id,
            "title": card.get("title", f"{model_id} ({contract})"),
            "source": "registry",
            "input_contract": contract,
            "directory": str(directory),
            "checkpoint_path": str(ckpt_path) if ckpt_path else None,
            "checkpoint_sha256": ckpt_sha,
            "onnx_path": str(onnx_path) if onnx_path else None,
            "onnx_sha256": onnx_sha,
            "kmodel_path": str(kmodel_path) if kmodel_path else None,
            "kmodel_sha256": kmodel_sha,
            "kmodel_bytes": kmodel_bytes,
            "module_audit": mod_audit,
            "quant_type": card.get("quant_type", report.get("quant_type") if report else None),
            "w_quant_type": card.get("w_quant_type", report.get("w_quant_type") if report else None),
            "remote_dir": remote_dir,
            "supported_backends": backends,
            "on_board": False,
            "notes": card.get("notes", ""),
        }
        return manifest, report, spec

    def _merge_board_models_locked(self, manifests: dict, specs: dict):
        for mid, bitem in self.board_reported_models.items():
            contract = bitem["input_contract"]
            if mid in specs:
                spec = specs[mid]
                spec["on_board"] = True
                spec["board_kmodel_bytes"] = bitem.get("kmodel_bytes")
                spec["board_kmodel_sha256"] = bitem.get("kmodel_sha256")
                spec["board_quant_type"] = bitem.get("quant_type")
                if "k230_board" not in spec["supported_backends"]:
                    spec["supported_backends"].append("k230_board")
                has_local_ref = ("pytorch" in spec["supported_backends"]) or ("onnx" in spec["supported_backends"])
                if has_local_ref and "compare_board" not in spec["supported_backends"]:
                    spec["supported_backends"].append("compare_board")
            else:
                base_m = manifests.get(contract, {})
                b_sha = bitem.get("kmodel_sha256") or f"board:{mid}:{bitem.get('kmodel_bytes', 0)}"
                manifests[mid] = {
                    "model": mid,
                    "input_contract": contract,
                    "checkpoint_sha256": f"kmodel:{b_sha}",
                    "kmodel_sha256": bitem.get("kmodel_sha256"),
                    "time_definition": base_m.get("time_definition"),
                    "metadata": base_m.get("metadata") if contract == "gru_dt" else None,
                    "preprocess": base_m.get("preprocess"),
                }
                raw_title = bitem.get("title") or mid
                specs[mid] = {
                    "id": mid,
                    "title": raw_title if "K230" in raw_title else f"[K230板端] {raw_title}",
                    "source": "k230_board",
                    "input_contract": contract,
                    "directory": None,
                    "checkpoint_path": None,
                    "checkpoint_sha256": None,
                    "onnx_path": None,
                    "onnx_sha256": None,
                    "kmodel_path": None,
                    "kmodel_sha256": bitem.get("kmodel_sha256"),
                    "kmodel_bytes": bitem.get("kmodel_bytes"),
                    "quant_type": bitem.get("quant_type", "float32"),
                    "remote_dir": None,
                    "supported_backends": ["k230_board"],
                    "on_board": True,
                    "board_kmodel_bytes": bitem.get("kmodel_bytes"),
                    "board_kmodel_sha256": bitem.get("kmodel_sha256"),
                    "board_quant_type": bitem.get("quant_type", "float32"),
                    "notes": bitem.get("notes") or "由K230开发板实时上报，无需本机预存配置",
                }

    def reload_models(self, initial: bool = False):
        with self.model_lock:
            new_manifests, new_reports, new_specs = {}, {}, {}
            for name in ("single", "gru_dt"):
                m, r, spec = self._load_builtin_model(name)
                new_manifests[name] = m
                new_specs[name] = spec
                if r is not None:
                    new_reports[name] = r

            prev_manifests = self.manifests
            self.manifests = new_manifests
            try:
                candidate_dirs = []
                if self.root.exists():
                    for child in sorted(self.root.iterdir()):
                        if child.is_dir() and child.name not in ("single", "gru_dt", "registry") and (child / "model_card.json").exists():
                            candidate_dirs.append(child)
                if self.registry_root.exists():
                    for child in sorted(self.registry_root.iterdir()):
                        if child.is_dir() and (child / "model_card.json").exists():
                            candidate_dirs.append(child)

                seen_dynamic = set()
                for folder in candidate_dirs:
                    m, r, spec = self._load_card_model(folder)
                    mid = spec["id"]
                    if mid in seen_dynamic:
                        raise ValueError(f"Duplicate registered model id: {mid}")
                    seen_dynamic.add(mid)
                    new_manifests[mid] = m
                    new_specs[mid] = spec
                    if r is not None:
                        new_reports[mid] = r

                if bool(self.config.get("dual_track")) and self.dual_track.is_available() and "multimodal_mobilenet_v2_distilled" not in new_specs:
                    mid = "multimodal_mobilenet_v2_distilled"
                    base_m = new_manifests.get("gru_dt", {})
                    new_manifests[mid] = {
                        "model": mid,
                        "input_contract": "gru_dt",
                        "checkpoint_sha256": sha256_file(self.dual_track.paths["b_backbone"]),
                        "time_definition": base_m.get("time_definition"),
                        "metadata": base_m.get("metadata"),
                        "preprocess": "per_crop_zscore_pre_ln",
                    }
                    new_specs[mid] = {
                        "id": mid,
                        "title": "多模态 · 10温度发育时钟 (MobileNetV2 蒸馏)",
                        "source": "registry",
                        "input_contract": "gru_dt",
                        "checkpoint_path": str(self.dual_track.paths["b_backbone"]),
                        "checkpoint_sha256": new_manifests[mid]["checkpoint_sha256"],
                        "quant_type": "float32",
                        "supported_backends": ["pytorch"],
                        "on_board": False,
                        "notes": "10温度留一验证多模态模型（视觉等效发育期 s_vis × Sharpe-Schoolfield 水温预期 s_env）",
                    }

                self._merge_board_models_locked(new_manifests, new_specs)
            except Exception:
                self.manifests = prev_manifests
                raise

            for mid in list(self.loaded):
                old_spec = self.model_specs.get(mid)
                new_spec = new_specs.get(mid)
                if not new_spec or (old_spec and old_spec.get("checkpoint_sha256") != new_spec.get("checkpoint_sha256")):
                    self.loaded.pop(mid, None)
            for mid in list(self.onnx_sessions):
                old_spec = self.model_specs.get(mid)
                new_spec = new_specs.get(mid)
                if not new_spec or (old_spec and old_spec.get("onnx_sha256") != new_spec.get("onnx_sha256")):
                    self.onnx_sessions.pop(mid, None)

            self.manifests = new_manifests
            self.reports = new_reports
            self.model_specs = new_specs
            return {
                "models": list(self.manifests),
                "model_specs": self.model_specs,
                "reports": self.reports,
            }

    def register_board(self, req: BoardRegisterRequest, client_ip: str = ""):
        validated = {}
        for item in req.models:
            if not VALID_MODEL_ID.match(item.id):
                raise ValueError(f"Invalid board model id: {item.id}")
            if item.input_contract not in ("single", "gru_dt"):
                raise ValueError(f"Unsupported board input_contract for {item.id}: {item.input_contract}")
            validated[item.id] = item.model_dump()
        with self.board_lock:
            self.board_reported_models = validated
            self.board_info = {
                "online": True,
                "board_name": req.board_name,
                "firmware": req.firmware,
                "nncase": req.nncase,
                "transport": req.transport,
                "ip": req.ip or client_ip,
                "gc_free_bytes": req.gc_free_bytes,
                "last_seen": time.time(),
                "models": list(validated.keys()),
            }
        reloaded = self.reload_models(initial=False)
        self.append_board_log(
            f"开发板已同步 ({req.board_name} | {req.transport} | nncase {req.nncase})，上报模型 {len(validated)} 个：{', '.join(validated.keys()) or '无'}"
        )
        return {"registered": len(validated), "models": reloaded["models"], "model_specs": reloaded["model_specs"]}

    def poll_board_task(self, wait_seconds: float = 0.0):
        with self.board_lock:
            if self.board_info.get("last_seen") is not None:
                self.board_info["last_seen"] = time.time()
        try:
            if wait_seconds > 0:
                task = self.board_task_queue.get(timeout=min(wait_seconds, 15.0))
            else:
                task = self.board_task_queue.get_nowait()
            return {"task": task}
        except queue.Empty:
            return {"task": None}

    def complete_board_task(self, req: BoardResultRequest):
        with self.board_lock:
            if self.board_info.get("last_seen") is not None:
                self.board_info["last_seen"] = time.time()
            slot = self.board_pending.get(req.request_id)
        if slot is None:
            raise KeyError(f"Unknown or expired board request_id: {req.request_id}")
        slot["response"] = req.model_dump()
        slot["event"].set()
        if req.error:
            self.append_board_log(f"推理失败 [{req.request_id[:8]}]: {req.error}", level="error", request_id=req.request_id)
        elif req.multimodal:
            mm = req.multimodal
            self.append_board_log(
                f"推理完成 [{req.model_id or ''}] s_vis={mm.get('stage_vis_h')}h s_env={mm.get('stage_env_h')}h "
                f"Δs={mm.get('residual_h')}h z={mm.get('z_score')} | pre={req.preprocess_ms}ms infer={req.infer_ms}ms",
                request_id=req.request_id,
            )
        else:
            self.append_board_log(
                f"推理完成 [{req.model_id or ''}] logits={req.logits} | pre={req.preprocess_ms}ms infer={req.infer_ms}ms",
                request_id=req.request_id,
            )
        return {"accepted": True}

    def infer_k230_board(self, name: str, contract: str, sample: dict, args, temp_c_override: float | None = None):
        if not self.is_board_online():
            raise RuntimeError("CanMV K230 开发板当前未在线，请先在开发板运行上报脚本或串口桥接")
        request_id = uuid.uuid4().hex
        total_frames = len(sample["frames"])
        indices = [total_frames - 1] if contract == "single" else list(range(total_frames))
        frame_urls = [f"/api/image/{sample['id']}/{i}" for i in indices]
        temp_val = float(temp_c_override if temp_c_override is not None else sample.get("temp_c", 28.0))
        task = {
            "request_id": request_id,
            "sample_id": sample["id"],
            "track_id": sample["track_id"],
            "model_id": name,
            "input_contract": contract,
            "current_time_days": float(args[1][0, 0].item()),
            "temp_c": temp_val,
            "metadata": args[2][0].tolist() if contract == "gru_dt" else None,
            "frame_urls": frame_urls,
            "frame_times_s": [float(sample["frames"][i]["relative_time_s"]) for i in indices],
            "early_urls": [f"/api/early/{sample['id']}/{i}" for i, _ in enumerate(
                self.multimodal_early_frames.get(sample["track_id"], []))] if "multimodal" in name.lower() else [],
        }
        ev = threading.Event()
        slot = {"event": ev, "response": None}
        with self.board_lock:
            self.board_pending[request_id] = slot
        self.append_board_log(
            f"下发任务 [{request_id[:8]}] -> 模型={name} ({contract}) 样本={sample['track_id']} 帧数={len(frame_urls)}",
            request_id=request_id,
        )
        self.board_task_queue.put(task)
        timeout_s = float(self.config.get("board_timeout_seconds", 240))
        try:
            if not ev.wait(timeout=timeout_s):
                raise RuntimeError(f"等待 K230 开发板返回结果超时（>{int(timeout_s)}s）")
            resp = slot["response"] or {}
            if resp.get("error"):
                raise RuntimeError(f"K230 板端报错: {resp['error']}")
            logits = resp.get("logits")
            if not isinstance(logits, list) or len(logits) != 2:
                raise RuntimeError("K230 返回的 logits 格式无效")
            spec = self.model_specs[name]
            qtype = resp.get("quant_type") or spec.get("board_quant_type") or spec.get("quant_type") or "float32"
            result_payload = {
                "logits": [float(logits[0]), float(logits[1])],
                "execution": f"CanMV K230 实物开发板 ({self.board_info.get('board_name', 'K230')} · nncase {self.board_info.get('nncase', '')})",
                "quant_type": qtype,
                "kmodel_sha256": resp.get("kmodel_sha256") or spec.get("board_kmodel_sha256") or spec.get("kmodel_sha256") or "",
                "board_infer_ms": resp.get("infer_ms"),
                "board_preprocess_ms": resp.get("preprocess_ms"),
                "board_load_ms": resp.get("load_ms"),
                "gc_free_bytes": resp.get("gc_free_bytes"),
            }
            if "multimodal" in name.lower():
                mm = resp.get("multimodal") or {}
                if not isinstance(mm.get("alert_triggered"), bool) or not mm.get("alarm_mode"):
                    raise RuntimeError("请同步更新板端推理程序与传输脚本，旧版结果缺少判定模式")
                if (logits[1] >= logits[0]) != mm["alert_triggered"]:
                    raise RuntimeError("开发板返回的分类与序列报警不一致")
            if resp.get("multimodal"):
                result_payload["multimodal"] = resp["multimodal"]
            return result_payload
        finally:
            with self.board_lock:
                self.board_pending.pop(request_id, None)

    def analyze_dual_track_on_board(self, sample: dict, temp_c: float) -> dict:
        if not self.is_board_online():
            raise RuntimeError("CanMV K230 开发板当前未在线，无法执行板端双轨推理")
        with self.board_lock:
            b_models = list(self.board_reported_models.keys())
            b_name = str(self.board_info.get("board_name") or "K230")

        track_a_id = (
            "v2_mobilenet_distilled"
            if "v2_mobilenet_distilled" in b_models
            else next((m for m in b_models if "multimodal" not in m.lower() and m != "single"), None)
        )
        track_b_id = (
            "multimodal_mobilenet_v2_distilled"
            if "multimodal_mobilenet_v2_distilled" in b_models
            else next((m for m in b_models if "multimodal" in m.lower()), None)
        )
        if not track_a_id or not track_b_id:
            raise RuntimeError(
                f"开发板缺少双轨模型（当前已上报：{b_models}；需同时包含表型模型与多模态模型）"
            )

        t0 = time.perf_counter()
        sample_root = self.sample_root_for(sample)
        args = load_inputs(sample, sample_root, "gru_dt")

        self.append_board_log(f"双轨板端实跑 [1/2] 下发轨道 A ({track_a_id})...")
        res_a = self.infer_k230_board(track_a_id, "gru_dt", sample, args, temp_c_override=temp_c)
        lg_a = [float(res_a["logits"][0]), float(res_a["logits"][1])]
        arr_a = np.array(lg_a, dtype=np.float64)
        probs_a = np.exp(arr_a - arr_a.max())
        probs_a = (probs_a / probs_a.sum()).tolist()
        pred_a = "NODAL" if lg_a[1] >= lg_a[0] else "NORMAL"

        self.append_board_log(f"双轨板端实跑 [2/2] 下发轨道 B ({track_b_id}, T={temp_c:.1f}°C)...")
        res_b = self.infer_k230_board(track_b_id, "gru_dt", sample, args, temp_c_override=temp_c)
        mm = res_b.get("multimodal") or {}
        if not mm:
            raise RuntimeError(
                "开发板未回传 multimodal 字段，请先将新版 board_agent_wifi.py 覆盖到 TF 卡 /sdcard/embryo_demo/"
            )

        s_vis = float(mm.get("stage_vis_h", 0.0))
        s_aux = float(mm.get("stage_aux_h", s_vis))
        s_env = float(mm.get("stage_env_h", 0.0))
        residual_h = float(mm.get("residual_h", s_vis - s_env))
        sigma_h = float(mm.get("sigma_h", 1.2))
        z_score = float(mm.get("z_score", abs(residual_h) / max(sigma_h, 1e-4)))
        rate_ss = float(mm.get("rate_sharpe", 1.0))
        t_el_h = float(mm.get("t_elapsed_h", float(sample["relative_time_s"]) / 3600.0))
        # Estimate linear EAT reference for display parity
        rate_eat = max(0.05, 0.068 * (float(temp_c) - 13.0))
        s_env_eat = 1.0 + rate_eat * t_el_h

        if not isinstance(mm.get("alert_triggered"), bool):
            raise RuntimeError("开发板缺少序列判定，请更新板端程序")
        tempo_alert = mm["alert_triggered"]
        morph_alert = pred_a == "NODAL"
        quadrant, diag_title, diag_action = describe_screening(
            morph_alert, tempo_alert, mm.get("alarm_mode"), mm.get("eligible_frames", 0))
        if sample.get("dataset_kind") == "multimodal":
            diag_action += "温度演示样本没有形态标注，轨道 A 仅供参考。"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        gt_label = ("NORMAL", "NODAL")[int(sample["label"])] if sample.get("dataset_kind") != "multimodal" and sample.get("label") in (0, 1) else None
        return scope_diagnosis({
            "sample_id": sample["id"],
            "track_id": sample["track_id"],
            "frames_used": len(sample["frames"]),
            "reference_label": gt_label,
            "total_ms": total_ms,
            "execution_backend": "k230_board",
            "execution_label": f"CanMV K230 实物开发板 ({b_name})",
            "track_a": {
                "model_id": track_a_id,
                "predicted_class": pred_a,
                "scores": {"NORMAL": round(probs_a[0], 6), "NODAL": round(probs_a[1], 6)},
                "logits": [round(lg_a[0], 5), round(lg_a[1], 5)],
                "matched_well_baseline": None,
                "is_a001_challenge": False,
                "head_ms": float(res_a.get("board_infer_ms") or 0.0),
            },
            "track_b": {
                "model_id": track_b_id,
                "temp_c": round(float(temp_c), 1),
                "t_elapsed_h": round(t_el_h, 2),
                "stage_vis_h": round(s_vis, 3),
                "stage_aux_h": round(s_aux, 3),
                "s_env_sharpe_h": round(float(mm.get("s_env_sharpe_h", s_env)), 3),
                "stage_env_h": round(s_env, 3),
                "reference_rate": mm.get("reference_rate", rate_ss),
                "postprocessing": mm.get("postprocessing", "legacy"),
                "s_env_eat_h": round(s_env_eat, 3),
                "s_env_notemp_h": round(1.0 + t_el_h, 3),
                "rate_sharpe": round(rate_ss, 4),
                "rate_eat": round(rate_eat, 4),
                "residual_h": round(residual_h, 3),
                "sigma_h": round(sigma_h, 3),
                "z_score": round(z_score, 3),
                "proto_cos_dist": mm.get("proto_cos_dist"),
                "proto_p95": mm.get("proto_p95"),
                "matched_well_baseline": mm.get("matched_well_baseline"),
                "alert_triggered": tempo_alert,
                "alarm_mode": mm.get("alarm_mode"),
                "prototype_enabled": mm.get("prototype_enabled", False),
                "first_alarm_index": mm.get("first_alarm_index"),
                "eligible_frames": mm.get("eligible_frames"),
                "locked_alert_rule": mm.get("locked_alert_rule"),
                "head_ms": float(res_b.get("board_infer_ms") or 0.0),
            },
            "diagnosis": {
                "quadrant": quadrant,
                "morph_alert": morph_alert,
                "tempo_alert": tempo_alert,
                "title": diag_title,
                "action": diag_action,
            },
        }, sample)

    def board_status_snapshot(self, since_seq: int = 0):
        with self.board_lock:
            info = dict(self.board_info)
            info["online"] = self.is_board_online()
            logs = [e for e in self.board_logs if e["seq"] > since_seq]
            latest_seq = self.board_log_seq
        return {
            "board": info,
            "logs": logs,
            "latest_seq": latest_seq,
            "models": list(self.manifests),
            "model_specs": self.model_specs,
        }

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.remote.close()

    def db(self):
        return sqlite3.connect(self.output, timeout=10)

    def reference(self, name, args, sample):
        spec = self.model_specs[name]
        ckpt_path = spec.get("checkpoint_path")
        if not ckpt_path:
            raise ValueError(f"Model {name} has no PyTorch checkpoint")
        if name not in self.loaded:
            if sha256_file(ckpt_path) != spec["checkpoint_sha256"]:
                raise ValueError("Reference checkpoint changed since last scan")
            self.loaded[name] = load_finetuned(ckpt_path, "cpu")[:2]
        backbone, head = self.loaded[name]
        contract = spec["input_contract"]
        with torch.inference_mode():
            features = backbone(args[0]).numpy()
            frames = sample["frames"][-1:] if contract == "single" else sample["frames"]
            batch = collate(features, [{"indices": list(range(len(frames))),
                                       "selected_times_s": [f["relative_time_s"] for f in frames],
                                       "time_s": sample["relative_time_s"]}], "cpu", 4)
            return head(*batch[:4])[0].tolist()

    def run_onnx(self, name, args):
        import onnxruntime as ort
        spec = self.model_specs[name]
        onnx_path = spec.get("onnx_path")
        if not onnx_path:
            raise ValueError(f"Model {name} has no ONNX artifact")
        if name not in self.onnx_sessions:
            if sha256_file(onnx_path) != spec["onnx_sha256"]:
                raise ValueError("ONNX file changed since last scan")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.onnx_sessions[name] = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        session = self.onnx_sessions[name]
        contract = spec["input_contract"]
        input_names = ["images", "current_time"] + (["metadata"] if contract != "single" else [])
        feed = {k: v.numpy() for k, v in zip(input_names, args)}
        out = session.run(None, feed)[0]
        return out[0].tolist()

    def sample_root_for(self, sample: dict) -> Path:
        if sample.get("dataset_kind") == "multimodal" and self.multimodal_data_root is not None:
            return self.multimodal_data_root
        return self.data_root

    def run(self, job_id, request):
        with self.job_lock:
            self.jobs[job_id] = {"state": "running", "id": job_id}
        try:
            sample = self.samples[request.sample_id]
            sample_root = self.sample_root_for(sample)
            name = request.model
            spec = self.model_specs[name]
            contract = spec["input_contract"]
            started = time.perf_counter()
            args = load_inputs(sample, sample_root, contract)
            if request.backend == "compare":
                ref_backend = "pytorch" if spec.get("checkpoint_path") else "onnx"
                backends = [ref_backend, "simulator"]
            elif request.backend == "compare_board":
                ref_backend = "pytorch" if spec.get("checkpoint_path") else "onnx"
                backends = [ref_backend, "k230_board"]
            else:
                backends = [request.backend]
            values = []
            for backend in backends:
                start = time.perf_counter()
                details = {}
                if backend == "pytorch":
                    if "multimodal" in name.lower() and self.dual_track.is_available():
                        with self.dual_track_lock:
                            mm_out = self.dual_track.analyze_multimodal_sample(
                                sample,
                                sample_root,
                                temp_c=sample.get("temp_c"),
                                early_frames=self.multimodal_early_frames.get(sample["track_id"]),
                            )
                        logits = mm_out["logits"]
                        details["multimodal"] = mm_out["multimodal"]
                        details["execution"] = "本机 CPU · PyTorch 多模态解耦推理"
                    else:
                        logits = self.reference(name, args, sample)
                        details["execution"] = "Mac CPU · PyTorch"
                elif backend == "onnx":
                    logits = self.run_onnx(name, args)
                    details["execution"] = "Mac CPU · ONNX Runtime"
                elif backend == "k230_board":
                    details = self.infer_k230_board(name, contract, sample, args)
                    logits = details.pop("logits")
                else:
                    details = self.remote.infer(
                        contract if spec["source"] == "builtin" else name,
                        [v.numpy() for v in args],
                        self.manifests[name],
                        self.reports[name],
                        remote_dir=spec.get("remote_dir"),
                    )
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
                      "model_title": spec["title"],
                      "input_contract": contract,
                      "checkpoint_sha256": self.manifests[name]["checkpoint_sha256"],
                      "selected_frames": sample["frames"][-1:] if contract == "single" else sample["frames"],
                      "label": sample["label"], "split": sample["split"],
                      "annotation_source": self.catalog.get("annotation_source", "matvey_relabel_json"),
                      "label_definition": self.catalog.get("label_definition", "official manual/time-rule-derived relabel"),
                      "catalog_sha256": sha256_file(self.config["catalog"]),
                      "time_definition": "elapsed since original well acquisition, not hpf",
                      "time_normalization": self.manifests[name].get("time_definition"),
                      "sequence_metadata": self.manifests[name].get("metadata") if contract == "gru_dt" else None,
                      "preprocess": self.manifests[name].get("preprocess"),
                      "input_window_s": [sample["frames"][-1 if contract == "single" else 0]["relative_time_s"],
                                         sample["relative_time_s"]],
                      "score_interpretation": "NORMAL/NODAL class scores, not hatch probability",
                      "elapsed_seconds": time.perf_counter()-started, "results": values}
            if sample.get("dataset_kind") == "multimodal":
                result.update(annotation_source="KonDATA temperature demo",
                              label_definition="demo window, including synthetic arrest",
                              catalog_sha256=sha256_file(sample_root / "catalog.json"),
                              time_definition="seconds elapsed from 1 hpf",
                              score_interpretation="Decision flags only. Read multimodal.alert_triggered.")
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


def _check_board_origin(request: Request, config: dict):
    secret = config.get("board_secret")
    if secret:
        if not secrets.compare_digest(request.headers.get("x-board-key", ""), str(secret)):
            raise HTTPException(403, "Invalid X-Board-Key")
        return
    host = request.client.host if request.client else ""
    if host in ("testclient", "localhost", "127.0.0.1", "::1"):
        return
    try:
        addr = ipaddress.ip_address(host)
        if addr.is_loopback or addr.is_private or addr.is_link_local:
            return
    except ValueError:
        pass
    raise HTTPException(403, "Board endpoints are restricted to local/LAN origins")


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
                "models": list(workspace.manifests),
                "model_specs": workspace.model_specs,
                "registry_dir": str(workspace.registry_root),
                "board": dict(workspace.board_info, online=workspace.is_board_online())}

    @app.post("/api/models/reload")
    def reload_models(request: Request):
        authorize(request)
        try:
            return workspace.reload_models(initial=False)
        except Exception as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/board/register")
    def board_register(data: BoardRegisterRequest, request: Request):
        _check_board_origin(request, config)
        try:
            client_ip = request.client.host if request.client else ""
            return workspace.register_board(data, client_ip=client_ip)
        except Exception as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/board/poll")
    def board_poll(request: Request, wait: float = 0.0):
        _check_board_origin(request, config)
        return workspace.poll_board_task(wait_seconds=wait)

    @app.post("/api/board/log")
    def board_log(data: BoardLogRequest, request: Request):
        _check_board_origin(request, config)
        entry = workspace.append_board_log(data.line, level=data.level, request_id=data.request_id)
        return {"ok": True, "seq": entry["seq"]}

    @app.post("/api/board/result")
    def board_result(data: BoardResultRequest, request: Request):
        _check_board_origin(request, config)
        try:
            return workspace.complete_board_task(data)
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/board/status")
    def board_status(since: int = 0):
        return workspace.board_status_snapshot(since_seq=since)

    @app.post("/api/board/logs/clear")
    def board_clear_logs(request: Request):
        authorize(request)
        with workspace.board_lock:
            workspace.board_logs.clear()
        return {"cleared": True}

    @app.get("/api/dual_track/info")
    def dual_track_info():
        return workspace.dual_track.info()

    @app.post("/api/dual_track/analyze")
    def dual_track_analyze(data: DualTrackAnalyzeRequest, request: Request):
        authorize(request)
        sample = workspace.samples.get(data.sample_id)
        if sample is None:
            raise HTTPException(400, "Unknown sample")
        temp_c = data.temp_c if data.temp_c is not None else float(sample.get("temp_c", 28.))
        if data.backend == "k230_board":
            try:
                return workspace.analyze_dual_track_on_board(sample, temp_c=temp_c)
            except RuntimeError as exc:
                raise HTTPException(503, str(exc))
            except Exception as exc:
                raise HTTPException(500, f"K230 板端双轨推理失败: {exc}")
        if not workspace.dual_track.is_available():
            raise HTTPException(503, "双轨多模态本地权重未就绪")
        try:
            with workspace.dual_track_lock:
                out = workspace.dual_track.analyze_sample(
                    sample,
                    workspace.sample_root_for(sample),
                    temp_c=temp_c,
                    early_frames=workspace.multimodal_early_frames.get(sample["track_id"]),
                )
                out["execution_backend"] = "pytorch"
                out["execution_label"] = "本机 CPU · PyTorch（快速预览）"
                return out
        except Exception as exc:
            raise HTTPException(500, f"双轨分析失败: {exc}")

    @app.get("/api/early/{sample_id}/{index}")
    def early_image(sample_id: str, index: int):
        sample = workspace.samples.get(sample_id)
        early = workspace.multimodal_early_frames.get(sample["track_id"], []) if sample else []
        if not 0 <= index < len(early):
            raise HTTPException(404, "Early image not found")
        return FileResponse(workspace.sample_root_for(sample) / early[index])

    @app.get("/api/image/{sample_id}/{index}")
    def image(sample_id: str, index: int):
        sample = workspace.samples.get(sample_id)
        if sample is None or not 0 <= index < len(sample["frames"]):
            raise HTTPException(404, "Image not found")
        return FileResponse(workspace.sample_root_for(sample) / sample["frames"][index]["path"])

    @app.post("/api/predict", status_code=202)
    def predict(data: PredictRequest, request: Request):
        authorize(request)
        if data.sample_id not in workspace.samples or data.model not in workspace.manifests:
            raise HTTPException(400, "Unknown sample or model")
        if "multimodal" in data.model.lower() and not has_thermal_clock(workspace.samples[data.sample_id]):
            raise HTTPException(400, "样本缺少受精时间锚点，请使用形态筛查或选择温度序列")
        spec = workspace.model_specs[data.model]
        contract = spec["input_contract"]
        if contract not in workspace.samples[data.sample_id].get("available_models", ["single", "gru_dt"]):
            raise HTTPException(400, "The selected frame has insufficient history for this model")
        if data.backend not in ("pytorch", "onnx", "simulator", "compare", "k230_board", "compare_board"):
            raise HTTPException(400, "Unknown backend")
        if data.backend in ("simulator", "compare") and data.model not in workspace.reports:
            raise HTTPException(409, "This model has no verified simulator artifact")
        if data.backend not in spec["supported_backends"]:
            raise HTTPException(409, f"Backend '{data.backend}' is not available for model '{data.model}'")
        if data.backend in ("k230_board", "compare_board") and not workspace.is_board_online():
            raise HTTPException(409, "CanMV K230 开发板当前离线，请先运行板端连接脚本")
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
    app = create_app(json.loads(Path(args.config).read_text(encoding="utf-8")))
    atexit.register(app.state.workspace.close)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
