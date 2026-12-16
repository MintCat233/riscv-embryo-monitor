"""Decoupled model discovery & memory-safe hot switcher for CanMV K230.

Responsibilities (strictly separated from preprocessing & per-model inference):
  1. Discover models on `/sdcard/embryo_demo/` and `/sdcard/embryo_demo/models/`
     via `model_card.json` (recommended) or bare `.kmodel` auto-probing.
  2. Enforce single-active-runner memory hygiene: unload the previous runner and
     shrink K230's memory pool before loading a new runner.
  3. Dispatch uniform `infer()` requests to the active runner in `RUNNER_REGISTRY`.
"""
import gc
import json
import os
import nncase_runtime as nn

from runners import RUNNER_REGISTRY


def _exists(path):
    try:
        os.stat(path)
        return True
    except Exception:
        return False


def _is_dir(path):
    try:
        return (os.stat(path)[0] & 0x4000) != 0
    except Exception:
        return False


def _detect_quant_type(kmodel_path):
    try:
        with open(kmodel_path, "rb") as f:
            head = f.read(256)
        if b"k230" in head:
            return "quantized_kpu"
    except Exception:
        pass
    return "float32"


def _probe_monolithic_kmodel(kmodel_path):
    """Auto-detect legacy bare single-file kmodel contract via input/output counts."""
    quant_type = _detect_quant_type(kmodel_path)
    kpu = nn.kpu()
    try:
        kpu.load_kmodel(kmodel_path)
        ins = kpu.inputs_size()
        outs = kpu.outputs_size()
    finally:
        del kpu
        nn.shrink_memory_pool()
        gc.collect()
    if outs != 1 or ins not in (2, 3):
        return None, quant_type
    return ("single" if ins == 2 else "gru_dt"), quant_type


def _resolve_in_dir(folder, rel_or_abs):
    if not rel_or_abs:
        return None
    if rel_or_abs.startswith("/"):
        return rel_or_abs
    return folder.rstrip("/") + "/" + rel_or_abs


class ModelManager:
    def __init__(self, demo_dir="/sdcard/embryo_demo", log_fn=None):
        self.demo_dir = demo_dir.rstrip("/")
        self.models_dir = self.demo_dir + "/models"
        self.log_fn = log_fn
        self.specs = {}
        self.active_id = None
        self.active_runner = None
        if not _exists(self.models_dir):
            try:
                os.mkdir(self.models_dir)
            except Exception:
                pass
        self.scan()

    def log(self, message):
        text = str(message)
        if self.log_fn:
            self.log_fn(text)
        else:
            print("BOARD_LOG " + text)

    def _parse_card_dir(self, folder, fallback_id):
        card_file = folder + "/model_card.json"
        with open(card_file, "r") as f:
            card = json.loads(f.read())
        mid = card.get("id", fallback_id)
        runner = card.get("runner")

        # 1) Decoupled multimodal thermal-developmental split model (`cnn_stage.kmodel` + `gru_temp_head_stream.kmodel`)
        if runner == "multimodal_stage":
            cnn_path = _resolve_in_dir(folder, card.get("cnn_kmodel", "cnn_stage.kmodel"))
            head_path = _resolve_in_dir(folder, card.get("head_kmodel", "gru_temp_head_stream.kmodel"))
            if not (cnn_path and _exists(cnn_path) and head_path and _exists(head_path)):
                return None
            idx_rel = card.get("baseline_index", "well_baselines/baseline_index.json")
            idx_path = _resolve_in_dir(folder, idx_rel)
            total_bytes = os.stat(cnn_path)[6] + os.stat(head_path)[6]
            env_branches = card.get("environmental_thermal_branch") or {}
            return {
                "id": mid,
                "title": card.get("title", mid),
                "runner": "multimodal_stage",
                "calibration_card_path": card_file,
                "input_contract": card.get("input_contract", "gru_dt"),
                "model_dir": folder,
                "cnn_kmodel_path": cnn_path,
                "head_kmodel_path": head_path,
                "baseline_index_path": idx_path if (idx_path and _exists(idx_path)) else None,
                "feat_dim": int(card.get("feat_dim", 1280)),
                "hidden_dim": int(card.get("hidden_dim", 64)),
                "default_step_mode": card.get("default_step_mode", "auto"),
                "default_temp_c": float(card.get("default_temp_c", 28.0)),
                "sharpe_schoolfield": env_branches.get("sharpe_schoolfield") or card.get("sharpe_schoolfield"),
                "uncertainty_band": card.get("uncertainty_band"),
                "track2_prototypes": card.get("track2_prototypes"),
                "primary_thermal_branch": card.get("primary_thermal_branch", "sharpe_schoolfield"),
                "locked_alert_rules": card.get("locked_alert_rules"),
                "kmodel_bytes": total_bytes,
                "quant_type": card.get("quant_type", _detect_quant_type(cnn_path)),
                "notes": card.get("notes", "K230 多模态解耦流式模型"),
            }

        # 2) Split streaming two-file kmodel card (`cnn_kmodel` + `head_kmodel`)
        if runner == "split_stream" or ("cnn_kmodel" in card and "head_kmodel" in card):
            cnn_path = _resolve_in_dir(folder, card.get("cnn_kmodel", "cnn.kmodel"))
            head_path = _resolve_in_dir(folder, card.get("head_kmodel", "gru_head_stream.kmodel"))
            if not (cnn_path and _exists(cnn_path) and head_path and _exists(head_path)):
                return None
            idx_rel = card.get("baseline_index", "well_baselines/baseline_index.json")
            idx_path = _resolve_in_dir(folder, idx_rel)
            total_bytes = os.stat(cnn_path)[6] + os.stat(head_path)[6]
            return {
                "id": mid,
                "title": card.get("title", mid),
                "runner": "split_stream",
                "input_contract": card.get("input_contract", "gru_dt"),
                "model_dir": folder,
                "cnn_kmodel_path": cnn_path,
                "head_kmodel_path": head_path,
                "baseline_index_path": idx_path if (idx_path and _exists(idx_path)) else None,
                "feat_dim": int(card.get("feat_dim", 1280)),
                "hidden_dim": int(card.get("hidden_dim", 64)),
                "default_step_mode": card.get("default_step_mode", "auto"),
                "kmodel_bytes": total_bytes,
                "quant_type": card.get("quant_type", _detect_quant_type(cnn_path)),
                "notes": card.get("notes", "K230 拆分流式模型"),
            }

        # 2) Legacy monolithic single-file kmodel card (`single` / `gru_dt`)
        km_path = _resolve_in_dir(folder, card.get("kmodel", "model.kmodel"))
        if not (km_path and _exists(km_path)):
            return None
        contract = card.get("input_contract")
        if runner not in ("single", "gru_dt"):
            if contract in ("single", "gru_dt"):
                runner = contract
                auto_q = _detect_quant_type(km_path)
            else:
                self.unload()
                runner, auto_q = _probe_monolithic_kmodel(km_path)
                contract = runner
        else:
            auto_q = _detect_quant_type(km_path)
            if contract not in ("single", "gru_dt"):
                contract = runner
        if runner not in RUNNER_REGISTRY:
            return None
        return {
            "id": mid,
            "title": card.get("title", mid),
            "runner": runner,
            "input_contract": contract,
            "model_dir": folder,
            "kmodel_path": km_path,
            "kmodel_bytes": os.stat(km_path)[6],
            "quant_type": card.get("quant_type", auto_q),
            "notes": card.get("notes", "K230 板端模型卡"),
        }

    def scan(self):
        """Discover all runnable models on SDCard without hardcoding inference logic."""
        found = {}

        # Built-in legacy baseline kmodels at demo_dir root
        for builtin_id, title in (
            ("single", "单帧 · MobileNetV2 + 时间"),
            ("gru_dt", "多帧 · MobileNetV2 + Δt-GRU"),
        ):
            p = self.demo_dir + "/" + builtin_id + ".kmodel"
            if _exists(p):
                found[builtin_id] = {
                    "id": builtin_id,
                    "title": title,
                    "runner": builtin_id,
                    "input_contract": builtin_id,
                    "model_dir": self.demo_dir,
                    "kmodel_path": p,
                    "kmodel_bytes": os.stat(p)[6],
                    "quant_type": _detect_quant_type(p),
                    "notes": "板端基准模型",
                }

        scan_roots = [self.demo_dir]
        if _exists(self.models_dir):
            scan_roots.append(self.models_dir)

        for folder_root in scan_roots:
            try:
                entries = sorted(os.listdir(folder_root))
            except Exception:
                continue
            for entry in entries:
                full = folder_root + "/" + entry
                if entry.endswith(".kmodel"):
                    stem = entry[:-7]
                    if stem in found:
                        continue
                    self.unload()
                    try:
                        contract, qtype = _probe_monolithic_kmodel(full)
                        if contract:
                            found[stem] = {
                                "id": stem,
                                "title": "{} ({})".format(stem, "单帧" if contract == "single" else "四帧"),
                                "runner": contract,
                                "input_contract": contract,
                                "model_dir": folder_root,
                                "kmodel_path": full,
                                "kmodel_bytes": os.stat(full)[6],
                                "quant_type": qtype,
                                "notes": "K230 SD卡自动探测模型",
                            }
                    except Exception as exc:
                        self.log("跳过无法解析的 kmodel " + full + ": " + repr(exc))
                elif folder_root == self.models_dir and _is_dir(full):
                    card_file = full + "/model_card.json"
                    default_km = full + "/model.kmodel"
                    if _exists(card_file):
                        try:
                            spec = self._parse_card_dir(full, entry)
                            if spec:
                                found[spec["id"]] = spec
                        except Exception as exc:
                            self.log("跳过无效 model_card " + full + ": " + repr(exc))
                    elif _exists(default_km) and entry not in found:
                        self.unload()
                        try:
                            contract, qtype = _probe_monolithic_kmodel(default_km)
                            if contract:
                                found[entry] = {
                                    "id": entry,
                                    "title": "{} ({})".format(entry, "单帧" if contract == "single" else "四帧"),
                                    "runner": contract,
                                    "input_contract": contract,
                                    "model_dir": full,
                                    "kmodel_path": default_km,
                                    "kmodel_bytes": os.stat(default_km)[6],
                                    "quant_type": qtype,
                                    "notes": "K230 SD卡文件夹自动探测",
                                }
                        except Exception as exc:
                            self.log("跳过无法解析的模型目录 " + full + ": " + repr(exc))

        self.specs = found
        if self.active_id and self.active_id not in self.specs:
            self.unload()
        self.log("板端扫描完成，发现 {} 个可用模型: {}".format(len(self.specs), list(self.specs.keys())))
        return self.specs

    def export_for_webui(self):
        out = []
        for mid, sp in self.specs.items():
            out.append({
                "id": mid,
                "title": sp["title"],
                "input_contract": sp["input_contract"],
                "kmodel_bytes": sp["kmodel_bytes"],
                "quant_type": sp["quant_type"],
                "notes": sp.get("notes", ""),
            })
        return out

    def unload(self):
        if self.active_runner is not None:
            old = self.active_id
            self.active_runner.unload()
            self.active_runner = None
            self.active_id = None
            self.log("已卸载模型 {} | gc_free={}".format(old, gc.mem_free()))

    def switch(self, model_id):
        if model_id not in self.specs:
            self.scan()
        if model_id not in self.specs:
            raise ValueError("板端未找到模型: " + str(model_id))
        if self.active_id == model_id and self.active_runner is not None and self.active_runner.is_loaded():
            self.log("复用常驻内存模型 {} (0 ms)".format(model_id))
            return self.specs[model_id], 0

        self.unload()
        spec = self.specs[model_id]
        runner_cls = RUNNER_REGISTRY.get(spec["runner"])
        if runner_cls is None:
            raise ValueError("未知的模型执行器 runner: " + str(spec["runner"]))
        runner = runner_cls(spec, demo_dir=self.demo_dir, log_fn=self.log_fn)
        load_ms = runner.load()
        self.active_runner = runner
        self.active_id = model_id
        self.log(
            "已加载模型 {} ({:.2f} MiB, runner={}) 耗时 {} ms | gc_free={}".format(
                model_id, spec["kmodel_bytes"] / 1048576.0, spec["runner"], load_ms, gc.mem_free()
            )
        )
        return spec, load_ms

    def infer(self, model_id, frame_paths_or_req, current_time_days=0.0, metadata_4x3=None, track_id=None, **kwargs):
        """Unified inference entry point.

        Accepts either:
          - New clean dict call: `mgr.infer(model_id, {"frame_paths": [...], "track_id": ..., ...})`
          - Legacy positional call: `mgr.infer(model_id, frame_paths, current_time_days, metadata_4x3)`
        """
        if isinstance(frame_paths_or_req, dict):
            req = dict(frame_paths_or_req)
        else:
            req = {
                "frame_paths": frame_paths_or_req,
                "current_time_days": current_time_days,
                "metadata": metadata_4x3,
                "track_id": track_id,
            }
            req.update(kwargs)

        _, load_ms = self.switch(model_id)
        result = self.active_runner.infer(req)
        result["load_ms"] = load_ms
        return result
