"""Decoupled per-architecture model runners for CanMV K230.

Each model family lives in its own self-contained Runner class implementing:
  - load()        -> load its own kmodel(s), return load_ms
  - unload()      -> release its own kpu instance(s) & shrink K230 memory pool
  - infer(req)    -> run preprocess + inference and return standardized result dict

Adding a new model architecture (e.g. future multimodal thermal-stage model) only
requires registering a new Runner subclass in `RUNNER_REGISTRY` without touching
existing runners or `ModelManager`.
"""
import gc
import json
import math
import os
import struct
import time
import ulab.numpy as np
import nncase_runtime as nn

from preprocess import preprocess_imagenet, preprocess_unit01

FLOAT32 = np.float32 if hasattr(np, "float32") else getattr(np, "float")
CLASSES = ("NORMAL", "NODAL")


def _ticks():
    return time.ticks_ms() if hasattr(time, "ticks_ms") else int(time.time() * 1000)


def _diff_ms(t0):
    return time.ticks_diff(time.ticks_ms(), t0) if hasattr(time, "ticks_diff") else int(time.time() * 1000) - t0


def _exists(path):
    try:
        os.stat(path)
        return True
    except Exception:
        return False


def _softmax2(l0, l1):
    m = l0 if l0 >= l1 else l1
    p0 = math.exp(l0 - m)
    p1 = math.exp(l1 - m)
    s = p0 + p1
    return (p0 / s, p1 / s)


def _build_result(spec, l0, l1, pre_ms, inf_ms, load_ms=0, extra=None):
    p0, p1 = _softmax2(l0, l1)
    pred_idx = 1 if l1 >= l0 else 0
    res = {
        "model_id": spec["id"],
        "model_title": spec["title"],
        "runner": spec["runner"],
        "input_contract": spec["input_contract"],
        "quant_type": spec["quant_type"],
        "kmodel_bytes": spec["kmodel_bytes"],
        "predicted_class": CLASSES[pred_idx],
        "scores": {"NORMAL": round(p0, 6), "NODAL": round(p1, 6)},
        "logits": [round(l0, 5), round(l1, 5)],
        "load_ms": load_ms,
        "preprocess_ms": pre_ms,
        "infer_ms": inf_ms,
        "gc_free_bytes": gc.mem_free(),
    }
    if extra:
        res.update(extra)
    return res


def _extract_well_key(track_id):
    """Extract canonical well key (`Class/Experiment/Well` or `Experiment/Well`) from track_id."""
    if not track_id:
        return ""
    parts = [p for p in str(track_id).strip("/").split("/") if p]
    if len(parts) >= 4:
        return "/".join(parts[:3])
    if len(parts) >= 3:
        return "/".join(parts[:2])
    return str(track_id)


def _extract_short_well_key(track_id):
    if not track_id:
        return ""
    parts = [p for p in str(track_id).strip("/").split("/") if p]
    if len(parts) >= 4:
        return parts[1] + "/" + parts[2]
    if len(parts) >= 3:
        return parts[0] + "/" + parts[1]
    return ""


class BaseRunner:
    """Common minimal interface for all K230 model runners."""

    runner_name = "base"

    def __init__(self, spec, demo_dir="/sdcard/embryo_demo", log_fn=None):
        self.spec = spec
        self.demo_dir = demo_dir.rstrip("/")
        self.log_fn = log_fn
        self._loaded = False

    def log(self, msg):
        text = str(msg)
        if self.log_fn:
            self.log_fn(text)
        else:
            print("BOARD_LOG " + text)

    def is_loaded(self):
        return self._loaded

    def load(self):
        raise NotImplementedError

    def unload(self):
        raise NotImplementedError

    def infer(self, req):
        raise NotImplementedError


class SingleFrameRunner(BaseRunner):
    """Legacy monolithic single-frame kmodel (`single.kmodel`, ImageNet norm, 2 inputs)."""

    runner_name = "single"

    def __init__(self, spec, demo_dir="/sdcard/embryo_demo", log_fn=None):
        super().__init__(spec, demo_dir=demo_dir, log_fn=log_fn)
        self.kpu = None

    def load(self):
        if self._loaded and self.kpu is not None:
            return 0
        t0 = _ticks()
        kpu = nn.kpu()
        kpu.load_kmodel(self.spec["kmodel_path"])
        load_ms = _diff_ms(t0)
        self.kpu = kpu
        self._loaded = True
        return load_ms

    def unload(self):
        if self.kpu is not None:
            del self.kpu
            self.kpu = None
        self._loaded = False
        nn.shrink_memory_pool()
        gc.collect()

    def infer(self, req):
        frame_paths = req["frame_paths"]
        if not frame_paths:
            raise ValueError("single 模型缺少输入图像路径")
        use_paths = frame_paths[-1:]
        cur_time = float(req["current_time_days"])

        self.log("开始单帧 ImageNet 预处理 (1 帧)...")
        t_pre = _ticks()
        img_np = preprocess_imagenet(use_paths, base_dir=self.demo_dir)
        cur_np = np.array([cur_time], dtype=FLOAT32).reshape((1, 1))
        pre_ms = _diff_ms(t_pre)
        self.log("预处理完成 ({} ms)，执行单帧 K230 推理...".format(pre_ms))

        t_inf = _ticks()
        self.kpu.set_input_tensor(0, nn.from_numpy(img_np))
        self.kpu.set_input_tensor(1, nn.from_numpy(cur_np))
        self.kpu.run()
        out = self.kpu.get_output_tensor(0).to_numpy().reshape((2,))
        inf_ms = _diff_ms(t_inf)

        l0, l1 = float(out[0]), float(out[1])
        del out, img_np, cur_np
        gc.collect()
        return _build_result(self.spec, l0, l1, pre_ms, inf_ms)


class Window4GruRunner(BaseRunner):
    """Legacy monolithic 4-frame kmodel (`gru_dt.kmodel`, ImageNet norm, 3 inputs)."""

    runner_name = "gru_dt"

    def __init__(self, spec, demo_dir="/sdcard/embryo_demo", log_fn=None):
        super().__init__(spec, demo_dir=demo_dir, log_fn=log_fn)
        self.kpu = None

    def load(self):
        if self._loaded and self.kpu is not None:
            return 0
        t0 = _ticks()
        kpu = nn.kpu()
        kpu.load_kmodel(self.spec["kmodel_path"])
        load_ms = _diff_ms(t0)
        self.kpu = kpu
        self._loaded = True
        return load_ms

    def unload(self):
        if self.kpu is not None:
            del self.kpu
            self.kpu = None
        self._loaded = False
        nn.shrink_memory_pool()
        gc.collect()

    def infer(self, req):
        frame_paths = req["frame_paths"]
        if len(frame_paths) != 4:
            raise ValueError("gru_dt 模型需要 4 帧图像，实际收到: {}".format(len(frame_paths)))
        metadata_4x3 = req.get("metadata")
        if metadata_4x3 is None:
            raise ValueError("gru_dt 模型缺少 metadata_4x3")
        cur_time = float(req["current_time_days"])

        self.log("开始四帧 ImageNet 预处理 (4 帧)...")
        t_pre = _ticks()
        img_np = preprocess_imagenet(frame_paths, base_dir=self.demo_dir)
        cur_np = np.array([cur_time], dtype=FLOAT32).reshape((1, 1))
        flat_meta = [float(v) for row in metadata_4x3 for v in row]
        meta_np = np.array(flat_meta, dtype=FLOAT32).reshape((1, 4, 3))
        pre_ms = _diff_ms(t_pre)
        self.log("预处理完成 ({} ms)，执行四帧整包 K230 推理...".format(pre_ms))

        t_inf = _ticks()
        self.kpu.set_input_tensor(0, nn.from_numpy(img_np))
        self.kpu.set_input_tensor(1, nn.from_numpy(cur_np))
        self.kpu.set_input_tensor(2, nn.from_numpy(meta_np))
        self.kpu.run()
        out = self.kpu.get_output_tensor(0).to_numpy().reshape((2,))
        inf_ms = _diff_ms(t_inf)

        l0, l1 = float(out[0]), float(out[1])
        del out, img_np, cur_np, meta_np
        gc.collect()
        return _build_result(self.spec, l0, l1, pre_ms, inf_ms)


class SplitStreamGruRunner(BaseRunner):
    """Decoupled split streaming runner (`cnn.kmodel` + 5KB well baseline + `gru_head_stream.kmodel`).

    Key properties:
      - In-graph Per-Crop Z-Score -> uses `preprocess_unit01` (pixel / 255.0 only)
      - Strictly causal well early baseline subtraction: delta_f = f_t - f_well_early
      - Per-frame 1280-D feature cache (avoids recomputing repeated frames on K230)
      - Supports both 1-frame fast streaming (`step_mode="single"` or 1 frame) and
        4-frame windowed streaming (`step_mode="window"` with 4 frames, compatible with WebUI)
    """

    runner_name = "split_stream"

    def __init__(self, spec, demo_dir="/sdcard/embryo_demo", log_fn=None):
        super().__init__(spec, demo_dir=demo_dir, log_fn=log_fn)
        self.cnn_kpu = None
        self.head_kpu = None
        self.feat_dim = int(spec.get("feat_dim", 1280))
        self.hidden_dim = int(spec.get("hidden_dim", 64))
        self.max_feat_cache = int(spec.get("max_feat_cache", 16))
        self._baseline_index = {}
        self._baseline_cache = {}
        self._feat_cache = {}
        self._feat_cache_order = []
        self._hidden_states = {}
        self._load_baseline_index()

    def _load_baseline_index(self):
        idx_path = self.spec.get("baseline_index_path")
        if idx_path and _exists(idx_path):
            try:
                with open(idx_path, "r") as f:
                    raw = json.loads(f.read())
                self._baseline_index = raw.get("wells", raw) if isinstance(raw, dict) else {}
            except Exception as exc:
                self.log("读取早帧基线索引失败: " + repr(exc))
                self._baseline_index = {}

    def load(self):
        if self._loaded and self.cnn_kpu is not None and self.head_kpu is not None:
            return 0
        t0 = _ticks()
        cnn = nn.kpu()
        cnn.load_kmodel(self.spec["cnn_kmodel_path"])
        head = nn.kpu()
        head.load_kmodel(self.spec["head_kmodel_path"])
        load_ms = _diff_ms(t0)
        self.cnn_kpu = cnn
        self.head_kpu = head
        self._loaded = True
        return load_ms

    def unload(self):
        if self.head_kpu is not None:
            del self.head_kpu
            self.head_kpu = None
        if self.cnn_kpu is not None:
            del self.cnn_kpu
            self.cnn_kpu = None
        self._loaded = False
        self._feat_cache = {}
        self._feat_cache_order = []
        self._hidden_states = {}
        nn.shrink_memory_pool()
        gc.collect()

    def reset_stream(self, track_id=None):
        if track_id is None:
            self._hidden_states = {}
        else:
            self._hidden_states.pop(str(track_id), None)

    def _get_well_baseline(self, track_id, well_key=None):
        candidates = []
        if well_key:
            candidates.append(str(well_key))
        wk = _extract_well_key(track_id)
        if wk:
            candidates.append(wk)
        swk = _extract_short_well_key(track_id)
        if swk:
            candidates.append(swk)

        for key in candidates:
            if key in self._baseline_cache:
                return self._baseline_cache[key], key
            rel = self._baseline_index.get(key)
            if rel:
                base_dir = self.spec.get("model_dir", self.demo_dir)
                full = rel if rel.startswith("/") else (base_dir.rstrip("/") + "/" + rel)
                if _exists(full):
                    with open(full, "rb") as f:
                        buf = f.read()
                    vals = struct.unpack("<{}f".format(self.feat_dim), buf)
                    arr = np.array(vals, dtype=FLOAT32).reshape((self.feat_dim,))
                    self._baseline_cache[key] = arr
                    return arr, key

        self.log("提示: 未匹配到孔级早帧基线 (track_id={})，回退零基线".format(track_id))
        return np.zeros((self.feat_dim,), dtype=FLOAT32), None

    def _extract_feature(self, frame_path, cache_key=None):
        if cache_key and cache_key in self._feat_cache:
            return self._feat_cache[cache_key], 0, 0, True

        t_pre = _ticks()
        img_np = preprocess_unit01([frame_path], base_dir=self.demo_dir)
        pre_ms = _diff_ms(t_pre)

        t_inf = _ticks()
        self.cnn_kpu.set_input_tensor(0, nn.from_numpy(img_np))
        self.cnn_kpu.run()
        feat = self.cnn_kpu.get_output_tensor(0).to_numpy().copy().reshape((self.feat_dim,))
        inf_ms = _diff_ms(t_inf)

        del img_np
        gc.collect()

        if cache_key:
            self._feat_cache[cache_key] = feat
            self._feat_cache_order.append(cache_key)
            while len(self._feat_cache_order) > self.max_feat_cache:
                old_k = self._feat_cache_order.pop(0)
                self._feat_cache.pop(old_k, None)
        return feat, pre_ms, inf_ms, False

    def _step_head(self, delta_feat, dt_hours, h_prev):
        df_np = delta_feat.reshape((1, self.feat_dim))
        dt_np = np.array([float(dt_hours)], dtype=FLOAT32).reshape((1, 1))
        self.head_kpu.set_input_tensor(0, nn.from_numpy(df_np))
        self.head_kpu.set_input_tensor(1, nn.from_numpy(dt_np))
        self.head_kpu.set_input_tensor(2, nn.from_numpy(h_prev))
        self.head_kpu.run()
        logits = self.head_kpu.get_output_tensor(0).to_numpy().copy().reshape((2,))
        h_next = self.head_kpu.get_output_tensor(1).to_numpy().copy().reshape((1, self.hidden_dim))
        del df_np, dt_np
        return logits, h_next

    def _compute_dt_list(self, n_frames, req):
        if req.get("dt_hours_list") is not None:
            return [float(v) for v in req["dt_hours_list"]]
        meta = req.get("metadata")
        if meta is not None and len(meta) == n_frames:
            dts = [0.0]
            for i in range(1, n_frames):
                dts.append(float(meta[i][1]))
            return dts
        return [float(req.get("dt_hours", 0.0)) if i == 0 else 0.0 for i in range(n_frames)]

    def infer(self, req):
        frame_paths = req["frame_paths"]
        if not frame_paths:
            raise ValueError("split_stream 模型缺少输入图像路径")

        step_mode = req.get("step_mode") or self.spec.get("default_step_mode", "auto")
        if step_mode == "single_last":
            use_paths = frame_paths[-1:]
            frame_keys = (req.get("frame_keys") or [None] * len(frame_paths))[-1:]
        else:
            use_paths = frame_paths
            frame_keys = req.get("frame_keys") or [None] * len(use_paths)

        track_id = req.get("track_id")
        well_ref, matched_well = self._get_well_baseline(track_id, req.get("well_key"))

        # Stateful streaming if caller passes 1 frame with keep_state=True;
        # Stateless per-window rollout (from h0=0) when evaluating a multi-frame window.
        keep_state = bool(req.get("keep_state", len(use_paths) == 1))
        if keep_state and track_id and str(track_id) in self._hidden_states:
            h = self._hidden_states[str(track_id)]
        else:
            h = np.zeros((1, self.hidden_dim), dtype=FLOAT32)

        dts = self._compute_dt_list(len(use_paths), req)
        total_pre_ms = 0
        total_cnn_ms = 0
        total_head_ms = 0
        cache_hits = 0
        logits = None

        self.log(
            "开始拆分流式推理 ({} 帧, baseline={})...".format(
                len(use_paths), matched_well or "zero_fallback"
            )
        )
        for i, fpath in enumerate(use_paths):
            ckey = frame_keys[i] if i < len(frame_keys) else None
            if len(use_paths) > 1:
                self.log("拆分流式进度 {}/{}: 开始 CNN 特征编码...".format(i + 1, len(use_paths)))
            feat, p_ms, c_ms, hit = self._extract_feature(fpath, cache_key=ckey)
            total_pre_ms += p_ms
            total_cnn_ms += c_ms
            if hit:
                cache_hits += 1
            delta_f = feat - well_ref
            t_h = _ticks()
            logits, h = self._step_head(delta_f, dts[i], h)
            h_ms = _diff_ms(t_h)
            total_head_ms += h_ms
            del delta_f
            if len(use_paths) > 1:
                self.log(
                    "拆分流式进度 {}/{}: cnn={}ms{} head={}ms".format(
                        i + 1, len(use_paths), c_ms, "(cache)" if hit else "", h_ms
                    )
                )

        if keep_state and track_id:
            self._hidden_states[str(track_id)] = h

        l0, l1 = float(logits[0]), float(logits[1])
        del logits
        gc.collect()
        return _build_result(
            self.spec,
            l0,
            l1,
            total_pre_ms,
            total_cnn_ms + total_head_ms,
            extra={
                "cnn_ms": total_cnn_ms,
                "head_ms": total_head_ms,
                "frames_evaluated": len(use_paths),
                "feature_cache_hits": cache_hits,
                "matched_well_baseline": matched_well,
            },
        )


class MultimodalStageRunner(BaseRunner):
    """Decoupled multimodal thermal-developmental runner (`cnn_stage.kmodel` + `gru_temp_head_stream.kmodel`).

    Combines:
      - In-graph Per-Crop Z-Score + Pre-LN visual encoder (`cnn_stage.kmodel`)
      - Strictly causal 5KB well early baseline subtraction (`delta_f = f_ln_t - f_well_early_ln`)
      - Decoupled visual streaming LN-GRU (`gru_temp_head_stream.kmodel`, zero temp/time inputs)
      - Sharpe-Schoolfield biophysical thermal curve s_env(T, t) + heteroscedastic sigma + Track-2 prototypes
    """

    runner_name = "multimodal_stage"

    def __init__(self, spec, demo_dir="/sdcard/embryo_demo", log_fn=None):
        super().__init__(spec, demo_dir=demo_dir, log_fn=log_fn)
        self.cnn_kpu = None
        self.head_kpu = None
        self.feat_dim = int(spec.get("feat_dim", 1280))
        self.hidden_dim = int(spec.get("hidden_dim", 64))
        self.max_feat_cache = int(spec.get("max_feat_cache", 16))
        self._baseline_index = {}
        self._baseline_cache = {}
        self._feat_cache = {}
        self._feat_cache_order = []
        self._hidden_states = {}
        self._ss = spec.get("sharpe_schoolfield") or {
            "r_ref": 0.980266,
            "Ea_eV": 0.967865,
            "Eh_eV": 2.180156,
            "Th_C": 34.8213,
            "T_ref_K": 299.15,
            "kB_eV_per_K": 8.617333262e-05,
        }
        self._sigma = spec.get("uncertainty_band") or {
            "sigma_min": 0.35,
            "c0": -0.362127,
            "c1_stage_per_24h": 1.007776,
            "c2_temp_per_10C": 0.643447,
        }
        proto_cfg = spec.get("track2_prototypes") or {}
        self._proto_bin_w = float(proto_cfg.get("bin_width_h", 2.0))
        self._proto_max_s = float(proto_cfg.get("max_stage_h", 42.0))
        self._proto_p95 = float(proto_cfg.get("global_p95_cos_dist", 0.04217))
        self._prototypes = proto_cfg.get("prototypes") or []
        self._load_baseline_index()

    def _load_baseline_index(self):
        idx_path = self.spec.get("baseline_index_path")
        if idx_path and _exists(idx_path):
            try:
                with open(idx_path, "r") as f:
                    raw = json.loads(f.read())
                self._baseline_index = raw.get("wells", raw) if isinstance(raw, dict) else {}
            except Exception as exc:
                self.log("读取多模态早帧基线索引失败: " + repr(exc))
                self._baseline_index = {}

    def load(self):
        if self._loaded and self.cnn_kpu is not None and self.head_kpu is not None:
            return 0
        t0 = _ticks()
        cnn = nn.kpu()
        cnn.load_kmodel(self.spec["cnn_kmodel_path"])
        head = nn.kpu()
        head.load_kmodel(self.spec["head_kmodel_path"])
        load_ms = _diff_ms(t0)
        self.cnn_kpu = cnn
        self.head_kpu = head
        self._loaded = True
        return load_ms

    def unload(self):
        if self.head_kpu is not None:
            del self.head_kpu
            self.head_kpu = None
        if self.cnn_kpu is not None:
            del self.cnn_kpu
            self.cnn_kpu = None
        self._loaded = False
        self._feat_cache = {}
        self._feat_cache_order = []
        self._hidden_states = {}
        nn.shrink_memory_pool()
        gc.collect()

    def _get_well_baseline(self, track_id, well_key=None):
        candidates = []
        if well_key:
            candidates.append(str(well_key))
        wk = _extract_well_key(track_id)
        if wk:
            candidates.append(wk)
        swk = _extract_short_well_key(track_id)
        if swk:
            candidates.append(swk)
        for key in candidates:
            if key in self._baseline_cache:
                return self._baseline_cache[key], key
            rel = self._baseline_index.get(key)
            if rel:
                base_dir = self.spec.get("model_dir", self.demo_dir)
                full = rel if rel.startswith("/") else (base_dir.rstrip("/") + "/" + rel)
                if _exists(full):
                    with open(full, "rb") as f:
                        buf = f.read()
                    vals = struct.unpack("<{}f".format(self.feat_dim), buf)
                    arr = np.array(vals, dtype=FLOAT32).reshape((self.feat_dim,))
                    self._baseline_cache[key] = arr
                    return arr, key
        self.log("提示: 未匹配到多模态早帧基线 (track_id={})，回退零基线".format(track_id))
        return np.zeros((self.feat_dim,), dtype=FLOAT32), None

    def _extract_feature(self, frame_path, cache_key=None):
        if cache_key and cache_key in self._feat_cache:
            return self._feat_cache[cache_key], 0, 0, True
        t_pre = _ticks()
        img_np = preprocess_unit01([frame_path], base_dir=self.demo_dir)
        pre_ms = _diff_ms(t_pre)
        t_inf = _ticks()
        self.cnn_kpu.set_input_tensor(0, nn.from_numpy(img_np))
        self.cnn_kpu.run()
        feat_ln = self.cnn_kpu.get_output_tensor(0).to_numpy().copy().reshape((self.feat_dim,))
        inf_ms = _diff_ms(t_inf)
        del img_np
        gc.collect()
        if cache_key:
            self._feat_cache[cache_key] = feat_ln
            self._feat_cache_order.append(cache_key)
            while len(self._feat_cache_order) > self.max_feat_cache:
                old_k = self._feat_cache_order.pop(0)
                self._feat_cache.pop(old_k, None)
        return feat_ln, pre_ms, inf_ms, False

    def _step_head(self, delta_feat, h_prev):
        df_np = delta_feat.reshape((1, self.feat_dim))
        self.head_kpu.set_input_tensor(0, nn.from_numpy(df_np))
        self.head_kpu.set_input_tensor(1, nn.from_numpy(h_prev))
        self.head_kpu.run()
        s_vis = float(self.head_kpu.get_output_tensor(0).to_numpy().reshape((1,))[0])
        s_aux = float(self.head_kpu.get_output_tensor(1).to_numpy().reshape((1,))[0])
        z_norm = self.head_kpu.get_output_tensor(2).to_numpy().copy().reshape((self.hidden_dim,))
        h_next = self.head_kpu.get_output_tensor(3).to_numpy().copy().reshape((1, self.hidden_dim))
        del df_np
        return s_vis, s_aux, z_norm, h_next

    def _sharpe_rate(self, temp_c):
        ss = self._ss
        tk = float(temp_c) + 273.15
        th_k = float(ss["Th_C"]) + 273.15
        kb = float(ss["kB_eV_per_K"])
        num = float(ss["r_ref"]) * math.exp((float(ss["Ea_eV"]) / kb) * (1.0 / float(ss["T_ref_K"]) - 1.0 / tk))
        den = 1.0 + math.exp((float(ss["Eh_eV"]) / kb) * (1.0 / th_k - 1.0 / tk))
        return num / den

    def _sigma_at(self, temp_c, s_env):
        sg = self._sigma
        raw = float(sg["c0"]) + float(sg["c1_stage_per_24h"]) * (s_env / 24.0) + float(sg["c2_temp_per_10C"]) * ((float(temp_c) - 26.0) / 10.0)
        softplus = math.log(1.0 + math.exp(raw)) if raw < 20.0 else raw
        return float(sg["sigma_min"]) + softplus

    def _proto_cos_dist(self, z_norm, stage_h):
        if not self._prototypes:
            return None
        n_bins = len(self._prototypes)
        s_clamped = max(0.0, min(self._proto_max_s - 1e-4, float(stage_h)))
        b = int(math.floor(s_clamped / self._proto_bin_w))
        if b < 0:
            b = 0
        elif b >= n_bins:
            b = n_bins - 1
        proto = self._prototypes[b]
        dot = 0.0
        for i in range(self.hidden_dim):
            dot += float(z_norm[i]) * float(proto[i])
        d = 1.0 - dot
        return 0.0 if d < 0.0 else (2.0 if d > 2.0 else d)

    def infer(self, req):
        frame_paths = req["frame_paths"]
        if not frame_paths:
            raise ValueError("multimodal_stage 模型缺少输入图像路径")
        step_mode = req.get("step_mode") or self.spec.get("default_step_mode", "auto")
        if step_mode == "single_last":
            use_paths = frame_paths[-1:]
            frame_keys = (req.get("frame_keys") or [None] * len(frame_paths))[-1:]
        else:
            use_paths = frame_paths
            frame_keys = req.get("frame_keys") or [None] * len(use_paths)

        track_id = req.get("track_id")
        temp_c = float(req.get("temp_c", self.spec.get("default_temp_c", 28.0)))
        t_elapsed_h = float(req.get("current_time_days", 0.0)) * 24.0
        well_ref, matched_well = self._get_well_baseline(track_id, req.get("well_key"))

        keep_state = bool(req.get("keep_state", len(use_paths) == 1))
        if keep_state and track_id and str(track_id) in self._hidden_states:
            h = self._hidden_states[str(track_id)]
        else:
            h = np.zeros((1, self.hidden_dim), dtype=FLOAT32)

        total_pre_ms = 0
        total_cnn_ms = 0
        total_head_ms = 0
        cache_hits = 0
        s_vis = 0.0
        s_aux = 0.0
        z_norm = None

        self.log(
            "开始多模态解耦流式推理 ({} 帧, T={:.1f}C, baseline={})...".format(
                len(use_paths), temp_c, matched_well or "zero_fallback"
            )
        )
        for i, fpath in enumerate(use_paths):
            ckey = frame_keys[i] if i < len(frame_keys) else None
            if len(use_paths) > 1:
                self.log("多模态进度 {}/{}: 开始 CNN 特征编码...".format(i + 1, len(use_paths)))
            feat_ln, p_ms, c_ms, hit = self._extract_feature(fpath, cache_key=ckey)
            total_pre_ms += p_ms
            total_cnn_ms += c_ms
            if hit:
                cache_hits += 1
            delta_f = feat_ln - well_ref
            t_h = _ticks()
            s_vis, s_aux, z_norm, h = self._step_head(delta_f, h)
            h_ms = _diff_ms(t_h)
            total_head_ms += h_ms
            del delta_f
            if len(use_paths) > 1:
                self.log(
                    "多模态进度 {}/{}: stage_vis={:.2f}h cnn={}ms{} head={}ms".format(
                        i + 1, len(use_paths), s_vis, c_ms, "(cache)" if hit else "", h_ms
                    )
                )

        if keep_state and track_id:
            self._hidden_states[str(track_id)] = h

        rate = self._sharpe_rate(temp_c)
        s_env = 1.0 + rate * t_elapsed_h
        residual_h = s_vis - s_env
        sigma_h = self._sigma_at(temp_c, s_env)
        z_score = abs(residual_h) / max(sigma_h, 1e-4)
        cos_dist = self._proto_cos_dist(z_norm, s_vis) if z_norm is not None else None
        # Convert anomaly z-score into a standardized 2-logit score [normal_logit, alert_logit] for WebUI compatibility
        alert_logit = round(z_score - 2.0, 5)
        normal_logit = round(2.0 - z_score, 5)
        gc.collect()
        return _build_result(
            self.spec,
            normal_logit,
            alert_logit,
            total_pre_ms,
            total_cnn_ms + total_head_ms,
            extra={
                "cnn_ms": total_cnn_ms,
                "head_ms": total_head_ms,
                "frames_evaluated": len(use_paths),
                "feature_cache_hits": cache_hits,
                "matched_well_baseline": matched_well,
                "multimodal": {
                    "temp_c": round(temp_c, 2),
                    "t_elapsed_h": round(t_elapsed_h, 3),
                    "rate_sharpe": round(rate, 4),
                    "stage_vis_h": round(s_vis, 4),
                    "stage_aux_h": round(s_aux, 4),
                    "stage_env_h": round(s_env, 4),
                    "residual_h": round(residual_h, 4),
                    "sigma_h": round(sigma_h, 4),
                    "z_score": round(z_score, 4),
                    "proto_cos_dist": round(cos_dist, 5) if cos_dist is not None else None,
                    "proto_p95": round(self._proto_p95, 5),
                },
            },
        )


RUNNER_REGISTRY = {
    "single": SingleFrameRunner,
    "gru_dt": Window4GruRunner,
    "split_stream": SplitStreamGruRunner,
    "multimodal_stage": MultimodalStageRunner,
}
