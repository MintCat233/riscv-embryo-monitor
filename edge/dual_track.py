"""Dual-Track Multimodal Cross-Check Engine (Pure PyTorch CPU, zero ORT dependency).

Provides unified local inference for:
  - Track A (`v2_mobilenet_distilled`): De-shortcut distilled MobileNetV2 + 5KB well early
    baseline subtraction + streaming LayerNorm-GRU (Normal vs Nodal).
  - Track B (`multimodal_mobilenet_v2_distilled`): 10-Temperature distilled MobileNetV2 +
    Pre-LN well early baseline subtraction + decoupled streaming LN-GRU + Sharpe-Schoolfield
    nonlinear thermal clock + heteroscedastic sigma + Track-2 stage prototype bank.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2

from k230_board import continuous_alarm


KB_EV_PER_K = 8.617333262e-5
CLASSES = ("NORMAL", "NODAL")


def _extract_well_keys(track_id: str) -> list[str]:
    parts = [p for p in str(track_id or "").strip("/").split("/") if p]
    out: list[str] = []
    if len(parts) >= 4:
        out.append("/".join(parts[:3]))
        out.append(f"{parts[1]}/{parts[2]}")
    elif len(parts) >= 3:
        out.append("/".join(parts[:2]))
        out.append(f"{parts[0]}/{parts[1]}")
    return out


def _preprocess_unit01(image_path: Path) -> torch.Tensor:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w == 224 and h == 224:
            crop = rgb
        else:
            if h <= w:
                nh, nw = 232, int(round(w * 232.0 / h))
            else:
                nw, nh = 232, int(round(h * 232.0 / w))
            resized = rgb.resize((nw, nh), Image.BILINEAR)
            top, left = (nh - 224) // 2, (nw - 224) // 2
            crop = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(crop, dtype=np.float32) / 255.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)


def _per_crop_zscore(x01: torch.Tensor) -> torch.Tensor:
    mu = x01.mean(dim=(2, 3), keepdim=True)
    sd = torch.sqrt(((x01 - mu) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-8).clamp(min=1e-4)
    return (x01 - mu) / sd


def _prenorm_feat(f: torch.Tensor) -> torch.Tensor:
    mu = f.mean(dim=-1, keepdim=True)
    sd = torch.sqrt(((f - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=1e-4)
    return (f - mu) / sd


class _TrackABinaryHead(nn.Module):
    def __init__(self, feat_dim: int = 1280, hidden_dim: int = 64):
        super().__init__()
        self.ln = nn.LayerNorm(feat_dim)
        self.gru = nn.GRU(feat_dim + 1, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, delta_seq: torch.Tensor, dt_seq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.ln(delta_seq), dt_seq], dim=-1)
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class _TrackBMultimodalHead(nn.Module):
    def __init__(self, feat_dim: int = 1280, proj_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(proj_dim, hidden_dim, batch_first=True)
        self.head_seq = nn.Linear(hidden_dim, 1)
        self.head_frame = nn.Linear(proj_dim, 1)

    def forward(self, delta_seq: torch.Tensor):
        z_in = self.proj(delta_seq)
        out, _ = self.gru(z_in)
        stage_seq = self.head_seq(out[:, -1, :]).squeeze(-1)
        stage_aux = self.head_frame(z_in[:, -1, :]).squeeze(-1)
        state_norm = F.normalize(out[:, -1, :], dim=-1, eps=1e-6)
        return stage_seq, stage_aux, state_norm


def describe_screening(morph_alert, tempo_alert, mode, eligible):
    if morph_alert and tempo_alert:
        quadrant, title = "compound_high_risk", "两轨均触发，请复核"
    elif morph_alert:
        quadrant, title = "latent_morph_defect", "轨道 A 形态预警"
    elif tempo_alert:
        quadrant, title = "tempo_or_thermal_alert", "轨道 B 序列预警"
    else:
        quadrant, title = "healthy", "本次筛查未触发报警"
    if mode == "ensemble_dense":
        detail = "轨道 B 综合节律与阶段原型。"
    else:
        detail = "轨道 B 仅筛查节律，未评估阶段原型。"
    if eligible < 3:
        detail += "有效帧不足三帧，暂不能判定节律。"
        if not morph_alert and not tempo_alert:
            title = "节律判定待补帧"
    return quadrant, title, detail


def has_thermal_clock(sample):
    # Relative timestamps in the phenotype archive start at the first stored
    # image, not at 1 hpf. A temperature slider cannot supply a time origin.
    if "time_origin_hpf" in sample:
        return sample["time_origin_hpf"] == 1.0
    return sample.get("dataset_kind") == "multimodal" and "temp_c" in sample


def scope_diagnosis(result, sample):
    """Keep out-of-domain diagnostics visible without issuing a cross-task verdict."""
    a, b, diag = result["track_a"], result["track_b"], result["diagnosis"]
    if sample.get("dataset_kind") == "multimodal" and not a["matched_well_baseline"]:
        diag.update(morph_alert=None, quadrant="tempo_only",
                    title="节律预警" if diag["tempo_alert"] else "节律筛查未报警")
    if not has_thermal_clock(sample) or (b.get("eligible_frames") or 0) < 3:
        b.update(simulation_alert=b["alert_triggered"], alert_triggered=None)
        reason = "缺少受精时间锚点" if not has_thermal_clock(sample) else "有效帧不足三帧"
        diag.update(tempo_alert=None, quadrant="morph_only",
                    title="形态预警" if diag["morph_alert"] else "形态筛查未报警",
                    action=reason + "，轨道 B 不参与判定。")
        if diag["morph_alert"] is None:
            diag.update(quadrant="insufficient", title="两轨均缺少有效输入")
    return result


class DualTrackEngine:
    """Lazy-loading local PyTorch dual-track cross-check engine."""

    def __init__(self, repo_root: Path | None = None, config: dict | None = None):
        self.repo_root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.config = config or {}
        self.paths = self._discover_paths()
        self._loaded = False
        self._a_backbone: nn.Module | None = None
        self._a_head: _TrackABinaryHead | None = None
        self._a_tcal: float = 1.0
        self._a_baselines: dict[str, np.ndarray] = {}
        self._b_backbone: nn.Module | None = None
        self._b_head: _TrackBMultimodalHead | None = None
        self._b_card: dict = {}
        self._b_baselines: dict[str, np.ndarray] = {}
        self._b_protos: np.ndarray | None = None
        self._feat_cache_a: dict[str, np.ndarray] = {}
        self._feat_cache_b: dict[str, np.ndarray] = {}

    def _discover_paths(self) -> dict[str, Path | None]:
        r = self.repo_root
        dt_cfg = self.config.get("dual_track", {}) if isinstance(self.config, dict) else {}

        def pick(key: str, default_rel: str) -> Path | None:
            raw = dt_cfg.get(key)
            p = Path(raw).resolve() if raw else (r / default_rel)
            return p if p.exists() else None

        return {
            "a_backbone": pick("track_a_backbone", "models/track_a/best.pt"),
            "a_head": pick("track_a_head", "models/track_a/stream_ln_gru_best.pt"),
            "a_baselines": pick("track_a_baselines", "models/track_a/well_baselines/baseline_index.json"),
            "b_backbone": pick("track_b_backbone", "models/track_b/backbone_best.pt"),
            "b_head": pick("track_b_head", "models/track_b/head_best.pt"),
            "b_card": pick("track_b_card", "models/track_b/model_card.json"),
            "b_baselines": pick("track_b_baselines", "models/track_b/well_baselines/baseline_index.json"),
        }

    def is_available(self) -> bool:
        req = ("a_backbone", "a_head", "b_backbone", "b_head", "b_card")
        return all(self.paths.get(k) is not None for k in req)

    def info(self) -> dict:
        return {
            "available": self.is_available(),
            "loaded": self._loaded,
            "default_temp_c": 28.0,
            "temp_range_c": [18.0, 36.0],
            "track_a": {
                "id": "v2_mobilenet_distilled",
                "title": "轨道 A · 去捷径蒸馏表型模型（Normal vs Nodal）",
                "official_test_macro_f1_pct": None,
                "a001_challenge_hits": None,
                "demo_102_windows_acc": None,
                "k230_total_mb": None,
            },
            "track_b": {
                "id": "multimodal_mobilenet_v2_distilled",
                "title": "轨道 B · 10 温度多模态发育时钟（Sharpe-Schoolfield）",
                "loto_10fold_mae_h": None,
                "loto_eat_mae_h": None,
                "loto_notemp_mae_h": None,
                "arrest_6h_auc": None,
                "delay_05x_auc": None,
                "shortcut_counterproof_arrest_auc": None,
                "k230_total_mb": None,
            },
            "cross_dataset_evidence": {
                "zero_shot_normal_stage_h": None,
                "zero_shot_nodal_stage_h": None,
                "zero_shot_stage_lag_h": None,
                "summary": "",
            },
        }

    def _load_baseline_dict(self, idx_path: Path | None) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if not idx_path or not idx_path.exists():
            return out
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
        wells = raw.get("wells", raw) if isinstance(raw, dict) else {}
        base_dir = idx_path.parent.parent
        for k, rel in wells.items():
            p = Path(rel) if str(rel).startswith("/") else (base_dir / rel)
            if p.exists():
                out[k] = np.fromfile(p, dtype=np.float32)
        return out

    def ensure_loaded(self):
        if self._loaded:
            return
        if not self.is_available():
            raise RuntimeError("双轨多模态模型权重未就绪，请检查models 目录或 dual_track 配置。")

        # Load Track A (v2_mobilenet_distilled)
        a_bb_raw = torch.load(self.paths["a_backbone"], map_location="cpu", weights_only=False)
        a_sd = {k[len("encoder.net."):]: v for k, v in a_bb_raw["state_dict"].items() if k.startswith("encoder.net.")}
        a_net = mobilenet_v2(weights=None).features.eval()
        a_net.load_state_dict(a_sd, strict=True)
        self._a_backbone = a_net

        a_h_raw = torch.load(self.paths["a_head"], map_location="cpu", weights_only=False)
        a_head = _TrackABinaryHead(int(a_h_raw["feat_dim"]), int(a_h_raw["hidden_dim"])).eval()
        a_head.load_state_dict(a_h_raw["state_dict"], strict=True)
        self._a_head = a_head
        self._a_tcal = float(a_h_raw.get("T_cal", 1.0))
        self._a_baselines = self._load_baseline_dict(self.paths["a_baselines"])

        # Load Track B (multimodal_mobilenet_v2_distilled)
        b_bb_raw = torch.load(self.paths["b_backbone"], map_location="cpu", weights_only=False)
        b_sd = {k[len("features."):]: v for k, v in b_bb_raw["state_dict"].items() if k.startswith("features.")}
        b_net = mobilenet_v2(weights=None).features.eval()
        b_net.load_state_dict(b_sd, strict=True)
        self._b_backbone = b_net

        b_h_raw = torch.load(self.paths["b_head"], map_location="cpu", weights_only=False)
        best_idx = int(b_h_raw.get("best_seed_idx", 0))
        self._b_heads = []
        for state in b_h_raw["state_dicts"]:
            head = _TrackBMultimodalHead(
                feat_dim=int(b_h_raw.get("feat_dim", 1280)),
                proj_dim=int(b_h_raw.get("proj_dim", 128)),
                hidden_dim=int(b_h_raw.get("hidden_dim", 64)),
                dropout=float(b_h_raw.get("dropout", 0.25)),
            ).eval()
            head.load_state_dict(state, strict=True)
            self._b_heads.append(head)
        self._b_head = self._b_heads[best_idx]
        self._early_cutoff = float(b_bb_raw.get("early_hpf_cutoff", 2.5))

        self._b_card = json.loads(self.paths["b_card"].read_text(encoding="utf-8"))
        self._b_protos = np.array(self._b_card["track2_prototypes"]["prototypes"], dtype=np.float32)
        # v0.9.4 predates the export manifest. Bind its verified card to the
        # matching checkpoint pair. Equal head counts alone prove no alignment.
        contract = self._b_card.get("prototype_contract") or {}
        def digest(key):
            return hashlib.sha256(self.paths[key].read_bytes()).hexdigest()

        deployed_card = digest("b_card") == "7e3b60386f325a7acb7b1e99d7a459fde9c6f07a641e0c909e77674ab002da12"
        if deployed_card:
            contract = {
                "source_heads": 3,
                "head_sha256": "ac3932ef4f900a9fd6d6b7503a0032d6d05630d64a4495ccc4d4e3afa219f971",
                "backbone_sha256": "5a84b3c8fe5386d706aabe87faeb1977bb1a360f328a1c0ae36cd6d1be346854",
            }
        self._prototype_matched = (
            contract.get("source_heads") == len(self._b_heads)
            and contract.get("head_sha256") == digest("b_head")
            and contract.get("backbone_sha256") == digest("b_backbone")
        )
        self._continuous_compatible = self._prototype_matched and deployed_card
        self._b_baselines = self._load_baseline_dict(self.paths["b_baselines"])
        self._loaded = True

    def _lookup_baseline(self, store: dict[str, np.ndarray], track_id: str) -> tuple[np.ndarray, str | None]:
        for k in _extract_well_keys(track_id):
            if k in store:
                return store[k], k
        return np.zeros((1280,), dtype=np.float32), None

    def _encode_pair(self, frame_path: Path) -> tuple[np.ndarray, np.ndarray]:
        key = str(frame_path)
        if key in self._feat_cache_a and key in self._feat_cache_b:
            return self._feat_cache_a[key], self._feat_cache_b[key]
        x01 = _preprocess_unit01(frame_path)
        xz = _per_crop_zscore(x01)
        with torch.inference_mode():
            fa = self._a_backbone(xz).mean(dim=(2, 3))[0].numpy().astype(np.float32)
            fb_raw = self._b_backbone(xz).mean(dim=(2, 3))
            fb_ln = _prenorm_feat(fb_raw)[0].numpy().astype(np.float32)
        self._feat_cache_a[key] = fa
        self._feat_cache_b[key] = fb_ln
        return fa, fb_ln

    def _thermal_eval(self, temp_c: float, t_elapsed_h: float, reference_rate=None) -> dict:
        env = self._b_card["environmental_thermal_branch"]
        ss = env["sharpe_schoolfield"]
        tk = temp_c + 273.15
        th_k = float(ss["Th_C"]) + 273.15
        kb = float(ss.get("kB_eV_per_K", KB_EV_PER_K))
        r_ss = float(ss["r_ref"]) * math.exp((float(ss["Ea_eV"]) / kb) * (1.0 / float(ss["T_ref_K"]) - 1.0 / tk)) / (
            1.0 + math.exp((float(ss["Eh_eV"]) / kb) * (1.0 / th_k - 1.0 / tk))
        )
        eat = env["eat_linear"]
        r_eat = max(0.05, float(eat["slope_a_per_C"]) * (temp_c - float(eat["T0_c"])))

        s_env_ss = 1.0 + r_ss * t_elapsed_h
        s_env_eat = 1.0 + r_eat * t_elapsed_h
        s_env_notemp = 1.0 + 1.0 * t_elapsed_h

        rate = r_ss if reference_rate is None else reference_rate
        s_env = 1.0 + rate * t_elapsed_h
        sg = self._b_card["uncertainty_band"]
        raw_sig = float(sg["c0"]) + float(sg["c1_stage_per_24h"]) * (s_env / 24.0) + float(sg["c2_temp_per_10C"]) * (abs(temp_c - 26.0) / 10.0)
        sigma_h = float(sg["sigma_min"]) + (math.log(1.0 + math.exp(raw_sig)) if raw_sig < 20.0 else raw_sig)
        return {
            "rate_sharpe": r_ss,
            "reference_rate": rate,
            "stage_env_h": s_env,
            "rate_eat": r_eat,
            "s_env_sharpe_h": s_env_ss,
            "s_env_eat_h": s_env_eat,
            "s_env_notemp_h": s_env_notemp,
            "sigma_h": sigma_h,
        }

    def _get_or_compute_track_b_baseline(
        self, track_id: str, data_root: Path, early_frames: list[str] | None = None
    ) -> tuple[np.ndarray, str | None]:
        ref_b, matched_b = self._lookup_baseline(self._b_baselines, track_id)
        if matched_b is not None:
            return ref_b, matched_b
        if early_frames:
            feats = []
            for rel in early_frames:
                fp = (data_root / rel).resolve()
                if fp.exists():
                    _, fb = self._encode_pair(fp)
                    feats.append(fb)
            if len(feats) == len(early_frames) and len(feats) >= 3:
                base = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
                return base, track_id
        raise ValueError("轨道 B 缺少匹配基线或至少三张完整早帧，无法评估")

    def _get_locked_alert_rule(self) -> dict:
        """Read locked validation-calibrated alert rule from Track B model_card.json (with safe defaults)."""
        rules = self._b_card.get("locked_alert_rules") or {}
        primary = self._b_card.get("primary_thermal_branch", "sharpe_schoolfield")
        b_rule = (rules.get("per_branch") or {}).get(primary) or {}
        return {
            "warmup_hpf": float(rules.get("warmup_hpf", 2.0)),
            "min_consec_frames": int(rules.get("min_consec_frames", 3)),
            "fixed_raw_tau_h": float(rules.get("fixed_raw_tau_h", 2.0)),
            "tau_raw_val_p95_h": float(b_rule["tau_raw_val_p95_h"]) if "tau_raw_val_p95_h" in b_rule else float(rules.get("fixed_raw_tau_h", 2.0)),
            "tau_z_val_p95": float(b_rule["tau_z_val_p95"]) if "tau_z_val_p95" in b_rule else 2.5,
            "tau_dual_val_p95": float(b_rule["tau_dual_val_p95"]) if "tau_dual_val_p95" in b_rule else 1.0,
            "has_val_calibrated_tau": "tau_dual_val_p95" in b_rule,
        }

    @staticmethod
    def _dense_history(times):
        # The prototype bank was fitted on 6-minute streams starting at 1 hpf.
        return len(times) > 0 and abs(times[0]) <= 1 and all(abs(b - a - 360) <= 1 for a, b in zip(times, times[1:]))

    def evaluate_track_b_features(self, features_ln, times, temp_c, baseline=None):
        """Input is one track of per-frame normalized CNN features, before subtraction."""
        features = np.asarray(features_ln, dtype=np.float32)
        if not len(times) or len(features) != len(times):
            raise ValueError("轨道 B 帧数与时间戳不匹配")
        if self._dense_history(times):
            # Cumulative during early development, frozen thereafter (models.py).
            k = min(len(times), max(3, sum(1 + t / 3600 <= self._early_cutoff for t in times)))
            ref = np.cumsum(features[:k], axis=0) / np.arange(1, k + 1, dtype=np.float32)[:, None]
            delta = features - ref[-1]
            delta[:k] = features[:k] - ref
        else:
            if baseline is None:
                raise ValueError("稀疏窗口缺少早帧基线，无法评估")
            delta = features - baseline
        return self._eval_track_b_sequence_alarm(delta, times, temp_c)

    def _eval_track_b_sequence_alarm(
        self, db: np.ndarray, frame_times_s: list[float], temp_c: float, hpf_init: float = 1.0,
    ) -> dict:
        if (not len(db) or len(frame_times_s) != len(db) or not 18 <= temp_c <= 36
                or not np.isfinite(db).all() or not np.isfinite(frame_times_s).all()
                or frame_times_s[0] < 0 or np.any(np.diff(frame_times_s) <= 0)):
            raise ValueError("轨道 B 需要有效特征和严格递增的非负时间戳")
        rule = self._get_locked_alert_rule()
        p_cfg = self._b_card["track2_prototypes"]
        proto_p95 = max(float(p_cfg["global_p95_cos_dist"]), 1e-3)
        dense = self._dense_history(frame_times_s)
        # Legacy v0.9.4 prototypes correspond to all three checkpoint heads.
        use_proto = dense and self._prototype_matched
        heads = self._b_heads if use_proto else [self._b_head]
        mode = "ensemble_dense" if use_proto else ("tempo_stream" if dense else "tempo_sparse")
        if not use_proto:
            rule.update(tau_raw_val_p95_h=rule["fixed_raw_tau_h"], tau_dual_val_p95=1.0,
                        has_val_calibrated_tau=False)
        with torch.inference_mode():
            x_seq = torch.from_numpy(db).unsqueeze(0)
            stages, aux, states = [], [], []
            for head in heads:
                z_in = head.proj(x_seq)
                aux.append(head.head_frame(z_in)[0, :, 0])
                if dense:
                    out, _ = head.gru(z_in)
                    stages.append(head.head_seq(out)[0, :, 0])
                    states.append(F.normalize(out[0], dim=-1, eps=1e-6))
            s_aux_seq = torch.stack(aux).mean(0).numpy()
            visual = torch.stack(stages).mean(0).numpy() if dense else s_aux_seq
            if use_proto:
                z_norm_seq = F.normalize(torch.stack(states).mean(0), dim=-1, eps=1e-6).numpy()

        profile = None
        if use_proto and self._continuous_compatible and hpf_init == 1.0:
            profile = continuous_alarm.select_profile(
                "ensemble", temp_c, self.config.get("continuous_alarm"),
                self._thermal_eval(temp_c, 0.)["rate_sharpe"])
        state = None
        if profile:
            rule = dict(min_consec_frames=profile["lag_consecutive"], **profile)
        first_alarm = None
        proto_exceedances = 0
        eligible = 0
        triggered_frames = 0
        consec_dual = 0
        consec_raw = 0
        max_consec_dual = 0
        max_consec_raw = 0
        last_step = None

        for i in range(len(db)):
            t_el_h = float(frame_times_s[i]) / 3600.0
            t_hpf = hpf_init + t_el_h
            th = self._thermal_eval(temp_c, t_el_h, profile["rate"] if profile else None)
            s_aux_i = float(s_aux_seq[i])
            s_vis_i = float(visual[i])
            res_i = s_vis_i - th["stage_env_h"]
            z_i = abs(res_i) / max(th["sigma_h"], 1e-4)

            if not math.isfinite(z_i):
                raise ValueError("轨道 B 推理结果无效")
            proto_d = None
            dual_i = z_i / 2.5
            if use_proto:
                stage = min(max(0., th["stage_env_h"]), p_cfg["max_stage_h"] - 1e-4)
                b_idx = min(int(stage / p_cfg["bin_width_h"]), len(self._b_protos) - 1)
                proto_d = float(np.clip(1.0 - np.dot(z_norm_seq[i], self._b_protos[b_idx]), 0, 2))
                dual_i = max(dual_i, proto_d / proto_p95)

            if t_hpf >= rule["warmup_hpf"]:
                eligible += 1
                if use_proto and proto_d > proto_p95:
                    proto_exceedances += 1
                if profile:
                    state = continuous_alarm.update(profile, state, res_i, proto_d / proto_p95)
                    consec_raw, consec_dual = max(state[2], state[3]), state[4]
                else:
                    consec_dual = consec_dual + 1 if dual_i > rule["tau_dual_val_p95"] else 0
                    consec_raw = consec_raw + 1 if abs(res_i) > rule["tau_raw_val_p95_h"] else 0
                if consec_dual > max_consec_dual:
                    max_consec_dual = consec_dual
                if consec_raw > max_consec_raw:
                    max_consec_raw = consec_raw
            else:
                consec_dual = 0
                consec_raw = 0

            fired = (continuous_alarm.triggered(profile, state) if profile else
                     max(consec_dual, consec_raw) >= rule["min_consec_frames"])
            if fired:
                triggered_frames += 1
                if first_alarm is None:
                    first_alarm = i
            last_step = {
                "alarm_mode": mode,
                "postprocessing": profile["source"] if profile else "legacy",
                "smoothed_residual_h": state[0] if state else None,
                "prototype_enabled": use_proto,
                "proto_exceedances": proto_exceedances,
                "first_alarm_index": first_alarm,
                "eligible_frames": eligible,
                "triggered_frames": triggered_frames,
                "t_elapsed_h": t_el_h,
                "t_hpf": t_hpf,
                "th": th,
                "s_vis": s_vis_i,
                "s_aux": s_aux_i,
                "residual_h": res_i,
                "z_score": z_i,
                "proto_cos_dist": proto_d,
                "proto_p95": proto_p95,
                "dual_score": dual_i,
            }

        last_step["rule"] = rule
        last_step["consec_exceed_dual"] = consec_dual
        last_step["max_consec_exceed_dual"] = max_consec_dual
        last_step["consec_exceed_raw"] = consec_raw
        last_step["max_consec_exceed_raw"] = max_consec_raw
        last_step["alert_triggered"] = first_alarm is not None
        return last_step

    def analyze_multimodal_sample(
        self,
        sample: dict,
        data_root: Path,
        temp_c: float | None = None,
        early_frames: list[str] | None = None,
    ) -> dict:
        if not has_thermal_clock(sample):
            raise ValueError("缺少受精时间锚点，无法独立评估节律")
        self.ensure_loaded()
        t_val = float(temp_c if temp_c is not None else sample.get("temp_c", 28.0))
        if not 18 <= t_val <= 36:
            raise ValueError("水温应在 18 至 36 ℃ 之间")
        frames = sample["frames"]
        track_id = sample["track_id"]

        fb_list = []
        frame_times_s = []
        for f in frames:
            _, fb = self._encode_pair((data_root / f["path"]).resolve())
            fb_list.append(fb)
            frame_times_s.append(float(f["relative_time_s"]))

        ref_b, matched_b = (None, "causal") if self._dense_history(frame_times_s) else (
            self._get_or_compute_track_b_baseline(track_id, data_root, early_frames))
        st = self.evaluate_track_b_features(fb_list, frame_times_s, t_val, ref_b)
        rule = st["rule"]
        # These are decision logits, not a probability or the last frame's score.
        margin = 1.0 if st["alert_triggered"] else -1.0
        alert_logit = round(float(margin), 5)
        normal_logit = round(float(-margin), 5)
        return {
            "logits": [normal_logit, alert_logit],
            "multimodal": {
                "temp_c": round(t_val, 2),
                "t_elapsed_h": round(st["t_elapsed_h"], 3),
                "rate_sharpe": round(st["th"]["rate_sharpe"], 4),
                "stage_vis_h": round(st["s_vis"], 4),
                "stage_aux_h": round(st["s_aux"], 4),
                "stage_env_h": round(st["th"]["stage_env_h"], 4),
                "residual_h": round(st["residual_h"], 4),
                "sigma_h": round(st["th"]["sigma_h"], 4),
                "z_score": round(st["z_score"], 4),
                "proto_cos_dist": round(st["proto_cos_dist"], 5) if st["prototype_enabled"] else None,
                "proto_p95": round(st["proto_p95"], 5),
                "dual_score": round(st["dual_score"], 5),
                "alert_triggered": st["alert_triggered"],
                "alarm_mode": st["alarm_mode"],
                "postprocessing": st["postprocessing"],
                "smoothed_residual_h": st["smoothed_residual_h"],
                "reference_rate": round(st["th"]["reference_rate"], 6),
                "prototype_enabled": st["prototype_enabled"],
                "first_alarm_index": st["first_alarm_index"],
                "eligible_frames": st["eligible_frames"],
                "consec_exceed_raw": st["consec_exceed_raw"],
                "max_consec_exceed_raw": st["max_consec_exceed_raw"],
                "consec_exceed_dual": st["consec_exceed_dual"],
                "max_consec_exceed_dual": st["max_consec_exceed_dual"],
                "locked_alert_rule": rule,
                "matched_well_baseline": matched_b,
            },
        }

    def analyze_sample(
        self,
        sample: dict,
        data_root: Path,
        temp_c: float | None = None,
        early_frames: list[str] | None = None,
    ) -> dict:
        self.ensure_loaded()
        temp_c = float(temp_c if temp_c is not None else sample.get("temp_c", 28.0))
        if not 18 <= temp_c <= 36:
            raise ValueError("水温应在 18 至 36 ℃ 之间")
        frames = sample["frames"]
        track_id = sample["track_id"]

        t0 = time.perf_counter()
        fa_list, fb_list, ts = [], [], []
        for f in frames:
            fa, fb = self._encode_pair((data_root / f["path"]).resolve())
            fa_list.append(fa)
            fb_list.append(fb)
            ts.append(float(f["relative_time_s"]))

        # Track A inference
        t_a0 = time.perf_counter()
        ref_a, matched_a = self._lookup_baseline(self._a_baselines, track_id)
        da = np.stack([f - ref_a for f in fa_list], axis=0)
        dts = [0.0] + [(ts[i] - ts[i - 1]) / 3600.0 for i in range(1, len(ts))]
        with torch.inference_mode():
            logits_a = self._a_head(
                torch.from_numpy(da).unsqueeze(0),
                torch.tensor(dts, dtype=torch.float32).view(1, -1, 1),
            )[0] / self._a_tcal
            probs_a = torch.softmax(logits_a, dim=-1).tolist()
            lg_a = logits_a.tolist()
        a_ms = round((time.perf_counter() - t_a0) * 1000.0, 1)
        pred_a_idx = 1 if lg_a[1] >= lg_a[0] else 0
        pred_a = CLASSES[pred_a_idx]

        # Track B uses only branches supported by this sequence and checkpoint.
        t_b0 = time.perf_counter()
        ref_b, matched_b = (None, "causal") if self._dense_history(ts) else (
            self._get_or_compute_track_b_baseline(track_id, data_root, early_frames))
        st = self.evaluate_track_b_features(fb_list, ts, temp_c, ref_b)
        b_ms = round((time.perf_counter() - t_b0) * 1000.0, 1)

        s_vis = st["s_vis"]
        s_aux = st["s_aux"]
        t_elapsed_h = st["t_elapsed_h"]
        th = st["th"]
        residual_h = st["residual_h"]
        z_score = st["z_score"]
        proto_cos_dist = st["proto_cos_dist"]
        proto_p95 = st["proto_p95"]

        tempo_alert = bool(st["alert_triggered"])
        morph_alert = pred_a == "NODAL"

        quadrant, diag_title, diag_action = describe_screening(
            morph_alert, tempo_alert, st["alarm_mode"], st["eligible_frames"])
        if not matched_a:
            diag_action += "轨道 A 缺少匹配的孔位基线，形态结果仅供参考。"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        gt_label = CLASSES[int(sample["label"])] if sample.get("dataset_kind") != "multimodal" and sample.get("label") in (0, 1) else None

        return scope_diagnosis({
            "sample_id": sample["id"],
            "track_id": track_id,
            "frames_used": len(frames),
            "reference_label": gt_label,
            "total_ms": total_ms,
            "track_a": {
                "model_id": "v2_mobilenet_distilled",
                "predicted_class": pred_a,
                "scores": {"NORMAL": round(probs_a[0], 6), "NODAL": round(probs_a[1], 6)},
                "logits": [round(lg_a[0], 5), round(lg_a[1], 5)],
                "matched_well_baseline": matched_a,
                "is_a001_challenge": "210423" in track_id and "A001" in track_id,
                "head_ms": a_ms,
            },
            "track_b": {
                "model_id": "multimodal_mobilenet_v2_distilled",
                "temp_c": round(temp_c, 1),
                "t_elapsed_h": round(t_elapsed_h, 2),
                "stage_vis_h": round(s_vis, 3),
                "stage_aux_h": round(s_aux, 3),
                "s_env_sharpe_h": round(th["s_env_sharpe_h"], 3),
                "stage_env_h": round(th["stage_env_h"], 3),
                "s_env_eat_h": round(th["s_env_eat_h"], 3),
                "s_env_notemp_h": round(th["s_env_notemp_h"], 3),
                "rate_sharpe": round(th["rate_sharpe"], 4),
                "rate_eat": round(th["rate_eat"], 4),
                "residual_h": round(residual_h, 3),
                "sigma_h": round(th["sigma_h"], 3),
                "z_score": round(z_score, 3),
                "proto_cos_dist": round(proto_cos_dist, 5) if st["prototype_enabled"] else None,
                "proto_p95": round(proto_p95, 5),
                "dual_score": round(st["dual_score"], 5),
                "alert_triggered": st["alert_triggered"],
                "alarm_mode": st["alarm_mode"],
                "postprocessing": st["postprocessing"],
                "smoothed_residual_h": st["smoothed_residual_h"],
                "reference_rate": round(st["th"]["reference_rate"], 6),
                "prototype_enabled": st["prototype_enabled"],
                "first_alarm_index": st["first_alarm_index"],
                "eligible_frames": st["eligible_frames"],
                "consec_exceed_raw": st["consec_exceed_raw"],
                "max_consec_exceed_raw": st["max_consec_exceed_raw"],
                "consec_exceed_dual": st["consec_exceed_dual"],
                "max_consec_exceed_dual": st["max_consec_exceed_dual"],
                "locked_alert_rule": st["rule"],
                "matched_well_baseline": matched_b,
                "head_ms": b_ms,
            },
            "diagnosis": {
                "quadrant": quadrant,
                "morph_alert": morph_alert,
                "tempo_alert": tempo_alert,
                "title": diag_title,
                "action": diag_action,
            },
        }, sample)
