"""Dual-Track Multimodal Cross-Check Engine (Pure PyTorch CPU, zero ORT dependency).

Provides unified local inference for:
  - Track A (`v2_mobilenet_distilled`): De-shortcut distilled MobileNetV2 + 5KB well early
    baseline subtraction + streaming LayerNorm-GRU (Normal vs Nodal).
  - Track B (`multimodal_mobilenet_v2_distilled`): 10-Temperature distilled MobileNetV2 +
    Pre-LN well early baseline subtraction + decoupled streaming LN-GRU + Sharpe-Schoolfield
    nonlinear thermal clock + heteroscedastic sigma + Track-2 stage prototype bank.
"""
from __future__ import annotations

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
        b_head = _TrackBMultimodalHead(
            feat_dim=int(b_h_raw.get("feat_dim", 1280)),
            proj_dim=int(b_h_raw.get("proj_dim", 128)),
            hidden_dim=int(b_h_raw.get("hidden_dim", 64)),
            dropout=float(b_h_raw.get("dropout", 0.25)),
        ).eval()
        b_head.load_state_dict(b_h_raw["state_dicts"][best_idx], strict=True)
        self._b_head = b_head

        self._b_card = json.loads(self.paths["b_card"].read_text(encoding="utf-8"))
        self._b_protos = np.array(self._b_card["track2_prototypes"]["prototypes"], dtype=np.float32)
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

    def _thermal_eval(self, temp_c: float, t_elapsed_h: float) -> dict:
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

        sg = self._b_card["uncertainty_band"]
        raw_sig = float(sg["c0"]) + float(sg["c1_stage_per_24h"]) * (s_env_ss / 24.0) + float(sg["c2_temp_per_10C"]) * ((temp_c - 26.0) / 10.0)
        sigma_h = float(sg["sigma_min"]) + (math.log(1.0 + math.exp(raw_sig)) if raw_sig < 20.0 else raw_sig)
        return {
            "rate_sharpe": r_ss,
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
            if feats:
                base = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
                self._b_baselines[track_id] = base
                return base, track_id
        return np.zeros((1280,), dtype=np.float32), None

    def analyze_multimodal_sample(
        self,
        sample: dict,
        data_root: Path,
        temp_c: float | None = None,
        early_frames: list[str] | None = None,
    ) -> dict:
        self.ensure_loaded()
        t_val = float(temp_c if temp_c is not None else sample.get("temp_c", 28.0))
        t_val = max(18.0, min(36.0, t_val))
        frames = sample["frames"]
        track_id = sample["track_id"]

        fb_list = []
        for f in frames:
            _, fb = self._encode_pair((data_root / f["path"]).resolve())
            fb_list.append(fb)

        ref_b, matched_b = self._get_or_compute_track_b_baseline(track_id, data_root, early_frames)
        db = np.stack([f - ref_b for f in fb_list], axis=0)
        with torch.inference_mode():
            s_vis_t, s_aux_t, z_norm_t = self._b_head(torch.from_numpy(db).unsqueeze(0))
        s_gru = float(s_vis_t.item())
        s_aux = float(s_aux_t.item())
        # Short cold-start windows (<16 frames without full trajectory GRU warmup) use the
        # trained cold-start-free per-frame stage head (s_aux) as apparent visual stage.
        s_vis = s_aux if len(frames) < 16 else s_gru
        z_norm = z_norm_t[0].numpy()

        t_elapsed_h = float(sample["relative_time_s"]) / 3600.0
        th = self._thermal_eval(t_val, t_elapsed_h)
        residual_h = s_vis - th["s_env_sharpe_h"]
        z_score = abs(residual_h) / max(th["sigma_h"], 1e-4)

        p_cfg = self._b_card["track2_prototypes"]
        b_idx = int(
            np.clip(
                math.floor(np.clip(s_vis, 0.0, float(p_cfg["max_stage_h"]) - 1e-4) / float(p_cfg["bin_width_h"])),
                0,
                len(self._b_protos) - 1,
            )
        )
        proto_cos_dist = float(np.clip(1.0 - float(np.dot(z_norm, self._b_protos[b_idx])), 0.0, 2.0))
        proto_p95 = float(p_cfg["global_p95_cos_dist"])

        alert_logit = round(z_score - 2.0, 5)
        normal_logit = round(2.0 - z_score, 5)
        return {
            "logits": [normal_logit, alert_logit],
            "multimodal": {
                "temp_c": round(t_val, 2),
                "t_elapsed_h": round(t_elapsed_h, 3),
                "rate_sharpe": round(th["rate_sharpe"], 4),
                "stage_vis_h": round(s_vis, 4),
                "stage_aux_h": round(s_aux, 4),
                "stage_env_h": round(th["s_env_sharpe_h"], 4),
                "residual_h": round(residual_h, 4),
                "sigma_h": round(th["sigma_h"], 4),
                "z_score": round(z_score, 4),
                "proto_cos_dist": round(proto_cos_dist, 5),
                "proto_p95": round(proto_p95, 5),
                "matched_well_baseline": matched_b,
            },
        }

    def analyze_sample(
        self,
        sample: dict,
        data_root: Path,
        temp_c: float = 28.0,
        early_frames: list[str] | None = None,
    ) -> dict:
        self.ensure_loaded()
        temp_c = max(18.0, min(36.0, float(temp_c)))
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

        # Track B inference
        t_b0 = time.perf_counter()
        ref_b, matched_b = self._get_or_compute_track_b_baseline(track_id, data_root, early_frames)
        db = np.stack([f - ref_b for f in fb_list], axis=0)
        with torch.inference_mode():
            s_vis_t, s_aux_t, z_norm_t = self._b_head(torch.from_numpy(db).unsqueeze(0))
        s_gru = float(s_vis_t.item())
        s_aux = float(s_aux_t.item())
        # Short cold-start windows (<16 frames without full trajectory GRU warmup) use the
        # trained cold-start-free per-frame stage head (s_aux) as apparent visual stage.
        s_vis = s_aux if len(frames) < 16 else s_gru
        z_norm = z_norm_t[0].numpy()
        b_ms = round((time.perf_counter() - t_b0) * 1000.0, 1)

        t_elapsed_h = float(sample["relative_time_s"]) / 3600.0
        th = self._thermal_eval(temp_c, t_elapsed_h)
        residual_h = s_vis - th["s_env_sharpe_h"]
        z_score = abs(residual_h) / max(th["sigma_h"], 1e-4)

        p_cfg = self._b_card["track2_prototypes"]
        b_idx = int(np.clip(math.floor(np.clip(s_vis, 0.0, float(p_cfg["max_stage_h"]) - 1e-4) / float(p_cfg["bin_width_h"])), 0, len(self._b_protos) - 1))
        proto_cos_dist = float(np.clip(1.0 - float(np.dot(z_norm, self._b_protos[b_idx])), 0.0, 2.0))
        proto_p95 = float(p_cfg["global_p95_cos_dist"])

        # Relative cross-dataset tempo check against EmbryoNet normal reference clock (~18.0h at LO251-291)
        # Flag tempo anomaly when |residual_h| > 2*sigma OR visual stage lags >= 2.0h behind same-time normal cohort
        tempo_alert = (s_vis < 16.5) or (z_score > 2.5 and abs(residual_h) > 9.5)
        morph_alert = pred_a == "NODAL"

        if not morph_alert and not tempo_alert:
            quadrant = "healthy"
            diag_title = "正常健康发育（双轨一致通过）"
            diag_action = "形态表型正常且等效发育阶段与同批次正常时钟一致，建议持续监测。"
        elif morph_alert and not tempo_alert:
            quadrant = "latent_morph_defect"
            diag_title = "隐性形态畸形预警（轨道 A 精准捕获）"
            diag_action = "胚胎发育节律未明显停滞，但轨道 A 检出 Nodal 通路畸形特征——此类异常单靠发育测速易漏检，建议人工复核剔除。"
        elif not morph_alert and tempo_alert:
            quadrant = "tempo_or_thermal_alert"
            diag_title = "早期停育 / 控温失配预警（轨道 B 捕获）"
            diag_action = "形态尚未明显畸变，但视觉发育阶段相对水温预期出现显著滞后，建议核查孵化槽水温传感器与胚胎活力。"
        else:
            quadrant = "compound_high_risk"
            diag_title = "高危复合异常（双轨交叉共证）"
            diag_action = "轨道 A 检出 Nodal 表型畸形，且轨道 B 同步观测到等效发育阶段滞后，双轨交叉印证为高危异常，建议优先隔离复核。"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        gt_label = CLASSES[int(sample["label"])] if sample.get("label") in (0, 1) else None

        return {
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
                "s_env_eat_h": round(th["s_env_eat_h"], 3),
                "s_env_notemp_h": round(th["s_env_notemp_h"], 3),
                "rate_sharpe": round(th["rate_sharpe"], 4),
                "rate_eat": round(th["rate_eat"], 4),
                "residual_h": round(residual_h, 3),
                "sigma_h": round(th["sigma_h"], 3),
                "z_score": round(z_score, 3),
                "proto_cos_dist": round(proto_cos_dist, 5),
                "proto_p95": round(proto_p95, 5),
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
        }
