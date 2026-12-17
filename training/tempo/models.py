#!/usr/bin/env python3
"""
Visual Developmental Encoders, Strictly Causal Early-Baseline Delta Features,
Decoupled Streaming LN-GRU Head, Early-Concat Shortcut Ablation Head,
Single-Frame Control MLP, and Track-2 Stage Prototype Bank.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    MobileNet_V2_Weights,
    convnext_tiny,
    mobilenet_v2,
)


def prenorm_feature_torch(f: torch.Tensor) -> torch.Tensor:
    """Parameter-free per-frame LayerNorm applied BEFORE causal early-baseline subtraction."""
    mu = f.mean(dim=-1, keepdim=True)
    sd = torch.sqrt(((f - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=1e-4)
    return (f - mu) / sd


def prenorm_feature_numpy(f: np.ndarray) -> np.ndarray:
    """NumPy bit-aligned equivalent of prenorm_feature_torch for [L, D] float32 features."""
    f = np.asarray(f, dtype=np.float32)
    mu = f.mean(axis=-1, keepdims=True)
    sd = np.maximum(np.sqrt(np.mean((f - mu) ** 2, axis=-1, keepdims=True) + 1e-6), 1e-4)
    return ((f - mu) / sd).astype(np.float32)


def compute_causal_delta_features(
    raw_feats: np.ndarray,
    hpf: np.ndarray,
    use_early_sub: bool = True,
    early_hpf_cutoff: float = 2.5,
    early_min_frames: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute strictly causal early-baseline subtracted features:
      1. f_ln = LN(f_t)  (per-frame normalization BEFORE subtraction)
      2. Early reference window: all frames with hpf <= early_hpf_cutoff, or at least
         the first min(early_min_frames, L) frames.
      3. Strictly causal subtraction:
           - For t < K_early: f_ref(t) = mean(f_ln[0 : t+1])  (never peeks into future!)
           - For t >= K_early: f_ref(t) = mean(f_ln[0 : K_early]) (frozen well/embryo anchor!)
      4. delta_f_t = f_ln[t] - f_ref(t)  (NEVER concatenate raw static f_t!)

    Returns:
      feat_in:  [L, D] float32 (delta_f if use_early_sub else f_ln)
      f_ln:     [L, D] float32
      f_early:  [D] float32 (final frozen early reference vector, 5 KB for MobileNetV2)
    """
    L = len(raw_feats)
    f_ln = prenorm_feature_numpy(raw_feats)

    early_mask = np.asarray(hpf, dtype=np.float32) <= float(early_hpf_cutoff)
    k_early = int(np.sum(early_mask))
    k_early = max(k_early, min(int(early_min_frames), L))
    k_early = max(1, min(k_early, L))

    f_early = f_ln[:k_early].mean(axis=0).astype(np.float32)
    if not use_early_sub:
        return f_ln.copy(), f_ln, f_early

    # Strictly causal cumulative reference during early frames, frozen after k_early
    delta_f = np.empty_like(f_ln)
    cumsum = np.cumsum(f_ln[:k_early], axis=0)
    for t in range(k_early):
        ref_t = cumsum[t] / float(t + 1)
        delta_f[t] = f_ln[t] - ref_t
    if k_early < L:
        delta_f[k_early:] = f_ln[k_early:] - f_early[None, :]
    return delta_f.astype(np.float32), f_ln, f_early


class VisualBackbone(nn.Module):
    """
    Unified visual encoder wrapper supporting:
      - mobilenet_v2  (student / K230 edge deployment, feat_dim=1280)
      - convnext_tiny (teacher, feat_dim=768; supports timm or torchvision)
    Includes an auxiliary single-frame developmental stage regression head
    that takes pre-normalized features (forcing backbone to encode continuous stage).
    """

    def __init__(
        self,
        arch: str = "mobilenet_v2",
        unfreeze_from: int = 0,
        teacher_source: str = "torchvision",
        pretrained: bool = True,
    ):
        super().__init__()
        self.arch = arch
        self.teacher_source = teacher_source

        if arch == "mobilenet_v2":
            weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
            m = mobilenet_v2(weights=weights)
            self.features = m.features
            self.feat_dim = 1280
            self.is_timm = False
            if unfreeze_from > 0:
                for p in self.features[:unfreeze_from].parameters():
                    p.requires_grad = False
        elif arch == "convnext_tiny":
            loaded_timm = False
            if teacher_source == "timm":
                try:
                    import timm
                    self.timm_model = timm.create_model(
                        "convnext_tiny.fb_in22k_ft_in1k",
                        pretrained=pretrained,
                        num_classes=0,
                    )
                    self.feat_dim = int(self.timm_model.num_features)
                    self.is_timm = True
                    loaded_timm = True
                except Exception:
                    loaded_timm = False
            if not loaded_timm:
                weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
                m = convnext_tiny(weights=weights)
                self.features = m.features
                self.norm = nn.LayerNorm(768)
                self.feat_dim = 768
                self.is_timm = False
                if unfreeze_from > 0:
                    for p in self.features[:unfreeze_from].parameters():
                        p.requires_grad = False
        else:
            raise ValueError(f"Unsupported backbone arch: {arch}")

        self.aux_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.feat_dim, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, 224, 224] normalized -> [B, D] raw pooled visual feature."""
        if self.arch == "convnext_tiny" and self.is_timm:
            return self.timm_model(x)
        h = self.features(x).mean(dim=(2, 3))
        if self.arch == "convnext_tiny":
            h = self.norm(h)
        return h

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (raw_feat [B, D], aux_stage_pred [B])."""
        feat = self.encode(x)
        # Predict stage from pre-normalized feature so backbone matches downstream LN(f_t)
        stage_pred = self.aux_head(prenorm_feature_torch(feat)).squeeze(-1)
        return feat, stage_pred


class CausalStageLNGRU(nn.Module):
    """
    Core Decoupled Visual Temporal Head (K230-friendly, ZERO temperature/time inputs!).
      Input:  delta_f [B, T, D]
      Output: dict with:
        - stage_seq:       [B, T]  apparent equivalent developmental stage s_vis(t)
        - stage_frame_aux: [B, T]  per-frame auxiliary stage prediction (for 0.3*L_frame + L_seq)
        - state_norm:      [B, T, H] L2-normalized GRU hidden state z_t (for Track-2 prototypes)
        - hidden_last:     [1, B, H]
    """

    def __init__(self, feat_dim: int = 1280, proj_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(proj_dim, hidden_dim, batch_first=True)
        self.head_seq = nn.Linear(hidden_dim, 1)
        self.head_frame = nn.Linear(proj_dim, 1)

    def forward(
        self,
        delta_f: torch.Tensor,
        temp_c: Optional[torch.Tensor] = None,
        t_elapsed: Optional[torch.Tensor] = None,
        h0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Intentionally ignores temp_c and t_elapsed to guarantee strict visual decoupling!
        z_in = self.proj(delta_f)
        out, h_last = self.gru(z_in, h0)
        stage_seq = self.head_seq(out).squeeze(-1)
        stage_frame_aux = self.head_frame(z_in).squeeze(-1)
        state_norm = F.normalize(out, dim=-1, eps=1e-6)
        return {
            "stage_seq": stage_seq,
            "stage_frame_aux": stage_frame_aux,
            "state_norm": state_norm,
            "hidden_last": h_last,
        }


class EarlyConcatShortcutGRU(nn.Module):
    """
    Counter-Proof Ablation Head (`early_concat_shortcut`):
    Directly feeds water temperature T and physical elapsed time t into the visual
    branch via BOTH feature concatenation AND FiLM modulation (gamma * h_vis + beta).

    Scientific purpose:
      On normal unseen embryos, this appears deceptively accurate because (T, t)
      already predicts normal developmental stage. HOWEVER, under developmental arrest
      or 0.5x/0.7x delay stress tests, the model cheats via (T, t) and hallucinates
      normal progress even when the embryo image is frozen — collapsing anomaly AUC!
      This directly proves why our decoupled residual (s_vis - s_env(T, t)) is essential.
    """

    def __init__(self, feat_dim: int = 1280, proj_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim

        self.vis_proj = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # FiLM + concat conditioning on (T_norm, t_elapsed_norm, T_norm * t_elapsed_norm)
        self.env_film = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, proj_dim * 2),
        )
        self.gru = nn.GRU(proj_dim + 3, hidden_dim, batch_first=True)
        self.head_seq = nn.Linear(hidden_dim + 3, 1)
        self.head_frame = nn.Linear(proj_dim + 3, 1)

    @staticmethod
    def _encode_env(temp_c: torch.Tensor, t_elapsed: torch.Tensor) -> torch.Tensor:
        t_n = (temp_c - 26.0) / 10.0
        te_n = t_elapsed / 24.0
        return torch.stack([t_n, te_n, t_n * te_n], dim=-1)

    def forward(
        self,
        delta_f: torch.Tensor,
        temp_c: Optional[torch.Tensor] = None,
        t_elapsed: Optional[torch.Tensor] = None,
        h0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if temp_c is None or t_elapsed is None:
            raise ValueError("EarlyConcatShortcutGRU requires temp_c and t_elapsed tensors.")
        env_vec = self._encode_env(temp_c, t_elapsed)  # [B, T, 3]
        h_vis = self.vis_proj(delta_f)
        film = self.env_film(env_vec)
        gamma, beta = film.chunk(2, dim=-1)
        h_mod = h_vis * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        gru_in = torch.cat([h_mod, env_vec], dim=-1)
        out, h_last = self.gru(gru_in, h0)
        stage_seq = self.head_seq(torch.cat([out, env_vec], dim=-1)).squeeze(-1)
        stage_frame_aux = self.head_frame(gru_in).squeeze(-1)
        state_norm = F.normalize(out, dim=-1, eps=1e-6)
        return {
            "stage_seq": stage_seq,
            "stage_frame_aux": stage_frame_aux,
            "state_norm": state_norm,
            "hidden_last": h_last,
        }


class SingleFrameStageMLP(nn.Module):
    """Pure single-frame control on delta_f_t (zero temporal recurrence, zero temperature)."""

    def __init__(self, feat_dim: int = 1280, proj_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        delta_f: torch.Tensor,
        temp_c: Optional[torch.Tensor] = None,
        t_elapsed: Optional[torch.Tensor] = None,
        h0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h1 = self.fc1(delta_f)
        h2 = self.fc2(h1)
        stage = self.head(h2).squeeze(-1)
        state_norm = F.normalize(h2, dim=-1, eps=1e-6)
        return {
            "stage_seq": stage,
            "stage_frame_aux": stage,
            "state_norm": state_norm,
            "hidden_last": h2[:, -1:, :].transpose(0, 1),
        }


def build_temporal_head(
    head_type: str,
    feat_dim: int = 1280,
    proj_dim: int = 128,
    hidden_dim: int = 64,
    dropout: float = 0.25,
) -> nn.Module:
    if head_type == "causal_ln_gru":
        return CausalStageLNGRU(feat_dim=feat_dim, proj_dim=proj_dim, hidden_dim=hidden_dim, dropout=dropout)
    if head_type == "early_concat_shortcut":
        return EarlyConcatShortcutGRU(feat_dim=feat_dim, proj_dim=proj_dim, hidden_dim=hidden_dim, dropout=dropout)
    if head_type == "single_frame_mlp":
        return SingleFrameStageMLP(feat_dim=feat_dim, proj_dim=proj_dim, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unknown head_type: {head_type}")


class StagePrototypeBank:
    """
    Track-2 Morphological Anomaly Detector:
    Computes stage-binned L2-normalized normal prototypes mu_b in state space z_t
    strictly on training-fold normal embryos, and scores each test frame by
    cosine distance `proto_cos_dist = 1.0 - dot(z_t, mu_b)`.

    Supports both single-head states `[L, H]` and multi-head ensemble states `[L, K, H]`.
    For multi-head ensembles, each head fits its own independent bank in its own hidden space
    and per-head cosine distances are averaged — guaranteeing exact invariance to arbitrary
    hidden-unit permutations (or orthogonal basis changes) of each head independently.
    """

    def __init__(self, bin_width_h: float = 2.0, max_stage_h: float = 42.0):
        self.bin_width_h = float(bin_width_h)
        self.max_stage_h = float(max_stage_h)
        self.num_bins = int(np.ceil(self.max_stage_h / self.bin_width_h))
        self.prototypes: Optional[np.ndarray] = None     # [B, H] (single) or [K, B, H] (multi-head)
        self.valid_bins: Optional[np.ndarray] = None     # [B] bool
        self.bin_p95: Optional[np.ndarray] = None        # [B] float32
        self.global_p95: float = 0.25
        self.head_banks: Optional[List["StagePrototypeBank"]] = None
        self.num_heads: int = 1

    def _stage_to_bin(self, stages: np.ndarray) -> np.ndarray:
        idx = np.floor(np.clip(stages, 0.0, self.max_stage_h - 1e-4) / self.bin_width_h).astype(np.int64)
        return np.clip(idx, 0, self.num_bins - 1)

    def fit(self, states_list: List[np.ndarray], stages_list: List[np.ndarray]):
        first = np.asarray(states_list[0], dtype=np.float32)
        if first.ndim == 3:
            k_heads = int(first.shape[1])
            self.num_heads = k_heads
            self.head_banks = [
                StagePrototypeBank(self.bin_width_h, self.max_stage_h).fit(
                    [np.asarray(z, dtype=np.float32)[:, k, :] for z in states_list],
                    stages_list,
                )
                for k in range(k_heads)
            ]
            self.prototypes = np.stack([hb.prototypes for hb in self.head_banks], axis=0)
            self.valid_bins = self.head_banks[0].valid_bins.copy()
            s_all = np.concatenate(stages_list, axis=0).astype(np.float32)
            bins = self._stage_to_bin(s_all)
            d_all = np.concatenate(
                [self.score(np.asarray(z, dtype=np.float32), s) for z, s in zip(states_list, stages_list)],
                axis=0,
            )
            self.global_p95 = float(np.percentile(d_all, 95))
            p95 = np.full(self.num_bins, self.global_p95, dtype=np.float32)
            for b in range(self.num_bins):
                m = bins == b
                if np.sum(m) >= 10:
                    p95[b] = float(np.percentile(d_all[m], 95))
            self.bin_p95 = p95
            return self

        self.head_banks = None
        self.num_heads = 1
        H = first.shape[-1]
        z_all = np.concatenate([np.asarray(z, dtype=np.float32) for z in states_list], axis=0)
        s_all = np.concatenate(stages_list, axis=0).astype(np.float32)
        norms = np.maximum(np.linalg.norm(z_all, axis=-1, keepdims=True), 1e-6)
        z_all = z_all / norms

        bins = self._stage_to_bin(s_all)
        protos = np.zeros((self.num_bins, H), dtype=np.float32)
        valid = np.zeros(self.num_bins, dtype=bool)
        for b in range(self.num_bins):
            m = bins == b
            if np.sum(m) >= 5:
                mu = z_all[m].mean(axis=0)
                mu_n = max(float(np.linalg.norm(mu)), 1e-6)
                protos[b] = mu / mu_n
                valid[b] = True

        # Fill empty tail/head bins with nearest valid prototype
        valid_ids = np.where(valid)[0]
        if len(valid_ids) == 0:
            protos[:] = 0.0
            protos[:, 0] = 1.0
        else:
            for b in range(self.num_bins):
                if not valid[b]:
                    nearest = valid_ids[np.argmin(np.abs(valid_ids - b))]
                    protos[b] = protos[nearest]

        self.prototypes = protos
        self.valid_bins = valid

        # Compute normal distance quantiles per bin
        dists = 1.0 - np.sum(z_all * protos[bins], axis=-1)
        self.global_p95 = float(np.percentile(dists, 95))
        p95 = np.full(self.num_bins, self.global_p95, dtype=np.float32)
        for b in range(self.num_bins):
            m = bins == b
            if np.sum(m) >= 10:
                p95[b] = float(np.percentile(dists[m], 95))
        self.bin_p95 = p95
        return self

    def score(self, states: np.ndarray, ref_stages: np.ndarray) -> np.ndarray:
        """Compute per-frame proto_cos_dist (averaged across independent head banks if multi-head)."""
        if self.head_banks is not None:
            z = np.asarray(states, dtype=np.float32)
            if z.ndim != 3 or z.shape[1] != len(self.head_banks):
                raise ValueError(
                    f"Expected multi-head states [L, {len(self.head_banks)}, H], got shape {z.shape}"
                )
            per_head = [hb.score(z[:, k, :], ref_stages) for k, hb in enumerate(self.head_banks)]
            return np.mean(per_head, axis=0).astype(np.float32)
        if self.prototypes is None:
            raise RuntimeError("StagePrototypeBank must be fitted before score().")
        z = np.asarray(states, dtype=np.float32)
        norms = np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
        z = z / norms
        bins = self._stage_to_bin(np.asarray(ref_stages, dtype=np.float32))
        cos_sim = np.sum(z * self.prototypes[bins], axis=-1)
        return np.clip(1.0 - cos_sim, 0.0, 2.0).astype(np.float32)

    def to_dict(self) -> dict:
        out = {
            "bin_width_h": float(self.bin_width_h),
            "max_stage_h": float(self.max_stage_h),
            "num_bins": int(self.num_bins),
            "num_heads": int(self.num_heads),
            "aggregation": "per_head_independent_mean_v1" if self.head_banks is not None else "single_head_v1",
            "global_p95_cos_dist": float(self.global_p95),
            "valid_bin_count": int(self.valid_bins.sum()) if self.valid_bins is not None else 0,
            "bin_p95": self.bin_p95.astype(float).tolist() if self.bin_p95 is not None else [],
        }
        if self.head_banks is not None:
            out["per_head_banks"] = [hb.to_dict() for hb in self.head_banks]
        else:
            out["prototypes"] = self.prototypes.astype(float).tolist() if self.prototypes is not None else []
        return out
