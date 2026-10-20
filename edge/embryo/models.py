"""Frozen-image-feature heads. All predictions use only observations at or before t."""
from __future__ import annotations

import torch
from torch import nn

MODEL_NAMES = ("single", "single_meta", "time_only", "mean", "gru", "gru_dt", "gru_gated")


class EmbryoHead(nn.Module):
    """Input: features [B,T,D], time [B,1], (delta hours, age hours, valid) [B,T,3].

    Valid observations are compacted to the start of each sequence and the
    current observation is its last valid item. Right padding never affects
    the selected causal GRU output. A sigmoid fusion gate is a learned weight,
    not a calibrated measure of image quality.
    """

    def __init__(self, kind="gru_dt", feature_dim=1280, hidden_dim=64, frames=4):
        super().__init__()
        if kind not in MODEL_NAMES:
            raise ValueError(f"Unknown model {kind!r}; choose from {MODEL_NAMES}")
        self.kind, self.feature_dim, self.hidden_dim, self.frames = (
            kind, feature_dim, hidden_dim, frames
        )
        if kind in ("gru", "gru_dt", "gru_gated"):
            self.gru = nn.GRU(
                feature_dim + (3 if kind != "gru" else 0),
                hidden_dim, batch_first=True, bidirectional=False,
            )
        if kind == "gru_gated":
            self.current_projection = nn.Linear(feature_dim, hidden_dim)
            self.fusion_gate = nn.Linear(2 * hidden_dim + 1, hidden_dim)
            head_dim = hidden_dim + 1
        elif kind in ("gru", "gru_dt"):
            head_dim = hidden_dim + 1
        elif kind == "single_meta":
            head_dim = feature_dim + 1 + frames * 3
        elif kind == "time_only":
            head_dim = 1
        else:
            head_dim = feature_dim + 1
        self.head = nn.Linear(head_dim, 2)

    def forward(self, features, current_time, time_metadata=None, mask=None):
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError(f"features must have shape [B,T,{self.feature_dim}]")
        if mask is None:
            mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        else:
            mask = mask.bool()
        lengths = mask.sum(1)
        # Reject internal holes instead of treating a missing observation as a
        # black image; the batching function compacts retained observations.
        expected = torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]
        if bool((lengths < 1).any()) or not torch.equal(expected, mask):
            raise ValueError("mask must contain at least one valid item, followed by right padding")
        last = lengths - 1
        batch = torch.arange(len(features), device=features.device)
        current = features[batch, last]
        if self.kind == "time_only":
            return self.head(current_time)
        if self.kind == "single":
            return self.head(torch.cat((current, current_time), 1))
        if self.kind == "single_meta":
            if features.shape[1] != self.frames or time_metadata is None:
                raise ValueError("single_meta requires its configured sampling schedule")
            valid_metadata = time_metadata * mask[:, :, None]
            return self.head(torch.cat((current, current_time, valid_metadata.flatten(1)), 1))
        if self.kind == "mean":
            mean = (features * mask[:, :, None]).sum(1) / lengths[:, None]
            return self.head(torch.cat((mean, current_time), 1))
        inputs = features
        if self.kind != "gru":
            if time_metadata is None or time_metadata.shape != (*features.shape[:2], 3):
                raise ValueError("time-aware GRU requires delta/age/valid metadata")
            inputs = torch.cat((features, time_metadata), -1)
        sequence, _ = self.gru(inputs)
        history = sequence[batch, last]
        if self.kind == "gru_gated":
            now = torch.tanh(self.current_projection(current))
            gate = torch.sigmoid(self.fusion_gate(torch.cat((now, history, current_time), 1)))
            history = (1 - gate) * now + gate * history
        return self.head(torch.cat((history, current_time), 1))


def build_model(config):
    return EmbryoHead(
        kind=config.get("model", "gru_dt"),
        feature_dim=int(config.get("feature_dim", 1280)),
        hidden_dim=int(config.get("hidden_dim", 64)),
        frames=int(config.get("frames", 4)),
    )
