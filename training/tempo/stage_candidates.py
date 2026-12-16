"""Opt-in, training-only candidates for the decoupled visual head and Track B prototypes."""
import numpy as np
import torch
from torch.nn import functional as F

from models import StagePrototypeBank
from thermal_models import BaseThermalBranch


def progression_loss(prediction, target):
    """Compare finite differences to the actual resampled stages, including freezes."""
    error = prediction - target
    terms = []
    for k in (1, 5, 10):
        if k < error.shape[1]:
            delta = error[:, k:] - error[:, :-k]
            terms.append(F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.25))
    return torch.stack(terms).mean() if terms else error.sum() * 0.


def persistent_bias_loss(prediction, target):
    """Penalize sustained signed error within each trajectory, never across donors."""
    error = prediction - target
    width = min(error.shape[1], 10)
    bias = error.unfold(1, width, 1).mean(-1)
    return F.smooth_l1_loss(bias, torch.zeros_like(bias), beta=0.5)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _equal_donor_p95(trajectories):
    """Give each contributing donor unit total weight even for unequal frame counts."""
    nonempty = [x for x in trajectories if len(x)]
    values = np.concatenate(nonempty)
    weights = np.concatenate([np.full(len(x), 1. / len(x)) for x in nonempty])
    order = np.argsort(values)
    cdf = weights[order].cumsum()
    return float(values[order[np.searchsorted(cdf, .95 * len(nonempty) - 1e-10)]])


class BalancedStageBank(StagePrototypeBank):
    """One directional vote per donor per bin. Distance scales exclude the donor scored."""
    def _mapping(self, stage, valid):
        centers = (np.flatnonzero(valid) + .5) * self.bin_width_h
        ids = np.flatnonzero(valid)
        if not len(ids):
            raise ValueError("No usable reference donors in prototype fit")
        pos = np.interp(stage, centers, np.arange(len(ids)))
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(ids) - 1)
        return ids[lo], ids[hi], (pos - lo).astype(np.float32)

    def _distance(self, x, stage, vectors, valid):
        lo, hi, w = self._mapping(stage, valid)
        ref = _unit((1 - w[:, None]) * vectors[lo] + w[:, None] * vectors[hi])
        return np.clip(1 - (_unit(x) * ref).sum(-1), 0., 2.).astype(np.float32)

    def fit(self, states_list, stages_list):
        if len(states_list) != len(stages_list) or len(states_list) < 2:
            raise ValueError("Need at least two matching training donor trajectories")
        votes = np.zeros((len(states_list), self.num_bins, states_list[0].shape[-1]), np.float64)
        bins = []
        for i, (x, stage) in enumerate(zip(states_list, stages_list)):
            if (not len(stage) or len(x) != len(stage) or not np.isfinite(x).all()
                    or not np.isfinite(stage).all()):
                raise ValueError("Invalid prototype training trajectory")
            b = self._stage_to_bin(stage)
            bins.append(b)
            np.add.at(votes[i], b, _unit(x))
        votes = _unit(votes)
        present = np.linalg.norm(votes, axis=-1) > 1e-6
        self.donor_counts = present.sum(0)
        total = votes.sum(0)
        self.valid_bins = (self.donor_counts >= 2) & (np.linalg.norm(total, axis=-1) > 1e-6)
        if not self.valid_bins.any():
            raise ValueError("No stage with two overlapping prototype donors")
        self.prototypes = _unit(total).astype(np.float32)
        scores = []
        for i, (x, stage) in enumerate(zip(states_list, stages_list)):
            # Remove the entire donor before interpolating, including neighboring bins.
            others = total - votes[i]
            valid = ((self.donor_counts - present[i]) > 0) & (np.linalg.norm(others, axis=-1) > 1e-6)
            scores.append(self._distance(x, stage, _unit(others), valid))
        self.global_p95 = max(_equal_donor_p95(scores), 1e-3)
        self.bin_p95 = np.full(self.num_bins, self.global_p95, np.float32)
        for b in np.flatnonzero(self.valid_bins):
            # Sparse stages borrow more of the global scale.
            n = int(self.donor_counts[b])
            local = _equal_donor_p95([d[idx == b] for d, idx in zip(scores, bins)])
            self.bin_p95[b] = max(1e-3, (n * local + 20 * self.global_p95) / (n + 20))
        return self

    def score(self, states, ref_stages):
        return self._distance(states, ref_stages, self.prototypes, self.valid_bins)

    def ratio(self, states, ref_stages):
        lo, hi, w = self._mapping(ref_stages, self.valid_bins)
        scale = (1 - w) * self.bin_p95[lo] + w * self.bin_p95[hi]
        return self.score(states, ref_stages) / np.maximum(scale, 1e-3)

    def to_dict(self):
        return dict(method="donor_equal_linear_loo_v1", bin_width_h=self.bin_width_h,
                    max_stage_h=self.max_stage_h, valid_bins=self.valid_bins.tolist(),
                    donor_counts=self.donor_counts.tolist(), prototypes=self.prototypes.tolist(),
                    global_p95_cos_dist=self.global_p95, bin_p95=self.bin_p95.tolist())


class LocalClock(BaseThermalBranch):
    """Half-strength interpolation of training-rate residuals, with tapered outer edges."""
    name = "sharpe_local_residual"

    def __init__(self, base, train_rates, held_out):
        temps = sorted(train_rates)
        if held_out in temps or len(temps) < 2:
            raise ValueError("Need at least two training temperatures, excluding the held-out fold")
        self.base = base
        # Decay the correction to zero one training interval beyond either edge.
        self.knots = [2 * temps[0] - temps[1], *temps, 2 * temps[-1] - temps[-2]]
        self.offsets = [0., *[.5 * (float(train_rates[t]) - base.predict_rate(t)) for t in temps], 0.]

    def predict_rate(self, temp_c):
        delta = float(np.interp(temp_c, self.knots, self.offsets))
        return max(.05, self.base.predict_rate(temp_c) + delta)

    def to_dict(self):
        return dict(type=self.name, knots=self.knots, offsets=self.offsets, base=self.base.to_dict())
