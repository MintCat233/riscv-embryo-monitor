#!/usr/bin/env python3
"""
Environmental-Thermal Developmental Rate & Heteroscedastic Uncertainty Models.

All parameters are fitted STRICTLY on the training temperatures of each LOTO fold
(NEVER touching the held-out test temperature).

Supported environmental branches:
  1. no_temp            : r(T) = 1.0  (s_env = hpf_init + t_elapsed)
  2. eat_linear         : Effective Accumulated Temperature r(T) = max(0.05, a * (T - T0))
  3. sharpe_schoolfield : Biophysical Arrhenius rise + high-temperature thermal inactivation
                          (captures both 18-31 C acceleration and 33-36 C heat-stress plateau!)
  4. mlp_spline         : Smooth concave/unimodal 1D neural spline r_theta(T)

Also includes:
  - Heteroscedastic UncertaintyBandModel sigma_theta(T, s_env) fitted on internal val residuals
  - Self-Calibrated Training-Fold Visual Rate Estimator (estimates r(T) without external rate labels)
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KB_EV_PER_K = 8.617333262e-5
T_REF_K = 26.0 + 273.15


class BaseThermalBranch:
    name: str = "base"

    def predict_rate(self, temp_c: float) -> float:
        raise NotImplementedError

    def predict_stage(self, temp_c: float, t_elapsed_h: np.ndarray, hpf_init: float = 1.0) -> np.ndarray:
        return hpf_init + float(self.predict_rate(temp_c)) * np.asarray(t_elapsed_h, dtype=np.float32)

    def to_dict(self) -> dict:
        raise NotImplementedError


class NoTempBranch(BaseThermalBranch):
    name = "no_temp"

    def fit(self, train_temps: List[float], train_rates: List[float]):
        return self

    def predict_rate(self, temp_c: float) -> float:
        return 1.0

    def to_dict(self) -> dict:
        return {"type": "no_temp", "rate_const": 1.0}


class LinearEATBranch(BaseThermalBranch):
    """Linear Effective Accumulated Temperature: r(T) = max(0.05, a * (T - T0))."""
    name = "eat_linear"

    def __init__(self):
        self.slope_a: float = 0.095
        self.t0_c: float = 15.5

    def fit(self, train_temps: List[float], train_rates: List[float]):
        ts = np.asarray(train_temps, dtype=np.float64)
        rs = np.asarray(train_rates, dtype=np.float64)
        if len(ts) < 2:
            self.slope_a = 0.0
            self.t0_c = 0.0
            return self
        tm, rm = ts.mean(), rs.mean()
        denom = float(np.sum((ts - tm) ** 2))
        a = float(np.sum((ts - tm) * (rs - rm)) / max(denom, 1e-8))
        b = rm - a * tm
        self.slope_a = max(1e-4, a)
        self.t0_c = float(-b / self.slope_a)
        return self

    def predict_rate(self, temp_c: float) -> float:
        return float(max(0.05, self.slope_a * (float(temp_c) - self.t0_c)))

    def to_dict(self) -> dict:
        return {
            "type": "eat_linear",
            "slope_a_per_C": float(self.slope_a),
            "T0_c": float(self.t0_c),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LinearEATBranch":
        br = cls()
        br.slope_a = float(d["slope_a_per_C"])
        br.t0_c = float(d["T0_c"])
        return br


class SharpeSchoolfieldBranch(BaseThermalBranch):
    """
    Biophysical Sharpe-Schoolfield high-temperature inactivation thermal curve:
        r(T) = r_ref * exp((Ea / kB) * (1/T_ref - 1/T_K)) / (1 + exp((Eh / kB) * (1/T_h - 1/T_K)))
    Naturally models Arrhenius acceleration at 18..31 C AND thermal plateau / heat-stress
    deceleration at 32..36 C. Fitted in pure PyTorch with multi-start optimization
    strictly on train_temps.
    """
    name = "sharpe_schoolfield"

    def __init__(self):
        self.r_ref: float = 1.0
        self.ea_ev: float = 0.65
        self.eh_ev: float = 2.80
        self.th_c: float = 33.0
        self.t_ref_k: float = T_REF_K

    @staticmethod
    def _eval_torch(t_k: torch.Tensor, log_r: torch.Tensor, log_ea: torch.Tensor,
                    log_eh_excess: torch.Tensor, th_c: torch.Tensor) -> torch.Tensor:
        r_ref = torch.exp(log_r)
        ea = torch.exp(log_ea).clamp(0.15, 2.0)
        # Ensure Eh > Ea so curve flattens or bends down at high temperature
        eh = ea + torch.exp(log_eh_excess).clamp(0.2, 8.0)
        th_k = (th_c + 273.15).clamp(298.15, 315.15)
        num = r_ref * torch.exp(((ea / KB_EV_PER_K) * (1.0 / T_REF_K - 1.0 / t_k)).clamp(-20.0, 20.0))
        den = 1.0 + torch.exp(((eh / KB_EV_PER_K) * (1.0 / th_k - 1.0 / t_k)).clamp(-20.0, 20.0))
        return num / den

    def fit(self, train_temps: List[float], train_rates: List[float], steps: int = 800):
        ts_c = np.asarray(train_temps, dtype=np.float64)
        rs = np.asarray(train_rates, dtype=np.float64)
        t_k = torch.tensor(ts_c + 273.15, dtype=torch.float64)
        y = torch.tensor(rs, dtype=torch.float64)

        # Mild biophysical prior regularization (especially helpful when few temps, e.g. 2-temp M4 smoke)
        reg_w = 0.02 if len(ts_c) < 4 else 1e-3

        best_loss = float("inf")
        best_params = (1.0, 0.65, 2.80, 33.0)

        inits = [
            (0.0, math.log(0.65), math.log(2.0), 32.5),
            (0.05, math.log(0.85), math.log(3.0), 34.0),
            (-0.05, math.log(0.55), math.log(1.5), 31.0),
            (0.10, math.log(0.75), math.log(2.5), 35.0),
        ]
        for r0, ea0, eh0, th0 in inits:
            log_r = torch.tensor(r0, dtype=torch.float64, requires_grad=True)
            log_ea = torch.tensor(ea0, dtype=torch.float64, requires_grad=True)
            log_eh_ex = torch.tensor(eh0, dtype=torch.float64, requires_grad=True)
            th_c = torch.tensor(th0, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([log_r, log_ea, log_eh_ex, th_c], lr=0.03)

            for _ in range(steps):
                opt.zero_grad()
                pred = self._eval_torch(t_k, log_r, log_ea, log_eh_ex, th_c)
                # Relative + absolute MSE so cold temps (0.32) and hot temps (1.20) are both well-fitted
                mse = torch.mean((pred - y) ** 2) + 0.25 * torch.mean(((pred - y) / y.clamp(min=0.2)) ** 2)
                ea = torch.exp(log_ea)
                eh_ex = torch.exp(log_eh_ex)
                prior = (
                    (ea - 0.70) ** 2
                    + 0.1 * (eh_ex - 2.2) ** 2
                    + 0.02 * (th_c - 33.0) ** 2
                )
                loss = mse + reg_w * prior
                loss.backward()
                opt.step()

            with torch.no_grad():
                pred = self._eval_torch(t_k, log_r, log_ea, log_eh_ex, th_c)
                final_loss = float((torch.mean((pred - y) ** 2) + reg_w * (torch.exp(log_ea) - 0.70) ** 2).item())
                if final_loss < best_loss and math.isfinite(final_loss):
                    best_loss = final_loss
                    ea_v = float(torch.exp(log_ea).clamp(0.15, 2.0).item())
                    eh_v = ea_v + float(torch.exp(log_eh_ex).clamp(0.2, 8.0).item())
                    th_v = float(th_c.clamp(25.0, 42.0).item())
                    r_v = float(torch.exp(log_r).item())
                    best_params = (r_v, ea_v, eh_v, th_v)

        self.r_ref, self.ea_ev, self.eh_ev, self.th_c = best_params
        return self

    def predict_rate(self, temp_c: float) -> float:
        t_k = float(temp_c) + 273.15
        th_k = self.th_c + 273.15
        arg1 = max(-20.0, min(20.0, (self.ea_ev / KB_EV_PER_K) * (1.0 / self.t_ref_k - 1.0 / t_k)))
        arg2 = max(-20.0, min(20.0, (self.eh_ev / KB_EV_PER_K) * (1.0 / th_k - 1.0 / t_k)))
        val = self.r_ref * math.exp(arg1) / (1.0 + math.exp(arg2))
        return float(max(0.05, val))

    def to_dict(self) -> dict:
        return {
            "type": "sharpe_schoolfield",
            "r_ref": float(self.r_ref),
            "Ea_eV": float(self.ea_ev),
            "Eh_eV": float(self.eh_ev),
            "Th_C": float(self.th_c),
            "T_ref_K": float(self.t_ref_k),
            "kB_eV_per_K": float(KB_EV_PER_K),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SharpeSchoolfieldBranch":
        br = cls()
        br.r_ref = float(d["r_ref"])
        br.ea_ev = float(d["Ea_eV"])
        br.eh_ev = float(d["Eh_eV"])
        br.th_c = float(d["Th_C"])
        br.t_ref_k = float(d.get("T_ref_K", T_REF_K))
        return br


class ConcaveSplineMLPBranch(BaseThermalBranch):
    """
    Smooth lightweight 1D MLP r_theta(T) with curvature regularization to model
    arbitrary smooth unimodal/concave developmental rate curves strictly from train_temps.
    """
    name = "mlp_spline"

    def __init__(self, hidden: int = 16):
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        ).double()

    def fit(self, train_temps: List[float], train_rates: List[float], steps: int = 1000, seed: int = 42):
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(1, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, 1),
        ).double()
        x = torch.tensor([(t - 26.0) / 10.0 for t in train_temps], dtype=torch.float64).unsqueeze(-1)
        y = torch.tensor(train_rates, dtype=torch.float64).unsqueeze(-1)
        grid = torch.linspace(-1.0, 1.2, 45, dtype=torch.float64).unsqueeze(-1)

        opt = torch.optim.AdamW(self.net.parameters(), lr=0.02, weight_decay=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            pred = F.softplus(self.net(x)) + 0.05
            mse = torch.mean((pred - y) ** 2)
            # Second-derivative smoothness & concavity preference across 16..38 C
            g_pred = F.softplus(self.net(grid)) + 0.05
            d2 = g_pred[2:] - 2.0 * g_pred[1:-1] + g_pred[:-2]
            smooth_loss = torch.mean(d2 ** 2) + 0.5 * torch.mean(F.relu(d2) ** 2)
            loss = mse + 2.0 * smooth_loss
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def predict_rate(self, temp_c: float) -> float:
        with torch.no_grad():
            x = torch.tensor([[(float(temp_c) - 26.0) / 10.0]], dtype=torch.float64)
            v = float((F.softplus(self.net(x)) + 0.05).item())
        return max(0.05, v)

    def to_dict(self) -> dict:
        grid_temps = [18.0, 21.0, 23.0, 26.0, 28.0, 30.0, 31.0, 32.0, 33.0, 36.0]
        return {
            "type": "mlp_spline",
            "hidden": self.hidden,
            "rate_lut": {str(int(t)): float(self.predict_rate(t)) for t in grid_temps},
        }


class UncertaintyBandModel:
    """
    Heteroscedastic normal residual bandwidth sigma_theta(T, s_env):
        sigma(T, s) = max(sigma_min, softplus(c0 + c1 * (s / 24.0) + c2 * |T - 26.0| / 10.0))
    Fitted via Gaussian NLL strictly on internal validation embryos of the training fold.
    """

    def __init__(self, sigma_min: float = 0.35):
        self.sigma_min = float(sigma_min)
        self.c0: float = 0.6
        self.c1: float = 0.2
        self.c2: float = 0.1

    def fit(self, residuals: np.ndarray, stages: np.ndarray, temps: np.ndarray, steps: int = 500):
        res = torch.tensor(np.asarray(residuals, dtype=np.float64))
        st = torch.tensor(np.asarray(stages, dtype=np.float64) / 24.0)
        dt = torch.tensor(np.abs(np.asarray(temps, dtype=np.float64) - 26.0) / 10.0)
        if len(res) < 10:
            return self

        c0 = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        c1 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        c2 = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([c0, c1, c2], lr=0.05)

        for _ in range(steps):
            opt.zero_grad()
            # Enforce non-negative growth with stage & thermal distance from 26 C
            sigma = self.sigma_min + F.softplus(c0 + F.softplus(c1) * st + F.softplus(c2) * dt)
            nll = torch.mean(torch.log(sigma) + 0.5 * (res / sigma) ** 2)
            reg = 1e-2 * (c0 ** 2 + c1 ** 2 + c2 ** 2)
            (nll + reg).backward()
            opt.step()

        self.c0 = float(c0.item())
        self.c1 = float(F.softplus(c1).item())
        self.c2 = float(F.softplus(c2).item())
        return self

    def predict_sigma(self, temp_c: float, s_env: np.ndarray) -> np.ndarray:
        s_arr = np.asarray(s_env, dtype=np.float64)
        z = self.c0 + self.c1 * (s_arr / 24.0) + self.c2 * (abs(float(temp_c) - 26.0) / 10.0)
        sp = np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -30.0, 20.0))))
        return (self.sigma_min + sp).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "sigma_min": float(self.sigma_min),
            "c0": float(self.c0),
            "c1_stage_per_24h": float(self.c1),
            "c2_temp_per_10C": float(self.c2),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UncertaintyBandModel":
        m = cls(sigma_min=float(d["sigma_min"]))
        m.c0 = float(d["c0"])
        m.c1 = float(d["c1_stage_per_24h"])
        m.c2 = float(d["c2_temp_per_10C"])
        return m


def fit_all_thermal_branches(
    train_temps: List[float],
    train_rate_map: Dict[float, float],
) -> Dict[str, BaseThermalBranch]:
    """Fit all 4 environmental branches strictly on training temperatures."""
    ts = sorted(train_temps)
    rs = [float(train_rate_map[t]) for t in ts]
    return {
        "no_temp": NoTempBranch().fit(ts, rs),
        "eat_linear": LinearEATBranch().fit(ts, rs),
        "sharpe_schoolfield": SharpeSchoolfieldBranch().fit(ts, rs),
        "mlp_spline": ConcaveSplineMLPBranch().fit(ts, rs),
    }


def estimate_self_calibrated_rates(
    emb_feats_train: List[dict],
    anchor_temp: Optional[float] = None,
    anchor_rate: float = 1.0,
) -> Tuple[Dict[float, float], dict]:
    """
    Estimate relative developmental rates r_self(T) STRICTLY from training-fold visual
    features WITHOUT using any external literature rate labels!

    Method:
      1. Choose anchor temperature T_ref in train_temps (prefers 26.0 C; if 26.0 C is held out,
         picks training temp closest to 26.0 C).
      2. Fit ridge-regularized linear stage regressor w on anchor-temp embeddings (delta_f -> t_elapsed).
      3. Project every other training temp's embryo embeddings through w to obtain apparent
         anchor-equivalent elapsed time s_hat(t), and compute robust median slope
         r_self(T) = median_e(slope(s_hat vs t_elapsed)) * anchor_rate.
    """
    by_t: Dict[float, List[dict]] = {}
    for e in emb_feats_train:
        by_t.setdefault(float(e["temp_c"]), []).append(e)
    temps = sorted(by_t.keys())
    if anchor_temp is None or anchor_temp not in by_t:
        # Prefer 26.0 C; on ties (e.g., 21 C vs 31 C), prefer warmer temp with broader stage coverage
        anchor_temp = min(temps, key=lambda t: (abs(t - 26.0), -t))

    # Build anchor-temp ridge regression: delta_f -> t_elapsed_h
    X_list, y_list = [], []
    for e in by_t[anchor_temp]:
        X_list.append(e["feat_in"])
        y_list.append(e["t_elapsed"])
    X_a = np.concatenate(X_list, axis=0).astype(np.float64)
    y_a = np.concatenate(y_list, axis=0).astype(np.float64)

    # Add bias column & ridge solve (X^T X + lam I) w = X^T y
    D = X_a.shape[1]
    Xb = np.concatenate([X_a, np.ones((len(X_a), 1), dtype=np.float64)], axis=1)
    lam = 50.0
    reg = np.eye(D + 1, dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_a)

    # Estimate relative slope for each training temperature within overlapping developmental range
    max_anchor_t = float(np.percentile(y_a, 90))
    rates: Dict[float, float] = {}
    pre_norm_rates: Dict[str, float] = {}
    per_temp_diagnostics: Dict[str, dict] = {}
    any_fallback = False
    for t in temps:
        t_key = str(int(t)) if abs(t - round(t)) < 1e-6 else f"{t:g}"
        tracks_t = by_t[t]
        n_total = len(tracks_t)
        if abs(t - anchor_temp) < 1e-6:
            rates[t] = float(anchor_rate)
            pre_norm_rates[t_key] = float(rates[t])
            per_temp_diagnostics[t_key] = {
                "n_total_tracks": n_total,
                "n_valid_tracks": n_total,
                "n_excluded_tracks": 0,
                "used_fallback": False,
                "fallback_reason": None,
                "raw_median_slope": float(anchor_rate),
                "pre_norm_rate": float(rates[t]),
            }
            continue
        slopes = []
        n_short = 0
        n_nonpos = 0
        for e in tracks_t:
            Xf = np.concatenate([e["feat_in"].astype(np.float64), np.ones((e["L"], 1), dtype=np.float64)], axis=1)
            pred_t = Xf @ w
            # Use frames where predicted stage stays inside anchor's reliable dynamic range
            te = e["t_elapsed"].astype(np.float64)
            m = (te >= 1.0) & (pred_t >= 0.5) & (pred_t <= max_anchor_t * 0.92)
            if m.sum() < 8:
                m = te >= 1.0
            if m.sum() >= 5:
                xm, ym = te[m], pred_t[m]
                slope = float(np.sum((xm - xm.mean()) * (ym - ym.mean())) / max(np.sum((xm - xm.mean()) ** 2), 1e-6))
                if slope > 0.05:
                    slopes.append(slope)
                else:
                    n_nonpos += 1
            else:
                n_short += 1
        used_fallback = len(slopes) == 0
        fallback_reason = None
        if used_fallback:
            any_fallback = True
            fallback_reason = (
                f"no_valid_positive_slope_gt_0.05 (n_total={n_total}, n_nonpos={n_nonpos}, n_short={n_short}); "
                "defaulted_to_1.0"
            )
            med = 1.0
        else:
            med = float(np.median(slopes))
        rates[t] = float(np.clip(med * anchor_rate, 0.15, 2.5))
        pre_norm_rates[t_key] = float(rates[t])
        per_temp_diagnostics[t_key] = {
            "n_total_tracks": n_total,
            "n_valid_tracks": len(slopes),
            "n_excluded_tracks": n_total - len(slopes),
            "used_fallback": used_fallback,
            "fallback_reason": fallback_reason,
            "raw_median_slope": float(med) if not used_fallback else None,
            "pre_norm_rate": float(rates[t]),
        }

    # Re-normalize into canonical 26.0 C equivalent clock units using fitted Sharpe-Schoolfield
    renorm_factor = 1.0
    if len(temps) >= 2 and abs(anchor_temp - 26.0) > 1e-4:
        ss_tmp = SharpeSchoolfieldBranch().fit(temps, [rates[t] for t in temps], steps=400)
        renorm_factor = float(max(0.15, ss_tmp.predict_rate(26.0)))
        rates = {t: float(np.clip(rates[t] / renorm_factor, 0.15, 2.5)) for t in temps}

    post_norm_rates = {
        (str(int(t)) if abs(t - round(t)) < 1e-6 else f"{t:g}"): float(rates[t])
        for t in temps
    }
    for t_key, diag in per_temp_diagnostics.items():
        diag["post_norm_rate"] = post_norm_rates[t_key]

    info = {
        "anchor_temp_c": float(anchor_temp),
        "anchor_rate": float(anchor_rate),
        "renormalization_r26_factor": float(renorm_factor),
        "any_fallback": bool(any_fallback),
        "pre_norm_rates": pre_norm_rates,
        "post_norm_rates": post_norm_rates,
        "estimated_train_rates": post_norm_rates,
        "per_temp_diagnostics": per_temp_diagnostics,
    }
    return rates, info
