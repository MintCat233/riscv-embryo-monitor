"""CPU-only regression tests. Never train weights or open an actual image cache."""
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import continuous_calibration as ca
import evaluation as ev
import train_fold as tf
from config import ExperimentConfig
from run_pro6000_suite import aggregate_suite
from thermal_models import BaseThermalBranch, NoTempBranch, UncertaintyBandModel


class Clock(BaseThermalBranch):
    name = "sharpe_schoolfield"

    def predict_rate(self, temp_c):
        return .9 + (temp_c - 26.) * .04

    def to_dict(self):
        return {"type": self.name}


class Fixed(torch.nn.Module):
    feat_dim = 3

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, temp_c, t_elapsed):
        y = x[:, :, 0] + .01 * temp_c
        return {"stage_seq": y, "stage_frame_aux": y, "state_norm": x}


def embryo(t, i):
    elapsed = np.arange(121, dtype=np.float32) / 10
    y = 1 + Clock().predict_rate(t) * elapsed
    x = np.column_stack([y, np.cos(y), np.sin(y)]).astype(np.float32)
    return dict(embryo_id=f"{t}/{i}", temp_c=t, t_elapsed=elapsed, t_hpf=1 + elapsed,
                feat_in=x, cnn_pred=y, hpf_init=1., L=len(y))


class TestCalibration(unittest.TestCase):
    def test_split_by_donor(self):
        val = [embryo(t, i) for t in (21., 31.) for i in range(5)]
        parts = ca.split_validation(val, [21., 31.], 26.)
        self.assertEqual(parts, ca.split_validation(val[::-1], [31., 21.], 26.))
        self.assertEqual(len({e["embryo_id"] for group in parts for e in group}), 10)
        for group in parts:
            self.assertEqual({e["temp_c"] for e in group}, {21., 31.})
        for invalid in (val + [val[0]], val + [embryo(26., 1)]):
            with self.assertRaises(ValueError):
                ca.split_validation(invalid, [21., 31.], 26.)

    def test_clock_and_sensor_never_rewrite_history(self):
        e = embryo(26., 7)
        branch = Clock()
        normal = ev.scenario_clock(e, branch, 26., 0)
        self.assertAlmostEqual(float(normal[100]), 10.)
        for kind in ev.STRESS_TEST_TYPES:
            x, sensor, k = ev.scenario_inputs(e, kind, 456)
            np.testing.assert_array_equal(sensor[:k], 26.)
            np.testing.assert_array_equal(x[:k], e["feat_in"][:k])
            env = ev.scenario_clock(e, branch, float(sensor[-1]), k)
            np.testing.assert_array_equal(env[:k + 1], normal[:k + 1])
            y = ev.predict_ensemble_sequence([Fixed()], x, sensor, e["t_elapsed"], "cpu")[0]
            np.testing.assert_array_equal(y[:k], e["feat_in"][:k, 0] + np.float32(.26))
            if "minus" in kind:
                self.assertLess(env[-1], normal[-1])
            elif "plus" in kind:
                self.assertGreater(env[-1], normal[-1])
            else:
                self.assertFalse(np.array_equal(x[k], e["feat_in"][k]))
        self.assertEqual(ev.scenario_inputs(e, "arrest_6h", 456)[2], 51)

    def test_short_track_does_not_invent_an_early_arrest(self):
        e = embryo(21., 0)
        for key in ("feat_in", "t_hpf", "t_elapsed"):
            e[key] = e[key][:60]
        e["L"] = 60
        x, _, start = ev.scenario_inputs(e, "arrest_8h", 1)
        self.assertEqual(start, e["L"])
        np.testing.assert_array_equal(x, e["feat_in"])

    def test_target_direction_follows_the_fitted_curve(self):
        bank = SimpleNamespace(global_p95=1., score=lambda z, env: np.zeros_like(env))
        branch = Clock()
        branch.predict_rate = lambda temp: 1. - (temp - 26.) * .04
        rows = ca.traces([embryo(31., 1)], [Fixed()], branch, bank, "cpu")
        targets = {r.kind: ca.CHANNELS[r.target] for r in rows}
        self.assertEqual(targets["temp_mismatch_minus4"], "lag")
        self.assertEqual(targets["temp_mismatch_plus5"], "advance")
        self.assertEqual(targets["morph_perturb_track2"], "prototype")

    def test_one_outlier_cannot_set_ceiling(self):
        def trials(outlier):
            rows = [ca.Trace(str(i), "normal", np.arange(15), np.full((15, 3), float(m)))
                    for i, m in enumerate([3] * 9 + [outlier])]
            return list(ca.candidates(rows))
        self.assertEqual(trials(10), trials(1e6))
        self.assertIn([2., 3., 3.], [p["limits"] for p in trials(10)])

    def test_simultaneous_first_alarm_and_silent_control(self):
        normal = ca.Trace("d", "normal", np.arange(10), np.zeros((10, 3)))
        p = {"limits": [2., 2., 1.], "runs": [3, 3, 3]}
        self.assertEqual(ca.normal_events([normal], p)["d"]["first_channels"], [])
        normal.scores[2:, 1:] = 3.
        event = ca.normal_events([normal], p)["d"]
        self.assertEqual(event["first_channels"], ["advance", "prototype"])
        self.assertEqual(event["first_hpf"], 4.)
        self.assertIsNone(event["channel_hpf"]["lag"])

    def test_paired_channel_and_false_alarms(self):
        p = {"limits": [2., 2., 1.], "runs": [3, 3, 3]}
        kind = "morph_perturb_track2"
        normal = ca.Trace("a", "normal", np.arange(12), np.zeros((12, 3)))
        change = ca.Trace("a", kind, normal.times, normal.scores.copy(), 4, 2)

        def score():
            return ca.measure([normal, change], p)
        change.scores[4:, 0] = 3
        other = score()
        self.assertEqual(other["by_scenario"][kind]["target_paired"], 0)
        change.scores[4:, 2] = 3
        good = score()
        self.assertEqual(good["by_scenario"][kind]["target_paired"], 1)
        self.assertIn(kind, ca.regressions(other, good))
        normal.scores[4:, 0] = 3
        self.assertEqual(score()["by_scenario"][kind]["target_paired"], 0)
        change.scores[:3, 1] = 3
        self.assertEqual(score()["by_scenario"][kind]["early"], 1)
        change.scores[:] = 0
        change.scores[::2, 0] = change.scores[1::2, 1] = 3
        self.assertEqual(score()["by_scenario"][kind]["missed"], 1)

    def test_audit_cannot_retune(self):
        val = [embryo(t, i) for t in (21., 31.) for i in range(4)]
        _, audit = ca.split_validation(val, [21., 31.], 26.)
        bank = SimpleNamespace(global_p95=1., score=lambda z, env: np.zeros_like(env))
        args = [val, [21., 31.], 26., [Fixed()], Clock(), bank, "cpu"]
        first = ca.calibrate(*args)
        for e in audit:
            e["feat_in"] += 20.
        again = ca.calibrate(*args)
        self.assertEqual(first["profile"], again["profile"])
        self.assertEqual(first["fit_trials"], again["fit_trials"])
        self.assertNotEqual(first["audit"], again["audit"])
        self.assertEqual(again["status"], "needs_review")
        with self.assertRaises(ValueError):
            ca.replay(audit, 26., first, *args[3:])

    def test_teacher_requires_matching_split_cache_temperature_and_digest(self):
        student = ExperimentConfig(exp_name="student_mobilenet_distilled")
        members = dict(train=["a"], val=["b"], test=["c"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "backbone_best.pt"
            for missing in (None, folder):
                with self.assertRaises(RuntimeError):
                    tf.teacher_input(student, missing, 26., "data", members)
            ckpt = dict(test_temp=26., exp_name="teacher_convnext_tiny", arch="convnext_tiny",
                        protocol_version=tf.EVAL_PROTOCOL_VERSION, data_fingerprint="data",
                        members=members, state_dict={"w": torch.ones(1)})
            torch.save(ckpt, path)
            sha = tf.sha256_path(path)
            (folder / "fold_result.json").write_text(json.dumps({"artifact_sha256": {path.name: sha}}))
            self.assertEqual(tf.teacher_input(student, folder, 26., "data", members)[1], sha)
            for temp, fp, split in [(21., "data", members), (26., "other", members),
                                    (26., "data", dict(members, test=["d"]))]:
                with self.assertRaises(RuntimeError):
                    tf.teacher_input(student, folder, temp, fp, split)
            torch.save(dict(ckpt, state_dict={"w": torch.zeros(1)}), path)
            with self.assertRaisesRegex(RuntimeError, "Unverified"):
                tf.teacher_input(student, folder, 26., "data", members)

    def test_temperature_and_donor_leak_rejected_before_training(self):
        tr, va, te = [SimpleNamespace(embryo_id=str(i), temp_c=t)
                      for i, t in enumerate([21., 21., 26.])]
        for parts in (([tr], [te], [va]), ([tr], [tr], [te]), ([te], [va], [te])):
            with self.assertRaises(ValueError):
                tf.fold_membership(parts, 26.)

    def test_fold_lock_replay_resume_and_report(self):
        def tr(t, i):
            e = embryo(t, i)
            return SimpleNamespace(**e, hpf=e["t_hpf"], t_elapsed_h=e["t_elapsed"])
        train = [tr(t, 0) for t in (21., 31.)]
        val = [tr(t, i) for t in (21., 31.) for i in (1, 2, 3)]
        test = [tr(26., 0)]
        cache = SimpleNamespace(tracks=train + val + test, split_loto=lambda **kw: (train, val, test))
        cfg = ExperimentConfig()
        branches = dict(sharpe_schoolfield=Clock(), no_temp=NoTempBranch(),
                        eat_linear=Clock(), mlp_spline=Clock())
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp) / cfg.exp_name / "holdout_26_0C"
            lock = folder / "thermal_calibration.json"

            def features(cache, tracks, *args):
                if tracks is test:
                    self.assertEqual(json.loads(lock.read_text())["continuous_alarm"]["spec"], ca.SPEC)
                return [vars(t) for t in tracks]
            with patch.object(tf, "train_backbone_stage", return_value=(Fixed(), None, {})), \
                 patch.object(tf, "extract_track_features", features), \
                 patch.object(tf, "estimate_self_calibrated_rates", return_value=({}, {})), \
                 patch.object(tf, "fit_all_thermal_branches", return_value=branches), \
                 patch.object(tf, "train_temporal_heads_stage", return_value=([Fixed()], [{"best_internal_val_mae_h": .2}])), \
                 patch.object(tf.UncertaintyBandModel, "fit", return_value=UncertaintyBandModel()):
                result = tf.run_single_fold(cache, 26., cfg, folder, torch.device("cpu"))
            self.assertTrue(ca.complete(result))
            self.assertEqual(result["continuous_alarm"], json.loads(lock.read_text())["continuous_alarm"])
            self.assertEqual(result["continuous_test"]["locked"]["normal_n"], 1)
            self.assertEqual(len(result["continuous_test"]["locked"]["by_scenario"]), 10)
            aggregate_suite(Path(tmp), [])
            report = (Path(tmp) / "SUITE_REPORT.md").read_text()
            for k in ca.SPEC["scenarios"]:
                self.assertIn(k, report)
            tf.run_single_fold(cache, 26., cfg, folder, torch.device("cpu"))
            with self.assertRaises(RuntimeError):
                tf.run_single_fold(cache, 26., replace(cfg, head_epochs=1), folder, torch.device("cpu"))
            head = folder / "head_best.pt"
            original = head.read_bytes()
            head.write_bytes(b"mismatched")
            with self.assertRaisesRegex(RuntimeError, "head_best.pt"):
                tf.run_single_fold(cache, 26., cfg, folder, torch.device("cpu"))
            with self.assertRaisesRegex(RuntimeError, "head_best.pt"):
                aggregate_suite(Path(tmp), [])
            head.write_bytes(original)
            fp = tf.compute_cache_data_fingerprint(cache)
            train[0].hpf[0] += .001
            self.assertNotEqual(fp, tf.compute_cache_data_fingerprint(cache))
            result.pop("continuous_test")
            self.assertFalse(ca.complete(result))

    def test_p02_exact_six_hour_boundary(self):
        """P02: 59th & 60th 6-min intervals must count within 6h; 61st must not (both f32 & f64)."""
        p = {"limits": [2.0, 2.0, 1.0], "runs": [3, 3, 3]}
        for dtype in (np.float32, np.float64):
            times = (1.0 + np.arange(180, dtype=dtype) * dtype(0.1))
            for onset_hpf in (4.1, 6.1):
                start = int(np.searchsorted(times, onset_hpf))
                normal = ca.Trace("e0", "normal", times, np.zeros((len(times), 3)))
                for steps_after, expected_within in ((59, 1), (60, 1), (61, 0)):
                    sc = np.zeros((len(times), 3))
                    trigger_idx = start + steps_after
                    # 3 consecutive frames ending exactly at trigger_idx
                    sc[trigger_idx - 2:trigger_idx + 1, 0] = 3.0
                    abn = ca.Trace("e0", "arrest_4h", times, sc, start=start, target=0)
                    res = ca.measure([normal, abn], p)["by_scenario"]["arrest_4h"]
                    self.assertEqual(res["target_paired"], 1, f"dtype={dtype} onset={onset_hpf} k={steps_after}")
                    self.assertEqual(res["target_within_6h"], expected_within,
                                     f"dtype={dtype} onset={onset_hpf} k={steps_after}")

    def test_p29_per_head_permutation_invariance(self):
        """P29: Independent hidden-unit permutation of head 0 or all 3 heads must not change prototype scores."""
        import copy
        import models
        from stage_candidates import BalancedStageBank

        torch.manual_seed(20261203)
        rng = np.random.default_rng(16)
        nets = [models.CausalStageLNGRU(16, 32, 32, 0.0).eval() for _ in range(3)]
        other = copy.deepcopy(nets)

        def permute_gru(m, perm):
            g = torch.cat([perm + 32 * i for i in range(3)])
            with torch.no_grad():
                for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
                    v = getattr(m.gru, name)
                    vv = v[g]
                    if name == "weight_hh_l0":
                        vv = vv[:, perm]
                    v.copy_(vv)
                m.head_seq.weight.copy_(m.head_seq.weight[:, perm])

        permute_gru(other[0], torch.randperm(32))
        t = np.arange(120, dtype=np.float64) / 10.0
        xs = [rng.normal(size=(120, 16)).astype(np.float32) for _ in range(16)]

        def run_both(cur_nets):
            out = [ev.predict_ensemble_sequence(cur_nets, x, 26.0, t, torch.device("cpu")) for x in xs]
            stages = [1.0 + t] * 8
            sb = models.StagePrototypeBank(bin_width_h=2.0, max_stage_h=42.0).fit([v[2] for v in out[:8]], stages)
            bb = BalancedStageBank(bin_width_h=2.0, max_stage_h=42.0).fit([v[2] for v in out[:8]], stages)
            r_sb = np.stack([sb.score(v[2], 1.0 + t) / sb.global_p95 for v in out[8:]])
            r_bb = np.stack([bb.ratio(v[2], 1.0 + t) for v in out[8:]])
            return np.stack([v[0] for v in out]), r_sb, r_bb

        u0, sb0, bb0 = run_both(nets)
        u1, sb1, bb1 = run_both(other)
        self.assertLess(float(np.max(np.abs(u0 - u1))), 1e-5)
        self.assertLess(float(np.max(np.abs(sb0 - sb1))), 1e-5)
        self.assertLess(float(np.max(np.abs(bb0 - bb1))), 1e-5)
        self.assertEqual(int(np.sum((sb0 > 1.0) != (sb1 > 1.0))), 0)
        self.assertEqual(int(np.sum((bb0 > 1.0) != (bb1 > 1.0))), 0)

        # Independently permute heads 1 and 2 with DIFFERENT permutations too
        permute_gru(other[1], torch.randperm(32))
        permute_gru(other[2], torch.randperm(32))
        u2, sb2, bb2 = run_both(other)
        self.assertLess(float(np.max(np.abs(sb0 - sb2))), 1e-5)
        self.assertLess(float(np.max(np.abs(bb0 - bb2))), 1e-5)
        self.assertEqual(int(np.sum((sb0 > 1.0) != (sb2 > 1.0))), 0)

    def test_p30_r3_sequence_sampler_bounds_and_clock(self):
        """P30 + R3 §2.1 & §2.3: Zero speed-warp end-clipping, full coverage when warp off, monotonic clock."""
        import dataset
        import random
        import sys

        class TrackRandom(random.Random):
            def __init__(self, seed):
                super().__init__(seed)
                self.modes = []

            def random(self):
                v = super().random()
                if sys._getframe(1).f_code.co_name == "sample_sequence_batch":
                    self.modes.append(v)
                return v

        t = np.arange(240, dtype=np.float64) / 10.0
        for L in (180, 194, 200, 204, 240):
            e = dict(temp_c=26.0, hpf_init=1.0, L=L, t_elapsed=t[:L],
                     feat_in=np.arange(L)[:, None].astype(np.float32))
            r = TrackRandom(20261203)
            X, _, _, t_seq = dataset.sample_sequence_batch([e], {26.0: 1.0}, 2000, 96, r, feat_noise_std=0.0)
            modes = np.asarray(r.modes)
            warp_mask = (modes >= 0.30) & (modes < 0.65)
            last_counts = (X[warp_mask, :, 0] == (L - 1)).sum(axis=1)
            self.assertEqual(int(np.sum(last_counts >= 3)), 0, f"L={L} had end-frame repeats >=3")
            # Physical monotonic clock must strictly advance (no frozen duplicate timestamps)
            self.assertTrue(np.all(np.diff(t_seq, axis=1) > 0.0))

        # R3 §2.1: anti_step_warp=False must cover late frames (index > 100 on L=240)
        e240 = dict(temp_c=26.0, hpf_init=1.0, L=240, t_elapsed=t,
                    feat_in=np.arange(240)[:, None].astype(np.float32))
        X_nowarp, _, _, _ = dataset.sample_sequence_batch(
            [e240], {26.0: 1.0}, 500, 96, random.Random(42), anti_step_warp=False, feat_noise_std=0.0
        )
        self.assertGreater(int(np.sum(X_nowarp[:, :, 0] > 100)), 10000)

    def test_r4_equal_temperature_remainder_sampling(self):
        """R4: StageUniformFrameSampler must assign batch_size % n_temps remainders uniformly."""
        import dataset

        tracks = []
        temps = [18.0, 21.0, 23.0, 28.0, 30.0, 31.0, 32.0, 33.0, 36.0]
        g = 0
        for t in temps:
            L = 20
            tracks.append(dataset.EmbryoTrack(
                embryo_id=f"{t}/0", temp_c=t, date="d", dataset_name="ds", well_xy="XY0",
                hpf_init=1.0, lo=np.arange(L, dtype=np.int64),
                hpf=1.0 + np.arange(L, dtype=np.float64) * 0.1,
                t_elapsed_h=np.arange(L, dtype=np.float64) * 0.1,
                global_indices=np.arange(g, g + L, dtype=np.int64),
                npy_key="k.npy", row_indices=np.arange(L, dtype=np.int64),
            ))
            g += L
        sampler = dataset.StageUniformFrameSampler(tracks, {t: 1.0 for t in temps}, seed=20261203)
        counts = {t: 0 for t in temps}
        for _ in range(1500):
            _, _, ts, _ = sampler.sample_batch(96)
            for tv in ts:
                counts[float(tv)] += 1
        vals = list(counts.values())
        self.assertLess(max(vals) / min(vals), 1.04)

    def test_r3_single_frame_no_early_sub_and_p24_p25_p26(self):
        """R3 §2.2, P24 self-cal fallback diagnostics, P25 bit-exact thermal replay, P26 non-finite AUC."""
        import config
        import models
        import thermal_models as tm

        # R3 §2.2: single_frame_no_gru disables early baseline subtraction
        cfg_sf = config.get_ablation_presets()["single_frame_no_gru"]
        self.assertFalse(cfg_sf.use_early_sub)
        raw = np.arange(60 * 4, dtype=np.float32).reshape(60, 4)
        hpf = 1.0 + np.arange(60, dtype=np.float64) * 0.1
        f1, _, _ = models.compute_causal_delta_features(raw, hpf, use_early_sub=False)
        raw2 = raw.copy()
        raw2[:16] += 99.0
        f2, _, _ = models.compute_causal_delta_features(raw2, hpf, use_early_sub=False)
        np.testing.assert_array_equal(f1[16:], f2[16:])

        # P24: self-calibrated rate estimator reports fallback & track counts
        te = np.arange(160, dtype=np.float64) * 0.1
        e26 = dict(temp_c=26.0, L=160, t_elapsed=te, feat_in=te[:, None].astype(np.float32))
        e21_bad = dict(temp_c=21.0, L=160, t_elapsed=te, feat_in=(-te)[:, None].astype(np.float32))
        e21_zero = dict(temp_c=21.0, L=160, t_elapsed=te, feat_in=np.zeros((160, 1), dtype=np.float32))
        rates, info = tm.estimate_self_calibrated_rates([e26, e21_bad, e21_zero], anchor_temp=26.0)
        self.assertTrue(info["any_fallback"])
        d21 = info["per_temp_diagnostics"]["21"]
        self.assertTrue(d21["used_fallback"])
        self.assertEqual(d21["n_total_tracks"], 2)
        self.assertEqual(d21["n_valid_tracks"], 0)
        self.assertEqual(d21["n_excluded_tracks"], 2)
        self.assertIsNotNone(d21["fallback_reason"])

        # P25: Sharpe-Schoolfield & EAT & UncertaintyBand bit-exact to_dict -> from_dict roundtrip
        train_t = [t for t in config.ALL_TEMPS if t != 26.0]
        train_r = [config.SPECIES_RATES_26C[t] for t in train_t]
        ss = tm.SharpeSchoolfieldBranch().fit(train_t, train_r, steps=200)
        ss_rt = tm.SharpeSchoolfieldBranch.from_dict(json.loads(json.dumps(ss.to_dict())))
        grid = np.arange(240, dtype=np.float64) * 0.1
        np.testing.assert_array_equal(ss.predict_stage(26.0, grid, 1.0), ss_rt.predict_stage(26.0, grid, 1.0))
        eat = tm.LinearEATBranch().fit(train_t, train_r)
        eat_rt = tm.LinearEATBranch.from_dict(json.loads(json.dumps(eat.to_dict())))
        self.assertEqual(eat.predict_rate(26.0), eat_rt.predict_rate(26.0))

        # P26: ROC-AUC never fabricates 1.0 or 0.5 on NaN/Inf or single-class inputs
        self.assertIsNone(ev.roc_auc_numpy([0, 1, 1], [0.0, 1.0, float("nan")]))
        self.assertIsNone(ev.roc_auc_numpy([0, 1], [0.0, float("nan")]))
        self.assertIsNone(ev.roc_auc_numpy([0, 1], [0.0, float("inf")]))
        self.assertIsNone(ev.roc_auc_numpy([0, 0], [0.1, 0.9]))
        st = ev.roc_auc_checked([0, 1, 1], [0.0, 1.0, float("nan")])
        self.assertFalse(st["evaluable"])
        self.assertEqual((st["n_raw"], st["n_finite"], st["n_nonfinite"]), (3, 2, 1))
        self.assertAlmostEqual(ev.roc_auc_numpy([0, 1], [0.1, 0.9]), 1.0)

    def test_p27_p28_onnx_parity_and_config_guards(self):
        """P27: All 9 parity keys independently checked for finiteness & tolerance; P28: missing calibration rejected."""
        import export_k230_onnx as exp

        clean = {k: 1e-5 for k in exp.PARITY_METRIC_KEYS}
        res_ok = exp.verify_parity_metrics(clean, max_tol=5e-4)
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["failed_metrics"], {})
        for key in exp.PARITY_METRIC_KEYS:
            for bad_val in (0.02, float("nan"), float("inf"), -1e-4):
                injected = dict(clean, **{key: bad_val})
                res_bad = exp.verify_parity_metrics(injected, max_tol=5e-4)
                self.assertFalse(res_bad["passed"], f"Should fail for {key}={bad_val}")
                self.assertIn(key, res_bad["failed_metrics"])

        # P28: Missing thermal_calibration.json must raise FileNotFoundError
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td) / "fold"
            fdir.mkdir()
            torch.save({"arch": "mobilenet_v2", "feat_dim": 1280, "use_zscore": True, "use_early_sub": False, "state_dict": {}},
                       fdir / "backbone_best.pt")
            torch.save({"head_type": "causal_ln_gru", "proj_dim": 128, "hidden_dim": 64, "state_dicts": [{}]},
                       fdir / "head_best.pt")
            with self.assertRaises(FileNotFoundError):
                exp.export_k230_bundle(fdir, Path(td) / "out")

    def test_p01_backbone_reuse_and_r3_count_and_pixel_fp(self):
        """P01: Donor backbone cryptographic check; R3 §3: pixel digest changes on frame 0 edit & count tampering rejected."""
        cfg_main = ExperimentConfig(exp_name="ours_nonlinear_temp", reserve_audit=True)
        cfg_abl = ExperimentConfig(exp_name="no_anti_step_warp", anti_step_warp=False, reserve_audit=True)
        cfg_bad = ExperimentConfig(exp_name="no_zscore_no_aug", use_zscore=False, use_aug=False, reserve_audit=True)
        members = dict(train=["a"], val=["b"], selection=["b"], audit=[], test=["c"])
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "backbone_best.pt"
            ckpt = dict(
                test_temp=26.0, exp_name="ours_nonlinear_temp", arch="mobilenet_v2",
                protocol_version=tf.EVAL_PROTOCOL_VERSION, data_fingerprint="dfp",
                members=members, teacher_sha256=None,
                cnn_signature=tf.backbone_cnn_signature(cfg_main),
                state_dict={"w": torch.ones(1)},
            )
            torch.save(ckpt, p)
            sha = tf.sha256_path(p)
            (folder / "fold_result.json").write_text(json.dumps({"artifact_sha256": {p.name: sha}}))
            _, got_sha = tf.backbone_input(cfg_abl, folder, 26.0, "dfp", members)
            self.assertEqual(got_sha, sha)
            with self.assertRaisesRegex(RuntimeError, "cnn_signature"):
                tf.backbone_input(cfg_bad, folder, 26.0, "dfp", members)

        # R3 §3: pixel digest inside compute_cache_data_fingerprint changes when frame 0 changes
        arr = np.full((10, 8, 8, 3), 50, dtype=np.uint8)
        tr = SimpleNamespace(embryo_id="e0", temp_c=26.0, npy_key="p.npy",
                             hpf=np.arange(10, dtype=np.float64), t_elapsed_h=np.arange(10, dtype=np.float64),
                             lo=np.arange(10, dtype=np.int64), row_indices=np.arange(10, dtype=np.int64))
        c = SimpleNamespace(tracks=[tr], arrays={"p.npy": arr})
        fp1 = tf.compute_cache_data_fingerprint(c)
        arr[0, 0, 0, 0] = 51
        fp2 = tf.compute_cache_data_fingerprint(c)
        self.assertNotEqual(fp1, fp2)

        # R3 §3: validate_continuous_counts rejects normal_fp > normal_n
        bad_m = dict(normal_n=1, normal_fp=2, by_scenario={
            k: dict(n=1, ineligible=0, early=0, clean=1, missed=0, paired=1, target_paired=1,
                    target_within_6h=1, by_channel={"lag": {"n": 1, "paired": 1}})
            for k in ca.SPEC["scenarios"]
        })
        errs = tf.validate_continuous_counts(bad_m, 1, "test")
        self.assertTrue(any("normal_fp" in e for e in errs))

    def test_round9_fov_disjoint_split_loto_and_validation(self):
        """Round 9: Track B split_loto + split_validation keep dataset_name/well_xy strictly disjoint across 4 splits."""
        import dataset
        import paired_study

        # Build synthetic multi-FOV tracks across 3 temps, 6 FOVs per temp, 4 embryos per FOV
        tracks = []
        by_t = {}
        for t in (21.0, 26.0, 31.0):
            by_t[t] = []
            for f in range(6):
                for j in range(4):
                    eid = f"ds_{int(t)}/E{f}_{j}"
                    tr = dataset.EmbryoTrack(
                        embryo_id=eid, temp_c=t, date="d", dataset_name=f"ds_{int(t)}", well_xy=f"XY{f:02d}",
                        hpf_init=1.0, lo=np.arange(20, dtype=np.int64),
                        hpf=1.0 + np.arange(20, dtype=np.float64) * 0.1,
                        t_elapsed_h=np.arange(20, dtype=np.float64) * 0.1,
                        global_indices=np.arange(20, dtype=np.int64),
                        npy_key=f"p_{int(t)}.npy", row_indices=np.arange(20, dtype=np.int64),
                    )
                    tracks.append(tr)
                    by_t[t].append(tr)

        mock_cache = dataset.MedakaMultimodalCache.__new__(dataset.MedakaMultimodalCache)
        mock_cache.tracks = tracks
        mock_cache.tracks_by_temp = by_t
        mock_cache.available_temps = [21.0, 26.0, 31.0]

        for held in (21.0, 26.0, 31.0):
            groups = mock_cache.split_loto(test_temp=held, val_frac=0.20, seed=20261203)
            members = tf.fold_membership(groups, held)
            sel = paired_study.selection_tracks(groups, held, members)
            tr_g, va_g, te_g = groups
            sel_ids = {t.embryo_id for t in sel}
            aud_ids = set(members["audit"])
            fov_tr = {f"{t.dataset_name}/{t.well_xy}" for t in tr_g}
            fov_sel = {f"{t.dataset_name}/{t.well_xy}" for t in va_g if t.embryo_id in sel_ids}
            fov_aud = {f"{t.dataset_name}/{t.well_xy}" for t in va_g if t.embryo_id in aud_ids}
            fov_te = {f"{t.dataset_name}/{t.well_xy}" for t in te_g}
            self.assertTrue(fov_tr and fov_sel and fov_aud and fov_te)
            for a_set, b_set in ((fov_tr, fov_sel), (fov_tr, fov_aud), (fov_sel, fov_aud),
                                 (fov_tr, fov_te), (fov_sel, fov_te), (fov_aud, fov_te)):
                self.assertEqual(a_set & b_set, set())


if __name__ == "__main__":
    unittest.main()
