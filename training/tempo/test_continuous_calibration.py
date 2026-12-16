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


if __name__ == "__main__":
    unittest.main()
