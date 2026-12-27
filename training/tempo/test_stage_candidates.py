"""No real image training. Real GRU updates below use tiny, artificial input only."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import paired_study as paired
from run_paired_fold import check_cache, plan
import train_fold as tf
from config import ExperimentConfig
from stage_candidates import BalancedStageBank, LocalClock, progression_loss, persistent_bias_loss
from test_continuous_calibration import Clock, Fixed, embryo
from thermal_models import NoTempBranch, UncertaintyBandModel


class TestCandidates(unittest.TestCase):
    def test_freeze_and_speed_targets(self):
        y = torch.tensor([[1., 1.2, 1.2, 1.2, 1.4, 1.7, 2., 2., 2., 2., 2., 2.]])
        self.assertEqual(float(progression_loss(y, y)), 0.)
        self.assertAlmostEqual(float(progression_loss(y + 1., y)), 0., places=6)
        self.assertGreater(float(persistent_bias_loss(y + 1., y)), 0.)
        drift = torch.linspace(1., 3., 12).view(1, -1).requires_grad_()
        loss = progression_loss(drift, y) + persistent_bias_loss(drift, y)
        loss.backward()
        self.assertTrue(torch.isfinite(drift.grad).all())
        self.assertGreater(float(drift.grad.abs().sum()), 0.)
        self.assertEqual(float(progression_loss(y[:, :1], y[:, :1])), 0.)

    def test_equal_votes_with_unequal_sampling(self):
        a = np.array([[1., 0.], [0., 1.]])
        b = np.array([[0., 1.], [1., 0.]])
        c = np.array([[1., 1.], [1., 1.]])
        times = np.array([1., 3.])
        first = BalancedStageBank().fit([a, b, c], [times] * 3)
        second = BalancedStageBank().fit([np.repeat(a, 17, axis=0), b, c],
                                         [np.repeat(times, 17), times, times])
        np.testing.assert_allclose(first.prototypes, second.prototypes, atol=1e-6)
        np.testing.assert_allclose(first.bin_p95, second.bin_p95, atol=1e-6)
        self.assertAlmostEqual(first.global_p95, second.global_p95)
        self.assertEqual(first.donor_counts[:2].tolist(), [3, 3])

    def test_full_donor_exclusion_and_boundary(self):
        a = np.array([[1., 0.], [0., 1.]])
        b = np.array([[0., 1.], [1., 0.]])
        t = np.array([1., 3.])
        bank = BalancedStageBank().fit([a, b], [t, t])
        # Each donor is orthogonal to its only peer at both bin centers.
        self.assertAlmostEqual(bank.global_p95, 1.)
        smooth = BalancedStageBank().fit([a, a, b], [t, t, t])
        z = np.tile([1., 0.], (4, 1))
        scores = smooth.ratio(z, np.array([0., 1.99999, 2.00001, 100.]))
        self.assertLess(abs(scores[1] - scores[2]), .0001)
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaises(ValueError):
            BalancedStageBank().fit([a], [t])

    def test_clock_has_no_forced_anchor(self):
        clock = LocalClock(Clock(), {21.: .6, 31.: 1.2}, 26.)
        self.assertAlmostEqual(clock.predict_rate(26.), .9)
        self.assertAlmostEqual(clock.predict_rate(10.), Clock().predict_rate(10.))
        with self.assertRaises(ValueError):
            LocalClock(Clock(), {21.: .6, 26.: 1., 31.: 1.2}, 26.)

    def test_cache_timing_and_reused_rows(self):
        def row(i):
            return SimpleNamespace(embryo_id="a", temp_c=21., dataset_name="ds",
                                   npy_key="a.npy", row_idx=i)
        tr = SimpleNamespace(embryo_id="a", hpf=1 + np.arange(20) / 10.)
        cache = SimpleNamespace(records=[row(i) for i in range(20)], tracks=[tr],
                                arrays={"a.npy": range(20)})
        check_cache(cache)
        tr.hpf[9] += .05
        with self.assertRaisesRegex(ValueError, "six-minute"):
            check_cache(cache)
        cache.records[5].row_idx = 3
        with self.assertRaisesRegex(ValueError, "Repeated"):
            check_cache(cache)
        # R3 §3: check_cache must reject all-zero uint8 pixel arrays
        tr_ok = SimpleNamespace(embryo_id="a", hpf=1 + np.arange(20) / 10.)
        zero_cache = SimpleNamespace(records=[row(i) for i in range(20)], tracks=[tr_ok],
                                     arrays={"a.npy": np.zeros((20, 8, 8, 3), dtype=np.uint8)})
        with self.assertRaisesRegex(ValueError, "All-zero"):
            check_cache(zero_cache)
        nz_cache = SimpleNamespace(records=[row(i) for i in range(20)], tracks=[tr_ok],
                                   arrays={"a.npy": np.full((20, 8, 8, 3), 12, dtype=np.uint8)})
        check_cache(nz_cache)

    def test_launcher_matches_teacher_and_budget(self):
        main = plan(Path("out"), 26., False)
        teacher, student = plan(Path("out"), 26., True)
        self.assertIsNone(main[0][2])
        self.assertEqual(student[2], teacher[1])
        self.assertEqual(teacher[1].name, student[1].name)
        self.assertEqual(student[0].head_seeds, main[0][0].head_seeds)
        self.assertTrue(all(job[0].paired_study for job in [*main, teacher, student]))

    def test_teacher_and_student_selection(self):
        groups = [[SimpleNamespace(temp_c=t, embryo_id=f"{t}/{i}") for t in (21.,31.)
                   for i in ids] for ids in ((0,), (1,2,3,4))]
        groups.append([SimpleNamespace(temp_c=26., embryo_id="heldout")])
        members = tf.fold_membership(groups, 26.)
        selected = paired.selection_tracks(groups, 26., members)
        self.assertEqual(sorted(e.embryo_id for e in selected), members["selection"])
        self.assertEqual(sorted(members["selection"] + members["audit"]), members["val"])
        self.assertFalse(set(members["selection"]) & set(members["audit"]))
        self.assertFalse(paired.enabled(ExperimentConfig(exp_name="teacher_convnext_tiny", paired_study=True)))
        self.assertTrue(paired.enabled(ExperimentConfig(exp_name="student_mobilenet_distilled", paired_study=True)))

    def test_paired_fold_real_gru_synthetic_features(self):
        def track(t, i):
            e = embryo(t, i)
            e["feat_in"][:, 1] += .02 * i
            return SimpleNamespace(**e, hpf=e["t_hpf"], t_elapsed_h=e["t_elapsed"])
        train = [track(t, i) for t in (21., 31.) for i in (0, 1)]
        val = [track(t, i) for t in (21., 31.) for i in (2, 3, 4, 5)]
        test = [track(26., 0)]
        cache = SimpleNamespace(tracks=train + val + test, split_loto=lambda **kw: (train, val, test))
        cfg = ExperimentConfig(paired_study=True, head_epochs=1, head_steps_per_epoch=2,
                               head_batch_size=3, head_seeds=[71], head_hidden_dim=6,
                               head_proj_dim=8, head_seq_len=20)
        branches = dict(sharpe_schoolfield=Clock(), no_temp=NoTempBranch(),
                        eat_linear=Clock(), mlp_spline=Clock())
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(td)/cfg.exp_name/"holdout_26_0C"
            def features(cache, tracks, *args):
                if tracks is test:
                    locks = json.loads((folder / "paired_lock.json").read_text())
                    self.assertEqual(set(locks["arms"]), set(paired.ARMS))
                    self.assertTrue((folder / "thermal_calibration.json").exists())
                return [vars(t) for t in tracks]
            orig = tf.train_temporal_heads_stage
            with patch.object(tf, "train_backbone_stage", return_value=(Fixed(), None, {})) as cnn, \
                 patch.object(tf, "extract_track_features", features), \
                 patch.object(tf, "estimate_self_calibrated_rates", return_value=({}, {})), \
                 patch.object(tf, "fit_all_thermal_branches", return_value=branches), \
                 patch.object(tf, "train_temporal_heads_stage", wraps=orig) as heads, \
                 patch.object(tf.UncertaintyBandModel, "fit", return_value=UncertaintyBandModel()):
                result = tf.run_single_fold(cache, 26., cfg, folder, torch.device("cpu"))
            self.assertEqual(cnn.call_count, 1)
            self.assertEqual(heads.call_count, 2)
            ids = set(result["members"]["selection"])
            self.assertEqual({t.embryo_id for t in cnn.call_args.kwargs["val_tracks"]}, ids)
            self.assertEqual({e["embryo_id"] for e in heads.call_args_list[0].kwargs["va_embs"]}, ids)
            self.assertEqual({e["embryo_id"] for e in heads.call_args_list[1].args[1]}, ids)
            self.assertTrue(heads.call_args_list[1].kwargs["temporal_objective"])
            self.assertTrue(all((folder / name).is_file() for name in paired.FILES))
            res = json.loads((folder / "paired_results.json").read_text())
            self.assertEqual(set(res), set(paired.ARMS))
            for name, r in res.items():
                self.assertEqual(len(r["locked"]["by_scenario"]), 10)
                self.assertEqual(r["reference"]["normal_n"], 1)
            self.assertEqual(res["baseline"]["visual"], res["prototype"]["visual"])
            self.assertEqual(res["temporal"]["visual"], res["combined"]["visual"])
            a = torch.load(folder / "head_best.pt", weights_only=True)["state_dicts"][0]
            b = torch.load(folder / "paired_head.pt", weights_only=True)["state_dicts"][0]
            self.assertTrue(any(not torch.equal(a[k], b[k]) for k in a))
            tf.run_single_fold(cache, 26., cfg, folder, torch.device("cpu"))
            with self.assertRaises(RuntimeError):
                tf.run_single_fold(cache, 26., replace(cfg, paired_study=False), folder, torch.device("cpu"))
            (folder / "paired_lock.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "paired_lock"):
                tf.run_single_fold(cache, 26., cfg, folder, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
