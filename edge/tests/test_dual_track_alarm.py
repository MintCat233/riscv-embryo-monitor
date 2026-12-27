"""Regression checks without large checkpoints, network access or training."""
import unittest
from unittest.mock import patch
import numpy as np
from dual_track import DualTrackEngine, has_thermal_clock, scope_diagnosis


class AlarmContractTest(unittest.TestCase):
    def test_no_time_origin_no_tempo_verdict(self):
        s = dict(dataset_kind="phenotype", temp_c=28.)
        self.assertFalse(has_thermal_clock(s))
        result = dict(track_a={}, track_b=dict(eligible_frames=4, alert_triggered=True),
                      diagnosis=dict(morph_alert=False, tempo_alert=True))
        out = scope_diagnosis(result, s)
        self.assertIsNone(out["diagnosis"]["tempo_alert"])
        self.assertIsNone(out["track_b"]["alert_triggered"])
        self.assertTrue(out["track_b"]["simulation_alert"])
        self.assertEqual(out["diagnosis"]["quadrant"], "morph_only")
        self.assertTrue(has_thermal_clock(dict(s, time_origin_hpf=1.)))

    def test_causal_reference_and_history(self):
        engine = DualTrackEngine()
        engine._early_cutoff = 2.5
        x = np.arange(18, dtype=np.float32)[:,None]
        times = list(range(0, 18*360, 360))
        with patch.object(engine, "_eval_track_b_sequence_alarm", side_effect=lambda x,*a:x):
            y = engine.evaluate_track_b_features(x,times,26.)
            np.testing.assert_allclose(y[:16], x[:16]/2)
            np.testing.assert_allclose(y[16:], x[16:]-7.5)
            for i in (1,4,13,16):
                np.testing.assert_array_equal(y[:i],engine.evaluate_track_b_features(x[:i],times[:i],26.))
            with self.assertRaises(ValueError):
                engine.evaluate_track_b_features(x[1:],times[1:],26.)
        self.assertFalse(engine._dense_history([0,360,1080]))
        with self.assertRaises(ValueError):
            engine._eval_track_b_sequence_alarm(x[:2],[360,360],26.)

    def test_sparse_temperature_window_excludes_unmatched_shape_head(self):
        s = dict(dataset_kind="multimodal", temp_c=21.)
        result = dict(track_a=dict(matched_well_baseline=None),track_b=dict(eligible_frames=4),
                      diagnosis=dict(morph_alert=True,tempo_alert=False))
        out = scope_diagnosis(result,s)
        self.assertIsNone(out["diagnosis"]["morph_alert"])
        self.assertFalse(out["diagnosis"]["tempo_alert"])
        self.assertEqual(out["diagnosis"]["quadrant"], "tempo_only")


class ContinuousCalibrationTest(unittest.TestCase):
    def setUp(self):
        from k230_board import continuous_alarm
        self.fn = continuous_alarm
        self.profile = self.fn.select_profile("ensemble", 26., True)

    def test_reference_and_fallback(self):
        self.assertEqual(self.profile["rate"], 1.)
        old_rate = self.fn.select_profile("single", 26., "thresholds_only", .9004)
        self.assertEqual(old_rate["rate"], .9004)
        self.assertIsNone(self.fn.select_profile("ensemble", 26., False))
        self.assertIsNone(self.fn.select_profile("single", 25.5, True))
        self.assertIsNone(self.fn.select_profile("single", 28., True))
        self.assertFalse(self.fn.board_pair_matches({"id": "other"}))

    def test_lag_is_prompt_and_uses_unsmoothed_signed_error(self):
        state = None
        for i, value in enumerate([5., -2., -2.1, -2.1, -2.1, 0.]):
            state = self.fn.update(self.profile, state, value, 0.1)
            self.assertEqual(self.fn.triggered(self.profile, state), i == 4)

    def test_prototype_and_advance_reject_short_spikes(self):
        for high, distance in [(8.,0.), (0.,6.)]:
            state = None
            for i in range(10):
                state = self.fn.update(self.profile, state, high, distance)
                self.assertEqual(self.fn.triggered(self.profile, state), i == 9)
        state = None
        for value in [0.,9.,9.,9.]+[0.]*12:
            state = self.fn.update(self.profile, state, value, 0.)
            self.assertFalse(self.fn.triggered(self.profile, state))

    def test_different_directions_do_not_form_a_run(self):
        state = None
        for value in [-3., -3., 3., -3., -3.]:
            state = self.fn.update(self.profile, state, value, 0.)
            self.assertFalse(self.fn.triggered(self.profile, state))
