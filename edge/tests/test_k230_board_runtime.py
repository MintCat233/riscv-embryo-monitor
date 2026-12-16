"""Unit tests for the decoupled K230 board runtime (`preprocess`, `runners`, `model_manager`).

Mocks MicroPython's `ulab.numpy`, `nncase_runtime`, `cv2`, and `gc.mem_free` on desktop
Python so every board-side runner, hot-switch memory lifecycle, well baseline subtraction,
and per-frame feature cache is verified deterministically before flashing to SD card.
"""
import gc
import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np


K230_BOARD_DIR = str(Path(__file__).resolve().parents[1] / "k230_board")


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    def to_numpy(self) -> np.ndarray:
        return self._arr


class _FakeKpuEnv:
    def __init__(self):
        self.events = []
        self.cnn_calls = 0
        self.head_calls = 0

    def build_nn_module(self):
        env = self
        mod = types.ModuleType("nncase_runtime")

        class FakeKpu:
            def __init__(self):
                self.path = None
                self.inputs = {}

            def load_kmodel(self, path):
                self.path = str(path)
                env.events.append(("load", Path(self.path).name))

            def inputs_size(self):
                name = Path(self.path).name
                if "single" in name:
                    return 2
                if "gru_dt" in name:
                    return 3
                if "cnn" in name:
                    return 1
                return 3

            def outputs_size(self):
                name = Path(self.path).name
                if "temp_head" in name:
                    return 4
                if "head" in name:
                    return 2
                if "cnn_stage" in name:
                    return 2
                return 1

            def set_input_tensor(self, idx, tensor):
                self.inputs[idx] = tensor.to_numpy()

            def run(self):
                name = Path(self.path).name
                if "single" in name:
                    img = self.inputs[0]
                    t = self.inputs[1]
                    assert img.shape == (1, 3, 224, 224)
                    assert t.shape == (1, 1)
                    self.outputs = {0: _FakeTensor(np.array([[1.25, -0.75]], dtype=np.float32))}
                elif "gru_dt" in name:
                    img = self.inputs[0]
                    t = self.inputs[1]
                    meta = self.inputs[2]
                    assert img.shape == (4, 3, 224, 224)
                    assert t.shape == (1, 1)
                    assert meta.shape == (1, 4, 3)
                    self.outputs = {0: _FakeTensor(np.array([[2.0, -1.5]], dtype=np.float32))}
                elif "cnn_stage" in name:
                    img = self.inputs[0]
                    assert img.shape == (1, 3, 224, 224)
                    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
                    env.cnn_calls += 1
                    val = float(img.mean())
                    self.outputs = {
                        0: _FakeTensor(np.full((1, 1280), val, dtype=np.float32)),
                        1: _FakeTensor(np.array([[15.0]], dtype=np.float32)),
                    }
                elif "temp_head" in name:
                    df = self.inputs[0]
                    h_prev = self.inputs[1]
                    assert df.shape == (1, 1280)
                    assert h_prev.shape == (1, 64)
                    env.head_calls += 1
                    sv = 16.5 + float(df.mean())
                    zn = np.zeros((1, 64), dtype=np.float32)
                    zn[0, 0] = 1.0
                    self.outputs = {
                        0: _FakeTensor(np.array([[sv]], dtype=np.float32)),
                        1: _FakeTensor(np.array([[14.0]], dtype=np.float32)),
                        2: _FakeTensor(zn),
                        3: _FakeTensor(zn),
                    }
                elif "cnn" in name:
                    img = self.inputs[0]
                    assert img.shape == (1, 3, 224, 224)
                    # Verify unit01 preprocessing (strictly in [0, 1], never ImageNet shifted)
                    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
                    env.cnn_calls += 1
                    val = float(img.mean())
                    feat = np.full((1, 1280), val, dtype=np.float32)
                    self.outputs = {0: _FakeTensor(feat)}
                elif "head" in name:
                    df = self.inputs[0]
                    dt = self.inputs[1]
                    h_prev = self.inputs[2]
                    assert df.shape == (1, 1280)
                    assert dt.shape == (1, 1)
                    assert h_prev.shape == (1, 64)
                    env.head_calls += 1
                    score = float(df.mean()) + float(h_prev.mean()) + 0.1 * float(dt[0, 0])
                    h_next = np.full((1, 64), score, dtype=np.float32)
                    logits = np.array([[-score, score]], dtype=np.float32)
                    self.outputs = {0: _FakeTensor(logits), 1: _FakeTensor(h_next)}
                else:
                    raise AssertionError("Unexpected kmodel: " + self.path)

            def get_output_tensor(self, idx):
                return self.outputs[idx]

        mod.kpu = FakeKpu
        mod.from_numpy = lambda arr: _FakeTensor(arr)
        mod.shrink_memory_pool = lambda: env.events.append(("shrink", ""))
        mod.version = lambda: "2.11.0-mock"
        return mod


class _FakeCv2Module(types.ModuleType):
    COLOR_BGR2RGB = 4

    def __init__(self):
        super().__init__("cv2")

    @staticmethod
    def imread(path):
        # Deterministic pixel value encoded from file content (single byte repeated)
        b = Path(path).read_bytes()
        val = b[0] if b else 128
        return np.full((300, 300, 3), val, dtype=np.uint8)

    @staticmethod
    def cvtColor(img, code):
        return img[:, :, ::-1].copy()

    @staticmethod
    def resize(img, dsize):
        w, h = dsize
        return np.full((h, w, 3), int(img[0, 0, 0]), dtype=np.uint8)


class DecoupledK230RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.demo_dir = Path(self.tmp.name) / "embryo_demo"
        self.demo_dir.mkdir()
        (self.demo_dir / "models").mkdir()

        # Legacy built-ins
        (self.demo_dir / "single.kmodel").write_bytes(b"LDMK_single_stub")
        (self.demo_dir / "gru_dt.kmodel").write_bytes(b"LDMK_gru_dt_stub")

        # Decoupled split model directory
        split_dir = self.demo_dir / "models" / "v2_mobilenet_distilled"
        (split_dir / "well_baselines").mkdir(parents=True)
        (split_dir / "cnn.kmodel").write_bytes(b"LDMK_cnn_stub")
        (split_dir / "gru_head_stream.kmodel").write_bytes(b"LDMK_head_stub")
        # Baseline with constant value 0.25 -> 1280 float32s
        baseline = np.full((1280,), 0.25, dtype=np.float32)
        (split_dir / "well_baselines" / "a001.bin").write_bytes(struct.pack("<1280f", *baseline.tolist()))
        (split_dir / "well_baselines" / "baseline_index.json").write_text(
            json.dumps({"wells": {"Nodal/210423_Nodal_40_20_10_5uM/A001": "well_baselines/a001.bin"}}),
            encoding="utf-8",
        )
        (split_dir / "model_card.json").write_text(
            json.dumps({
                "id": "v2_mobilenet_distilled",
                "title": "去捷径蒸馏流式版 (A001优化)",
                "runner": "split_stream",
                "input_contract": "gru_dt",
                "cnn_kmodel": "cnn.kmodel",
                "head_kmodel": "gru_head_stream.kmodel",
                "baseline_index": "well_baselines/baseline_index.json",
                "feat_dim": 1280,
                "hidden_dim": 64,
                "quant_type": "float32",
            }),
            encoding="utf-8",
        )

        # Model 4: Multimodal stage split model directory
        mm_dir = self.demo_dir / "models" / "multimodal_mobilenet_v2_distilled"
        (mm_dir / "well_baselines").mkdir(parents=True)
        (mm_dir / "cnn_stage.kmodel").write_bytes(b"LDMK_cnn_stage_stub")
        (mm_dir / "gru_temp_head_stream.kmodel").write_bytes(b"LDMK_temp_head_stub")
        (mm_dir / "well_baselines" / "a001.bin").write_bytes(struct.pack("<1280f", *baseline.tolist()))
        (mm_dir / "well_baselines" / "baseline_index.json").write_text(
            json.dumps({"wells": {"Nodal/210423_Nodal_40_20_10_5uM/A001": "well_baselines/a001.bin"}}),
            encoding="utf-8",
        )
        proto_vec = [1.0] + [0.0] * 63
        (mm_dir / "model_card.json").write_text(
            json.dumps({
                "id": "multimodal_mobilenet_v2_distilled",
                "title": "轨道B · 10温度多模态发育时钟",
                "runner": "multimodal_stage",
                "input_contract": "gru_dt",
                "cnn_kmodel": "cnn_stage.kmodel",
                "head_kmodel": "gru_temp_head_stream.kmodel",
                "baseline_index": "well_baselines/baseline_index.json",
                "feat_dim": 1280,
                "hidden_dim": 64,
                "default_temp_c": 28.0,
                "quant_type": "float32",
                "track2_prototypes": {
                    "bin_width_h": 2.0,
                    "max_stage_h": 42.0,
                    "global_p95_cos_dist": 0.042,
                    "prototypes": [proto_vec for _ in range(21)],
                },
            }),
            encoding="utf-8",
        )

        # Synthetic image files (byte value encodes pixel intensity)
        self.frames = []
        for idx, val in enumerate((128, 150, 180, 200)):
            p = self.demo_dir / f"f{idx}.png"
            p.write_bytes(bytes([val]))
            self.frames.append(f"f{idx}.png")

        self.env = _FakeKpuEnv()
        self._saved_modules = {}
        ulab_pkg = types.ModuleType("ulab")
        ulab_pkg.numpy = np
        mocks = {
            "ulab": ulab_pkg,
            "ulab.numpy": np,
            "nncase_runtime": self.env.build_nn_module(),
            "cv2": _FakeCv2Module(),
        }
        for name, mod in mocks.items():
            self._saved_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod

        self._had_mem_free = hasattr(gc, "mem_free")
        if not self._had_mem_free:
            gc.mem_free = lambda: 4120000

        if K230_BOARD_DIR not in sys.path:
            sys.path.insert(0, K230_BOARD_DIR)
        for mod_name in ("preprocess", "runners", "model_manager"):
            sys.modules.pop(mod_name, None)

        import model_manager  # noqa: E402
        self.model_manager = model_manager

    def tearDown(self):
        for mod_name in ("preprocess", "runners", "model_manager"):
            sys.modules.pop(mod_name, None)
        for name, orig in self._saved_modules.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        if not self._had_mem_free and hasattr(gc, "mem_free"):
            delattr(gc, "mem_free")
        self.tmp.cleanup()

    def test_alarm_counts_frames_not_calls_and_rejects_replays(self):
        mgr = self.model_manager.ModelManager(str(self.demo_dir), log_fn=lambda _: None)
        name = "multimodal_mobilenet_v2_distilled"
        mgr.switch(name)
        b = mgr.active_runner
        b._sigma_at = lambda temp, stage: 1.
        b._sharpe_rate = lambda temp: 1.
        def run(times, offsets, **opts):
            values = iter(1 + t/3600 + x for t, x in zip(times, offsets))
            b._step_head = lambda delta, h: (0., next(values), None, h)
            return b.infer(dict(frame_paths=self.frames[:len(times)], frame_times_s=times,
                                track_id="Nodal/210423_Nodal_40_20_10_5uM/A001/1", **opts))
        batch = run([3600,7200,10800,14400], [2.25]*3+[0.])
        mm = batch["multimodal"]
        self.assertEqual(mm["first_alarm_index"], 2)
        self.assertEqual(mm["max_consec_exceed_dual"], 0)
        self.assertEqual(mm["consec_exceed_raw"], 0)
        self.assertGreater(batch["logits"][1], batch["logits"][0])
        self.assertFalse(run([3600], [2.25])["multimodal"]["alert_triggered"])
        with self.assertRaises(ValueError):
            run([3600], [2.25])
        self.assertFalse(run([7200], [2.25])["multimodal"]["alert_triggered"])
        self.assertTrue(run([10800], [2.25])["multimodal"]["alert_triggered"])
        self.assertFalse(run([3600], [2.25], reset_state=True)["multimodal"]["alert_triggered"])
        with self.assertRaises(ValueError):
            run([7200,7200], [3.,3.])
        with self.assertRaises(ValueError):
            b.infer(dict(frame_paths=self.frames, frame_times_s=[3600,7200,10800,14400],
                         track_id="unknown"))

    def test_time_metadata_and_warmup(self):
        mgr = self.model_manager.ModelManager(str(self.demo_dir), log_fn=lambda _: None)
        mgr.switch("v2_mobilenet_distilled")
        meta = [[0,3,1],[1,2,1],[1,1,1],[1,0,1]]
        self.assertEqual(mgr.active_runner._compute_dt_list(4, {"metadata":meta}), [0,1,1,1])
        mgr.switch("multimodal_mobilenet_v2_distilled")
        b = mgr.active_runner
        self.assertAlmostEqual(b._sigma_at(21, 2), b._sigma_at(31, 2))
        req = dict(frame_paths=self.frames, metadata=meta, current_time_days=3/24,
                   track_id="Nodal/210423_Nodal_40_20_10_5uM/A001/1")
        req["metadata"] = [[0,2.5,1],[.5,2,1],[1,1,1],[1,0,1]]
        self.assertEqual(b.infer(req)["multimodal"]["eligible_frames"], 3)
        req["metadata"] = None
        with self.assertRaises(ValueError):
            b.infer(req)

    def test_scan_hot_switch_and_all_three_runners_independently(self):
        mgr = self.model_manager.ModelManager(str(self.demo_dir), log_fn=lambda _: None)
        self.assertEqual(set(mgr.specs.keys()), {"single", "gru_dt", "v2_mobilenet_distilled", "multimodal_mobilenet_v2_distilled"})
        self.assertEqual(mgr.specs["single"]["runner"], "single")
        self.assertEqual(mgr.specs["gru_dt"]["runner"], "gru_dt")
        self.assertEqual(mgr.specs["v2_mobilenet_distilled"]["runner"], "split_stream")
        self.assertEqual(mgr.specs["multimodal_mobilenet_v2_distilled"]["runner"], "multimodal_stage")
        self.assertEqual(mgr.specs["v2_mobilenet_distilled"]["input_contract"], "gru_dt")

        meta4 = [[2.0, 0.0, 0.87], [0.66, 1.33, 0.92], [0.16, 0.5, 0.94], [0.0, 0.16, 0.95]]

        # 1) Legacy positional call for single
        r_single = mgr.infer("single", self.frames, 0.95)
        self.assertEqual(r_single["predicted_class"], "NORMAL")
        self.assertEqual(r_single["runner"], "single")

        # 2) Switch to gru_dt must shrink memory pool first
        r_gru = mgr.infer("gru_dt", self.frames, 0.95, meta4)
        self.assertEqual(r_gru["predicted_class"], "NORMAL")
        self.assertIn(("shrink", ""), self.env.events)

        # 3) Switch to decoupled split_stream model (4-frame rollout + well baseline subtraction)
        r_v2 = mgr.infer("v2_mobilenet_distilled", {
            "frame_paths": self.frames,
            "frame_keys": self.frames,
            "current_time_days": 0.95,
            "metadata": meta4,
            "track_id": "Nodal/210423_Nodal_40_20_10_5uM/A001/1",
        })
        self.assertEqual(r_v2["runner"], "split_stream")
        self.assertEqual(r_v2["predicted_class"], "NODAL")
        self.assertEqual(r_v2["matched_well_baseline"], "Nodal/210423_Nodal_40_20_10_5uM/A001")
        self.assertEqual(self.env.cnn_calls, 4)
        self.assertEqual(self.env.head_calls, 4)
        self.assertEqual(r_v2["feature_cache_hits"], 0)

        # 4) Re-running on overlapping frames reuses cached CNN features (0 extra CNN runs!)
        r_v2_cached = mgr.infer("v2_mobilenet_distilled", {
            "frame_paths": self.frames,
            "frame_keys": self.frames,
            "current_time_days": 0.95,
            "metadata": meta4,
            "track_id": "Nodal/210423_Nodal_40_20_10_5uM/A001/1",
        })
        self.assertEqual(self.env.cnn_calls, 4)
        self.assertEqual(r_v2_cached["feature_cache_hits"], 4)
        self.assertEqual(r_v2_cached["logits"], r_v2["logits"])

        # 5) Single-frame fast streaming mode only runs 1 head step
        r_v2_1step = mgr.infer("v2_mobilenet_distilled", {
            "frame_paths": self.frames,
            "frame_keys": self.frames,
            "current_time_days": 0.95,
            "metadata": meta4,
            "track_id": "Nodal/210423_Nodal_40_20_10_5uM/A001/1",
            "step_mode": "single_last",
            "keep_state": False,
        })
        self.assertEqual(r_v2_1step["frames_evaluated"], 1)
        self.assertEqual(r_v2_1step["predicted_class"], "NODAL")

        # 6) Switch to Model 4 (multimodal_stage runner)
        r_mm = mgr.infer("multimodal_mobilenet_v2_distilled", {
            "frame_paths": self.frames,
            "frame_keys": self.frames,
            "current_time_days": 0.95,
            "frame_times_s": [3600, 7200, 10800, 14400],
            "track_id": "Nodal/210423_Nodal_40_20_10_5uM/A001/1",
            "temp_c": 28.0,
        })
        self.assertEqual(r_mm["runner"], "multimodal_stage")
        self.assertIn("multimodal", r_mm)
        self.assertIsNone(r_mm["multimodal"]["proto_cos_dist"])
        self.assertEqual(r_mm["multimodal"]["stage_vis_h"], 14.0)

        # 7) Exported metadata matches WebUI board registration contract
        webui_list = mgr.export_for_webui()
        ids = {m["id"] for m in webui_list}
        self.assertEqual(ids, {"single", "gru_dt", "v2_mobilenet_distilled", "multimodal_mobilenet_v2_distilled"})
        for item in webui_list:
            self.assertIn(item["input_contract"], ("single", "gru_dt"))

        mgr.unload()


if __name__ == "__main__":
    unittest.main()
