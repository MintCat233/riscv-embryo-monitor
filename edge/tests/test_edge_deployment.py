"""Protect unrolled GRU math, real-result persistence, and failure visibility."""
import csv
import io
import json
import struct
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from fastapi.testclient import TestClient

from edge_export import DeploymentModel
from edge_web import create_app
from edge_worker import audit_modules
from embryo.data import sha256_file
from embryo.models import EmbryoHead


class ExportMathTest(unittest.TestCase):
    def test_kmodel_module_audit_distinguishes_storage_from_execution(self):
        header = struct.pack("<8I", 0x4B4D444C, 7, 0, 8, 2, 0, 0, 0)
        cpu = struct.pack("<16s4IQ", b"stackvm", 1, 0, 4, 0, 48) + b"\0" * 8
        kpu = struct.pack("<16s4IQ", b"k230", 1, 0, 3, 0, 40)
        audit = audit_modules(header + cpu + kpu)
        self.assertTrue(audit["has_kpu_module"])
        self.assertEqual([m["bytes"] for m in audit["modules"]], [48, 40])
        with self.assertRaises(ValueError):
            audit_modules(header + cpu + kpu[:-1])
        with self.assertRaises(ValueError):
            audit_modules(header + cpu + kpu + b"extra")

    def test_unrolled_gru_matches_original_across_times_and_features(self):
        torch.manual_seed(113)
        head = EmbryoHead("gru_dt", feature_dim=11, hidden_dim=7, frames=4).eval()
        deployed = DeploymentModel(nn.Identity(), head).eval()
        for _ in range(5):
            features = torch.randn(4, 11)
            metadata = torch.randn(1, 4, 3)
            current = torch.rand(1, 1)
            expected = head(features[None], current, metadata)
            torch.testing.assert_close(deployed(features, current, metadata), expected,
                                       atol=1e-6, rtol=1e-6)

    def test_single_keeps_time_input(self):
        head = EmbryoHead("single", feature_dim=4)
        with torch.no_grad():
            head.head.weight.zero_()
            head.head.weight[:, -1] = torch.tensor([1., -1.])
        model = DeploymentModel(nn.Identity(), head)
        features = torch.zeros(1, 4)
        difference = model(features, torch.ones(1, 1)) - model(features, torch.zeros(1, 1))
        torch.testing.assert_close(difference, torch.tensor([[1., -1.]]))


def fixture(root):
    image = root / "crop.png"
    Image.new("RGB", (240, 240), "gray").save(image)
    sample = {"id": "validation-1", "split": "validation", "track_id": "Normal/210531/A/1",
              "experiment": "210531_Normal", "label": 0, "relative_time_s": 9000.,
              "frames": [{"path": "crop.png", "sha256": sha256_file(image),
                          "relative_time_s": float(t), "frame_index": i}
                         for i, t in enumerate((1800, 6600, 8700, 9000))]}
    catalog = root / "catalog.json"
    catalog.write_text(json.dumps({"samples": [sample]}))
    checkpoints = {}
    for name in ("single", "gru_dt"):
        directory = root / name
        directory.mkdir()
        checkpoint = directory / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic unit-test identity only")
        checkpoints[name] = str(checkpoint)
        (directory / "model.kmodel").write_bytes(b"synthetic unit-test identity only")
        manifest = {"checkpoint_sha256": sha256_file(checkpoint), "onnx_sha256": "test"}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "conversion_report.json").write_text(json.dumps({
            **manifest, "complete": True, "kmodel_sha256": sha256_file(directory / "model.kmodel"),
        }))
    return {"catalog": str(catalog), "models": str(root), "history": str(root / "history.sqlite3"),
            "checkpoints": checkpoints, "remote": {"host": "test-only"}}


class WebWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = fixture(Path(self.tmp.name))
        self.app = create_app(self.config)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.headers = {"x-session-token": self.client.get("/api/config").json()["token"]}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.tmp.cleanup()

    def submit(self, backend="pytorch"):
        response = self.client.post("/api/predict", json={"sample_id": "validation-1",
                                    "model": "single", "backend": backend}, headers=self.headers)
        self.assertEqual(response.status_code, 202)
        identifier = response.json()["id"]
        for _ in range(100):
            result = self.client.get("/api/jobs/" + identifier).json()
            if result["state"] in ("complete", "failed"):
                return result
            time.sleep(.02)
        self.fail("Job did not complete")

    def test_real_result_record_notes_export_and_reopen(self):
        with patch.object(self.app.state.workspace, "reference", return_value=[2., -1.]):
            result = self.submit()
        self.assertEqual(result["state"], "complete")
        identifier = result["id"]
        response = self.client.put(f"/api/history/{identifier}/note",
                                  json={"note": "=review"}, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        exported = self.client.get("/api/export.json").json()
        self.assertEqual(exported[0]["note"], "=review")
        csv_text = self.client.get("/api/export.csv").text
        self.assertIn("'=review", csv_text)
        record = next(csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff"))))
        self.assertEqual(record["reference_label"], "NORMAL")
        self.assertTrue(record["inference_catalog_sha256"])
        csv_row = list(csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff"))))[0]
        self.assertEqual(csv_row["execution"], "Mac CPU · PyTorch")
        self.assertEqual(json.loads(csv_row["selected_frames"]), exported[0]["selected_frames"])
        self.assertEqual(json.loads(csv_row["input_window_s"]), [9000., 9000.])
        reopened = create_app(self.config)
        self.assertEqual(reopened.state.workspace.history()[0]["id"], identifier)
        reopened.state.workspace.close()

    def test_simulator_error_is_not_silently_replaced_by_reference(self):
        with patch.object(self.app.state.workspace.remote, "infer", side_effect=RuntimeError("SSH unavailable")):
            result = self.submit("simulator")
        self.assertEqual(result["state"], "failed")
        self.assertIn("SSH unavailable", result["error"])
        self.assertEqual(self.client.get("/api/history").json(), [])

    def test_invalid_inputs_and_missing_session_do_not_start_jobs(self):
        payload = {"sample_id": "unknown", "model": "single"}
        self.assertEqual(self.client.post("/api/predict", json=payload).status_code, 403)
        self.assertEqual(self.client.post("/api/predict", json=payload, headers=self.headers).status_code, 400)
        self.assertEqual(self.client.get("/api/image/validation-1/99").status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/missing").status_code, 404)
        self.assertEqual(self.client.get("/api/nonexistent").status_code, 404)

    def test_nextjs_frontend_entry_route(self):
        out_index = Path(__file__).resolve().parents[1] / "web" / "out" / "index.html"
        response = self.client.get("/")
        if out_index.is_file():
            self.assertEqual(response.status_code, 200)
            self.assertIn("text/html", response.headers["content-type"])
            self.assertIn("/_next/", response.text)
        else:
            self.assertEqual(response.status_code, 503)

    def test_offline_config_without_remote_allows_pytorch_and_reports_simulator_error(self):
        offline_config = dict(self.config)
        offline_config.pop("remote", None)
        app = create_app(offline_config)
        with TestClient(app) as client:
            cfg = client.get("/api/config").json()
            self.assertEqual(cfg["remote_host"], "")
            headers = {"x-session-token": cfg["token"]}
            resp = client.post("/api/predict", json={"sample_id": "validation-1",
                               "model": "single", "backend": "simulator"}, headers=headers)
            self.assertEqual(resp.status_code, 202)
            job_id = resp.json()["id"]
            for _ in range(100):
                state = client.get("/api/jobs/" + job_id).json()
                if state["state"] in ("complete", "failed"):
                    break
                time.sleep(.02)
            self.assertEqual(state["state"], "failed")
            self.assertIn("not configured", state["error"])

    def test_future_frame_and_changed_crop_rejected(self):
        path = Path(self.config["catalog"])
        data = json.loads(path.read_text())
        data["samples"][0]["frames"][-1]["relative_time_s"] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Wrong current time"):
            create_app(self.config)
        data["samples"][0]["frames"][-1]["relative_time_s"] -= 1
        path.write_text(json.dumps(data))
        (path.parent / "crop.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Crop identity"):
            create_app(self.config)

    def test_test_catalog_is_separate_and_single_frame_cannot_start_gru(self):
        path = Path(self.config["catalog"])
        data = json.loads(path.read_text())
        data.update(purpose="official_test_demo_only", not_for_calibration=True)
        sample = data["samples"][0]
        sample.update(split="test", available_models=["single"], frames=sample["frames"][-1:])
        path.write_text(json.dumps(data))
        config = dict(self.config, inference_catalog_sha256=sha256_file(path))
        app = create_app(config)
        with TestClient(app) as client:
            headers = {"x-session-token": client.get("/api/config").json()["token"]}
            result = client.post("/api/predict", json={"sample_id": sample["id"],
                                 "model": "gru_dt", "backend": "pytorch"}, headers=headers)
            self.assertEqual(result.status_code, 400)
            self.assertEqual(app.state.workspace.jobs, {})
            self.assertEqual(len(client.get("/api/config").json()["samples"][0]["frames"]), 1)
        data["samples"][0]["label"] = 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "catalog identity"):
            create_app(config)


if __name__ == "__main__":
    unittest.main()
