"""Recompute conversion errors and verify delivery identities from saved outputs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from embryo.data import sha256_file, write_json
from edge_worker import softmax, metrics


def audit(root, output):
    root = Path(root)
    summaries = []
    for variant, directory in (("float32", "models"), ("int16", "quantized")):
        for model in ("single", "gru_dt"):
            folder = root / directory / model
            manifest = json.loads((root / "models" / model / "manifest.json").read_text())
            report = json.loads((folder / "conversion_report.json").read_text())
            assert report["complete"] and report["quant_type"] == variant
            assert sha256_file(folder / "model.kmodel") == report["kmodel_sha256"]
            assert report["checkpoint_sha256"] == manifest["checkpoint_sha256"]
            assert report["onnx_sha256"] == manifest["onnx_sha256"]
            refs = manifest["references"]
            predictions = report["predictions"]
            assert [p["id"] for p in predictions] == [r["id"] for r in refs]
            a = np.array([r["logits"] for r in refs])
            b = np.array([p["logits"] for p in predictions])
            original, converted = softmax(a), softmax(b)
            error = float(np.max(np.abs(original-converted)))
            agreement = float(np.mean((original[:, 1] >= .5) == (converted[:, 1] >= .5)))
            np.testing.assert_allclose(converted, [p["scores"] for p in predictions], atol=1e-12)
            np.testing.assert_allclose(error, report["max_abs_score_error"], atol=1e-12)
            assert agreement == report["class_agreement"]
            assert metrics(refs, converted) == report["simulator_metrics"]
            assert metrics(refs, original) == report["reference_metrics"]
            assert (agreement >= .95 and error <= .05) == report["quality_gate"]["passed"]
            code = (folder / "model.kmodel").read_bytes()
            # Diagnostic tag inspection, in addition to successful runtime loading.
            has_kpu_tag = b"k230\0" in code
            assert has_kpu_tag == (variant != "float32")
            summaries.append({
                "model": model, "variant": variant, "samples": len(refs),
                "class_agreement": agreement, "max_abs_score_error": error,
                "max_score_error_percentage_points": error * 100,
                "kmodel_bytes": len(code), "kpu_module_tag_present": has_kpu_tag,
                "quality_gate_passed": report["quality_gate"]["passed"],
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "kmodel_sha256": report["kmodel_sha256"],
            })
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {"checked_at": datetime.now(timezone.utc).isoformat(),
                     "identity_and_recomputed_metrics_passed": True, "models": summaries})
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    audit(a.root, a.output)
