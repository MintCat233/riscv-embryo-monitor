"""Export the retained single/GRU models with fixed, causal input contracts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V2_Weights
from PIL import Image

from embryo.data import sha256_file, write_json
from embryo.features import PREPROCESS, MOBILENET_V2_SHA256
from embryo.finetune import load_finetuned
from embryo.sampling import collate


class DeploymentModel(nn.Module):
    """Exactly unroll four PyTorch GRU steps; no training or parameter changes."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.classifier = backbone, head.head
        self.kind, self.frames = head.kind, head.frames
        if self.kind not in ("single", "gru_dt"):
            raise ValueError("Deployment currently supports single and gru_dt")
        if self.kind == "gru_dt":
            self.gru = head.gru

    def forward(self, images, current_time, metadata=None):
        features = self.backbone(images)
        if self.kind == "single":
            return self.classifier(torch.cat((features, current_time), dim=1))
        # PyTorch gate order is reset, update, new. Reset is applied AFTER
        # the recurrent linear transform, including its new-gate bias.
        inputs = torch.cat((features.reshape(1, self.frames, -1), metadata), dim=2)
        hidden = torch.zeros_like(self.gru.bias_hh_l0[:self.gru.hidden_size]).reshape(1, -1)
        for i in range(self.frames):
            ir, iz, inn = F.linear(inputs[:, i], self.gru.weight_ih_l0,
                                  self.gru.bias_ih_l0).chunk(3, dim=1)
            hr, hz, hn = F.linear(hidden, self.gru.weight_hh_l0,
                                 self.gru.bias_hh_l0).chunk(3, dim=1)
            reset, update = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            new = torch.tanh(inn + reset * hn)
            hidden = (1 - update) * new + update * hidden
        return self.classifier(torch.cat((hidden, current_time), dim=1))


def load_inputs(sample, root, kind):
    frames = sample["frames"] if kind != "single" else sample["frames"][-1:]
    times = np.array([f["relative_time_s"] for f in frames], dtype=np.float64)
    if (len(frames) != (1 if kind == "single" else 4) or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)
            or times[-1] != sample["relative_time_s"]):
        raise ValueError("Invalid fixed-frame causal input")
    root = Path(root).resolve()
    transform = MobileNet_V2_Weights.IMAGENET1K_V2.transforms()
    images = []
    for row in frames:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != row["sha256"]:
            raise ValueError("Crop identity mismatch")
        with Image.open(path) as picture:
            images.append(transform(picture.convert("RGB")))
    images = torch.stack(images)
    current = torch.tensor([[sample["relative_time_s"] / 86400]], dtype=torch.float32)
    meta = np.stack((np.r_[0, np.diff(times)] / 3600,
                     (sample["relative_time_s"] - times) / 3600,
                     np.ones(len(times))), axis=1).astype("float32")[None]
    args = (images, current)
    if kind != "single":
        args += (torch.from_numpy(meta),)
    return args


def export(checkpoint, catalog_path, destination):
    import onnx
    import onnxruntime as ort
    root = Path(catalog_path).resolve().parent
    catalog = json.loads(Path(catalog_path).read_text())
    backbone, head, saved = load_finetuned(checkpoint, "cpu")
    source = saved["cache_provenance"]["provenance"]
    if source["preprocess"] != PREPROCESS or source["weights_sha256"] != MOBILENET_V2_SHA256:
        raise ValueError("Unexpected input preprocessing")
    config = saved["config"]
    if config["frames"] != 4:
        raise ValueError("This deployment contract requires four frames")
    torch.set_num_threads(4)
    model = DeploymentModel(backbone, head).eval()
    kind = head.kind
    out = Path(destination).resolve() / kind
    out.mkdir(parents=True, exist_ok=True)
    names = ["images", "current_time"] + (["metadata"] if kind != "single" else [])
    samples = catalog["samples"]
    # Calibration must come from training dates, checks from held-out dev dates.
    for sample in samples:
        allowed = config["train_dates"] if sample["split"] == "train" else config["validation_dates"]
        if sample["experiment"][:6] not in allowed or sample["split"] not in ("train", "validation"):
            raise ValueError("Sample date/split is outside the development partition")
    example = load_inputs(samples[0], root, kind)
    onnx_path = out / "model.onnx"
    torch.onnx.export(model, example, str(onnx_path), input_names=names,
                      output_names=["logits"], opset_version=13, dynamo=False)
    graph = onnx.load(onnx_path)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    calibrate, validation, references, checks = [], [], [], []
    with torch.inference_mode():
        for sample in samples:
            args = load_inputs(sample, root, kind)
            features = backbone(args[0]).numpy()
            original_batch = collate(features, [{
                "indices": list(range(len(features))),
                "selected_times_s": [f["relative_time_s"] for f in
                                     (sample["frames"] if kind != "single" else sample["frames"][-1:])],
                "time_s": sample["relative_time_s"],
            }], "cpu", config["frames"])
            original = head(*original_batch[:4]).numpy()
            unfolded = model(*args).numpy()
            values = [x.numpy() for x in args]
            converted = session.run(None, dict(zip(names, values)))[0]
            np.testing.assert_allclose(unfolded, original, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(converted, original, rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(torch.softmax(torch.from_numpy(converted), 1).numpy(),
                                       torch.softmax(torch.from_numpy(original), 1).numpy(),
                                       rtol=1e-4, atol=1e-4)
            checks.append({"id": sample["id"], "split": sample["split"],
                           "unroll_max_abs": float(np.max(np.abs(unfolded-original))),
                           "onnx_max_abs": float(np.max(np.abs(converted-original)))})
            if sample["split"] == "train":
                calibrate.append(values)
            else:
                validation.append(values)
                references.append({"id": sample["id"], "track_id": sample["track_id"],
                                   "label": sample["label"], "logits": original[0].tolist()})
    for name, group in (("calibration", calibrate), ("validation", validation)):
        if not group:
            raise ValueError(f"Missing {name} examples")
        np.savez_compressed(out / f"{name}.npz",
                 **{key: np.stack([s[i] for s in group]) for i, key in enumerate(names)})
    manifest = {
        "schema_version": 1, "model": kind, "config": config,
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint": str(Path(checkpoint).resolve()),
        "onnx_sha256": sha256_file(onnx_path), "input_names": names,
        "input_shapes": [list(x.shape) for x in example],
        "preprocess": PREPROCESS, "fixed_frames": 1 if kind == "single" else 4,
        "calibration_samples": len(calibrate), "validation_samples": len(validation),
        "time_definition": "seconds since original well acquisition start; current_time=seconds/86400",
        "metadata": "delta_hours, age_hours, valid=1; four distinct chronological frames",
        "class_mapping": {"NORMAL": 0, "NODAL": 1},
        "references": references, "export_checks": checks,
        "catalog_sha256": sha256_file(catalog_path),
        "scope": "complete CNN + time input + classifier; GRU exactly unrolled for gru_dt",
    }
    for name in ("calibration.npz", "validation.npz"):
        manifest[name + "_sha256"] = sha256_file(out / name)
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"model": kind, "onnx": str(onnx_path),
                      "max_abs": max(c["onnx_max_abs"] for c in checks)}, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    export(a.checkpoint, a.catalog, a.output)
