"""Windows nncase compiler and persistent simulator, controlled over SSH."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys
import time

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def audit_modules(code):
    """Read nncase v7 module headers; byte shares are not compute shares."""
    if len(code) < 32:
        raise ValueError("Truncated kmodel header")
    magic, version, _, alignment, count, *_ = struct.unpack_from("<8I", code)
    if magic != 0x4B4D444C or version != 7 or alignment != 8:
        raise ValueError("Unsupported kmodel format")
    offset, modules = 32, []
    for _ in range(count):
        if offset + 40 > len(code):
            raise ValueError("Truncated module header")
        kind, module_version, sections, functions, _, size = struct.unpack_from("<16s4IQ", code, offset)
        if size < 40 or offset + size > len(code):
            raise ValueError("Invalid module size")
        modules.append({"kind": kind.split(b"\0")[0].decode("ascii"),
                        "version": module_version, "sections": sections,
                        "functions": functions, "bytes": size})
        offset += size
    if offset != len(code):
        raise ValueError("Unexpected bytes after modules")
    return {"modules": modules, "has_kpu_module": any(m["kind"] == "k230" for m in modules),
            "interpretation": "Module storage bytes, not operation count or hardware speed"}


def metrics(refs, probabilities):
    counts = Counter(r["track_id"] for r in refs)
    cm = np.zeros((2, 2))
    for row, prob in zip(refs, probabilities):
        cm[row["label"], int(prob[1] >= prob[0])] += 1 / counts[row["track_id"]]
    tn, fp, fn, tp = cm.ravel()
    def div(a, b):
        return float(a / b) if b else 0.0
    return {"track_balanced_macro_f1": (div(2*tn, 2*tn+fp+fn)+div(2*tp, 2*tp+fp+fn))/2,
            "confusion_matrix": cm.tolist(), "n": len(refs), "tracks": len(counts)}


class Runner:
    def __init__(self, directory):
        import nncase
        import _nncase
        self.nncase = nncase
        # KPU plugin DLL/executables live beside _nncase, not beside python.exe.
        library_dir = str(Path(_nncase.__file__).parent)
        os.environ["PATH"] = library_dir + os.pathsep + os.environ["PATH"]
        self.dll_dir = os.add_dll_directory(library_dir) if os.name == "nt" else None
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        self.model_hash = digest(self.directory / "model.kmodel")
        self.sim = nncase.Simulator()
        # The native runtime may retain views into the supplied model buffer.
        self.model_bytes = (self.directory / "model.kmodel").read_bytes()
        print("EDGE_PROGRESS loading " + self.directory.name, flush=True)
        self.sim.load_model(self.model_bytes)
        print("EDGE_PROGRESS loaded " + self.directory.name, flush=True)

    def run(self, arrays):
        if len(arrays) != len(self.manifest["input_shapes"]):
            raise ValueError("Wrong input count")
        self.input_buffers, self.input_tensors = [], []
        for i, (value, shape) in enumerate(zip(arrays, self.manifest["input_shapes"])):
            value = np.asarray(value, dtype=np.float32)
            if list(value.shape) != shape or not np.isfinite(value).all():
                raise ValueError("Wrong input shape or nonfinite input")
            self.input_buffers.append(np.ascontiguousarray(value))
            self.input_tensors.append(self.nncase.RuntimeTensor.from_numpy(self.input_buffers[-1]))
            self.sim.set_input_tensor(i, self.input_tensors[-1])
        start = time.perf_counter()
        self.sim.run()
        output = self.sim.get_output_tensor(0).to_numpy().copy()
        seconds = time.perf_counter() - start
        if output.shape != (1, 2) or not np.isfinite(output).all():
            raise ValueError("Invalid simulator output")
        return output, seconds


def compile_model(directory, quant_type="int16", validate_only=False, compile_only=False,
                  weight_type="uint8", mse_weights=False, diagnostics=False, quant_scheme="",
                  rounding="NoFineTuneWeights", export_scheme=False, strict_scheme=False):
    if mse_weights:
        raise ValueError("nncase 2.10 Python binding does not forward use_mse_quant_w; use --rounding instead")
    import nncase
    import _nncase
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for filename, key in (("model.onnx", "onnx_sha256"),
                          ("calibration.npz", "calibration.npz_sha256"),
                          ("validation.npz", "validation.npz_sha256")):
        if digest(directory / filename) != manifest[key]:
            raise ValueError(f"Hash mismatch: {filename}")
    start = time.perf_counter()
    if not validate_only:
        opt = nncase.CompileOptions()
        opt.target = "k230"
        opt.preprocess = False  # exact torchvision preprocessing in host adapter
        opt.dump_dir = str(directory / "compiler")
        opt.dump_ir = diagnostics or export_scheme or bool(quant_scheme)
        opt.dump_asm = False
        compiler = nncase.Compiler(opt)
        compiler.import_onnx((directory / "model.onnx").read_bytes(), nncase.ImportOptions())
        if quant_type != "float32":
            ptq = nncase.PTQTensorOptions()
            ptq.samples_count = manifest["calibration_samples"]
            ptq.quant_type = quant_type
            ptq.w_quant_type = weight_type
            ptq.calibrate_method = "NoClip"
            ptq.use_mse_quant_w = mse_weights
            ptq.export_quant_scheme = diagnostics or export_scheme
            ptq.export_weight_range_by_channel = True
            ptq.dump_quant_error = diagnostics
            ptq.quant_scheme = quant_scheme
            ptq.quant_scheme_strict_mode = strict_scheme
            ptq.finetune_weights_method = rounding
            with np.load(directory / "calibration.npz", allow_pickle=False) as data:
                ptq.set_tensor_data([[np.ascontiguousarray(x) for x in data[key]]
                                     for key in manifest["input_names"]])
            compiler.use_ptq(ptq)
        compiler.compile()
        (directory / "model.kmodel").write_bytes(compiler.gencode_tobytes())
        save(directory / "compile_record.json", {
            "quant_type": quant_type, "w_quant_type": None if quant_type == "float32" else weight_type,
            "use_mse_quant_w": mse_weights, "diagnostics": diagnostics,
            "finetune_weights_method": rounding,
            "strict_scheme": strict_scheme,
            "quant_scheme_sha256": digest(quant_scheme) if quant_scheme else None, "target": "k230",
            "nncase": str(_nncase.__version__), "kmodel_sha256": digest(directory / "model.kmodel"),
            "compile_seconds": time.perf_counter() - start,
            "onnx_sha256": manifest["onnx_sha256"],
        })
    code = (directory / "model.kmodel").read_bytes()
    record_path = directory / "compile_record.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["kmodel_sha256"] != digest(directory / "model.kmodel") or record["onnx_sha256"] != manifest["onnx_sha256"]:
            raise ValueError("Compilation identity changed")
        quant_type = record["quant_type"]
    else:
        record = {"compile_seconds": None, "use_mse_quant_w": False}
    duration = record["compile_seconds"]
    if compile_only:
        print("EDGE_RESULT " + json.dumps(record), flush=True)
        return
    runner = Runner(directory)
    predictions, times = [], []
    with np.load(directory / "validation.npz", allow_pickle=False) as data:
        for i in range(manifest["validation_samples"]):
            print(f"EDGE_PROGRESS validation {i+1}/{manifest['validation_samples']}", flush=True)
            result, seconds = runner.run([data[key][i] for key in manifest["input_names"]])
            predictions.append(result[0])
            times.append(seconds)
            print(f"EDGE_PROGRESS finished {i+1}: {seconds:.3f}s {result.tolist()}", flush=True)
    predictions = np.stack(predictions)
    refs = manifest["references"]
    original = np.array([r["logits"] for r in refs])
    scores, original_scores = softmax(predictions), softmax(original)
    agreement = float(np.mean((scores[:, 1] >= .5) == (original_scores[:, 1] >= .5)))
    error = float(np.max(np.abs(scores-original_scores)))
    report = {
        "complete": True, "target": "k230", "execution": "nncase PC Simulator on Windows",
        "hostname": platform.node(), "nncase": str(_nncase.__version__),
        "model": manifest["model"], "checkpoint_sha256": manifest["checkpoint_sha256"],
        "onnx_sha256": digest(directory / "model.onnx"), "kmodel_sha256": digest(directory / "model.kmodel"),
        "kmodel_bytes": len(code), "onnx_bytes": (directory / "model.onnx").stat().st_size,
        "quant_type": quant_type, "w_quant_type": record.get("w_quant_type", None if quant_type == "float32" else "uint8"),
        "use_mse_quant_w": record["use_mse_quant_w"],
        "finetune_weights_method": record.get("finetune_weights_method", "NoFineTuneWeights"),
        "execution_scope": "K230 floating-point CPU/VM baseline" if quant_type == "float32" else "K230 mixed execution; inspect module_audit and compiler IR for KPU scope",
        "module_audit": audit_modules(code),
        "calibrate_method": None if quant_type == "float32" else "NoClip",
        "calibration_samples": 0 if quant_type == "float32" else manifest["calibration_samples"],
        "available_training_samples": manifest["calibration_samples"],
        "validation_samples": len(refs), "max_abs_logit_error": float(np.max(np.abs(predictions-original))),
        "max_abs_score_error": error, "class_agreement": agreement,
        "reference_metrics": metrics(refs, original_scores), "simulator_metrics": metrics(refs, scores),
        "quality_gate": {"class_agreement_min": .95, "max_abs_score_error_max": .05,
                         "passed": agreement >= .95 and error <= .05},
        "compile_seconds": duration, "simulator_seconds_per_sample": times,
        "performance_scope": "Windows PC simulator measurements, not K230 hardware speed",
        "predictions": [{"id": r["id"], "logits": pred.tolist(), "scores": score.tolist()}
                        for r, pred, score in zip(refs, predictions, scores)],
    }
    save(directory / "conversion_report.json", report)
    print("EDGE_RESULT " + json.dumps(report), flush=True)


def serve(root):
    import re
    import _nncase
    safe_dir = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    root_path = Path(root).resolve()
    runners = {}
    print("EDGE_RESULT " + json.dumps({"ready": True, "hostname": platform.node(),
                                       "nncase": str(_nncase.__version__)}), flush=True)
    # Validated model directories under root; incoming requests cannot traverse outside root.
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            name = request["model"]
            variant = request.get("variant", "int16")
            if variant not in ("float32", "int16", "uint8"):
                raise ValueError("Unsupported variant")
            remote_dir = request.get("remote_dir")
            if remote_dir:
                if not safe_dir.match(remote_dir):
                    raise ValueError("Invalid remote_dir")
                key = remote_dir
            else:
                if name not in ("single", "gru_dt"):
                    raise ValueError("Unsupported model")
                key = name + ("_float" if variant == "float32" else "")
            target_dir = (root_path / key).resolve()
            if target_dir.parent != root_path:
                raise ValueError("Invalid model directory path")
            if key not in runners:
                runners[key] = Runner(target_dir)
            runner = runners[key]
            if request.get("checkpoint_sha256") and not str(request["checkpoint_sha256"]).startswith(("onnx:", "kmodel:")):
                if request["checkpoint_sha256"] != runner.manifest["checkpoint_sha256"]:
                    raise ValueError("Remote checkpoint identity differs")
            if request["kmodel_sha256"] != runner.model_hash:
                raise ValueError("Remote kmodel identity differs")
            arrays = []
            if len(request["inputs"]) != len(runner.manifest["input_shapes"]):
                raise ValueError("Wrong input count")
            for encoded, shape in zip(request["inputs"], runner.manifest["input_shapes"]):
                raw = base64.b64decode(encoded, validate=True)
                if len(raw) != int(np.prod(shape)) * 4:
                    raise ValueError("Wrong input byte length")
                arrays.append(np.frombuffer(raw, dtype="<f4").reshape(shape))
            logits, seconds = runner.run(arrays)
            result = {"request_id": request["request_id"], "logits": logits[0].tolist(),
                      "simulator_seconds": seconds, "hostname": platform.node(),
                      "kmodel_sha256": runner.model_hash, "nncase": str(_nncase.__version__)}
        except Exception as exc:
            result = {"request_id": request.get("request_id"), "error": str(exc)}
        print("EDGE_RESULT " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["compile", "validate", "serve"])
    p.add_argument("--root", required=True)
    p.add_argument("--dotnet", default=r"D:\embryo-edge\dotnet")
    p.add_argument("--quant-type", default="int16", choices=["int16", "uint8", "float32"])
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--weight-type", default="uint8", choices=["uint8", "int8", "int16"])
    p.add_argument("--mse-weights", action="store_true")
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--quant-scheme", default="")
    p.add_argument("--rounding", default="NoFineTuneWeights",
                   choices=["NoFineTuneWeights", "UseSquant", "UseAdaRound"])
    p.add_argument("--export-scheme", action="store_true")
    p.add_argument("--strict-scheme", action="store_true")
    a = p.parse_args()
    os.environ["DOTNET_ROOT"] = a.dotnet
    os.environ["PATH"] = a.dotnet + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if a.mode in ("compile", "validate"):
        compile_model(a.root, a.quant_type, a.mode == "validate", a.compile_only,
                      a.weight_type, a.mse_weights, a.diagnostics, a.quant_scheme, a.rounding,
                      a.export_scheme, a.strict_scheme)
    else:
        serve(a.root)
