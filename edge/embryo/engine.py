"""Portable frozen-feature training, epoch-boundary resume and evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn

from .data import json_digest, load_cache, sha256_file, write_json
from .metrics import binary_metrics, grouped_metrics
from .models import build_model
from .sampling import build_windows, collate

CHECKPOINT_VERSION = 1
DEFAULT_CONFIG = {
    "model": "gru_dt", "feature_dim": 1280, "hidden_dim": 64,
    "frames": 4, "horizon_minutes": 120, "sampling": "recent_dense",
    "max_compare_frames": 16, "sampling_tolerance_seconds": 180,
    "nominal_interval_seconds": 300,
    "train_dates": ["210519", "210529"], "validation_dates": ["210531"],
    "calibration_dates": [], "epochs": 20, "batch_size": 128,
    "lr": 0.001, "weight_decay": 0.0001, "seed": 42, "patience": 5,
    "gradient_clip": 5.0, "track_balanced_sampling": True,
    "history_dropout": 0.0, "cpu_threads": 4,
}


def normalized_config(config):
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    result = {**DEFAULT_CONFIG, **config}
    for key in ("frames", "max_compare_frames", "hidden_dim", "epochs", "batch_size", "cpu_threads"):
        if not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if result["feature_dim"] != 1280:
        raise ValueError("MobileNetV2 cache requires feature_dim=1280")
    if result["horizon_minutes"] <= 0 or result["sampling_tolerance_seconds"] < 0:
        raise ValueError("Invalid time span or tolerance")
    if not 0 <= result["history_dropout"] < 1:
        raise ValueError("history_dropout must be in [0,1)")
    if result["lr"] <= 0 or result["weight_decay"] < 0 or result["gradient_clip"] <= 0:
        raise ValueError("Invalid optimizer settings")
    if result["patience"] < 0:
        raise ValueError("patience must be nonnegative; zero disables early stopping")
    for key in ("train_dates", "validation_dates", "calibration_dates"):
        result[key] = sorted(set(str(x) for x in result[key]))
    return result


def resolve_device(device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install CUDA PyTorch and check the NVIDIA driver.")
    if result.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable on this computer")
    if result.type not in ("cuda", "cpu", "mps"):
        raise ValueError("Supported devices are auto, cpu, cuda and mps")
    return result


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    return value


def _save_torch(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def _rng_state(generator, device):
    numpy_state = np.random.get_state()
    result = {
        "python": random.getstate(), "torch_cpu": torch.get_rng_state(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                  int(numpy_state[3]), float(numpy_state[4])],
        "sampling": generator.get_state(), "source_device": str(device),
    }
    if device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state_all()
    if device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
        result["mps"] = torch.mps.get_rng_state()
    return _cpu_tree(result)


def _restore_rng(state, generator, device):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32),
                         np_state[2], np_state[3], np_state[4]))
    torch.set_rng_state(state["torch_cpu"])
    generator.set_state(state["sampling"])
    if device.type == "cuda" and "cuda" in state:
        for index, rng in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(rng, index)
    if device.type == "mps" and "mps" in state and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(state["mps"])


def _optimizer_device(optimizer, device):
    # Adam's scalar step stays on CPU for the default non-capturable optimizer.
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device) if key != "step" else value.cpu()


def _checkpoint_read(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("checkpoint_version") != CHECKPOINT_VERSION or value.get("purpose") != "frozen_feature_training":
        raise ValueError("This is not a compatible training checkpoint. Old timing-trial files cannot resume this trainer.")
    for required in ("model_state", "config", "cache_fingerprint", "epoch"):
        if required not in value:
            raise ValueError(f"Checkpoint is missing {required}")
    return value


def load_model(checkpoint_path, device="auto"):
    checkpoint = _checkpoint_read(checkpoint_path)
    if checkpoint["epoch"] < 1:
        raise ValueError("This checkpoint has no completed training epoch; resume training before prediction.")
    model = build_model(checkpoint["config"]).to(resolve_device(device))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _cache_fingerprint(cache_dir, metadata):
    return json_digest({
        "metadata_sha256": sha256_file(Path(cache_dir) / "metadata.json"),
        "features_sha256": metadata["features_sha256"],
    })


def _windows_fingerprint(samples):
    # Covers actual image selections and metadata, not only dataset size.
    return json_digest(samples)


def _write_predictions(path, samples, scores, logits=None):
    fields = ["track_id", "experiment", "frame_index", "time_s", "label", "prediction",
              "normal_score", "nodal_score", "selected_indices", "selected_times_s"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, p in zip(samples, scores):
            writer.writerow({
                **{k: row[k] for k in ("track_id", "experiment", "frame_index", "time_s", "label")},
                "prediction": int(p >= 0.5), "normal_score": float(1 - p), "nodal_score": float(p),
                "selected_indices": json.dumps(row["indices"]),
                "selected_times_s": json.dumps(row["selected_times_s"]),
            })


def _write_per_track(path, samples, scores):
    groups = defaultdict(list)
    for i, row in enumerate(samples):
        groups[row["track_id"]].append(i)
    fields = ["track_id", "experiment", "frames", "macro_f1", "accuracy",
              "nodal_recall", "normal_specificity", "brier"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for track, indices in sorted(groups.items()):
            metric = binary_metrics([samples[i]["label"] for i in indices], scores[indices])
            writer.writerow({
                "track_id": track, "experiment": samples[indices[0]]["experiment"], "frames": len(indices),
                **{key: metric[key] for key in fields[3:]},
            })


def _predict(model, features, samples, config, device, temperature=1.0):
    if not samples:
        raise ValueError("No eligible samples in requested split")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    parts = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(samples), config["batch_size"]):
            batch = samples[start:start + config["batch_size"]]
            x, current, metadata, mask, _ = collate(features, batch, device, config["frames"])
            logits = model(x, current, metadata, mask)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite model output")
            parts.append(logits.cpu())
    logits = torch.cat(parts)
    probabilities = torch.softmax(logits / temperature, 1)[:, 1].numpy()
    return probabilities, logits


def _validate_split(samples, name):
    subset = [row for row in samples if row["split"] == name]
    if not subset:
        raise ValueError(f"No eligible {name} windows. Check dates, span and image limit.")
    if set(row["label"] for row in subset) != {0, 1}:
        raise ValueError(f"{name} requires both NORMAL and NODAL after eligibility filtering")
    return subset


def train(cache_dir, output_dir, config, device="auto", resume=None):
    """Train to total `epochs`; recover the last fully completed epoch.

    Incomplete epochs are replayed from their start. Source features, actual
    windows, split and learning settings must match on resume. A new output
    directory can be used for a cross-machine continuation.
    """
    config = normalized_config(config)
    device = resolve_device(device)
    torch.set_num_threads(config["cpu_threads"])
    features, metadata = load_cache(cache_dir, verify_hash=True)
    fingerprint = _cache_fingerprint(cache_dir, metadata)
    samples, selection_summary = build_windows(metadata["rows"], config)
    train_samples = _validate_split(samples, "train")
    validation = _validate_split(samples, "validation")
    window_hash = _windows_fingerprint(samples)
    output = Path(output_dir)
    if resume is None and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}. Use a new name or --resume last.pt.")
    if resume and output.exists() and any(output.iterdir()):
        existing = output / "last.pt"
        if not existing.is_file() or sha256_file(existing) != sha256_file(resume):
            raise FileExistsError(
                "Resume output contains another run or a different training snapshot. "
                "Use a new empty directory, or resume this directory's own last.pt."
            )
    output.mkdir(parents=True, exist_ok=True)
    _seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    start_epoch, steps, best_score, best_epoch, bad_epochs = 0, 0, -math.inf, 0, 0
    history, best_checkpoint = [], None
    resume_record = None
    if resume:
        saved = _checkpoint_read(resume)
        if saved["cache_fingerprint"] != fingerprint or saved["windows_sha256"] != window_hash:
            raise ValueError("Resume cache, split or selected frames differ from saved training data")
        for key, value in saved["config"].items():
            if key not in ("epochs", "cpu_threads") and config[key] != value:
                raise ValueError(f"Resume configuration changed: {key}")
        if config["epochs"] < saved["epoch"]:
            raise ValueError("--epochs is the total requested number, not extra epochs")
        if not all(k in saved for k in ("optimizer_state", "rng_state", "best_checkpoint")):
            raise ValueError("Checkpoint lacks optimizer/RNG/best state required for epoch resume. Use last.pt, not best.pt.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        _optimizer_device(optimizer, device)
        start_epoch, steps = saved["epoch"], saved["steps"]
        best_score, best_epoch, bad_epochs = saved["best_score"], saved["best_epoch"], saved["bad_epochs"]
        history, best_checkpoint = saved["history"], saved["best_checkpoint"]
        _restore_rng(saved["rng_state"], generator, device)
        resume_record = {"checkpoint": str(Path(resume).resolve()), "epoch": start_epoch,
                         "from_device": saved["environment"]["device"], "to_device": str(device),
                         "optimizer_loaded": True,
                         "reproducibility": "Exact CPU continuation is tested; cross-device floating-point paths can differ."}
        if best_checkpoint is not None:
            _save_torch(output / "best.pt", best_checkpoint)
    environment = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "device": str(device), "platform": platform.platform(),
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    write_json(output / "config.json", config)
    write_json(output / "split_summary.json", {**selection_summary, "config": config,
                                               "windows_sha256": window_hash})
    write_json(output / "environment.json", environment)
    write_json(output / "samples.json", samples)
    if resume_record:
        write_json(output / "resume.json", resume_record)
    track_counts = Counter(row["track_id"] for row in train_samples)
    sampling_weights = torch.tensor([1.0 / track_counts[row["track_id"]] for row in train_samples],
                                    dtype=torch.double)
    if resume is None:
        # An interruption in the first epoch must also be recoverable. This
        # snapshot precedes sampling, so replay starts with the same RNG state.
        _save_torch(output / "last.pt", {
            "checkpoint_version": CHECKPOINT_VERSION, "purpose": "frozen_feature_training",
            "config": config, "model_state": _cpu_tree(model.state_dict()),
            "optimizer_state": _cpu_tree(optimizer.state_dict()),
            "epoch": 0, "steps": 0, "best_epoch": 0, "best_score": -math.inf,
            "bad_epochs": 0, "history": [], "best_checkpoint": None,
            "rng_state": _rng_state(generator, device), "environment": environment,
            "cache_fingerprint": fingerprint, "windows_sha256": window_hash,
            "cache_provenance": {key: value for key, value in metadata.items() if key != "rows"},
            "class_mapping": {"NORMAL": 0, "NODAL": 1},
            "time_definition": "relative acquisition seconds / 86400; not hpf",
            "metadata_definition": ["delta_hours(first=0)", "age_hours_to_current", "valid"],
        })
    wall_start = time.perf_counter()
    stopped = False
    last_checkpoint = None
    for epoch in range(start_epoch + 1, config["epochs"] + 1):
        if config["patience"] and bad_epochs >= config["patience"]:
            stopped = True
            break
        epoch_start = time.perf_counter()
        if config["track_balanced_sampling"]:
            order = torch.multinomial(sampling_weights, len(train_samples), replacement=True, generator=generator)
        else:
            order = torch.randperm(len(train_samples), generator=generator)
        model.train()
        total_loss, processed = 0.0, 0
        for start in range(0, len(order), config["batch_size"]):
            batch = [train_samples[i] for i in order[start:start + config["batch_size"]].tolist()]
            x, current, time_metadata, mask, labels = collate(
                features, batch, device, config["frames"],
                config["history_dropout"], generator,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, current, time_metadata, mask)
            loss = nn.functional.cross_entropy(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training loss; last completed epoch is preserved")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError("Nonfinite gradient; last completed epoch is preserved")
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch)
            processed += len(batch)
            steps += 1
        scores, _ = _predict(model, features, validation, config, device)
        metrics = grouped_metrics([s["label"] for s in validation], scores,
                                  [s["track_id"] for s in validation])
        score = metrics["track_balanced"]["macro_f1"]
        improved = score > best_score
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
        else:
            bad_epochs += 1
        record = {
            "epoch": epoch, "steps": steps, "train_cross_entropy": total_loss / processed,
            "validation": metrics, "seconds": time.perf_counter() - epoch_start,
            "best_epoch": best_epoch, "best_score": best_score,
        }
        history.append(record)
        checkpoint = {
            "checkpoint_version": CHECKPOINT_VERSION, "purpose": "frozen_feature_training",
            "config": config, "model_state": _cpu_tree(model.state_dict()),
            "optimizer_state": _cpu_tree(optimizer.state_dict()),
            "epoch": epoch, "steps": steps, "best_epoch": best_epoch, "best_score": best_score,
            "bad_epochs": bad_epochs, "history": list(history),
            "rng_state": _rng_state(generator, device), "environment": environment,
            "cache_fingerprint": fingerprint, "windows_sha256": window_hash,
            "cache_provenance": {key: value for key, value in metadata.items() if key != "rows"},
            "class_mapping": {"NORMAL": 0, "NODAL": 1},
            "time_definition": "relative acquisition seconds / 86400; not hpf",
            "metadata_definition": ["delta_hours(first=0)", "age_hours_to_current", "valid"],
        }
        if improved:
            # This small nested snapshot preserves the previous best even when
            # resuming into a new directory or after validation gets worse.
            best_checkpoint = dict(checkpoint)
            _save_torch(output / "best.pt", best_checkpoint)
        checkpoint["best_checkpoint"] = best_checkpoint
        last_checkpoint = checkpoint
        _save_torch(output / "last.pt", checkpoint)
        write_json(output / "history.json", history)
        print(json.dumps({"epoch": epoch, "train_loss": record["train_cross_entropy"],
                          "validation_track_macro_f1": score, "best_epoch": best_epoch,
                          "seconds": record["seconds"]}, ensure_ascii=False), flush=True)
    if best_checkpoint is None:
        raise ValueError("No trained best checkpoint is available")
    if last_checkpoint is None and resume:
        # A completed/early-stopped resume still produces a portable run folder.
        _save_torch(output / "last.pt", saved)
        write_json(output / "history.json", history)
    model.load_state_dict(best_checkpoint["model_state"])
    probabilities, logits = _predict(model, features, validation, config, device)
    metrics = grouped_metrics([s["label"] for s in validation], probabilities,
                              [s["track_id"] for s in validation])
    _write_predictions(output / "validation_predictions.csv", validation, probabilities)
    _write_per_track(output / "validation_per_track.csv", validation, probabilities)
    summary = {
        "best_epoch": best_epoch, "completed_epochs": history[-1]["epoch"],
        "best_selection_metric": "validation track-balanced macro-F1", "validation": metrics,
        "train_windows": len(train_samples), "validation_windows": len(validation),
        "train_tracks": len(track_counts),
        "elapsed_this_invocation_seconds": time.perf_counter() - wall_start,
        "early_stopped": stopped, "limited_cache": bool(metadata.get("limited_cache")),
        "cache_fingerprint": fingerprint, "windows_sha256": window_hash,
        "checkpoints": {"best": "best.pt", "last": "last.pt"}, "resume": resume_record,
        "interpretation": "Development validation used to select a model; no independent final-test claim.",
    }
    write_json(output / "summary.json", summary)
    return summary


def evaluate(checkpoint_path, cache_dir, output_dir, device="auto", split="validation",
             calibration_path=None):
    model, checkpoint = load_model(checkpoint_path, device)
    device = next(model.parameters()).device
    features, metadata = load_cache(cache_dir)
    if _cache_fingerprint(cache_dir, metadata) != checkpoint["cache_fingerprint"]:
        raise ValueError("Evaluation cache differs from checkpoint; use image inference for new observations")
    config = checkpoint["config"]
    samples, summary = build_windows(metadata["rows"], config)
    if _windows_fingerprint(samples) != checkpoint["windows_sha256"]:
        raise ValueError("Sample selections differ from checkpoint")
    subset = _validate_split(samples, split)
    temperature, threshold = 1.0, None
    if calibration_path:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        if calibration["checkpoint_sha256"] != sha256_file(checkpoint_path):
            raise ValueError("Calibration was fitted to a different checkpoint")
        temperature, threshold = calibration["temperature"], calibration["confidence_threshold"]
    scores, logits = _predict(model, features, subset, config, device, temperature)
    result = grouped_metrics([row["label"] for row in subset], scores, [row["track_id"] for row in subset])
    if threshold is not None:
        accepted = np.maximum(scores, 1 - scores) >= threshold
        result["selective"] = {
            "confidence_threshold": threshold, "coverage": float(accepted.mean()),
            "accepted_frames": int(accepted.sum()), "review_frames": int((~accepted).sum()),
            "accepted": grouped_metrics(
                [row["label"] for row, yes in zip(subset, accepted) if yes], scores[accepted],
                [row["track_id"] for row, yes in zip(subset, accepted) if yes]
            ) if accepted.any() else None,
        }
    result.update({"split": split, "temperature": temperature, "limited_cache": metadata.get("limited_cache", False),
                   "warning": "Validation selects the checkpoint; calibration fits temperature. Neither is the untouched final test."})
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new evaluation output directory")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", result)
    _write_predictions(output / "predictions.csv", subset, scores)
    _write_per_track(output / "per_track.csv", subset, scores)
    return result


def calibrate(checkpoint_path, cache_dir, output_dir, device="cpu", confidence_threshold=0.8):
    """Fit one temperature on explicitly held-out calibration dates.

    The review threshold is supplied by the operator, not presented as an
    error-rate guarantee. A fresh final test is still required.
    """
    if not 0.5 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0.5,1]")
    model, checkpoint = load_model(checkpoint_path, device)
    features, metadata = load_cache(cache_dir)
    if _cache_fingerprint(cache_dir, metadata) != checkpoint["cache_fingerprint"]:
        raise ValueError("Calibration cache differs from checkpoint")
    config = checkpoint["config"]
    if not config.get("calibration_dates"):
        raise ValueError("No calibration dates were held out. Start a separately split run with calibration_dates.")
    samples, _ = build_windows(metadata["rows"], config)
    if _windows_fingerprint(samples) != checkpoint["windows_sha256"]:
        raise ValueError("Calibration sample selection differs from checkpoint")
    subset = _validate_split(samples, "calibration")
    raw_scores, logits = _predict(model, features, subset, config, next(model.parameters()).device)
    labels = torch.tensor([x["label"] for x in subset], dtype=torch.long)
    counts = Counter(row["track_id"] for row in subset)
    weights = torch.tensor([1 / counts[row["track_id"]] for row in subset], dtype=torch.float32)
    weights /= weights.sum()
    log_temperature = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = (nn.functional.cross_entropy(logits / temperature, labels, reduction="none") * weights).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    if not math.isfinite(temperature) or not bool(torch.isfinite(closure())):
        raise FloatingPointError("Temperature fitting produced nonfinite values; calibration was not saved")
    calibrated = torch.softmax(logits / temperature, 1)[:, 1].numpy()
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new calibration output directory")
    output.mkdir(parents=True, exist_ok=True)
    accepted = np.maximum(calibrated, 1 - calibrated) >= confidence_threshold
    result = {
        "checkpoint_sha256": sha256_file(checkpoint_path), "cache_fingerprint": checkpoint["cache_fingerprint"],
        "calibration_dates": config["calibration_dates"], "temperature": temperature,
        "confidence_threshold": confidence_threshold,
        "before": grouped_metrics(labels.numpy(), raw_scores, [x["track_id"] for x in subset]),
        "after": grouped_metrics(labels.numpy(), calibrated, [x["track_id"] for x in subset]),
        "calibration_coverage": float(accepted.mean()),
        "threshold_rule": "User-specified confidence cutoff; empirical calibration fit, no guaranteed error bound.",
    }
    write_json(output / "calibration.json", result)
    _write_predictions(output / "calibration_predictions.csv", subset, calibrated)
    return result
