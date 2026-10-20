"""Image-based partial fine tuning after frozen-feature training.

The stage boundary starts a new optimizer. Within this stage, last.pt resumes
the complete optimizer, sampling RNG and model at a completed epoch boundary.
All BatchNorm running statistics remain fixed; the selected tail's affine
parameters and convolutions, and the task head, can learn.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

from .data import json_digest, load_cache, sha256_file, write_json
from .engine import (
    _cache_fingerprint, _checkpoint_read, _cpu_tree, _optimizer_device,
    _restore_rng, _rng_state, _save_torch, _seed, _validate_split,
    _windows_fingerprint, _write_per_track, _write_predictions,
    normalized_config, resolve_device,
)
from .features import MOBILENET_V2_SHA256, PREPROCESS
from .metrics import grouped_metrics
from .models import build_model
from .sampling import build_windows, collate
from .augmentation import POLICY as AUGMENTATION_POLICY, sequence_mild


PURPOSE = "partial_finetune_training"
DEFAULT_FINETUNE_CONFIG = {
    "epochs": 5, "batch_size": 8, "backbone_lr": 0.00001,
    "head_lr": 0.0001, "unfreeze_from": 14, "patience": 3,
    "weight_decay": 0.0001, "gradient_clip": 5.0, "cpu_threads": 4,
    "augmentation": "none", "label_smoothing": 0.0,
}


def normalized_finetune_config(config=None):
    config = {} if config is None else config
    unknown = set(config) - set(DEFAULT_FINETUNE_CONFIG)
    if unknown:
        raise ValueError(f"Unknown fine-tuning configuration keys: {sorted(unknown)}")
    result = {**DEFAULT_FINETUNE_CONFIG, **config}
    for key in ("epochs", "batch_size", "unfreeze_from", "cpu_threads"):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(result["patience"], int) or result["patience"] < 0:
        raise ValueError("patience must be a nonnegative integer; zero disables early stopping")
    for key in ("backbone_lr", "head_lr", "gradient_clip"):
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not math.isfinite(result["weight_decay"]) or result["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    if result["augmentation"] not in ("none", "sequence_mild"):
        raise ValueError("augmentation must be none or sequence_mild")
    epsilon = result["label_smoothing"]
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError("label_smoothing must be finite and in [0,1)")
    return result


def _make_backbone(weights_path=None):
    """Construct without downloads; prediction loads its own checkpoint state."""
    from torchvision.models import mobilenet_v2
    backbone = mobilenet_v2(weights=None)
    if weights_path is not None:
        if sha256_file(weights_path) != MOBILENET_V2_SHA256:
            raise ValueError("Initial backbone weights do not match the frozen ImageNet backbone")
        backbone.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    backbone.classifier = nn.Identity()
    return backbone


def configure_backbone(backbone, unfreeze_from):
    """Unfreeze modules features[index:] and fix all BN running statistics."""
    if not 1 <= unfreeze_from < len(backbone.features):
        raise ValueError(f"unfreeze_from must be in [1, {len(backbone.features) - 1}]")
    backbone.requires_grad_(False)
    for block in list(backbone.features)[unfreeze_from:]:
        block.requires_grad_(True)
    _training_mode(backbone, unfreeze_from)
    return {
        "unfreeze_from": unfreeze_from,
        "trainable_feature_modules": list(range(unfreeze_from, len(backbone.features))),
        "trainable_backbone_parameters": sum(p.numel() for p in backbone.parameters() if p.requires_grad),
        "frozen_backbone_parameters": sum(p.numel() for p in backbone.parameters() if not p.requires_grad),
        "batchnorm": "all running mean/variance/count fixed; tail affine parameters trainable",
    }


def _training_mode(backbone, unfreeze_from):
    backbone.train()
    for block in list(backbone.features)[:unfreeze_from]:
        block.eval()
    for module in backbone.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def normalize_pixels(pixels, device, groups=None, generator=None):
    """The cached pixels already have the official resize and center crop."""
    if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[1:] != (224, 224, 3):
        raise ValueError("Expected uint8 images shaped [N,224,224,3]")
    # Advanced indexing/copy here is bounded by a minibatch, never the full cache.
    result = torch.from_numpy(np.array(pixels, copy=True)).permute(0, 3, 1, 2)
    result = result.to(device=device, dtype=torch.float32).div_(255.0)
    if groups is not None:
        result = sequence_mild(result, groups, generator)
    mean = torch.tensor(PREPROCESS["mean"], device=device)[None, :, None, None]
    std = torch.tensor(PREPROCESS["std"], device=device)[None, :, None, None]
    return result.sub_(mean).div_(std)


class _RowIds:
    """Let the existing collator select/drop history without loading features."""
    def __init__(self, count):
        self.shape = (count, 1)

    def __getitem__(self, indices):
        return np.asarray(indices, dtype=np.float32).reshape(-1, 1)


def forward_images(backbone, head, pixels, samples, config, device,
                   history_dropout=0.0, generator=None, augmentation="none"):
    """Encode distinct retained images, then reuse the frozen stage's head API."""
    ids, current, metadata, mask, labels = collate(
        _RowIds(len(pixels)), samples, "cpu", config["frames"], history_dropout, generator,
    )
    image_mask = mask.clone()
    if config["model"] in ("single", "single_meta"):
        # Their metadata still describes the complete selected history.
        image_mask[:] = False
        image_mask[torch.arange(len(samples)), mask.sum(1) - 1] = True
    selected = ids[:, :, 0][image_mask].long().numpy()
    unique, inverse = np.unique(selected, return_inverse=True)
    groups = None
    if augmentation == "sequence_mild":
        owners = {}
        for sample, row_ids, retained in zip(samples, ids[:, :, 0], image_mask):
            for index in row_ids[retained].long().tolist():
                track = sample["track_id"]
                if index in owners and owners[index] != track:
                    raise ValueError("A cached crop cannot belong to different tracks")
                owners[index] = track
        groups = [owners[int(index)] for index in unique]
    elif augmentation != "none":
        raise ValueError(f"Unknown augmentation: {augmentation}")
    encoded = backbone(normalize_pixels(pixels[unique], device, groups, generator))
    if encoded.shape != (len(unique), config["feature_dim"]):
        raise ValueError("Backbone returned an incompatible feature shape")
    positions = image_mask.flatten().nonzero().flatten().to(device)
    embeddings = encoded.new_zeros(len(samples) * config["frames"], config["feature_dim"])
    embeddings = embeddings.index_copy(
        0, positions, encoded.index_select(0, torch.from_numpy(inverse).to(device)),
    ).reshape(len(samples), config["frames"], config["feature_dim"])
    logits = head(embeddings, current.to(device), metadata.to(device), mask.to(device))
    return logits, labels.to(device)


def _read_finetuned(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_version") != 1 or checkpoint.get("purpose") != PURPOSE:
        raise ValueError("This is not a partial fine-tuning checkpoint")
    for field in ("backbone_state", "model_state", "config", "finetune_config", "epoch",
                  "cache_fingerprint", "pixels_fingerprint", "windows_sha256"):
        if field not in checkpoint:
            raise ValueError(f"Fine-tuning checkpoint is missing {field}")
    return checkpoint


def load_finetuned(checkpoint_path, device="auto"):
    """Load a self-contained predictor, including a valid epoch-zero fallback."""
    checkpoint = _read_finetuned(checkpoint_path)
    device = resolve_device(device)
    backbone = _make_backbone()
    backbone.load_state_dict(checkpoint["backbone_state"])
    backbone.requires_grad_(False).eval().to(device)
    head = build_model(checkpoint["config"]).to(device)
    head.load_state_dict(checkpoint["model_state"])
    head.eval()
    return backbone, head, checkpoint


def _pixels_fingerprint(metadata):
    return json_digest({"fingerprint": metadata["fingerprint"],
                        "pixels_sha256": metadata["pixels_sha256"]})


def _predict(backbone, head, pixels, samples, config, tuning, device, temperature=1.0):
    if not samples:
        raise ValueError("No eligible samples in requested split")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    backbone.eval()
    head.eval()
    outputs = []
    started = last_report = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(samples), tuning["batch_size"]):
            logits, _ = forward_images(
                backbone, head, pixels, samples[start:start + tuning["batch_size"]], config, device,
            )
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite model output")
            outputs.append(logits.cpu())
            now = time.perf_counter()
            if now - last_report >= 15:
                print(json.dumps({
                    "stage": "finetune_evaluation",
                    "processed_windows": min(start + tuning["batch_size"], len(samples)),
                    "total_windows": len(samples), "seconds": now - started,
                }), flush=True)
                last_report = now
    logits = torch.cat(outputs)
    return torch.softmax(logits / temperature, 1)[:, 1].numpy(), logits


def _metrics(samples, scores):
    return grouped_metrics([s["label"] for s in samples], scores, [s["track_id"] for s in samples])


def _load_training_data(cache_dir, image_cache_dir, config, mappings):
    from .pixel_cache import load_pixel_cache
    features, metadata = load_cache(cache_dir, verify_hash=True)
    features._mmap.close()  # Values are never used for fine-tuning gradients.
    pixels, pixel_metadata = load_pixel_cache(image_cache_dir, cache_dir, verify_hash=True)
    mappings.callback(pixels._mmap.close)
    samples, selection = build_windows(metadata["rows"], config)
    return pixels, metadata, pixel_metadata, samples, selection


def finetune(cache_dir, image_cache_dir, initial_checkpoint, output_dir, weights_path,
             config=None, device="auto", resume=None):
    """Start a new optimization stage from a frozen or self-contained fine-tuned model."""
    device = resolve_device(device)
    header = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
    warm_start = header.get("purpose") == PURPOSE
    initial = _read_finetuned(initial_checkpoint) if warm_start else _checkpoint_read(initial_checkpoint)
    del header
    if initial["epoch"] < 1 and not warm_start:
        raise ValueError("Fine tuning requires a frozen checkpoint with a completed training epoch")
    base = normalized_config(initial["config"])
    if base["model"] == "time_only":
        raise ValueError("time_only has no image backbone to fine-tune")
    source = initial.get("cache_provenance", {}).get("provenance", {})
    if source.get("weights_sha256") != MOBILENET_V2_SHA256 or source.get("preprocess") != PREPROCESS:
        raise ValueError("Initial checkpoint has incompatible backbone weights or preprocessing")
    saved = _read_finetuned(resume) if resume else None
    tuning = normalized_finetune_config({
        **(saved["finetune_config"] if saved else {}), **(config or {}),
    })
    torch.set_num_threads(tuning["cpu_threads"])
    source_sha = sha256_file(initial_checkpoint)
    with ExitStack() as mappings:
        pixels, metadata, pixel_metadata, samples, selection = _load_training_data(
            cache_dir, image_cache_dir, base, mappings,
        )
        fingerprint = _cache_fingerprint(cache_dir, metadata)
        pixel_fingerprint = _pixels_fingerprint(pixel_metadata)
        window_hash = _windows_fingerprint(samples)
        if initial["cache_fingerprint"] != fingerprint or initial["windows_sha256"] != window_hash:
            raise ValueError("Initial checkpoint cache, split or selected frames differ from fine-tuning inputs")
        if warm_start and initial["pixels_fingerprint"] != pixel_fingerprint:
            raise ValueError("Initial fine-tuned checkpoint image cache changed")
        train_samples = _validate_split(samples, "train")
        validation = _validate_split(samples, "validation")
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            existing = output / "last.pt"
            if not resume:
                raise FileExistsError(f"Output is not empty: {output}. Use a new directory or resume its last.pt.")
            if not existing.is_file() or sha256_file(existing) != sha256_file(resume):
                raise FileExistsError("Resume output contains another run; use an empty directory or its own last.pt")
        if saved:
            if (saved["cache_fingerprint"] != fingerprint or
                    saved["pixels_fingerprint"] != pixel_fingerprint or
                    saved["windows_sha256"] != window_hash or
                    saved["initial_checkpoint_sha256"] != source_sha):
                raise ValueError("Resume data or initial checkpoint changed")
            if saved["config"] != base:
                raise ValueError("Resume base configuration changed")
            for key, value in normalized_finetune_config(saved["finetune_config"]).items():
                if key not in ("epochs", "cpu_threads") and tuning[key] != value:
                    raise ValueError(f"Resume fine-tuning configuration changed: {key}")
            if tuning["epochs"] < saved["epoch"]:
                raise ValueError("epochs is the total fine-tuning target, not extra epochs")
            if not all(k in saved for k in ("optimizer_state", "rng_state", "best_checkpoint")):
                raise ValueError("Resume requires last.pt with optimizer, RNG and best state")
        output.mkdir(parents=True, exist_ok=True)
        _seed(base["seed"])
        generator = torch.Generator().manual_seed(base["seed"])
        backbone = _make_backbone(None if saved or warm_start else weights_path).to(device)
        if warm_start:
            backbone.load_state_dict(initial["backbone_state"])
        policy = configure_backbone(backbone, tuning["unfreeze_from"])
        head = build_model(base).to(device)
        head.load_state_dict(initial["model_state"])
        optimizer = torch.optim.AdamW([
            {"params": [p for p in backbone.parameters() if p.requires_grad],
             "lr": tuning["backbone_lr"], "name": "backbone_tail"},
            {"params": list(head.parameters()), "lr": tuning["head_lr"], "name": "task_head"},
        ], weight_decay=tuning["weight_decay"])
        trainable = [p for group in optimizer.param_groups for p in group["params"]]
        environment = {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "device": str(device), "platform": platform.platform(), "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        }
        track_counts = Counter(row["track_id"] for row in train_samples)
        sampling_weights = torch.tensor(
            [1.0 / track_counts[row["track_id"]] for row in train_samples], dtype=torch.double,
        )
        start_epoch, steps, bad_epochs = 0, 0, 0
        history, resume_record = [], None
        if saved:
            backbone.load_state_dict(saved["backbone_state"])
            head.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            _optimizer_device(optimizer, device)
            start_epoch, steps, bad_epochs = saved["epoch"], saved["steps"], saved["bad_epochs"]
            best_score, best_epoch = saved["best_score"], saved["best_epoch"]
            history, best_checkpoint = saved["history"], saved["best_checkpoint"]
            initial_metrics = saved["initial_validation"]
            _restore_rng(saved["rng_state"], generator, device)
            resume_record = {
                "checkpoint": str(Path(resume).resolve()), "epoch": start_epoch,
                "optimizer_loaded": True, "from_device": saved["environment"]["device"],
                "to_device": str(device),
                "reproducibility": "Exact CPU continuation is tested; cross-device numerical paths may differ.",
            }
        else:
            scores, _ = _predict(backbone, head, pixels, validation, base, tuning, device)
            initial_metrics = _metrics(validation, scores)
            best_score = initial_metrics["track_balanced"]["macro_f1"]
            best_epoch, best_checkpoint = 0, None

        def snapshot(epoch):
            return {
                "checkpoint_version": 1, "purpose": PURPOSE, "config": base,
                "finetune_config": tuning, "backbone_state": _cpu_tree(backbone.state_dict()),
                "model_state": _cpu_tree(head.state_dict()),
                "optimizer_state": _cpu_tree(optimizer.state_dict()),
                "rng_state": _rng_state(generator, device), "environment": environment,
                "epoch": epoch, "steps": steps, "bad_epochs": bad_epochs,
                "best_score": best_score, "best_epoch": best_epoch, "history": list(history),
                "initial_validation": initial_metrics,
                "initial_checkpoint_sha256": source_sha,
                "initial_frozen_epoch": initial.get("initial_frozen_epoch", initial["epoch"]),
                "initial_checkpoint_epoch": initial["epoch"],
                "initial_checkpoint_purpose": initial["purpose"], "backbone_policy": policy,
                "augmentation_policy": AUGMENTATION_POLICY if tuning["augmentation"] != "none" else None,
                "loss_definition": {"name": "cross_entropy", "label_smoothing": tuning["label_smoothing"]},
                "cache_fingerprint": fingerprint, "pixels_fingerprint": pixel_fingerprint,
                "windows_sha256": window_hash,
                "cache_provenance": {k: v for k, v in metadata.items() if k != "rows"},
                "pixel_provenance": pixel_metadata,
                "class_mapping": {"NORMAL": 0, "NODAL": 1},
                "time_definition": initial["time_definition"],
                "metadata_definition": initial["metadata_definition"],
                "preprocess": PREPROCESS,
            }

        def best_snapshot(checkpoint):
            # Prediction checkpoint need not duplicate Adam tensors or RNG.
            return {k: v for k, v in checkpoint.items()
                    if k not in ("optimizer_state", "rng_state", "best_checkpoint")}

        if not saved:
            checkpoint = snapshot(0)
            best_checkpoint = best_snapshot(checkpoint)
            checkpoint["best_checkpoint"] = best_checkpoint
            _save_torch(output / "last.pt", checkpoint)
        else:
            # Covers an already completed or early-stopped run copied elsewhere.
            _save_torch(output / "last.pt", saved)
        _save_torch(output / "best.pt", best_checkpoint)
        write_json(output / "config.json", {"base": base, "finetune": tuning, "backbone_policy": policy})
        write_json(output / "split_summary.json", {**selection, "windows_sha256": window_hash})
        write_json(output / "samples.json", samples)
        write_json(output / "environment.json", environment)
        write_json(output / "history.json", history)
        write_json(output / "initial_validation.json", initial_metrics)
        if resume_record:
            write_json(output / "resume.json", resume_record)
        wall_start = time.perf_counter()
        stopped = False
        for epoch in range(start_epoch + 1, tuning["epochs"] + 1):
            if tuning["patience"] and bad_epochs >= tuning["patience"]:
                stopped = True
                break
            epoch_start = time.perf_counter()
            if base["track_balanced_sampling"]:
                order = torch.multinomial(
                    sampling_weights, len(train_samples), replacement=True, generator=generator,
                )
            else:
                order = torch.randperm(len(train_samples), generator=generator)
            _training_mode(backbone, tuning["unfreeze_from"])
            head.train()
            total_loss, processed = 0.0, 0
            last_report = epoch_start
            for start in range(0, len(order), tuning["batch_size"]):
                batch = [train_samples[i] for i in order[start:start + tuning["batch_size"]].tolist()]
                optimizer.zero_grad(set_to_none=True)
                logits, labels = forward_images(
                    backbone, head, pixels, batch, base, device, base["history_dropout"], generator,
                    tuning["augmentation"],
                )
                loss = nn.functional.cross_entropy(logits, labels, label_smoothing=tuning["label_smoothing"])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite fine-tuning loss; last completed epoch is preserved")
                loss.backward()
                norm = nn.utils.clip_grad_norm_(trainable, tuning["gradient_clip"])
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError("Nonfinite gradient; last completed epoch is preserved")
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(batch)
                processed += len(batch)
                steps += 1
                now = time.perf_counter()
                if now - last_report >= 15:
                    progress = {
                        "stage": "finetune_training", "complete": False, "epoch": epoch,
                        "processed_windows": processed, "total_windows": len(train_samples),
                        "train_cross_entropy": total_loss / processed,
                        "seconds_this_epoch": now - epoch_start,
                    }
                    write_json(output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
                    last_report = now
            scores, _ = _predict(backbone, head, pixels, validation, base, tuning, device)
            metrics = _metrics(validation, scores)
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
                "label_smoothing": tuning["label_smoothing"],
            }
            history.append(record)
            checkpoint = snapshot(epoch)
            if improved:
                best_checkpoint = best_snapshot(checkpoint)
                _save_torch(output / "best.pt", best_checkpoint)
            checkpoint["best_checkpoint"] = best_checkpoint
            _save_torch(output / "last.pt", checkpoint)
            write_json(output / "history.json", history)
            print(json.dumps({
                "stage": "finetune", "epoch": epoch, "train_loss": record["train_cross_entropy"],
                "validation_track_macro_f1": score, "best_epoch": best_epoch,
                "seconds": record["seconds"],
            }, ensure_ascii=False), flush=True)
        backbone.load_state_dict(best_checkpoint["backbone_state"])
        head.load_state_dict(best_checkpoint["model_state"])
        scores, _ = _predict(backbone, head, pixels, validation, base, tuning, device)
        metrics = _metrics(validation, scores)
        _write_predictions(output / "validation_predictions.csv", validation, scores)
        _write_per_track(output / "validation_per_track.csv", validation, scores)
        summary = {
            "stage": "partial_finetune", "best_epoch": best_epoch,
            "completed_epochs": history[-1]["epoch"] if history else start_epoch,
            "best_selection_metric": "validation track-balanced macro-F1",
            "validation": metrics, "initial_validation": initial_metrics,
            "improved_over_initialization": best_epoch > 0,
            "fallback_to_initialization": best_epoch == 0,
            **({"improved_over_frozen_initialization": best_epoch > 0,
                "fallback_to_frozen_initialization": best_epoch == 0} if not warm_start else {}),
            "initial_checkpoint_purpose": initial["purpose"],
            "initial_checkpoint_epoch": initial["epoch"],
            "augmentation_policy": AUGMENTATION_POLICY if tuning["augmentation"] != "none" else None,
            "loss_definition": {"name": "cross_entropy", "label_smoothing": tuning["label_smoothing"]},
            "train_windows": len(train_samples), "validation_windows": len(validation),
            "train_tracks": len(track_counts), "early_stopped": stopped,
            "elapsed_this_invocation_seconds": time.perf_counter() - wall_start,
            "limited_cache": bool(metadata.get("limited_cache")), "resume": resume_record,
            "backbone_policy": policy, "finetune_config": tuning,
            "cache_fingerprint": fingerprint, "pixels_fingerprint": pixel_fingerprint,
            "windows_sha256": window_hash,
            "initial_checkpoint_sha256": source_sha,
            "checkpoints": {"best": "best.pt", "last": "last.pt"},
            "interpretation": "Validation selects the checkpoint; no independent final-test claim.",
        }
        write_json(output / "summary.json", summary)
        write_json(output / "progress.json", {
            "stage": "finetune_training", "complete": True,
            "completed_epochs": summary["completed_epochs"], "best_epoch": best_epoch,
        })
        return summary


def evaluate_finetuned(checkpoint_path, cache_dir, image_cache_dir, output_dir,
                       device="auto", split="validation", calibration_path=None):
    backbone, head, checkpoint = load_finetuned(checkpoint_path, device)
    device = next(head.parameters()).device
    config, tuning = checkpoint["config"], checkpoint["finetune_config"]
    torch.set_num_threads(tuning["cpu_threads"])
    with ExitStack() as mappings:
        pixels, metadata, pixel_metadata, samples, _ = _load_training_data(
            cache_dir, image_cache_dir, config, mappings,
        )
        if (_cache_fingerprint(cache_dir, metadata) != checkpoint["cache_fingerprint"] or
                _pixels_fingerprint(pixel_metadata) != checkpoint["pixels_fingerprint"] or
                _windows_fingerprint(samples) != checkpoint["windows_sha256"]):
            raise ValueError("Evaluation cache or selected windows differ from checkpoint")
        subset = _validate_split(samples, split)
        temperature, threshold = 1.0, None
        if calibration_path:
            calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
            if calibration["checkpoint_sha256"] != sha256_file(checkpoint_path):
                raise ValueError("Calibration was fitted to a different checkpoint")
            temperature, threshold = calibration["temperature"], calibration["confidence_threshold"]
        scores, _ = _predict(backbone, head, pixels, subset, config, tuning, device, temperature)
        result = _metrics(subset, scores)
        if threshold is not None:
            accepted = np.maximum(scores, 1 - scores) >= threshold
            result["selective"] = {
                "confidence_threshold": threshold, "coverage": float(accepted.mean()),
                "accepted_frames": int(accepted.sum()), "review_frames": int((~accepted).sum()),
                "accepted": _metrics(
                    [row for row, yes in zip(subset, accepted) if yes], scores[accepted],
                ) if accepted.any() else None,
            }
        result.update({
            "stage": "partial_finetune", "split": split, "temperature": temperature,
            "limited_cache": metadata.get("limited_cache", False),
            "warning": "Validation selects the checkpoint; calibration fits temperature. Neither is the untouched final test.",
        })
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Use a new evaluation output directory")
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "metrics.json", result)
        _write_predictions(output / "predictions.csv", subset, scores)
        _write_per_track(output / "per_track.csv", subset, scores)
        return result


def calibrate_finetuned(checkpoint_path, cache_dir, image_cache_dir, output_dir,
                       device="cpu", confidence_threshold=0.8):
    """Fit temperature from fresh image inference on separately held-out dates."""
    if not 0.5 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0.5,1]")
    backbone, head, checkpoint = load_finetuned(checkpoint_path, device)
    device = next(head.parameters()).device
    config, tuning = checkpoint["config"], checkpoint["finetune_config"]
    if not config.get("calibration_dates"):
        raise ValueError("No calibration dates were held out. Start a separately split run with calibration_dates.")
    torch.set_num_threads(tuning["cpu_threads"])
    with ExitStack() as mappings:
        pixels, metadata, pixel_metadata, samples, _ = _load_training_data(
            cache_dir, image_cache_dir, config, mappings,
        )
        if (_cache_fingerprint(cache_dir, metadata) != checkpoint["cache_fingerprint"] or
                _pixels_fingerprint(pixel_metadata) != checkpoint["pixels_fingerprint"] or
                _windows_fingerprint(samples) != checkpoint["windows_sha256"]):
            raise ValueError("Calibration cache or selected windows differ from checkpoint")
        subset = _validate_split(samples, "calibration")
        raw_scores, logits = _predict(backbone, head, pixels, subset, config, tuning, device)
        labels = torch.tensor([row["label"] for row in subset], dtype=torch.long)
        counts = Counter(row["track_id"] for row in subset)
        weights = torch.tensor([1.0 / counts[row["track_id"]] for row in subset], dtype=torch.float32)
        weights /= weights.sum()
        log_temperature = torch.tensor(0.0, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [log_temperature], lr=0.1, max_iter=100, line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(0.05, 20.0)
            loss = (nn.functional.cross_entropy(
                logits / temperature, labels, reduction="none",
            ) * weights).sum()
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
            "stage": "partial_finetune", "checkpoint_sha256": sha256_file(checkpoint_path),
            "cache_fingerprint": checkpoint["cache_fingerprint"],
            "pixels_fingerprint": checkpoint["pixels_fingerprint"],
            "calibration_dates": config["calibration_dates"], "temperature": temperature,
            "confidence_threshold": confidence_threshold,
            "before": _metrics(subset, raw_scores), "after": _metrics(subset, calibrated),
            "calibration_coverage": float(accepted.mean()),
            "threshold_rule": "User-specified confidence cutoff; empirical calibration fit, no guaranteed error bound.",
        }
        write_json(output / "calibration.json", result)
        _write_predictions(output / "calibration_predictions.csv", subset, calibrated)
        return result
