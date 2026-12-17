"""Fold-local continuous alarm study for the Track B ensemble. No deployment writes."""
import hashlib
from dataclasses import dataclass

import numpy as np

from evaluation import STRESS_TEST_TYPES, predict_ensemble_sequence, scenario_clock, scenario_inputs

CHANNELS = ("lag", "advance", "prototype")
SPEC = {
    "version": "continuous_v5_fov_exact6h_perhead",
    "split_unit": "dataset_name/well_xy",
    "clock": "fitted_primary_branch_only",
    "scenarios": list(STRESS_TEST_TYPES),
    "warmup_hpf": 2.0,
    "reference_limits": [2.0, 2.0, 1.0],
    "runs": [3, 10],
    "normal_quantile": 0.90,
    "quantile_method": "lower",
    "audit_stride": 3,
    "timely_h": 6.0,
    "timely_comparison": "exact_integer_seconds",
    "seed": 20261216,
}


@dataclass
class Trace:
    donor: str
    kind: str
    times: np.ndarray
    scores: np.ndarray
    start: int = 0
    target: int = 0


def _fov_group_key(e):
    well = str(e.get("well_xy") or "").strip()
    if well:
        ds = str(e.get("dataset_name") or "").strip()
        return f"{ds}/{well}" if ds else well
    return str(e["embryo_id"])


def split_validation(val, train_temps, held_out):
    """Split whole FOVs (`dataset_name/well_xy`) within each training temperature before generating scenarios."""
    groups = {float(t): [] for t in train_temps}
    seen = set()
    if held_out in groups:
        raise ValueError("Held-out temperature in training temperatures")
    for e in val:
        eid = e["embryo_id"]
        if eid in seen or e["temp_c"] not in groups:
            raise ValueError(f"Duplicate or non-training validation donor: {eid}")
        seen.add(eid)
        groups[e["temp_c"]].append(e)
    fit, audit = [], []
    for t, group in sorted(groups.items()):
        by_fov = {}
        for e in group:
            by_fov.setdefault(_fov_group_key(e), []).append(e)
        if len(by_fov) < 2:
            raise ValueError(f"Need two distinct validation FOV/donor groups at {t} C")
        fov_keys = sorted(
            by_fov.keys(),
            key=lambda fk: hashlib.sha256(f"{SPEC['seed']}/{fk}".encode()).digest(),
        )
        for i, fk in enumerate(fov_keys):
            members = sorted(by_fov[fk], key=lambda e: e["embryo_id"])
            (audit if i % SPEC["audit_stride"] == 0 else fit).extend(members)
    return fit, audit


def traces(embryos, models, branch, bank, device):
    """One normal trajectory and ten paired replays. The clock never uses reference rates."""
    rows = []
    for e in embryos:
        times = np.asarray(e["t_hpf"], dtype=np.float64)
        if len(times) != e["L"] or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"Invalid timestamps: {e['embryo_id']}")
        warm = int(np.searchsorted(times, SPEC["warmup_hpf"]))
        if len(times) - warm < max(SPEC["runs"]):
            raise ValueError(f"Too few post-warmup observations: {e['embryo_id']}")
        for kind in ["normal", *SPEC["scenarios"]]:
            if kind == "normal":
                x, sensor, start = e["feat_in"], e["temp_c"], 0
                reported = sensor
            else:
                x, sensor, start = scenario_inputs(e, kind, SPEC["seed"])
                reported = float(sensor[-1])
            env = scenario_clock(e, branch, reported, start)
            y, _, z = predict_ensemble_sequence(models, x, sensor, e["t_elapsed"], device)
            distance = (bank.ratio(z, env) if hasattr(bank, "ratio")
                        else bank.score(z, env) / max(bank.global_p95, 1e-3))
            scores = np.column_stack((env - y, y - env, distance))[warm:]
            if not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores: {e['embryo_id']}/{kind}")
            target = 0
            if kind == "morph_perturb_track2":
                target = 2
            elif kind.startswith("temp_mismatch_"):
                # On a descending thermal curve a low reading can speed the clock up.
                delta = branch.predict_rate(reported) - branch.predict_rate(e["temp_c"])
                target = -1 if abs(delta) < 1e-8 else int(delta < 0)
            rows.append(Trace(e["embryo_id"], kind, times[warm:], scores, start - warm, target))
    return rows


def sustained(scores, runs):
    """A window ends at the current frame. Opposite directions never share a counter."""
    result = np.full(scores.shape, -np.inf, dtype=float)
    for j, run in enumerate(runs):
        if len(scores) >= run:
            view = np.lib.stride_tricks.sliding_window_view(scores[:, j], run)
            result[run - 1:, j] = view.min(axis=1)
    return result


def candidates(rows):
    """Peak within each donor, then an empirical lower quantile across donors."""
    for run in SPEC["runs"]:
        runs = [3, run, run]
        peaks = [sustained(r.scores, runs).max(axis=0) for r in rows
                 if r.kind == "normal" and len(r.scores) >= max(runs)]
        base = SPEC["reference_limits"]
        yield {"runs": runs, "limits": base.copy()}
        if len(peaks) < 2:
            continue
        q = np.quantile(peaks, SPEC["normal_quantile"], axis=0, method=SPEC["quantile_method"])
        # Preserve the rapid lag response. Vary the two other cutoffs independently.
        for mask in (1, 2, 3):
            limits = list(base)
            for j in (1, 2):
                if mask & (1 << (j - 1)):
                    limits[j] = float(max(base[j], q[j]))
            if limits != base:
                yield {"runs": runs, "limits": limits}


def _first(row, profile):
    hits = sustained(row.scores, profile["runs"]) > profile["limits"]
    n = len(hits)
    return [int(idx[0]) if (idx := np.flatnonzero(col)).size else n
            for col in (hits.any(axis=1), *hits.T)]


def normal_events(rows, profile):
    """Report simultaneous first triggers explicitly rather than picking an arbitrary cause."""
    events = {}
    for r in rows:
        if r.kind != "normal":
            continue
        first, *hits = _first(r, profile)
        events[r.donor] = {
            "first_hpf": float(r.times[first]) if first < len(r.times) else None,
            "first_channels": [name for name, i in zip(CHANNELS, hits)
                               if i == first and i < len(r.times)],
            "channel_hpf": {name: float(r.times[i]) if i < len(r.times) else None
                            for name, i in zip(CHANNELS, hits)},
        }
    return events


def measure(rows, profile):
    """Count clean detections and require a paired gain in the intended channel."""
    normal = {r.donor: _first(r, profile) for r in rows if r.kind == "normal"}
    fp = sum(normal[r.donor][0] < len(r.times) for r in rows if r.kind == "normal")
    out = {"normal_n": len(normal), "normal_fp": fp, "by_scenario": {}}
    for kind in SPEC["scenarios"]:
        stats = dict(n=0, early=0, clean=0, missed=0, paired=0, target_paired=0,
                     target_within_6h=0, ineligible=0, by_channel={})
        delays = []
        for r in rows:
            if r.kind != kind:
                continue
            if r.start < 0 or r.start >= len(r.times) or r.target < 0:
                stats["ineligible"] += 1
                continue
            stats["n"] += 1
            channel = CHANNELS[r.target]
            detail = stats["by_channel"].setdefault(channel, {"n": 0, "paired": 0})
            detail["n"] += 1
            hit = _first(r, profile)
            first = hit[0]
            if first < r.start:
                stats["early"] += 1
            elif first == len(r.times):
                stats["missed"] += 1
            else:
                stats["clean"] += 1
                control = normal[r.donor][0]
                stats["paired"] += int(first < control)
                target = hit[1 + r.target]
                if target < control:
                    delay_sec = int(round((float(r.times[target]) - float(r.times[r.start])) * 3600.0))
                    timely_sec = int(round(float(SPEC["timely_h"]) * 3600.0))
                    delay = delay_sec / 3600.0
                    delays.append(delay)
                    stats["target_paired"] += 1
                    stats["target_within_6h"] += int(delay_sec <= timely_sec)
                    detail["paired"] += 1
        stats["median_target_delay_h"] = float(np.median(delays)) if delays else None
        out["by_scenario"][kind] = stats
    return out


def regressions(result, reference):
    bad = []
    if result["normal_fp"] > reference["normal_fp"]:
        bad.append("normal_fp")
    for kind, cur in result["by_scenario"].items():
        ref = reference["by_scenario"][kind]
        if any(cur[k] < ref[k] for k in ("clean", "paired", "target_paired", "target_within_6h")):
            bad.append(kind)
        for ch, group in cur["by_channel"].items():
            if group["paired"] < ref["by_channel"][ch]["paired"]:
                bad.append(f"{kind}/{ch}")
    return bad


def select(rows):
    trials = []
    for profile in candidates(rows):
        if any(t["profile"] == profile for t in trials):
            continue
        result = measure(rows, profile)
        base = trials[0]["metrics"] if trials else result
        trials.append(dict(profile=profile, metrics=result, regressions=regressions(result, base)))

    def rank(trial):
        m = trial["metrics"]
        groups = list(m["by_scenario"].values())
        return (m["normal_fp"], -sum(g["target_paired"] for g in groups),
                -sum(g["target_within_6h"] for g in groups), sum(trial["profile"]["runs"]))

    choice = min((t for t in trials if not t["regressions"]), key=rank)
    return choice["profile"], trials


def calibrate(val, train_temps, held_out, models, branch, bank, device):
    fit, audit = split_validation(val, train_temps, held_out)
    profile, trials = select(traces(fit, models, branch, bank, device))
    # The audit can flag the locked result. It cannot change the winner or fit new cutoffs.
    check = traces(audit, models, branch, bank, device)
    reference = measure(check, trials[0]["profile"])
    metrics = measure(check, profile)
    warnings = regressions(metrics, reference)
    if metrics["normal_fp"] == metrics["normal_n"]:
        warnings.append("all_normal_trajectories_alerted")
    for kind, m in metrics["by_scenario"].items():
        if not m["n"] or not m["target_paired"]:
            warnings.append(f"{kind}/no_paired_target_detection")
    return dict(spec=SPEC, channels=list(CHANNELS), branch=branch.name, profile=profile,
                fit_ids=[e["embryo_id"] for e in fit], audit_ids=[e["embryo_id"] for e in audit],
                fit_trials=trials, audit_reference=reference, audit=metrics,
                audit_normal_events=normal_events(check, profile),
                audit_warnings=warnings, status="needs_review" if warnings else "audit_passed")


def replay(test, held_out, alarm, models, branch, bank, device):
    """Evaluate the frozen profile and fixed reference without reselecting on test."""
    known = set(alarm["fit_ids"] + alarm["audit_ids"])
    if (not test or len({e["embryo_id"] for e in test}) != len(test)
            or any(e["temp_c"] != held_out or e["embryo_id"] in known for e in test)):
        raise ValueError("Invalid held-out donors")
    if branch.name != alarm["branch"] or alarm["spec"] != SPEC:
        raise ValueError("Incompatible branch or calibration protocol")
    rows = traces(test, models, branch, bank, device)
    return {"locked": measure(rows, alarm["profile"]),
            "normal_events": normal_events(rows, alarm["profile"]),
            "reference": measure(rows, alarm["fit_trials"][0]["profile"])}


def complete(fold):
    alarm = fold.get("continuous_alarm", {})
    test = fold.get("continuous_test", {})
    return (alarm.get("spec") == SPEC and bool(alarm.get("profile"))
            and alarm.get("status") in ("needs_review", "audit_passed")
            and all(set(test.get(mode, {}).get("by_scenario", {})) == set(SPEC["scenarios"])
                    for mode in ("locked", "reference")))
