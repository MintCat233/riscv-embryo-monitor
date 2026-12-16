"""Causal 6-minute Track B postprocessing, shared by PyTorch and CanMV.

Only the frozen deployment and the three evaluated fixed-temperature
protocols have a profile. Sparse windows keep the original decision path.
"""
try:
    from .alarm_limits import PROFILES, RATES, ENABLED
except ImportError:  # CanMV loads this file as a top-level module.
    from alarm_limits import PROFILES, RATES, ENABLED


def select_profile(mode, temp, enabled=None, original_rate=None):
    if temp not in RATES or not (ENABLED[mode] if enabled is None else enabled):
        return None
    profile = PROFILES[mode]
    keep_clock = enabled == "thresholds_only"
    if keep_clock and original_rate is None:
        raise ValueError("Original thermal rate required")
    return dict(source="thresholds_only" if keep_clock else "continuous_v2",
                lag_consecutive=profile["lag_run"], warmup_hpf=2.0,
                rate=original_rate if keep_clock else RATES[temp], span=profile["span"],
                consecutive=profile["run"], lag_h=profile["limits"][0],
                advance_h=profile["limits"][1],
                prototype_ratio=profile["limits"][2] if mode == "ensemble" else None)


def update(profile, state, residual, prototype_ratio=None):
    """One eligible observation, no future frame. Keep directions separate."""
    if state is None:
        smooth, distance, lag, advance, proto = residual, prototype_ratio, 0, 0, 0
    else:
        smooth, distance, lag, advance, proto = state
        alpha = 2.0 / (1 + profile["span"])
        smooth += alpha * (residual - smooth)
        if prototype_ratio is not None:
            distance += alpha * (prototype_ratio - distance)
    lag = lag + 1 if -residual > profile["lag_h"] else 0
    advance = advance + 1 if smooth > profile["advance_h"] else 0
    proto = proto + 1 if distance is not None and distance > profile["prototype_ratio"] else 0
    return smooth, distance, lag, advance, proto


def board_pair_matches(spec):
    """Check installed files once on load. Fall back if firmware lacks SHA-256."""
    if spec.get("id") != "multimodal_mobilenet_v2_distilled":
        return False
    try:
        import hashlib
        import binascii
        for key, expected in (
            ("calibration_card_path", "a13df6a47e26a45c730fbe36d24ba86a0940c552da6a963cfe25660c8b1ee154"),
            ("cnn_kmodel_path", "53084d3f2e68ab6ab04538bae965106b7fbdc4f2b188cc874a203adb7de0f393"),
            ("head_kmodel_path", "9f9fcd94aeeb03957186dcb23ed4361f6e09e216b17e084839d8e51e03120d02"),
        ):
            digest = hashlib.sha256()
            with open(spec[key], "rb") as stream:
                while True:
                    block = stream.read(16384)
                    if not block:
                        break
                    digest.update(block)
            if digest.digest() != binascii.unhexlify(expected):
                return False
        return True
    except (ImportError, AttributeError, OSError, KeyError, TypeError):
        return False

def triggered(profile, state):
    return state is not None and (state[2] >= profile["lag_consecutive"] or
                                  max(state[3], state[4]) >= profile["consecutive"])
