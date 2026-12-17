#!/usr/bin/env python3
"""
Global configuration, verified biophysical tempo reference, and experiment presets
for the PRO 6000 10-Temperature Multimodal Medaka Training & Ablation Suite.
"""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

# All 10 temperatures in KonDATA 10.48606/100 (461 Medaka embryos)
ALL_TEMPS: List[float] = [18.0, 21.0, 23.0, 26.0, 28.0, 30.0, 31.0, 32.0, 33.0, 36.0]

# 5 representative Leave-One-Temperature-Out (LOTO) holdout folds covering
# cold extrapolation (18C), mild cold (21C), canonical center (26C),
# warm acceleration (31C), and hot thermal-plateau/stress extrapolation (36C).
REP5_TEMPS: List[float] = [18.0, 21.0, 26.0, 31.0, 36.0]

CANONICAL_REF_TEMP: float = 26.0

# Published Medaka developmental tempo slopes from Toulany et al. (Nature Methods, 2023)
# on KonDATA 10.48606/100. Note the physiological plateau/slight decline above 32 C
# (32 C: 1.207 -> 33 C: 1.175 -> 36 C: 1.180), which linear EAT cannot capture.
PUBLISHED_SLOPES_TOULANY2023: Dict[float, float] = {
    18.0: 0.323,
    21.0: 0.361,
    23.0: 0.588,
    26.0: 0.842,
    28.0: 0.963,
    30.0: 0.966,
    31.0: 1.189,
    32.0: 1.207,
    33.0: 1.175,
    36.0: 1.180,
}

# Relative developmental rate normalized to 26.0 C canonical clock (r(26 C) = 1.0)
SPECIES_RATES_26C: Dict[float, float] = {
    t: slope / PUBLISHED_SLOPES_TOULANY2023[CANONICAL_REF_TEMP]
    for t, slope in PUBLISHED_SLOPES_TOULANY2023.items()
}

REFERENCE_SCALE_NOTE: str = (
    "Published Toulany et al. (Nature Methods, 2023) developmental tempo slopes are normalized by the "
    "published 26.0 C canonical constant (0.842) before selecting training temperatures. Accordingly, "
    "the 26.0 C holdout fold withholds 26.0 C embryo images while retaining the fixed literature scale; "
    "fully rate-blind generalization is evaluated separately via ours_self_calibrated."
)


def temp_to_tag(temp_c: float) -> str:
    """Convert float temperature (e.g., 26.0) to cache file tag '26_0'."""
    return f"{float(temp_c):.1f}".replace(".", "_")


@dataclass
class ExperimentConfig:
    """Full configuration for a single LOTO fold experiment."""
    exp_name: str = "ours_nonlinear_temp"
    backbone: str = "mobilenet_v2"          # mobilenet_v2 | convnext_tiny
    teacher_source: str = "torchvision"     # torchvision | timm (auto-fallback)
    head_type: str = "causal_ln_gru"        # causal_ln_gru | early_concat_shortcut | single_frame_mlp
    thermal_branch: str = "sharpe_schoolfield"  # sharpe_schoolfield | eat_linear | no_temp | mlp_spline
    rate_source: str = "literature"         # literature | self_calibrated

    # Anti-shortcut & preprocessing toggles
    use_zscore: bool = True
    use_aug: bool = True
    use_early_sub: bool = True
    early_hpf_cutoff: float = 2.5
    early_min_frames: int = 3
    anti_step_warp: bool = True
    warp_alpha_min: float = 0.4
    warp_alpha_max: float = 2.2
    stage_uniform_sampling: bool = True
    aux_frame_loss_weight: float = 0.3

    # Backbone fine-tuning hyperparameters
    unfreeze_from: int = 0                  # 0 = full fine-tune (PRO 6000), 6 = partial
    cnn_epochs: int = 12
    cnn_steps_per_epoch: int = 250
    cnn_batch_size: int = 96
    cnn_lr: float = 3e-4
    cnn_head_lr: float = 1e-3
    cnn_weight_decay: float = 2e-3

    # Temporal head hyperparameters
    head_hidden_dim: int = 64
    head_proj_dim: int = 128
    head_dropout: float = 0.25
    head_epochs: int = 60
    head_steps_per_epoch: int = 32
    head_batch_size: int = 32
    head_seq_len: int = 96
    head_lr: float = 1.5e-3
    head_weight_decay: float = 2e-3
    head_seeds: List[int] = field(default_factory=lambda: [20261203, 20261204, 20261205])

    # Distillation hyperparameters (when teacher_fold_dir is provided)
    # Scope: Stage-A visual backbone stage prediction + cosine feature distillation only;
    # temporal heads are trained independently on frozen student features (kd_head_alpha=0.0).
    kd_stage_alpha: float = 0.4
    kd_feat_beta: float = 0.5
    kd_head_alpha: float = 0.0
    distill_scope: str = "backbone_stage_and_features_only"

    # Track-2 morphological prototype bank
    proto_bin_width_h: float = 2.0
    proto_max_stage_h: float = 42.0

    # Runtime / precision
    use_bf16: bool = True
    seed: int = 20261203
    num_stage_bins: int = 16
    val_frac: float = 0.20
    reserve_audit: bool = False  # identical checkpoint selection for control experiments
    paired_study: bool = False  # opt-in, never changes deployed inference

    def to_dict(self) -> dict:
        return asdict(self)


def get_ablation_presets() -> Dict[str, ExperimentConfig]:
    """Return all standard ablation & main experiment presets."""
    presets: Dict[str, ExperimentConfig] = {
        "ours_nonlinear_temp": ExperimentConfig(
            exp_name="ours_nonlinear_temp",
            backbone="mobilenet_v2",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=True,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
        "no_zscore_no_aug": ExperimentConfig(
            exp_name="no_zscore_no_aug",
            backbone="mobilenet_v2",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            use_zscore=False,
            use_aug=False,
            use_early_sub=True,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
        "zscore_aug_no_earlysub": ExperimentConfig(
            exp_name="zscore_aug_no_earlysub",
            backbone="mobilenet_v2",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=False,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
        "no_anti_step_warp": ExperimentConfig(
            exp_name="no_anti_step_warp",
            backbone="mobilenet_v2",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=True,
            anti_step_warp=False,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
        "early_concat_shortcut": ExperimentConfig(
            exp_name="early_concat_shortcut",
            backbone="mobilenet_v2",
            head_type="early_concat_shortcut",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=True,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
        "single_frame_no_gru": ExperimentConfig(
            exp_name="single_frame_no_gru",
            backbone="mobilenet_v2",
            head_type="single_frame_mlp",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=False,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.0,
        ),
        "ours_self_calibrated": ExperimentConfig(
            exp_name="ours_self_calibrated",
            backbone="mobilenet_v2",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            rate_source="self_calibrated",
            use_zscore=True,
            use_aug=True,
            use_early_sub=True,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
        "teacher_convnext_tiny": ExperimentConfig(
            exp_name="teacher_convnext_tiny",
            backbone="convnext_tiny",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=True,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
            cnn_batch_size=64,
            cnn_lr=1.5e-4,
        ),
        "student_mobilenet_distilled": ExperimentConfig(
            exp_name="student_mobilenet_distilled",
            backbone="mobilenet_v2",
            head_type="causal_ln_gru",
            thermal_branch="sharpe_schoolfield",
            use_zscore=True,
            use_aug=True,
            use_early_sub=True,
            anti_step_warp=True,
            stage_uniform_sampling=True,
            aux_frame_loss_weight=0.3,
        ),
    }
    return presets
