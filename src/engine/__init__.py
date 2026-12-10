"""两阶段训练引擎与双单位排序损失函数模块。"""

from .losses import DualUnitRankingLoss, pairwise_ranking_loss
from .trainer_stage1 import (
    Stage1Trainer,
    build_warmup_cosine_scheduler,
    capture_rng_state,
    evaluate_single_conformer,
    initialize_readout_bias,
    overfit_sanity_check,
    resolve_device_and_amp,
    restore_rng_state,
)
from .trainer_stage2 import (
    Stage2EnsembleTrainer,
    compute_ensemble_diagnostics,
    evaluate_multi_conformer,
    evaluate_multi_conformer_all_pools,
    subsample_collated_set_batch,
)

__all__ = [
    "pairwise_ranking_loss",
    "DualUnitRankingLoss",
    "resolve_device_and_amp",
    "build_warmup_cosine_scheduler",
    "capture_rng_state",
    "restore_rng_state",
    "evaluate_single_conformer",
    "initialize_readout_bias",
    "overfit_sanity_check",
    "Stage1Trainer",
    "subsample_collated_set_batch",
    "compute_ensemble_diagnostics",
    "evaluate_multi_conformer",
    "evaluate_multi_conformer_all_pools",
    "Stage2EnsembleTrainer",
]
