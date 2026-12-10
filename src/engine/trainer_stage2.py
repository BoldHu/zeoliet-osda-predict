"""Stage 2 多构象玻尔兹曼系综微调引擎（解决 Dock-to-Relax 域偏移）。

核心功能：
1. 加载 Stage 1 最优单构象骨干权重（兼容新增的 BoltzmannPool 参数初始化）；
2. 分层学习率：底层骨干施加 0.1x 较小学习率（默认 5e-5），顶层读出与玻尔兹曼池化器
   （含可学习逆温度 tilde_beta 与位阻置信门控 MLP_clash）使用标准学习率（默认 5e-4）；
3. 支持训练期动态构象子采样（如从 8 构象集合中随机抽取 4~8 个构象），增强不同有效构象数适应性；
4. 逐轮记录并监控可学习逆温度 beta 演化轨迹、位阻置信门控抑制率及有效参与构象数，
   并以原子替换方式同步 last_resume.ckpt、best_mae.ckpt 与 metrics_history.jsonl 至云盘。
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.lmdb_dataset import GraphData
from ..utils.colab_sync import atomic_save_checkpoint, find_resume_checkpoint
from ..utils.metrics import compute_dual_unit_metrics, format_dual_metrics
from ..utils.seed_and_log import JsonlMetricsLogger, WallClockTimer, setup_logger
from .losses import DualUnitRankingLoss
from .trainer_stage1 import (
    _autocast_ctx,
    _make_grad_scaler,
    _unwrap_model,
    build_warmup_cosine_scheduler,
    capture_rng_state,
    resolve_device_and_amp,
    restore_rng_state,
)

PathLike = Union[str, Path]


def subsample_collated_set_batch(
    batch: GraphData,
    k_min: int,
    k_max: int,
    rng: Optional[np.random.Generator] = None,
) -> GraphData:
    """在已拼装的多构象集合批次上执行零 I/O 动态构象子采样（K_b' ∈ [k_min, min(K_b, k_max)]）。"""
    if not hasattr(batch, "set_batch_idx") or batch.set_batch_idx is None:
        return batch

    gen = rng if rng is not None else np.random.default_rng()
    set_batch_idx = batch.set_batch_idx.cpu().numpy()
    num_sets = int(set_batch_idx.max()) + 1
    num_total_poses = int(set_batch_idx.shape[0])

    keep_pose_indices: List[int] = []
    new_set_batch_idx: List[int] = []
    new_set_sizes: List[int] = []

    for s in range(num_sets):
        pose_ids = np.flatnonzero(set_batch_idx == s)
        k_avail = int(pose_ids.size)
        hi = min(k_avail, max(1, int(k_max)))
        lo = min(hi, max(1, int(k_min)))
        k_pick = int(gen.integers(lo, hi + 1)) if lo < hi else hi
        if k_pick == k_avail:
            chosen = pose_ids
        else:
            chosen = np.sort(gen.choice(pose_ids, size=k_pick, replace=False))
        keep_pose_indices.extend(chosen.tolist())
        new_set_batch_idx.extend([s] * k_pick)
        new_set_sizes.append(k_pick)

    if len(keep_pose_indices) == num_total_poses:
        return batch

    device = batch.z.device
    keep_pose_t = torch.tensor(keep_pose_indices, dtype=torch.long, device=device)

    # 构造旧构象编号 -> 新构象编号映射表（未选中的映射为 -1）
    pose_remap = torch.full((num_total_poses,), -1, dtype=torch.long, device=device)
    pose_remap[keep_pose_t] = torch.arange(keep_pose_t.shape[0], dtype=torch.long, device=device)

    new_node_batch = pose_remap[batch.batch]
    keep_node_mask = new_node_batch >= 0
    keep_node_idx = torch.nonzero(keep_node_mask, as_tuple=False).squeeze(-1)

    num_old_nodes = int(batch.z.shape[0])
    node_remap = torch.full((num_old_nodes,), -1, dtype=torch.long, device=device)
    node_remap[keep_node_idx] = torch.arange(keep_node_idx.shape[0], dtype=torch.long, device=device)

    ei = batch.edge_index
    keep_edge_mask = keep_node_mask[ei[0]] & keep_node_mask[ei[1]]
    new_ei = torch.stack([node_remap[ei[0, keep_edge_mask]], node_remap[ei[1, keep_edge_mask]]], dim=0)

    k_max_new = max(new_set_sizes)
    new_set_mask = torch.zeros((num_sets, k_max_new), dtype=torch.bool, device=device)
    for s, k_s in enumerate(new_set_sizes):
        new_set_mask[s, :k_s] = True

    return GraphData(
        z=batch.z[keep_node_mask],
        atom_role=batch.atom_role[keep_node_mask],
        is_guest=batch.is_guest[keep_node_mask],
        chem_feat=batch.chem_feat[keep_node_mask],
        pos=batch.pos[keep_node_mask],
        cell=batch.cell[keep_pose_t],
        batch=new_node_batch[keep_node_mask],
        edge_index=new_ei,
        edge_dist=batch.edge_dist[keep_edge_mask],
        edge_vec=batch.edge_vec[keep_edge_mask],
        edge_regime=batch.edge_regime[keep_edge_mask],
        xi_clash=batch.xi_clash[keep_pose_t],
        n_osda=batch.n_osda[keep_pose_t],
        n_si=batch.n_si[keep_pose_t],
        y_osda=batch.y_osda[keep_pose_t],
        y_si=batch.y_si[keep_pose_t],
        set_batch_idx=torch.tensor(new_set_batch_idx, dtype=torch.long, device=device),
        set_sizes=torch.tensor(new_set_sizes, dtype=torch.long, device=device),
        set_mask=new_set_mask,
        set_y_osda=batch.set_y_osda,
        set_y_si=batch.set_y_si,
        set_n_osda=batch.set_n_osda,
        set_n_si=batch.set_n_si,
        set_pair_keys=getattr(batch, "set_pair_keys", []),
    )


def compute_ensemble_diagnostics(
    out: Dict[str, Any],
    batch: Any,
    clash_score_thresh: float = -0.5,
    short_contact_thresh: float = 2.0,
) -> Dict[str, float]:
    """提取多构象玻尔兹曼池化的物理诊断量（逆温度 beta、位阻门控抑制率、有效构象数）。"""
    diag: Dict[str, float] = {
        "beta": float(out["beta"].detach().item()) if "beta" in out else 0.0,
        "clash_mean_score": 0.0,
        "clash_suppression_rate": 0.0,
        "short_contact_suppression_rate": 0.0,
        "effective_k": 1.0,
    }
    if "weights" not in out or "set_mask" not in out:
        return diag

    weights = out["weights"].detach().float()         # [B, K]
    mask = out["set_mask"].detach().bool()            # [B, K]
    clash = out.get("clash_scores")
    if clash is not None:
        clash_f = clash.detach().float()
        valid_clash = clash_f[mask]
        if valid_clash.numel() > 0:
            diag["clash_mean_score"] = float(valid_clash.mean().item())
            diag["clash_suppression_rate"] = float((valid_clash < clash_score_thresh).float().mean().item())

    # 计算玻尔兹曼权重熵对应的有效参与构象数 exp(-sum_k w_k ln w_k)
    safe_w = weights.clamp_min(1e-12)
    entropy = -(torch.where(mask, weights * torch.log(safe_w), torch.zeros_like(weights))).sum(dim=1)
    diag["effective_k"] = float(torch.exp(entropy).mean().item())

    # 统计存在短程接触 (d_min < 2.0 Å) 的位阻冲突构象是否被有效压权
    if hasattr(batch, "xi_clash") and hasattr(batch, "set_batch_idx") and batch.set_batch_idx is not None:
        d_min = batch.xi_clash[:, 0].detach().float()
        set_idx = batch.set_batch_idx.detach().long()
        num_sets = int(mask.shape[0])
        k_max = int(mask.shape[1])
        # 还原与 weights 相同槽位排布的 d_min
        order = torch.argsort(set_idx, stable=True)
        sorted_s = set_idx[order]
        counts = torch.bincount(set_idx, minlength=num_sets)
        offsets = torch.cumsum(counts, dim=0) - counts
        slots = torch.arange(sorted_s.shape[0], device=set_idx.device) - offsets[sorted_s]
        d_pad = torch.full((num_sets, k_max), 99.0, dtype=torch.float32, device=set_idx.device)
        d_pad[sorted_s, slots] = d_min[order]

        short_mask = mask & (d_pad < short_contact_thresh)
        if torch.any(short_mask):
            uniform_w = 1.0 / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            suppressed = weights < (0.8 * uniform_w)
            if clash is not None:
                suppressed = suppressed | (clash.detach().float() < clash_score_thresh)
            diag["short_contact_suppression_rate"] = float(suppressed[short_mask].float().mean().item())

    return diag


@torch.no_grad()
def evaluate_multi_conformer(
    model: nn.Module,
    loader: DataLoader,
    criterion: DualUnitRankingLoss,
    device: torch.device,
    amp_enabled: bool = False,
    amp_torch_dtype: torch.dtype = torch.float32,
    top_ns: Sequence[int] = (10, 50, 100),
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """在多构象集合验证/测试集上评估双单位精度与玻尔兹曼门控诊断统计量。"""
    model.eval()
    total_loss = 0.0
    total_count = 0

    yt_osda_all, yp_osda_all = [], []
    yt_si_all, yp_si_all = [], []
    pair_keys_all: List[str] = []

    beta_vals: List[float] = []
    clash_scores_acc: List[float] = []
    supp_rates_acc: List[float] = []
    eff_k_acc: List[float] = []

    for batch in loader:
        batch = batch.to(device, non_blocking=(device.type == "cuda"))
        bsz = int(batch.set_y_osda.view(-1).shape[0])

        with _autocast_ctx(device, amp_enabled, amp_torch_dtype):
            out = model(batch, return_pose_details=False)
            loss_dict = criterion(
                out["y_osda"], batch.set_y_osda, out["y_si"], batch.set_y_si
            )

        total_loss += float(loss_dict["loss"].item()) * bsz
        total_count += bsz

        diag = compute_ensemble_diagnostics(out, batch)
        beta_vals.append(diag["beta"])
        clash_scores_acc.append(diag["clash_mean_score"])
        supp_rates_acc.append(diag["clash_suppression_rate"])
        eff_k_acc.append(diag["effective_k"])

        yt_osda_all.append(batch.set_y_osda.detach().cpu().float().numpy())
        yp_osda_all.append(out["y_osda"].detach().cpu().float().numpy())
        yt_si_all.append(batch.set_y_si.detach().cpu().float().numpy())
        yp_si_all.append(out["y_si"].detach().cpu().float().numpy())
        if return_predictions:
            pair_keys_all.extend(list(getattr(batch, "set_pair_keys", [""] * bsz)))

    if total_count == 0:
        raise ValueError("Stage 2 评估 DataLoader 为空。")

    yt_osda = np.concatenate(yt_osda_all)
    yp_osda = np.concatenate(yp_osda_all)
    yt_si = np.concatenate(yt_si_all)
    yp_si = np.concatenate(yp_si_all)

    metrics = compute_dual_unit_metrics(
        y_true_osda=yt_osda,
        y_pred_osda=yp_osda,
        y_true_si=yt_si,
        y_pred_si=yp_si,
        top_ns=top_ns,
        lower_is_better=True,
    )
    metrics["loss"] = total_loss / float(total_count)
    metrics["beta"] = float(np.mean(beta_vals)) if beta_vals else 0.0
    metrics["clash_mean_score"] = float(np.mean(clash_scores_acc)) if clash_scores_acc else 0.0
    metrics["clash_suppression_rate"] = float(np.mean(supp_rates_acc)) if supp_rates_acc else 0.0
    metrics["effective_k"] = float(np.mean(eff_k_acc)) if eff_k_acc else 1.0

    if return_predictions:
        metrics["predictions"] = {
            "pair_key": pair_keys_all,
            "y_true_osda": yt_osda,
            "y_pred_osda": yp_osda,
            "y_true_si": yt_si,
            "y_pred_si": yp_si,
        }
    return metrics


@torch.no_grad()
def evaluate_multi_conformer_all_pools(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pool_modes: Sequence[str] = ("mean", "min", "attention", "boltzmann_gate", "free_energy_lse"),
    amp_enabled: bool = False,
    amp_torch_dtype: torch.dtype = torch.float32,
    top_ns: Sequence[int] = (10, 50),
) -> Dict[str, Dict[str, Any]]:
    """单次骨干前向编码后并行评估全部多构象池化算子（5x 加速且数值精确等价）。"""
    model.eval()
    raw_model = _unwrap_model(model)
    pool = getattr(raw_model, "boltzmann_pool", None)
    orig_mode = pool.pool_mode if pool is not None else None

    yt_osda_all: List[np.ndarray] = []
    yt_si_all: List[np.ndarray] = []
    yp_osda_by_mode: Dict[str, List[np.ndarray]] = {str(pm): [] for pm in pool_modes}
    yp_si_by_mode: Dict[str, List[np.ndarray]] = {str(pm): [] for pm in pool_modes}

    try:
        for batch in loader:
            batch = batch.to(device, non_blocking=(device.type == "cuda"))
            with _autocast_ctx(device, amp_enabled, amp_torch_dtype):
                single_out = raw_model.encode_single_conformer(batch, return_atom_contributions=False)

            pose_e = single_out["y_osda"]
            pose_h = single_out["h_guest_pool"]
            set_batch_idx = batch.set_batch_idx.long()
            set_n_osda = batch.set_n_osda.view(-1).to(pose_e.dtype).clamp_min(1.0)
            set_n_si = batch.set_n_si.view(-1).to(pose_e.dtype).clamp_min(1.0)
            ratio_si = set_n_osda / set_n_si

            yt_osda_all.append(batch.set_y_osda.detach().cpu().float().numpy())
            yt_si_all.append(batch.set_y_si.detach().cpu().float().numpy())

            for pm in pool_modes:
                pm_s = str(pm)
                if pool is not None:
                    pool.pool_mode = pm_s
                    p_out = pool(
                        pose_energies=pose_e,
                        pose_repr=pose_h,
                        xi_clash=batch.xi_clash,
                        set_batch_idx=set_batch_idx,
                    )
                    e_eff_osda = p_out["e_eff"]
                else:
                    # 无池化器时回退按每组首构象
                    num_sets = int(set_batch_idx.max().item()) + 1
                    first_idx = torch.zeros((num_sets,), dtype=torch.long, device=device)
                    for s in range(num_sets):
                        first_idx[s] = torch.nonzero(set_batch_idx == s, as_tuple=False)[0, 0]
                    e_eff_osda = pose_e[first_idx]
                e_eff_si = ratio_si * e_eff_osda
                yp_osda_by_mode[pm_s].append(e_eff_osda.detach().cpu().float().numpy())
                yp_si_by_mode[pm_s].append(e_eff_si.detach().cpu().float().numpy())
    finally:
        if pool is not None and orig_mode is not None:
            pool.pool_mode = orig_mode

    if not yt_osda_all:
        raise ValueError("evaluate_multi_conformer_all_pools 收到空 DataLoader。")

    yt_osda = np.concatenate(yt_osda_all)
    yt_si = np.concatenate(yt_si_all)
    out_by_mode: Dict[str, Dict[str, Any]] = {}
    for pm in pool_modes:
        pm_s = str(pm)
        out_by_mode[pm_s] = compute_dual_unit_metrics(
            y_true_osda=yt_osda,
            y_pred_osda=np.concatenate(yp_osda_by_mode[pm_s]),
            y_true_si=yt_si,
            y_pred_si=np.concatenate(yp_si_by_mode[pm_s]),
            top_ns=top_ns,
            lower_is_better=True,
        )
    return out_by_mode


class Stage2EnsembleTrainer:
    """Stage 2 多构象玻尔兹曼系综微调训练器（差分学习率 + 动态子采样 + beta 演化监控）。"""

    def __init__(
        self,
        model: nn.Module,
        ckpt_dir: PathLike,
        cfg: Optional[Dict[str, Any]] = None,
        device: Optional[Union[str, torch.device]] = None,
        logger_name: str = "zeohge.stage2",
    ) -> None:
        self.cfg = dict(cfg or {})
        s2 = self.cfg.get("stage2", self.cfg)
        eval_cfg = self.cfg.get("evaluation", {})

        self.epochs = int(s2.get("epochs", 25))
        self.backbone_lr = float(s2.get("backbone_lr", 5e-5))
        self.head_lr = float(s2.get("head_lr", 5e-4))
        self.min_lr = float(s2.get("min_lr", 1e-6))
        self.weight_decay = float(s2.get("weight_decay", 1e-4))
        self.warmup_epochs = int(s2.get("warmup_epochs", 2))
        self.max_grad_norm = float(s2.get("max_grad_norm", 1.0))
        self.patience = int(s2.get("patience", 8))
        self.grad_accum_steps = max(1, int(s2.get("grad_accum_steps", 1)))
        self.k_min_subsample = int(s2.get("k_min_subsample", 4))
        self.k_max_subsample = int(s2.get("k_max_subsample", 8))
        self.enable_batch_subsample = bool(s2.get("enable_batch_subsample", True))
        self.beta_valid_bounds = (
            float(s2.get("beta_min_valid", 0.03)),
            float(s2.get("beta_max_valid", 0.80)),
        )
        self.top_ns = tuple(int(x) for x in eval_cfg.get("top_ns", (10, 50, 100)))

        self.device, self.amp_enabled, self.amp_dtype, self.use_scaler = resolve_device_and_amp(
            device=device,
            amp=bool(s2.get("amp", True)),
            amp_dtype=str(s2.get("amp_dtype", "auto")),
        )

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.last_ckpt_path = self.ckpt_dir / "last_resume.ckpt"
        self.best_ckpt_path = self.ckpt_dir / "best_mae.ckpt"
        self.history_logger = JsonlMetricsLogger(self.ckpt_dir / "metrics_history.jsonl")
        self.logger = setup_logger(logger_name, log_file=self.ckpt_dir / "train_stage2.log")

        self.model = model.to(self.device)
        self.criterion = DualUnitRankingLoss.from_config(self.cfg)
        self.optimizer = self._build_differential_optimizer()
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=self.warmup_epochs,
            min_lr_ratio=self.min_lr / max(self.head_lr, 1e-12),
        )
        self.scaler = _make_grad_scaler(enabled=self.use_scaler)

        self.start_epoch = 1
        self.global_step = 0
        self.best_val_mae_osda = math.inf
        self.epochs_no_improve = 0
        self.beta_trajectory: List[Dict[str, float]] = []
        self._subsample_rng = np.random.default_rng(int(self.cfg.get("seed", 42)))

    def _build_differential_optimizer(self) -> torch.optim.Optimizer:
        raw = _unwrap_model(self.model)
        if hasattr(raw, "get_stage2_param_groups"):
            groups = raw.get_stage2_param_groups(
                backbone_lr=self.backbone_lr,
                head_lr=self.head_lr,
                weight_decay=self.weight_decay,
            )
            return torch.optim.AdamW(groups)

        # 通用回退差分学习率划分
        backbone_p, head_p = [], []
        for name, param in raw.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(("readout.", "boltzmann_pool.")):
                head_p.append(param)
            else:
                backbone_p.append(param)
        return torch.optim.AdamW(
            [
                {"params": backbone_p, "lr": self.backbone_lr, "weight_decay": self.weight_decay},
                {"params": head_p, "lr": self.head_lr, "weight_decay": self.weight_decay},
            ]
        )

    def load_stage1_backbone(self, stage1_ckpt_path: PathLike) -> Tuple[List[str], List[str]]:
        """从 Stage 1 最优断点加载单构象骨干与读出权重，保留玻尔兹曼池化器物理初值。"""
        ckpt_p = Path(stage1_ckpt_path)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Stage 1 权重文件不存在: {ckpt_p}")

        try:
            ckpt = torch.load(ckpt_p, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_p, map_location=self.device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        # 剔除 Stage 1 未使用过的 boltzmann_pool.* 随机初始化权重，确保 Stage 2 保留全新物理门控初值
        filtered_sd = {k: v for k, v in state_dict.items() if not str(k).startswith("boltzmann_pool.")}
        incompatible = _unwrap_model(self.model).load_state_dict(filtered_sd, strict=False)
        self.logger.info(
            "已加载 Stage 1 骨干权重: %s | 缺失键=%d (预期仅含新增池化参数) | 多余键=%d",
            ckpt_p.name,
            len(incompatible.missing_keys),
            len(incompatible.unexpected_keys),
        )
        return list(incompatible.missing_keys), list(incompatible.unexpected_keys)

    def _build_checkpoint_state(self, epoch: int, val_metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "stage": "stage2",
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_val_mae_osda": float(self.best_val_mae_osda),
            "epochs_no_improve": int(self.epochs_no_improve),
            "beta_trajectory": list(self.beta_trajectory),
            "model_state_dict": _unwrap_model(self.model).state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "rng_state": capture_rng_state(),
            "val_metrics": {k: v for k, v in val_metrics.items() if k not in ("osda", "si", "predictions")},
            "config": self.cfg,
        }

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: Dict[str, Any]) -> Path:
        return atomic_save_checkpoint(self._build_checkpoint_state(epoch, val_metrics), path)

    def load_resume_checkpoint(self, ckpt_path: Optional[PathLike] = None) -> bool:
        target = Path(ckpt_path) if ckpt_path is not None else find_resume_checkpoint(self.ckpt_dir, prefer_last=True)
        if target is None or not target.exists():
            return False

        try:
            ckpt = torch.load(target, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(target, map_location=self.device)
        _unwrap_model(self.model).load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and self.use_scaler:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        restore_rng_state(ckpt.get("rng_state"))

        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_val_mae_osda = float(ckpt.get("best_val_mae_osda", math.inf))
        self.epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        self.beta_trajectory = list(ckpt.get("beta_trajectory", []))
        self.logger.info(
            "已从断点恢复 Stage 2 微调: %s (下一轮 Epoch=%d, best_val_mae_osda=%.4f)",
            target.name,
            self.start_epoch,
            self.best_val_mae_osda,
        )
        return True

    def _current_beta(self) -> float:
        raw = _unwrap_model(self.model)
        pool = getattr(raw, "boltzmann_pool", None)
        if pool is not None and hasattr(pool, "beta"):
            return float(pool.beta.detach().item())
        return 0.0

    def _train_one_epoch(self, train_loader: DataLoader, epoch_idx: int = 0) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        sum_loss = 0.0
        n_sets = 0
        clash_scores: List[float] = []
        supp_rates: List[float] = []
        eff_ks: List[float] = []
        num_batches = len(train_loader)
        log_interval = max(1, min(250, num_batches // 5)) if num_batches >= 200 else 0
        t_ep0 = time.perf_counter()

        for step_idx, batch in enumerate(train_loader, start=1):
            if self.enable_batch_subsample and self.k_min_subsample < self.k_max_subsample:
                batch = subsample_collated_set_batch(
                    batch,
                    k_min=self.k_min_subsample,
                    k_max=self.k_max_subsample,
                    rng=self._subsample_rng,
                )

            batch = batch.to(self.device, non_blocking=(self.device.type == "cuda"))
            bsz = int(batch.set_y_osda.view(-1).shape[0])

            with _autocast_ctx(self.device, self.amp_enabled, self.amp_dtype):
                out = self.model(batch)
                loss_dict = self.criterion(
                    out["y_osda"], batch.set_y_osda, out["y_si"], batch.set_y_si
                )
                scaled_loss = loss_dict["loss"] / float(self.grad_accum_steps)

            if self.use_scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = (step_idx % self.grad_accum_steps == 0) or (step_idx == num_batches)
            if should_step:
                if self.use_scaler:
                    self.scaler.unscale_(self.optimizer)
                if self.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                if self.use_scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            diag = compute_ensemble_diagnostics(out, batch)
            clash_scores.append(diag["clash_mean_score"])
            supp_rates.append(diag["clash_suppression_rate"])
            eff_ks.append(diag["effective_k"])

            sum_loss += float(loss_dict["loss"].item()) * bsz
            n_sets += bsz

            if log_interval > 0 and (step_idx % log_interval == 0):
                dt = max(time.perf_counter() - t_ep0, 1e-6)
                bps = step_idx / dt
                eta_min = (num_batches - step_idx) / max(bps, 1e-6) / 60.0
                self.logger.info(
                    "  [Stage2 Epoch %02d 进度] %d/%d (%.1f%%) | avg_loss=%.4f | %.2f batch/s | 已用 %.1f min | 本轮剩余 ~%.1f min",
                    epoch_idx,
                    step_idx,
                    num_batches,
                    100.0 * step_idx / max(num_batches, 1),
                    sum_loss / max(float(n_sets), 1.0),
                    bps,
                    dt / 60.0,
                    eta_min,
                )

        return {
            "train_loss": sum_loss / max(float(n_sets), 1.0),
            "train_clash_mean_score": float(np.mean(clash_scores)) if clash_scores else 0.0,
            "train_clash_suppression_rate": float(np.mean(supp_rates)) if supp_rates else 0.0,
            "train_effective_k": float(np.mean(eff_ks)) if eff_ks else 1.0,
            "beta": self._current_beta(),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        stage1_ckpt_path: Optional[PathLike] = None,
        resume: bool = True,
        max_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """执行 Stage 2 多构象玻尔兹曼系综微调，实时跟踪 beta 演化并支持断点续跑。"""
        resumed = self.load_resume_checkpoint() if resume else False
        if not resumed and stage1_ckpt_path is not None:
            self.load_stage1_backbone(stage1_ckpt_path)

        end_epoch = int(max_epochs) if max_epochs is not None else self.epochs
        self.logger.info(
            "启动 Stage 2 多构象微调 | device=%s, backbone_lr=%.1e, head_lr=%.1e, "
            "K_subsample=[%d,%d], 初始 beta=%.4f",
            self.device,
            self.backbone_lr,
            self.head_lr,
            self.k_min_subsample,
            self.k_max_subsample,
            self._current_beta(),
        )

        last_val_metrics: Dict[str, Any] = {}
        if resumed and self.patience > 0 and self.epochs_no_improve >= self.patience:
            self.logger.info(
                "恢复断点已达早停条件 (epochs_no_improve=%d >= patience=%d)，直接跳过剩余训练。",
                self.epochs_no_improve,
                self.patience,
            )
            end_epoch = self.start_epoch - 1

        for epoch in range(self.start_epoch, end_epoch + 1):
            with WallClockTimer() as timer:
                lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
                train_stats = self._train_one_epoch(train_loader, epoch_idx=epoch)
                self.scheduler.step()
                val_metrics = evaluate_multi_conformer(
                    self.model,
                    val_loader,
                    self.criterion,
                    self.device,
                    amp_enabled=self.amp_enabled,
                    amp_torch_dtype=self.amp_dtype,
                    top_ns=self.top_ns,
                )

            beta_now = self._current_beta()
            b_lo, b_hi = self.beta_valid_bounds
            beta_healthy = bool(b_lo <= beta_now <= b_hi)
            self.beta_trajectory.append(
                {
                    "epoch": float(epoch),
                    "beta": beta_now,
                    "val_mae_osda": float(val_metrics["mae_osda"]),
                    "val_clash_suppression_rate": float(val_metrics["clash_suppression_rate"]),
                    "val_effective_k": float(val_metrics["effective_k"]),
                }
            )

            val_mae = float(val_metrics["mae_osda"])
            improved = val_mae < self.best_val_mae_osda
            if improved:
                self.best_val_mae_osda = val_mae
                self.epochs_no_improve = 0
                self.save_checkpoint(self.best_ckpt_path, epoch, val_metrics)
            else:
                self.epochs_no_improve += 1

            self.save_checkpoint(self.last_ckpt_path, epoch, val_metrics)

            record = {
                "stage": "stage2",
                "epoch": epoch,
                "global_step": self.global_step,
                "backbone_lr": min(lrs),
                "head_lr": max(lrs),
                **train_stats,
                "val_loss": float(val_metrics["loss"]),
                "val_mae_osda": val_mae,
                "val_rmse_osda": float(val_metrics["rmse_osda"]),
                "val_r2_osda": float(val_metrics["r2_osda"]),
                "val_spearman_osda": float(val_metrics["spearman_osda"]),
                "val_mae_si": float(val_metrics["mae_si"]),
                "val_r2_si": float(val_metrics["r2_si"]),
                "val_spearman_si": float(val_metrics["spearman_si"]),
                "val_clash_mean_score": float(val_metrics["clash_mean_score"]),
                "val_clash_suppression_rate": float(val_metrics["clash_suppression_rate"]),
                "val_effective_k": float(val_metrics["effective_k"]),
                "beta_healthy": beta_healthy,
                "best_val_mae_osda": float(self.best_val_mae_osda),
                "improved": improved,
                "elapsed_sec": round(timer.elapsed, 2),
            }
            self.history_logger.log(record)
            last_val_metrics = val_metrics

            self.logger.info(
                "Stage2 Epoch %02d/%02d | train_loss=%.4f | val_MAE=%.3f (best=%.3f) | "
                "beta=%.4f (%s) | 门控抑制率=%.2f%% | K_eff=%.2f | %.1fs",
                epoch,
                end_epoch,
                train_stats["train_loss"],
                val_mae,
                self.best_val_mae_osda,
                beta_now,
                "正常" if beta_healthy else "越界警示",
                100.0 * float(val_metrics["clash_suppression_rate"]),
                float(val_metrics["effective_k"]),
                timer.elapsed,
            )

            if self.patience > 0 and self.epochs_no_improve >= self.patience:
                self.logger.info("Stage 2 验证集连续 %d 轮未提升，触发早停。", self.patience)
                break

        if last_val_metrics:
            self.logger.info("\n%s", format_dual_metrics(last_val_metrics, prefix="Stage2-Final"))

        return {
            "best_val_mae_osda": float(self.best_val_mae_osda),
            "final_beta": self._current_beta(),
            "beta_trajectory": list(self.beta_trajectory),
            "best_ckpt_path": str(self.best_ckpt_path),
            "last_ckpt_path": str(self.last_ckpt_path),
            "history_path": str(self.history_logger.path),
            "last_val_metrics": last_val_metrics,
        }
