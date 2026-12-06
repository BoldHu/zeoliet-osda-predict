"""双单位 Huber 损失与同批次成对排序一致性损失（Pairwise Margin / Soft-Rank Loss）。

对应技术方案第 2.3 节公式 (131)-(133)：
    L = L_Huber(E_hat_OSDA, E*_OSDA)
      + lambda_Si   * L_Huber(E_hat_Si, E*_Si)
      + lambda_rank * L_Rank(E_hat_OSDA, E*_OSDA)
默认超参：delta_Huber = 5.0 kJ·mol⁻¹ (OSDA)，lambda_Si = 1.0，lambda_rank = 0.1。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_ranking_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    margin: float = 1.0,
    min_target_diff: float = 0.5,
    mode: str = "margin_huber",
    soft_temp: float = 2.0,
) -> torch.Tensor:
    """计算同批次样本间的成对排序一致性损失，增强虚拟筛选 Top-K 排序区分度。

    物理含义：
        对批次内任意一对满足 |y_i - y_j| > min_target_diff 的样本 (i, j)，
        令 s_ij = sign(y_i - y_j)。预测差值 s_ij * (y_hat_i - y_hat_j) 应保持正值且
        不小于自适应间隔 m_ij = min(|y_i - y_j|, margin)。
        - mode="margin_huber": 对违背量 v_ij = ReLU(m_ij - s_ij*(y_hat_i - y_hat_j))
          施加 C1 平滑 Huber 惩罚；完美预测时损失严格为 0，不引入常数下界；
        - mode="soft_rank": 平滑对数逻辑斯蒂排序损失（RankNet 变体）。
    """
    yp = y_pred.float().view(-1)
    yt = y_true.float().view(-1)
    bsz = yp.shape[0]
    if bsz < 2:
        return yp.sum() * 0.0

    # 仅取上三角严格不等对 (i < j)，避免重复计算
    diff_true = yt.unsqueeze(1) - yt.unsqueeze(0)  # [B, B]
    diff_pred = yp.unsqueeze(1) - yp.unsqueeze(0)  # [B, B]
    abs_diff = diff_true.abs()

    tri_mask = torch.triu(torch.ones((bsz, bsz), dtype=torch.bool, device=yp.device), diagonal=1)
    valid_mask = tri_mask & (abs_diff > float(min_target_diff))

    if not torch.any(valid_mask):
        return yp.sum() * 0.0

    dt = diff_true[valid_mask]
    dp = diff_pred[valid_mask]
    sign_t = torch.sign(dt)
    signed_pred_gap = sign_t * dp

    if mode == "margin_huber":
        adaptive_margin = torch.clamp(dt.abs(), max=float(margin))
        violation = F.relu(adaptive_margin - signed_pred_gap)
        return F.huber_loss(violation, torch.zeros_like(violation), delta=max(float(margin), 1e-3))

    if mode == "soft_rank":
        # 减去完美匹配时的软下界偏移以保证损失非负且有良好梯度
        temp = max(float(soft_temp), 1e-3)
        return F.softplus(-signed_pred_gap / temp).mean()

    raise ValueError(f"不支持的排序损失模式 '{mode}'，可选: 'margin_huber', 'soft_rank'")


class DualUnitRankingLoss(nn.Module):
    """双单位（OSDA + Si）Huber 回归损失叠加上同批次成对排序一致性损失。"""

    def __init__(
        self,
        huber_delta: float = 5.0,
        huber_delta_si: float = 0.5,
        lambda_si: float = 1.0,
        lambda_rank: float = 0.1,
        rank_margin: float = 1.0,
        min_target_diff: float = 0.5,
        rank_mode: str = "margin_huber",
    ) -> None:
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.huber_delta_si = float(huber_delta_si)
        self.lambda_si = float(lambda_si)
        self.lambda_rank = float(lambda_rank)
        self.rank_margin = float(rank_margin)
        self.min_target_diff = float(min_target_diff)
        self.rank_mode = str(rank_mode)

    @classmethod
    def from_config(cls, cfg: Dict[str, object]) -> "DualUnitRankingLoss":
        loss_cfg = cfg.get("loss", cfg) if isinstance(cfg, dict) else {}
        if not isinstance(loss_cfg, dict):
            loss_cfg = {}
        delta_osda = float(loss_cfg.get("huber_delta", 5.0))
        return cls(
            huber_delta=delta_osda,
            huber_delta_si=float(loss_cfg.get("huber_delta_si", delta_osda / 10.0)),
            lambda_si=float(loss_cfg.get("lambda_si", 1.0)),
            lambda_rank=float(loss_cfg.get("lambda_rank", 0.1)),
            rank_margin=float(loss_cfg.get("rank_margin", 1.0)),
            min_target_diff=float(loss_cfg.get("min_target_diff", 0.5)),
            rank_mode=str(loss_cfg.get("rank_mode", "margin_huber")),
        )

    def forward(
        self,
        pred_osda: torch.Tensor,
        target_osda: torch.Tensor,
        pred_si: torch.Tensor,
        target_si: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """计算总损失及各分项损失（所有分项在 float32 下计算保障 AMP 数值稳定）。"""
        p_osda = pred_osda.float().view(-1)
        t_osda = target_osda.float().view(-1)
        p_si = pred_si.float().view(-1)
        t_si = target_si.float().view(-1)

        loss_osda = F.huber_loss(p_osda, t_osda, delta=self.huber_delta)
        loss_si = (
            F.huber_loss(p_si, t_si, delta=self.huber_delta_si)
            if self.lambda_si > 0.0
            else p_osda.sum() * 0.0
        )
        loss_rank = (
            pairwise_ranking_loss(
                p_osda,
                t_osda,
                margin=self.rank_margin,
                min_target_diff=self.min_target_diff,
                mode=self.rank_mode,
            )
            if self.lambda_rank > 0.0
            else p_osda.sum() * 0.0
        )

        total_loss = loss_osda + self.lambda_si * loss_si + self.lambda_rank * loss_rank
        return {
            "loss": total_loss,
            "loss_osda": loss_osda,
            "loss_si": loss_si,
            "loss_rank": loss_rank,
        }
