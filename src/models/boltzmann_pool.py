"""含位阻置信门控与可学习逆温度的多构象玻尔兹曼系综池化层（BoltzmannPool）。

严格兑现技术方案第 2.3 节与 AGENT.md 第 2.2 节数学契约：
1. 可学习逆温度参数：beta = beta_min + Softplus(tilde_beta) > 0（默认 beta_min=0.01, beta_0=0.15）；
2. 非正位阻冲突置信门控：s_k = -Softplus(MLP_clash([h_bar_k || xi_k])) <= 0，
   自动压低存在短程原子穿模的异常对接构象权重；
3. 支持 5 种聚合模式切换供实验 2 与实验 3 一键对照：
   - "boltzmann_gate" : w_k = softmax_k(-beta * E_k + s_k), E_eff = sum_k w_k E_k
   - "free_energy_lse": F_eff = -(1/beta) * [logsumexp(s_k - beta*E_k) - logsumexp(s_k)]
   - "mean"           : E_eff = (1/K) * sum_k E_k
   - "min"            : E_eff = min_k E_k
   - "attention"      : DeepSets 集合注意力加权池化
4. 两大数学不变量保证：
   - K = 1 退化恒等性：对任意单构象输入，E_eff 与单构象直接输出精确相等（误差 < 1e-6）；
   - K > 1 严格置换不变性：任意打乱集合内构象顺序，输出差值 < 1e-6。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_POOL_MODES = ("boltzmann_gate", "free_energy_lse", "mean", "min", "attention")


def _inverse_softplus(y: float) -> float:
    """精确求解 softplus(x) = log(1 + exp(x)) = y 的逆函数。"""
    if y <= 0.0:
        raise ValueError(f"Softplus 目标值必须为正，当前为 {y}")
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _pack_ragged_to_padded(
    energies: torch.Tensor,
    h_guest: torch.Tensor,
    xi_clash: torch.Tensor,
    set_batch_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将扁平变长构象集合 (sum_K,) 打包为等长填充张量 ([B, K_max], mask)。"""
    device = energies.device
    num_sets = int(set_batch_idx.max().item()) + 1 if set_batch_idx.numel() > 0 else 0
    counts = torch.bincount(set_batch_idx, minlength=num_sets)
    k_max = int(counts.max().item()) if num_sets > 0 else 1

    # 向量化计算每个构象在其所属集合内的槽位编号 slot_idx ∈ [0, K_b - 1]
    # 使用稳定排序保证支持任意打乱的 set_batch_idx 输入
    order = torch.argsort(set_batch_idx, stable=True)
    sorted_set_ids = set_batch_idx[order]
    offsets = torch.cumsum(counts, dim=0) - counts
    local_slots = torch.arange(sorted_set_ids.shape[0], device=device) - offsets[sorted_set_ids]

    e_pad = torch.zeros((num_sets, k_max), dtype=energies.dtype, device=device)
    h_pad = torch.zeros((num_sets, k_max, h_guest.shape[-1]), dtype=h_guest.dtype, device=device)
    xi_pad = torch.zeros((num_sets, k_max, xi_clash.shape[-1]), dtype=xi_clash.dtype, device=device)
    mask = torch.zeros((num_sets, k_max), dtype=torch.bool, device=device)

    e_pad[sorted_set_ids, local_slots] = energies[order]
    h_pad[sorted_set_ids, local_slots] = h_guest[order]
    xi_pad[sorted_set_ids, local_slots] = xi_clash[order]
    mask[sorted_set_ids, local_slots] = True
    return e_pad, h_pad, xi_pad, mask


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """在 bool mask 上以 float64 精度计算数值稳定且反向梯度零 NaN 的 Softmax。"""
    z = logits.double()
    z_masked = z.masked_fill(~mask, float("-inf"))
    row_max = z_masked.max(dim=1, keepdim=True).values
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    shifted = torch.where(mask, z - row_max, torch.zeros_like(z))
    exp_val = torch.where(mask, torch.exp(shifted), torch.zeros_like(z))
    denom = exp_val.sum(dim=1, keepdim=True).clamp_min(1e-30)
    return exp_val / denom


def _masked_logsumexp(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """在 bool mask 上以 float64 精度计算数值稳定且反向梯度零 NaN 的 LogSumExp。"""
    z = logits.double()
    z_masked = z.masked_fill(~mask, float("-inf"))
    row_max = z_masked.max(dim=1, keepdim=True).values
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    shifted = torch.where(mask, z - row_max, torch.zeros_like(z))
    sum_exp = torch.where(mask, torch.exp(shifted), torch.zeros_like(z)).sum(dim=1).clamp_min(1e-30)
    return row_max.squeeze(1) + torch.log(sum_exp)


class BoltzmannPool(nn.Module):
    """含位阻置信门控与可学习逆温度的置换不变多构象系综聚合器。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        xi_dim: int = 2,
        pool_mode: str = "boltzmann_gate",
        beta_init: float = 0.15,
        beta_min: float = 0.01,
        use_clash_gate: bool = True,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if pool_mode not in VALID_POOL_MODES:
            raise ValueError(f"pool_mode 必须属于 {VALID_POOL_MODES}，当前为 '{pool_mode}'")
        if beta_init <= beta_min:
            raise ValueError(f"beta_init ({beta_init}) 必须严格大于 beta_min ({beta_min})")

        self.hidden_dim = int(hidden_dim)
        self.xi_dim = int(xi_dim)
        self.pool_mode = str(pool_mode)
        self.beta_min = float(beta_min)
        self.use_clash_gate = bool(use_clash_gate)

        # 可学习逆温度原始参数 tilde_beta，使得初值精确满足 beta = beta_min + softplus(tilde_beta) = beta_init
        init_tilde = _inverse_softplus(float(beta_init) - self.beta_min)
        self.tilde_beta = nn.Parameter(torch.tensor(init_tilde, dtype=torch.float32))

        # 位阻冲突置信门控 MLP_clash([h_bar_k || xi_k]) -> s_k <= 0
        self.clash_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim + self.xi_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim // 2, 1),
        )
        # 偏置初始化略偏负使正常构象初始 s_k 接近 0，避免训练初期过度抑制有效构象
        nn.init.constant_(self.clash_mlp[-1].bias, -2.0)

        # 物理短程排斥先验门控（对 d_min < d_clash 施加平滑非正惩罚，刚度系数可端到端学习）
        # s_phys(d_min) = -Softplus(raw_clash_stiffness) * Softplus((d_clash - d_min) / clash_tau) <= 0
        self.clash_d_thresh = 1.85
        self.clash_tau = 0.12
        self.raw_clash_stiffness = nn.Parameter(
            torch.tensor(_inverse_softplus(3.0), dtype=torch.float32)
        )

        # DeepSets 集合注意力模式专用打分头（供实验 3 对照）
        self.attn_score_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim + self.xi_dim, self.hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

    @property
    def beta(self) -> torch.Tensor:
        """返回严格为正的当前可学习逆温度标量 beta = beta_min + Softplus(tilde_beta)。"""
        return self.beta_min + F.softplus(self.tilde_beta)

    def forward(
        self,
        pose_energies: torch.Tensor,
        pose_repr: torch.Tensor,
        xi_clash: torch.Tensor,
        set_batch_idx: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """对同一 (zeolite, osda) 配对的 K 个候选构象执行系综聚合。

        支持两种输入形状：
          1) 扁平变长批次：pose_energies [sum_K], pose_repr [sum_K, D], xi_clash [sum_K, 2],
             配合 set_batch_idx [sum_K]；
          2) 填充张量批次：pose_energies [B, K], pose_repr [B, K, D], xi_clash [B, K, 2],
             配合可选 bool mask [B, K]（缺省视全部槽位有效）。
        """
        if set_batch_idx is not None:
            e_pad, h_pad, xi_pad, valid_mask = _pack_ragged_to_padded(
                pose_energies, pose_repr, xi_clash, set_batch_idx
            )
        else:
            if pose_energies.ndim == 1:
                # 单个集合或 K=1 退化兼容：[B] -> [B, 1]
                e_pad = pose_energies.unsqueeze(1)
                h_pad = pose_repr.unsqueeze(1)
                xi_pad = xi_clash.unsqueeze(1)
            else:
                e_pad = pose_energies
                h_pad = pose_repr
                xi_pad = xi_clash
            valid_mask = (
                mask.bool()
                if mask is not None
                else torch.ones_like(e_pad, dtype=torch.bool)
            )

        orig_dtype = e_pad.dtype
        # 在极小张量 [B, K] 上以 float64 执行配分函数规约，消除 float32 加法非结合性与大能级 ULP 误差
        e_clean = e_pad.double().masked_fill(~valid_mask, 0.0)
        beta_val = self.beta.double()

        # 计算位阻置信门控对数偏置 s_k = -Softplus(MLP_clash([h_k || xi_k])) - k_phys * Softplus((d_c - d_min)/tau) <= 0
        if self.use_clash_gate and self.pool_mode in ("boltzmann_gate", "free_energy_lse"):
            gate_in = torch.cat([h_pad, xi_pad], dim=-1)
            raw_penalty = self.clash_mlp(gate_in).squeeze(-1).double()
            d_min_hg = xi_pad[..., 0].double()
            stiffness = F.softplus(self.raw_clash_stiffness).double()
            phys_pen = stiffness * F.softplus((self.clash_d_thresh - d_min_hg) / self.clash_tau)
            clash_score = (-(F.softplus(raw_penalty) + phys_pen)).masked_fill(~valid_mask, 0.0)
        else:
            clash_score = torch.zeros_like(e_clean)

        if self.pool_mode == "boltzmann_gate":
            logits = -beta_val * e_clean + clash_score
            weights = _masked_softmax(logits, valid_mask)
            e_eff = (weights * e_clean).sum(dim=1)

        elif self.pool_mode == "free_energy_lse":
            # F_eff = -(1 / beta) * [logsumexp(s_k - beta * E_k) - logsumexp(s_k)]
            # 当 K=1 时严格退化为 -(1/beta)*((s_1 - beta*E_1) - s_1) = E_1
            logits = -beta_val * e_clean + clash_score
            weights = _masked_softmax(logits, valid_mask)
            lse_num = _masked_logsumexp(logits, valid_mask)
            lse_den = _masked_logsumexp(clash_score, valid_mask)
            e_eff = -(lse_num - lse_den) / beta_val

        elif self.pool_mode == "mean":
            counts = valid_mask.double().sum(dim=1, keepdim=True).clamp_min(1.0)
            weights = valid_mask.double() / counts
            e_eff = (weights * e_clean).sum(dim=1)

        elif self.pool_mode == "min":
            min_idx = e_clean.detach().masked_fill(~valid_mask, float("inf")).argmin(dim=1)
            e_eff = e_clean.gather(1, min_idx.unsqueeze(1)).squeeze(1)
            weights = torch.zeros_like(e_clean)
            weights.scatter_(1, min_idx.unsqueeze(1), 1.0)

        elif self.pool_mode == "attention":
            attn_in = torch.cat([h_pad, xi_pad], dim=-1)
            attn_logits = self.attn_score_mlp(attn_in).squeeze(-1).double()
            weights = _masked_softmax(attn_logits, valid_mask)
            e_eff = (weights * e_clean).sum(dim=1)

        else:
            raise ValueError(f"未知池化模式: {self.pool_mode}")

        return {
            "e_eff": e_eff.to(orig_dtype),
            "weights": weights.to(orig_dtype),
            "clash_scores": clash_score.to(orig_dtype),
            "beta": beta_val.float(),
            "mask": valid_mask,
        }
