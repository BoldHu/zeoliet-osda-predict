"""物理径向基模块：5 阶多项式平滑截断包络、正交球贝塞尔基与有界色散-排斥先验核。

对应技术方案第 2.2 (2) 节公式：
- 5 阶平滑多项式截断包络 u(d; r_c)，在 d -> r_c 处函数值及一、二阶导数连续归零；
- 正交球贝塞尔径向基 phi_m^Bessel(d) (默认 M_rbf = 32)，借助 torch.sinc 消除 d -> 0 奇异性；
- 主客体跨界通道有界伦敦色散-泡利排斥先验项：
    phi^vdW(d) = [tanh((d_0 / (d + eps))^6), tanh((d_0 / (d + eps))^12)]
- 消融开关 use_bessel_vdw=False 时退化为标量距离倒数 1/d 编码（对应消融模型 Model A）。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


def polynomial_cutoff_envelope(
    dist: torch.Tensor,
    cutoff: torch.Tensor,
    p: int = 5,
) -> torch.Tensor:
    """计算 p 阶多项式平滑截断包络 u(d; r_c)，在 d >= r_c 处严格为 0。"""
    x = (dist / cutoff.clamp_min(1e-6)).clamp(min=0.0, max=1.0)
    xp = x.pow(p)
    xp1 = xp * x
    xp2 = xp1 * x
    u = (
        1.0
        - 0.5 * (p + 1) * (p + 2) * xp
        + p * (p + 2) * xp1
        - 0.5 * p * (p + 1) * xp2
    )
    return torch.where(dist < cutoff, u.clamp(min=0.0, max=1.0), torch.zeros_like(u))


class PhysicsRadialBasis(nn.Module):
    """多项式包络球贝塞尔径向基 + 主客体跨界 vdW 色散-排斥物理先验核。"""

    def __init__(
        self,
        num_rbf: int = 32,
        envelope_p: int = 5,
        rc_hh: float = 5.0,
        rc_gg: float = 5.0,
        rc_hg: float = 8.0,
        rc_gh: float = 8.0,
        vdw_d0: float = 3.4,
        vdw_eps: float = 0.5,
        use_bessel_vdw: bool = True,
    ) -> None:
        super().__init__()
        self.num_rbf = int(num_rbf)
        self.envelope_p = int(envelope_p)
        self.vdw_d0 = float(vdw_d0)
        self.vdw_eps = float(vdw_eps)
        self.use_bessel_vdw = bool(use_bessel_vdw)

        # 按四类有向交互域 [0: HH, 1: GG, 2: HG, 3: GH] 注册截断半径缓冲
        self.register_buffer(
            "regime_cutoffs",
            torch.tensor([rc_hh, rc_gg, rc_hg, rc_gh], dtype=torch.float32),
        )
        # 频率序号 m = 1, 2, ..., M_rbf
        self.register_buffer(
            "freq_idx",
            torch.arange(1, self.num_rbf + 1, dtype=torch.float32),
        )

    @property
    def out_dim(self) -> int:
        return (self.num_rbf + 2) if self.use_bessel_vdw else 1

    def forward(
        self,
        edge_dist: torch.Tensor,
        edge_regime: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算边物理几何特征 e_ij 与截断包络标量 u_ij。

        输入:
            edge_dist:   [E] 精确最小镜像边长 (Å)
            edge_regime: [E] 有向交互域编号 (0:HH, 1:GG, 2:HG, 3:GH)，缺省时统一按 HG 截断处理
        返回:
            edge_feat: [E, M_rbf + 2]（或消融 Model A 时的 [E, 1]）
            envelope:  [E] 边截断包络权重 u(d_ij; r_c^{tau(i,j)})
        """
        orig_dtype = edge_dist.dtype
        # 径向基与 12 次幂在 float32 下计算以彻底杜绝 bf16/fp16 溢出
        d = edge_dist.float().clamp_min(1e-6)

        if edge_regime is not None:
            rc = self.regime_cutoffs[edge_regime.long()]
            is_cross = (edge_regime >= 2).float()
        else:
            rc = self.regime_cutoffs[2].expand_as(d)
            is_cross = torch.ones_like(d)

        if not self.use_bessel_vdw:
            # 消融变体 Model A：粗糙标量 1/d 编码 + 硬截断
            inv_d = (1.0 / (d + 0.1)).unsqueeze(-1)
            hard_env = (d < rc).float()
            return inv_d.to(orig_dtype), hard_env.to(orig_dtype)

        u = polynomial_cutoff_envelope(d, rc, p=self.envelope_p)  # [E]

        # 正交球贝塞尔径向基：sin(m * pi * d / rc) / d == (m * pi / rc) * sinc(m * d / rc)
        m = self.freq_idx.unsqueeze(0)  # [1, M]
        rc_col = rc.unsqueeze(-1)       # [E, 1]
        d_col = d.unsqueeze(-1)         # [E, 1]
        norm_factor = torch.sqrt(2.0 / rc_col)
        bessel = (
            u.unsqueeze(-1)
            * norm_factor
            * (m * math.pi / rc_col)
            * torch.sinc(m * d_col / rc_col)
        )  # [E, M_rbf]

        # 软截断保护的伦敦色散 (r^-6) 与泡利排斥 (r^-12) 物理先验核
        # 对 6 次幂结果截断上限 20.0 后再平方，tanh(20) == 1.0 (精度 1e-17) 且梯度零 NaN
        ratio = self.vdw_d0 / (d + self.vdw_eps)
        r6 = ratio.clamp(max=4.0).pow(6)
        r12 = r6.clamp(max=20.0).pow(2)
        vdw_disp = torch.tanh(r6) * is_cross
        vdw_rep = torch.tanh(r12) * is_cross
        vdw_feat = torch.stack([vdw_disp, vdw_rep], dim=-1)  # [E, 2]

        edge_feat = torch.cat([bessel, vdw_feat], dim=-1)    # [E, M_rbf + 2]
        return edge_feat.to(orig_dtype), u.to(orig_dtype)
