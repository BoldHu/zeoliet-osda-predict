"""三域四通道（HH / GG / HG / GH）解耦多头图注意力层与 SwiGLU 前馈网络。

对应技术方案第 2.2 (3) 节公式：
- 显式区分四类有向交互通道：0 HH (主→主)、1 GG (客→客)、2 HG (主←客)、3 GH (客←主)；
- 每个通道具备独立的径向注意力偏置投影 b_tau(e_ij) 与边特征门控投影 g_tau(e_ij)，
  并结合主/客体相态专用的 Q/K/V 线性投影；
- 采用带多项式包络加权的数值稳定分段 Softmax、Pre-LayerNorm 残差连接与 SwiGLU FFN；
- 消融开关 use_decoupled_attention=False 时退化为全图参数共享注意力（Model A / B）。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def envelope_segment_softmax(
    logits: torch.Tensor,
    envelope: torch.Tensor,
    dst_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """计算包络调制分段 Softmax：alpha_ij = u_ij * exp(z_ij) / sum_k u_ik * exp(z_ik)。

    完全在 float32 下减最大值计算，兼容 AMP (bf16/fp16) 且对孤立节点零 NaN。
    输入:
        logits:    [E, H]
        envelope:  [E]
        dst_index: [E] 接收节点索引 i
        num_nodes: N
    返回:
        alpha:     [E, H]
    """
    orig_dtype = logits.dtype
    if logits.shape[0] == 0:
        return logits

    z = logits.float()
    u = envelope.float().unsqueeze(-1).clamp_min(0.0)  # [E, 1]
    num_heads = z.shape[1]
    dst_exp = dst_index.unsqueeze(-1).expand(-1, num_heads)

    # 分段求最大值防指数上溢
    max_per_dst = torch.full(
        (num_nodes, num_heads),
        -1e9,
        dtype=torch.float32,
        device=z.device,
    )
    max_per_dst.scatter_reduce_(0, dst_exp, z, reduce="amax", include_self=True)
    shifted = (z - max_per_dst[dst_index]).clamp(max=0.0)

    unnorm = u * torch.exp(shifted)  # [E, H]
    denom = torch.zeros((num_nodes, num_heads), dtype=torch.float32, device=z.device)
    denom.index_add_(0, dst_index, unnorm)

    alpha = unnorm / denom[dst_index].clamp_min(1e-12)
    return alpha.to(orig_dtype)


class SwiGLUFFN(nn.Module):
    """SwiGLU 前馈网络（Pre-LayerNorm 外部接入）。"""

    def __init__(
        self,
        hidden_dim: int,
        ffn_multiplier: float = 2.67,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        raw_inner = int(round(hidden_dim * ffn_multiplier))
        inner_dim = max(8, ((raw_inner + 7) // 8) * 8)
        self.w_gate_up = nn.Linear(hidden_dim, 2 * inner_dim)
        self.w_down = nn.Linear(inner_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class DecoupledGraphAttentionLayer(nn.Module):
    """三域四通道解耦周期图变换器层（支持退化为全图共享注意力供消融对照）。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 34,
        num_heads: int = 8,
        ffn_multiplier: float = 2.67,
        dropout: float = 0.05,
        attention_dropout: float = 0.05,
        use_decoupled_attention: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) 必须能被 num_heads ({num_heads}) 整除。")

        self.hidden_dim = int(hidden_dim)
        self.edge_dim = int(edge_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_decoupled_attention = bool(use_decoupled_attention)

        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)

        if self.use_decoupled_attention:
            # 主相（Host）与客体（Guest）相态专用 Q/K/V 线性投影
            self.q_host = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.k_host = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.v_host = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

            self.q_guest = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.k_guest = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.v_guest = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

            # 四类有向交互域 (0:HH, 1:GG, 2:HG, 3:GH) 独立径向偏置投影与边门控投影
            self.bias_projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.edge_dim, self.hidden_dim // 4),
                        nn.SiLU(),
                        nn.Linear(self.hidden_dim // 4, self.num_heads),
                    )
                    for _ in range(4)
                ]
            )
            self.gate_projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.edge_dim, self.hidden_dim // 2),
                        nn.SiLU(),
                        nn.Linear(self.hidden_dim // 2, self.hidden_dim),
                    )
                    for _ in range(4)
                ]
            )
        else:
            # 消融退化模式：全图共享 Q/K/V、单一径向偏置与单一门控
            self.q_shared = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.k_shared = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.v_shared = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.bias_shared = nn.Sequential(
                nn.Linear(self.edge_dim, self.hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(self.hidden_dim // 4, self.num_heads),
            )
            self.gate_shared = nn.Sequential(
                nn.Linear(self.edge_dim, self.hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(self.hidden_dim // 2, self.hidden_dim),
            )

        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attn_dropout = nn.Dropout(attention_dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(
            hidden_dim=self.hidden_dim,
            ffn_multiplier=ffn_multiplier,
            dropout=dropout,
        )

    def _project_qkv(
        self, h_norm: torch.Tensor, is_guest: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_decoupled_attention:
            return self.q_shared(h_norm), self.k_shared(h_norm), self.v_shared(h_norm)

        guest_col = is_guest.unsqueeze(-1)
        q = torch.where(guest_col, self.q_guest(h_norm), self.q_host(h_norm))
        k = torch.where(guest_col, self.k_guest(h_norm), self.k_host(h_norm))
        v = torch.where(guest_col, self.v_guest(h_norm), self.v_host(h_norm))
        return q, k, v

    def _compute_edge_bias_and_gate(
        self,
        edge_feat: torch.Tensor,
        edge_regime: torch.Tensor,
        regime_slices: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_decoupled_attention:
            bias = self.bias_shared(edge_feat)
            gate = torch.sigmoid(self.gate_shared(edge_feat))
            return bias, gate

        dtype = edge_feat.dtype
        # 快速连续切片通道：边已在骨干入口按 edge_regime 排好序，零 GPU↔CPU 同步、零随机掩码散射
        if regime_slices is not None:
            bias_parts = []
            gate_parts = []
            for tau, (s, e) in enumerate(regime_slices):
                if e > s:
                    ef_tau = edge_feat[s:e]
                    bias_parts.append(self.bias_projs[tau](ef_tau).to(dtype))
                    gate_parts.append(torch.sigmoid(self.gate_projs[tau](ef_tau)).to(dtype))
            if not bias_parts:
                device = edge_feat.device
                return (
                    torch.zeros((0, self.num_heads), dtype=dtype, device=device),
                    torch.zeros((0, self.hidden_dim), dtype=dtype, device=device),
                )
            if len(bias_parts) == 1:
                return bias_parts[0], gate_parts[0]
            return torch.cat(bias_parts, dim=0), torch.cat(gate_parts, dim=0)

        num_edges = edge_feat.shape[0]
        device = edge_feat.device
        bias = torch.zeros((num_edges, self.num_heads), dtype=dtype, device=device)
        gate = torch.zeros((num_edges, self.hidden_dim), dtype=dtype, device=device)

        for tau in range(4):
            mask = edge_regime == tau
            if torch.any(mask):
                ef_tau = edge_feat[mask]
                bias[mask] = self.bias_projs[tau](ef_tau).to(dtype)
                gate[mask] = torch.sigmoid(self.gate_projs[tau](ef_tau)).to(dtype)
        return bias, gate

    def forward(
        self,
        h: torch.Tensor,
        is_guest: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_envelope: torch.Tensor,
        edge_regime: torch.Tensor,
        regime_slices: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """执行一层 Pre-LN 解耦图注意力更新与 SwiGLU 残差前馈。

        输入:
            h:             [N, D] 节点隐状态
            is_guest:      [N] 客体布尔掩码
            edge_index:    [2, E] ([src, dst]，消息方向 src -> dst)
            edge_feat:     [E, edge_dim] 边物理径向特征
            edge_envelope: [E] 平滑截断包络 u(d_ij; r_c)
            edge_regime:   [E] 有向交互域 (0:HH, 1:GG, 2:HG, 3:GH)
        返回:
            h_next:        [N, D] 更新后的节点隐状态
            mean_alpha:    [E] 多头平均注意力权重（供最后一层客体读出与图 5 可解释性使用）
        """
        num_nodes = h.shape[0]
        h_norm = self.norm1(h)
        q, k, v = self._project_qkv(h_norm, is_guest)

        src = edge_index[0]
        dst = edge_index[1]
        num_edges = src.shape[0]

        if num_edges == 0:
            mean_alpha = torch.zeros((0,), dtype=h.dtype, device=h.device)
            h_out = h + self.resid_dropout(self.ffn(self.norm2(h)))
            return h_out, mean_alpha

        q_dst = q[dst].view(num_edges, self.num_heads, self.head_dim)
        k_src = k[src].view(num_edges, self.num_heads, self.head_dim)

        bias, gate = self._compute_edge_bias_and_gate(
            edge_feat, edge_regime, regime_slices=regime_slices
        )

        # 多头缩放点积 + 域专用径向偏置（算完 logits 立刻释放 q_dst / k_src，再展开 v_src 降低单层峰值显存）
        logits = (q_dst * k_src).sum(dim=-1) * self.scale + bias  # [E, H]
        del q_dst, k_src
        alpha = envelope_segment_softmax(logits, edge_envelope, dst, num_nodes)  # [E, H]
        mean_alpha = alpha.mean(dim=-1)  # [E]

        alpha_drop = self.attn_dropout(alpha)
        v_src = v[src].view(num_edges, self.num_heads, self.head_dim)
        gate_mh = gate.view(num_edges, self.num_heads, self.head_dim)
        # 边特征门控调制值向量：alpha_ij * (V_j ⊙ g_tau(e_ij))
        msg = (v_src * gate_mh) * alpha_drop.unsqueeze(-1)  # [E, H, d_h]
        del v_src, gate_mh
        msg_flat = msg.reshape(num_edges, self.hidden_dim)

        agg = torch.zeros((num_nodes, self.hidden_dim), dtype=msg_flat.dtype, device=h.device)
        agg.index_add_(0, dst, msg_flat)

        h = h + self.resid_dropout(self.out_proj(agg.to(h.dtype)))
        h = h + self.resid_dropout(self.ffn(self.norm2(h)))
        return h, mean_alpha
