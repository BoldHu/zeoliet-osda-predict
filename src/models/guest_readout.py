"""客体原子级跨界能量分解读出层（Interfacial Guest-Centric Readout）。

对应技术方案第 2.2 (4) 节公式：
1. 从最后一层抽取 GH（客 ← 主，edge_regime == 3）跨界通道注意力，构造每个客体原子 g
   所受分子筛孔壁限域上下文向量 c_g；
2. 仅在客体原子子图 V_G 上回归单原子结合能贡献 eps_g = MLP_energy([h_g^(L) || c_g])，
   彻底消除占晶胞原子 80%~92% 的纯硅骨架自能背景干扰；
3. 按单胞客体数 n_OSDA 与硅原子数 N_Si 精确满足热力学广延性归一化：
     E^(OSDA) = (1 / n_OSDA) * sum_{g in V_G} eps_g
     E^(Si)   = (1 / N_Si)   * sum_{g in V_G} eps_g = (n_OSDA / N_Si) * E^(OSDA)
4. 保留 return_atom_contributions=True 接口直接导出原子贡献谱与桥氧注意力分布（供图 5 可解释性）；
5. 消融开关 use_guest_readout=False 时切换为全晶胞所有原子全局平均池化（Model A / B / C）。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..data.mic_graph_builder import REGIME_GH


def _segment_sum(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    out_shape = (num_segments,) + src.shape[1:]
    out = torch.zeros(out_shape, dtype=src.dtype, device=src.device)
    if src.shape[0] > 0:
        out.index_add_(0, index, src)
    return out


def _segment_mean(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    total = _segment_sum(src, index, num_segments)
    counts = torch.zeros((num_segments,), dtype=src.dtype, device=src.device)
    if index.numel() > 0:
        counts.index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    view_shape = (num_segments,) + (1,) * (src.ndim - 1)
    return total / counts.clamp_min(1.0).view(view_shape)


class InterfacialGuestReadout(nn.Module):
    """客体跨界原子能量广延性读出层（支持消融切换为全晶胞平均池化）。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 34,
        dropout: float = 0.05,
        use_guest_readout: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.edge_dim = int(edge_dim)
        self.use_guest_readout = bool(use_guest_readout)

        self.final_norm = nn.LayerNorm(self.hidden_dim)

        if self.use_guest_readout:
            # Eq. (85): W_ctx([h_u^(L) || e_gu])（保留真实跨界色散-排斥幅值，不施加归一化抹平）
            self.ctx_proj = nn.Sequential(
                nn.Linear(self.hidden_dim + self.edge_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            # Eq. (89): 双层 SiLU 感知机回归客体原子级结合能贡献 eps_g
            self.energy_mlp = nn.Sequential(
                nn.Linear(2 * self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(self.hidden_dim // 2, 1),
            )
        else:
            # 消融对照（Model A / B / C）：全晶胞平均池化读出
            self.global_mlp = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(self.hidden_dim // 2, 1),
            )

    def forward(
        self,
        h: torch.Tensor,
        is_guest: torch.Tensor,
        batch: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_regime: torch.Tensor,
        last_attn_weights: torch.Tensor,
        n_osda: torch.Tensor,
        n_si: torch.Tensor,
        return_atom_contributions: bool = False,
        gh_slice: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """计算单构象双单位结合能预测与客体池化表征。"""
        h_norm = self.final_norm(h)
        num_nodes = h_norm.shape[0]
        num_graphs = int(n_osda.shape[0])

        # 始终计算客体平均表征 h_guest_pool [B, D]（供玻尔兹曼位阻门控使用）
        guest_idx = torch.nonzero(is_guest, as_tuple=False).squeeze(-1)
        if guest_idx.numel() > 0:
            h_guest_pool = _segment_mean(h_norm[guest_idx], batch[guest_idx], num_graphs)
        else:
            h_guest_pool = _segment_mean(h_norm, batch, num_graphs)

        h_cell_pool = _segment_mean(h_norm, batch, num_graphs)

        n_osda_safe = n_osda.to(h_norm.dtype).clamp_min(1.0)
        n_si_safe = n_si.to(h_norm.dtype).clamp_min(1.0)

        atom_contrib_info: Optional[Dict[str, torch.Tensor]] = None

        if self.use_guest_readout:
            # 抽取 GH（客 ← 主，src=Host u, dst=Guest g）跨界边构建孔壁限域上下文 c_g
            if gh_slice is not None:
                s_gh, e_gh = gh_slice
                gh_edges = edge_index[:, s_gh:e_gh]
                gh_ef = edge_feat[s_gh:e_gh]
                gh_raw_alpha = last_attn_weights[s_gh:e_gh].float().clamp_min(0.0)
            else:
                gh_mask = edge_regime == REGIME_GH
                gh_edges = edge_index[:, gh_mask]
                gh_ef = edge_feat[gh_mask]
                gh_raw_alpha = last_attn_weights[gh_mask].float().clamp_min(0.0)

            c_g = torch.zeros((num_nodes, self.hidden_dim), dtype=h_norm.dtype, device=h_norm.device)
            gh_norm_alpha = torch.zeros_like(gh_raw_alpha)
            host_importance = torch.zeros((num_nodes,), dtype=torch.float32, device=h_norm.device)

            if gh_edges.shape[1] > 0:
                u_host = gh_edges[0]
                g_dst = gh_edges[1]
                # 按接收客体原子 g 对 GH 跨界注意力归一化，同时保留 W_ctx([h_u || e_gu]) 物理幅值
                alpha_sum = torch.zeros((num_nodes,), dtype=torch.float32, device=h_norm.device)
                alpha_sum.index_add_(0, g_dst, gh_raw_alpha)
                gh_norm_alpha = gh_raw_alpha / alpha_sum[g_dst].clamp_min(1e-12)

                ctx_in = torch.cat([h_norm[u_host], gh_ef.to(h_norm.dtype)], dim=-1)
                ctx_msg = self.ctx_proj(ctx_in).to(c_g.dtype) * gh_norm_alpha.to(c_g.dtype).unsqueeze(-1)
                c_g.index_add_(0, g_dst, ctx_msg)

                # 汇总每个骨架原子（尤其 8MR/10MR 桥氧）获得的跨界注意力总权重，供图 5(c)
                host_importance.index_add_(0, u_host, gh_norm_alpha)

            # 仅对客体原子计算局域能量贡献 eps_g，骨架原子严格置零
            # 能量广延求和统一在 float32 下执行，兼容 AMP (bf16/fp16) 下 LayerNorm(fp32) 与 Linear(bf16) 混排
            atom_energy = torch.zeros((num_nodes,), dtype=torch.float32, device=h_norm.device)
            if guest_idx.numel() > 0:
                guest_in = torch.cat([h_norm[guest_idx], c_g[guest_idx]], dim=-1)
                eps_guest = self.energy_mlp(guest_in).squeeze(-1).float()
                atom_energy[guest_idx] = eps_guest

            # 广延性求和与精确双单位归一化
            e_total = _segment_sum(atom_energy, batch, num_graphs)
            y_osda = e_total / n_osda_safe.float()
            y_si = e_total / n_si_safe.float()
            graph_repr = h_guest_pool

            if return_atom_contributions:
                atom_contrib_info = {
                    "atom_energies": atom_energy,
                    "guest_mask": is_guest,
                    "gh_edge_index": gh_edges,
                    "gh_attention_weights": gh_norm_alpha,
                    "host_attention_importance": host_importance,
                }
        else:
            # 消融模式（Model A / B / C）：全晶胞平均池化直接预测 OSDA 结合能
            y_osda = self.global_mlp(h_cell_pool).squeeze(-1)
            y_si = (n_osda_safe / n_si_safe) * y_osda
            graph_repr = h_cell_pool

            if return_atom_contributions:
                atom_contrib_info = {
                    "atom_energies": torch.zeros((num_nodes,), dtype=h_norm.dtype, device=h_norm.device),
                    "guest_mask": is_guest,
                    "gh_edge_index": edge_index[:, edge_regime == REGIME_GH],
                    "gh_attention_weights": torch.zeros((int((edge_regime == REGIME_GH).sum().item()),), device=h_norm.device),
                    "host_attention_importance": torch.zeros((num_nodes,), device=h_norm.device),
                }

        out: Dict[str, Any] = {
            "y_osda": y_osda,
            "y_si": y_si,
            "h_guest_pool": h_guest_pool,
            "h_cell_pool": h_cell_pool,
            "graph_repr": graph_repr,
        }
        if atom_contrib_info is not None:
            out["atom_contributions"] = atom_contrib_info
        return out
