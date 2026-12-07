"""6 组晶体图神经网络 / 周期图变换器对比基线统一封装。

以完全一致的输入（GraphData / PyG Batch）与双单位输出签名 {"y_osda", "y_si"}
轻量、忠实地实现以下 6 个代表性对比基线（零脆弱冷门第三方依赖）：
1. CGCNN       (Xie & Grossman, Phys. Rev. Lett. 2018)
2. SchNet      (Schütt et al., NeurIPS 2017)
3. DimeNet++   (Gasteiger et al., ICLRW 2020)
4. ALIGNN      (Choudhary & DeCost, npj Comput. Mater. 2021)
5. Matformer   (Yan et al., NeurIPS 2022)
6. Periodic-GT (通用 1/d + 全晶胞平均池化周期图变换器基线)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..decoupled_attention import envelope_segment_softmax
from ..guest_readout import _segment_mean, _segment_sum
from ..physics_basis import polynomial_cutoff_envelope


# ==============================================================================
# 公共基础组件：高斯径向基、ShiftedSoftplus、角度线图构建器
# ==============================================================================

class GaussianRBF(nn.Module):
    """标准等间距高斯径向基展开。"""

    def __init__(self, num_gaussians: int = 50, cutoff: float = 8.0, start: float = 0.0) -> None:
        super().__init__()
        centers = torch.linspace(start, cutoff, int(num_gaussians))
        step = float((cutoff - start) / max(num_gaussians - 1, 1))
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / max(step * step, 1e-6)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers.unsqueeze(0)
        return torch.exp(-self.gamma * diff * diff)


class ShiftedSoftplus(nn.Module):
    """SchNet 标准平滑激活函数：softplus(x) - ln(2)。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(x) - math.log(2.0)


def _get_batch_index(batch: Any) -> Tuple[torch.Tensor, int]:
    num_nodes = int(batch.z.shape[0])
    if hasattr(batch, "batch") and batch.batch is not None:
        b_idx = batch.batch.long()
    else:
        b_idx = torch.zeros((num_nodes,), dtype=torch.long, device=batch.z.device)
    num_graphs = int(batch.n_osda.view(-1).shape[0])
    return b_idx, num_graphs


def _dual_unit_output(
    y_osda: torch.Tensor, batch: Any
) -> Dict[str, torch.Tensor]:
    n_osda = batch.n_osda.view(-1).to(y_osda.dtype).clamp_min(1.0)
    n_si = batch.n_si.view(-1).to(y_osda.dtype).clamp_min(1.0)
    y_si = (n_osda / n_si) * y_osda
    return {"y_osda": y_osda, "y_si": y_si}


def _filter_edges_by_cutoff(
    edge_index: torch.Tensor,
    edge_dist: torch.Tensor,
    edge_vec: torch.Tensor,
    num_nodes: int,
    cutoff: float,
    max_num_neighbors: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按基线模型自身截断半径与每节点最大邻居数筛选子边集（避免 O(N*deg^2) 三体显存爆炸）。"""
    mask = edge_dist < cutoff
    ei = edge_index[:, mask]
    ed = edge_dist[mask]
    ev = edge_vec[mask]

    if max_num_neighbors is None or ei.shape[1] == 0:
        return ei, ed, ev

    # 按接收节点分组后，仅保留每节点最近的 max_num_neighbors 条边
    dst = ei[1]
    # 使用 double 组合键一次全局排序实现完全向量化精确 top-k 过滤
    sort_key = dst.double() * (cutoff + 1.0) + ed.double()
    order = torch.argsort(sort_key)
    ei_s = ei[:, order]
    ed_s = ed[order]
    ev_s = ev[order]
    dst_s = ei_s[1]

    counts = torch.bincount(dst_s, minlength=num_nodes)
    offsets = torch.cumsum(counts, dim=0) - counts
    local_rank = torch.arange(dst_s.shape[0], device=dst_s.device) - offsets[dst_s]
    keep = local_rank < int(max_num_neighbors)
    return ei_s[:, keep], ed_s[keep], ev_s[keep]


def _build_triplet_indices(
    edge_index: torch.Tensor,
    edge_vec: torch.Tensor,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 PyTorch GPU 向量化构建有向二跳三体线图索引 (e_kj -> e_ji) 与键角余弦 cos(theta_kji)。

    输入 edge_index = [src, dst]，edge_vec[e] 指向 src（即 r_src - r_dst）。
    对中心原子 j：
      - 入边 e1 = (k -> j)：向量 v_jk = edge_vec[e1]  (指向 k)
      - 出边 e2 = (j -> i)：向量 v_ji = -edge_vec[e2] (指向 i)
      排除回溯边 k == i，返回 (idx_e1, idx_e2, cos_angle)。
    """
    device = edge_index.device
    num_edges = int(edge_index.shape[1])
    if num_edges == 0:
        empty = torch.zeros((0,), dtype=torch.long, device=device)
        return empty, empty, torch.zeros((0,), dtype=edge_vec.dtype, device=device)

    src = edge_index[0]
    dst = edge_index[1]

    # 按接收原子 dst 分桶建立入边 CSR 索引（全张量运算，零 CPU 同步与零 Python 循环）
    in_order = torch.argsort(dst)
    in_deg = torch.bincount(dst, minlength=num_nodes)
    in_ptr = torch.cumsum(in_deg, dim=0) - in_deg

    # 每条出边 e2 = (j -> i) 对应的入边数即为 in_deg[j] = in_deg[src[e2]]
    counts = in_deg[src]
    total_cand = int(counts.sum().item())
    if total_cand == 0:
        empty = torch.zeros((0,), dtype=torch.long, device=device)
        return empty, empty, torch.zeros((0,), dtype=edge_vec.dtype, device=device)

    e2_ids = torch.arange(num_edges, device=device, dtype=torch.long)
    cand_e2 = torch.repeat_interleave(e2_ids, counts)

    e2_offsets = torch.cumsum(counts, dim=0) - counts
    local_pos = torch.arange(total_cand, device=device, dtype=torch.long) - torch.repeat_interleave(
        e2_offsets, counts
    )
    cand_in_slot = torch.repeat_interleave(in_ptr[src], counts) + local_pos
    cand_e1 = in_order[cand_in_slot]

    # 排除回溯边 (k == i, 即 src[e1] == dst[e2])
    keep = src[cand_e1] != dst[cand_e2]
    idx_e1 = cand_e1[keep]
    idx_e2 = cand_e2[keep]

    if idx_e1.numel() == 0:
        empty = torch.zeros((0,), dtype=torch.long, device=device)
        return empty, empty, torch.zeros((0,), dtype=edge_vec.dtype, device=device)

    v_jk = edge_vec[idx_e1].float()
    v_ji = -edge_vec[idx_e2].float()
    dot = (v_jk * v_ji).sum(dim=-1)
    norms = (v_jk.norm(dim=-1) * v_ji.norm(dim=-1)).clamp_min(1e-6)
    cos_theta = (dot / norms).clamp(-1.0 + 1e-6, 1.0 - 1e-6).to(edge_vec.dtype)
    return idx_e1, idx_e2, cos_theta


# ==============================================================================
# 基线 1：CGCNN (Phys. Rev. Lett. 2018)
# ==============================================================================

class _CGCNNConv(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.fc_full = nn.Linear(2 * hidden_dim + edge_dim, 2 * hidden_dim)
        self.bn1 = nn.BatchNorm1d(2 * hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        if src.numel() == 0:
            return h
        z_ij = torch.cat([h[dst], h[src], edge_attr], dim=-1)
        gated = self.bn1(self.fc_full(z_ij))
        nbr_filter, nbr_core = gated.chunk(2, dim=-1)
        msg = torch.sigmoid(nbr_filter) * F.softplus(nbr_core)
        agg = _segment_sum(msg, dst, h.shape[0])
        return F.softplus(h + self.dropout(self.bn2(agg)))


class CGCNNBaseline(nn.Module):
    """CGCNN 晶体图卷积基线。"""

    def __init__(
        self,
        hidden_dim: int = 128,
        edge_rbf_dim: int = 41,
        num_layers: int = 4,
        cutoff: float = 8.0,
        dropout: float = 0.05,
        **_: Any,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.emb = nn.Embedding(100, hidden_dim)
        self.rbf = GaussianRBF(num_gaussians=edge_rbf_dim, cutoff=cutoff)
        self.convs = nn.ModuleList(
            [_CGCNNConv(hidden_dim, edge_rbf_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        b_idx, num_graphs = _get_batch_index(batch)
        h = self.emb(batch.z.long().clamp(0, 99))
        ei, ed, _ = _filter_edges_by_cutoff(
            batch.edge_index, batch.edge_dist, batch.edge_vec, h.shape[0], self.cutoff
        )
        e_attr = self.rbf(ed).to(h.dtype)
        for conv in self.convs:
            h = conv(h, ei, e_attr)
        pooled = _segment_mean(h, b_idx, num_graphs)
        y_osda = self.head(pooled).squeeze(-1)
        return _dual_unit_output(y_osda, batch)


# ==============================================================================
# 基线 2：SchNet (NeurIPS 2017)
# ==============================================================================

class _SchNetInteraction(nn.Module):
    def __init__(self, hidden_dim: int, num_filters: int, num_gaussians: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_gaussians, num_filters),
            ShiftedSoftplus(),
            nn.Linear(num_filters, num_filters),
        )
        self.lin1 = nn.Linear(hidden_dim, num_filters, bias=False)
        self.lin2 = nn.Linear(num_filters, hidden_dim)
        self.act = ShiftedSoftplus()
        self.lin3 = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_rbf: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        if src.numel() == 0:
            return h
        w = self.mlp(edge_rbf) * edge_weight.unsqueeze(-1)
        x = self.lin1(h)
        msg = x[src] * w
        agg = _segment_sum(msg, dst, h.shape[0])
        return h + self.lin3(self.act(self.lin2(agg)))


class SchNetBaseline(nn.Module):
    """SchNet 连续径向滤波晶体图网络基线。"""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_filters: int = 128,
        num_interactions: int = 4,
        num_gaussians: int = 50,
        cutoff: float = 8.0,
        **_: Any,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.emb = nn.Embedding(100, hidden_dim)
        self.rbf = GaussianRBF(num_gaussians=num_gaussians, cutoff=cutoff)
        self.interactions = nn.ModuleList(
            [
                _SchNetInteraction(hidden_dim, num_filters, num_gaussians)
                for _ in range(num_interactions)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            ShiftedSoftplus(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        b_idx, num_graphs = _get_batch_index(batch)
        h = self.emb(batch.z.long().clamp(0, 99))
        ei, ed, _ = _filter_edges_by_cutoff(
            batch.edge_index, batch.edge_dist, batch.edge_vec, h.shape[0], self.cutoff
        )
        e_rbf = self.rbf(ed).to(h.dtype)
        cos_env = (0.5 * (torch.cos(math.pi * ed / self.cutoff) + 1.0)).clamp(0.0, 1.0).to(h.dtype)
        for inter in self.interactions:
            h = inter(h, ei, e_rbf, cos_env)
        pooled = _segment_mean(h, b_idx, num_graphs)
        y_osda = self.head(pooled).squeeze(-1)
        return _dual_unit_output(y_osda, batch)


# ==============================================================================
# 基线 3：DimeNet++ (ICLRW 2020)
# ==============================================================================

class _DimeNetPPBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        int_emb_dim: int,
        basis_emb_dim: int,
        num_radial: int,
        num_spherical: int,
    ) -> None:
        super().__init__()
        self.lin_rbf1 = nn.Linear(num_radial, basis_emb_dim, bias=False)
        self.lin_rbf2 = nn.Linear(basis_emb_dim, hidden_dim, bias=False)
        self.lin_sbf1 = nn.Linear(num_radial * num_spherical, basis_emb_dim, bias=False)
        self.lin_sbf2 = nn.Linear(basis_emb_dim, int_emb_dim, bias=False)

        self.lin_ji = nn.Linear(hidden_dim, hidden_dim)
        self.lin_kj = nn.Linear(hidden_dim, hidden_dim)
        self.lin_down = nn.Linear(hidden_dim, int_emb_dim, bias=False)
        self.lin_up = nn.Linear(int_emb_dim, hidden_dim, bias=False)

        self.lin_res1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_res2 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_out = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        m: torch.Tensor,
        rbf: torch.Tensor,
        sbf: torch.Tensor,
        idx_kj: torch.Tensor,
        idx_ji: torch.Tensor,
    ) -> torch.Tensor:
        x_ji = F.silu(self.lin_ji(m))
        x_kj = F.silu(self.lin_kj(m))

        rbf_w = self.lin_rbf2(self.lin_rbf1(rbf))
        x_kj = x_kj * rbf_w
        x_kj = F.silu(self.lin_down(x_kj))

        if idx_kj.numel() > 0:
            sbf_w = self.lin_sbf2(self.lin_sbf1(sbf))
            trip_msg = x_kj[idx_kj] * sbf_w
            agg = _segment_sum(trip_msg, idx_ji, m.shape[0])
            x_ji = x_ji + self.lin_up(agg)

        h = m + F.silu(self.lin_res2(F.silu(self.lin_res1(x_ji))))
        return F.silu(self.lin_out(h))


def _legendre_angular_basis(cos_theta: torch.Tensor, num_spherical: int) -> torch.Tensor:
    """计算前 num_spherical 阶勒让德多项式角基 P_l(cos theta)。"""
    polys: List[torch.Tensor] = [torch.ones_like(cos_theta)]
    if num_spherical >= 2:
        polys.append(cos_theta)
    for l in range(2, num_spherical):
        p_l = ((2 * l - 1) * cos_theta * polys[-1] - (l - 1) * polys[-2]) / float(l)
        polys.append(p_l)
    return torch.stack(polys[:num_spherical], dim=-1)


class DimeNetPPBaseline(nn.Module):
    """DimeNet++ 含键角方向信息的三体球贝塞尔消息传递网络基线。"""

    def __init__(
        self,
        hidden_dim: int = 128,
        out_emb_dim: int = 128,
        int_emb_dim: int = 64,
        basis_emb_dim: int = 8,
        num_blocks: int = 3,
        num_spherical: int = 5,
        num_radial: int = 6,
        cutoff: float = 6.0,
        max_num_neighbors: int = 24,
        **_: Any,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.max_num_neighbors = int(max_num_neighbors)
        self.num_radial = int(num_radial)
        self.num_spherical = int(num_spherical)

        self.register_buffer("freqs", torch.arange(1, num_radial + 1, dtype=torch.float32))
        self.emb = nn.Embedding(100, hidden_dim)
        self.lin_rbf_init = nn.Linear(num_radial, hidden_dim)
        self.lin_edge_init = nn.Linear(3 * hidden_dim, hidden_dim)

        self.blocks = nn.ModuleList(
            [
                _DimeNetPPBlock(hidden_dim, int_emb_dim, basis_emb_dim, num_radial, num_spherical)
                for _ in range(num_blocks)
            ]
        )
        self.out_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, out_emb_dim),
                    nn.SiLU(),
                    nn.Linear(out_emb_dim, 1),
                )
                for _ in range(num_blocks + 1)
            ]
        )
        self.out_rbf_projs = nn.ModuleList(
            [nn.Linear(num_radial, hidden_dim, bias=False) for _ in range(num_blocks + 1)]
        )

    def _bessel_rbf(self, d: torch.Tensor) -> torch.Tensor:
        d_f = d.float().clamp_min(1e-6)
        rc = torch.full_like(d_f, self.cutoff)
        u = polynomial_cutoff_envelope(d_f, rc, p=5)
        m = self.freqs.unsqueeze(0)
        bessel = (
            u.unsqueeze(-1)
            * math.sqrt(2.0 / self.cutoff)
            * (m * math.pi / self.cutoff)
            * torch.sinc(m * d_f.unsqueeze(-1) / self.cutoff)
        )
        return bessel.to(d.dtype)

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        b_idx, num_graphs = _get_batch_index(batch)
        h = self.emb(batch.z.long().clamp(0, 99))
        num_nodes = h.shape[0]
        ei, ed, ev = _filter_edges_by_cutoff(
            batch.edge_index, batch.edge_dist, batch.edge_vec, num_nodes, self.cutoff, self.max_num_neighbors
        )

        if ei.shape[1] == 0:
            y_zero = torch.zeros((num_graphs,), dtype=h.dtype, device=h.device)
            return _dual_unit_output(y_zero, batch)

        rbf = self._bessel_rbf(ed)  # [E, M_rad]
        idx_kj, idx_ji, cos_theta = _build_triplet_indices(ei, ev, num_nodes)
        if idx_kj.numel() > 0:
            ang = _legendre_angular_basis(cos_theta, self.num_spherical)  # [T, M_sph]
            sbf = (rbf[idx_kj].unsqueeze(-1) * ang.unsqueeze(1)).reshape(
                idx_kj.shape[0], self.num_radial * self.num_spherical
            )
        else:
            sbf = torch.zeros(
                (0, self.num_radial * self.num_spherical), dtype=h.dtype, device=h.device
            )

        src, dst = ei[0], ei[1]
        m = F.silu(
            self.lin_edge_init(torch.cat([h[src], h[dst], self.lin_rbf_init(rbf)], dim=-1))
        )

        # 逐块累加原子级输出再执行全晶胞平均读出
        node_out = torch.zeros((num_nodes, 1), dtype=h.dtype, device=h.device)
        m_out0 = _segment_sum(m * self.out_rbf_projs[0](rbf), dst, num_nodes)
        node_out = node_out + self.out_blocks[0](m_out0)

        for i, block in enumerate(self.blocks):
            m = block(m, rbf, sbf, idx_kj, idx_ji)
            m_agg = _segment_sum(m * self.out_rbf_projs[i + 1](rbf), dst, num_nodes)
            node_out = node_out + self.out_blocks[i + 1](m_agg)

        y_osda = _segment_mean(node_out.squeeze(-1), b_idx, num_graphs)
        return _dual_unit_output(y_osda, batch)


# ==============================================================================
# 基线 4：ALIGNN (npj Comput. Mater. 2021)
# ==============================================================================

class _EdgeGatedGraphConv(nn.Module):
    """ALIGNN 原子图与线图共享的边门控图卷积层。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.src_gate = nn.Linear(dim, dim)
        self.dst_gate = nn.Linear(dim, dim)
        self.edge_gate = nn.Linear(dim, dim)
        self.bn_edges = nn.LayerNorm(dim)

        self.src_update = nn.Linear(dim, dim)
        self.dst_update = nn.Linear(dim, dim)
        self.bn_nodes = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        if src.numel() == 0:
            return x, y
        e_new = self.src_gate(x[src]) + self.dst_gate(x[dst]) + self.edge_gate(y)
        sigma = torch.sigmoid(e_new)
        y_out = y + F.silu(self.bn_edges(e_new))

        num = _segment_sum(sigma * self.src_update(x[src]), dst, x.shape[0])
        den = _segment_sum(sigma, dst, x.shape[0]).clamp_min(1e-6)
        x_new = self.dst_update(x) + num / den
        x_out = x + F.silu(self.bn_nodes(x_new))
        return x_out, y_out


class ALIGNNBaseline(nn.Module):
    """ALIGNN 原子-键角线图对偶晶体网络基线。"""

    def __init__(
        self,
        hidden_dim: int = 128,
        edge_dim: int = 64,
        triplet_dim: int = 32,
        num_alignn_layers: int = 3,
        num_gcn_layers: int = 2,
        cutoff: float = 6.0,
        max_num_neighbors: int = 16,
        **_: Any,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.max_num_neighbors = int(max_num_neighbors)

        self.atom_emb = nn.Embedding(100, hidden_dim)
        self.edge_rbf = GaussianRBF(num_gaussians=edge_dim, cutoff=cutoff)
        self.edge_proj = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.SiLU())
        self.angle_rbf = GaussianRBF(num_gaussians=triplet_dim, cutoff=1.0, start=-1.0)
        self.angle_proj = nn.Sequential(nn.Linear(triplet_dim, hidden_dim), nn.SiLU())

        self.line_convs = nn.ModuleList(
            [_EdgeGatedGraphConv(hidden_dim) for _ in range(num_alignn_layers)]
        )
        self.atom_alignn_convs = nn.ModuleList(
            [_EdgeGatedGraphConv(hidden_dim) for _ in range(num_alignn_layers)]
        )
        self.atom_gcn_convs = nn.ModuleList(
            [_EdgeGatedGraphConv(hidden_dim) for _ in range(num_gcn_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        b_idx, num_graphs = _get_batch_index(batch)
        x = self.atom_emb(batch.z.long().clamp(0, 99))
        num_nodes = x.shape[0]
        ei, ed, ev = _filter_edges_by_cutoff(
            batch.edge_index, batch.edge_dist, batch.edge_vec, num_nodes, self.cutoff, self.max_num_neighbors
        )
        y = self.edge_proj(self.edge_rbf(ed).to(x.dtype))

        idx_kj, idx_ji, cos_theta = _build_triplet_indices(ei, ev, num_nodes)
        lg_ei = torch.stack([idx_kj, idx_ji], dim=0)
        z_ang = self.angle_proj(self.angle_rbf(cos_theta).to(x.dtype))

        for lg_conv, atom_conv in zip(self.line_convs, self.atom_alignn_convs):
            if lg_ei.shape[1] > 0:
                y, z_ang = lg_conv(y, lg_ei, z_ang)
            x, y = atom_conv(x, ei, y)

        for gcn_conv in self.atom_gcn_convs:
            x, y = gcn_conv(x, ei, y)

        pooled = _segment_mean(x, b_idx, num_graphs)
        y_osda = self.head(pooled).squeeze(-1)
        return _dual_unit_output(y_osda, batch)


# ==============================================================================
# 基线 5：Matformer (NeurIPS 2022)
# ==============================================================================

class _MatformerConvLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin_q = nn.Linear(hidden_dim, hidden_dim)
        self.lin_k = nn.Linear(hidden_dim, hidden_dim)
        self.lin_v = nn.Linear(hidden_dim, hidden_dim)
        self.lin_edge_k = nn.Linear(hidden_dim, hidden_dim)
        self.lin_edge_v = nn.Linear(hidden_dim, hidden_dim)
        self.lin_msg = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        if src.numel() == 0:
            return h + self.ffn(self.norm2(h))

        h_n = self.norm1(h)
        e_num = src.shape[0]
        q = self.lin_q(h_n)[dst].view(e_num, self.num_heads, self.head_dim)
        k = (self.lin_k(h_n)[src] + self.lin_edge_k(edge_emb)).view(e_num, self.num_heads, self.head_dim)
        v = (self.lin_v(h_n)[src] + self.lin_edge_v(edge_emb)).view(e_num, self.num_heads, self.head_dim)

        logits = (q * k).sum(dim=-1) * self.scale
        ones_env = torch.ones((e_num,), dtype=h.dtype, device=h.device)
        alpha = envelope_segment_softmax(logits, ones_env, dst, h.shape[0])
        msg = (v * self.dropout(alpha).unsqueeze(-1)).reshape(e_num, self.hidden_dim)
        agg = _segment_sum(msg, dst, h.shape[0])

        h = h + self.dropout(self.lin_msg(agg))
        h = h + self.dropout(self.ffn(self.norm2(h)))
        return h


class MatformerBaseline(nn.Module):
    """Matformer 周期图变换器代表基线。"""

    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 4,
        num_heads: int = 4,
        num_rbf: int = 64,
        cutoff: float = 8.0,
        dropout: float = 0.05,
        **_: Any,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.atom_emb = nn.Embedding(100, hidden_dim)
        self.rbf = GaussianRBF(num_gaussians=num_rbf, cutoff=cutoff)
        self.edge_proj = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [_MatformerConvLayer(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        b_idx, num_graphs = _get_batch_index(batch)
        h = self.atom_emb(batch.z.long().clamp(0, 99))
        ei, ed, _ = _filter_edges_by_cutoff(
            batch.edge_index, batch.edge_dist, batch.edge_vec, h.shape[0], self.cutoff
        )
        e_emb = self.edge_proj(self.rbf(ed).to(h.dtype))
        for layer in self.layers:
            h = layer(h, ei, e_emb)
        pooled = _segment_mean(h, b_idx, num_graphs)
        y_osda = self.head(pooled).squeeze(-1)
        return _dual_unit_output(y_osda, batch)


# ==============================================================================
# 基线 6：Periodic-GT（通用 1/d + 全图共享注意力 + 全晶胞均值池化周期图变换器）
# ==============================================================================

class PeriodicGTBaseline(nn.Module):
    """通用周期图变换器基线（1/d 距离倒数编码 + 全图共享多头注意力 + 全晶胞均值池化）。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        cutoff: float = 8.0,
        dropout: float = 0.05,
        **_: Any,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.atom_emb = nn.Embedding(100, hidden_dim)
        self.inv_d_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [_MatformerConvLayer(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        b_idx, num_graphs = _get_batch_index(batch)
        h = self.atom_emb(batch.z.long().clamp(0, 99))
        ei, ed, _ = _filter_edges_by_cutoff(
            batch.edge_index, batch.edge_dist, batch.edge_vec, h.shape[0], self.cutoff
        )
        inv_d = (1.0 / (ed.clamp_min(1e-4) + 0.1)).unsqueeze(-1).to(h.dtype)
        e_emb = self.inv_d_proj(inv_d)
        for layer in self.layers:
            h = layer(h, ei, e_emb)
        pooled = _segment_mean(h, b_idx, num_graphs)
        y_osda = self.head(pooled).squeeze(-1)
        return _dual_unit_output(y_osda, batch)


# ==============================================================================
# 统一工厂接口
# ==============================================================================

CRYSTAL_BASELINE_REGISTRY: Dict[str, type] = {
    "cgcnn": CGCNNBaseline,
    "schnet": SchNetBaseline,
    "dimenet_pp": DimeNetPPBaseline,
    "alignn": ALIGNNBaseline,
    "matformer": MatformerBaseline,
    "periodic_gt": PeriodicGTBaseline,
}


def build_crystal_baseline(
    name: str,
    baselines_cfg: Optional[Dict[str, Any]] = None,
    override_params: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """按基线名称及 configs/baselines.yaml 参数一键实例化任意神经晶体基线。"""
    key = name.strip().lower()
    if key not in CRYSTAL_BASELINE_REGISTRY:
        raise KeyError(
            f"未知的神经晶体基线 '{name}'，支持项: {list(CRYSTAL_BASELINE_REGISTRY.keys())}"
        )

    params: Dict[str, Any] = {}
    if baselines_cfg is not None:
        models_section = baselines_cfg.get("models", baselines_cfg)
        if key in models_section:
            params.update(models_section[key].get("params", models_section[key]))
    if override_params:
        params.update(override_params)

    return CRYSTAL_BASELINE_REGISTRY[key](**params)
