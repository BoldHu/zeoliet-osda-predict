"""HGE-Former（主客体解耦多构象周期图变换器）端到端主模型封装。

整合两级层次化原创架构：
  Level 1（单构象物理场编码器）：
    - AtomRoleChemEmbedding：原子序数 + 5 类主客体相态角色 + 8 维局域电性先验
    - PhysicsRadialBasis：5 阶多项式包络正交球贝塞尔径向基 (M=32) + 软截断 vdW 色散排斥核
    - L 层 DecoupledGraphAttentionLayer：HH / GG / HG / GH 四通道解耦多头注意力 + SwiGLU
    - InterfacialGuestReadout：客体跨界原子级能量广延性分解读出（支持图 5 原子贡献谱导出）
  Level 2（多构象统计热力学聚合器）：
    - BoltzmannPool：位阻冲突置信门控 s_k <= 0 + 可学习逆温度 beta 玻尔兹曼系综加权池化

支持：
  - Stage 1 单构象批量前向（无 set_batch_idx）与 Stage 2 变长多构象集合前向（带 set_batch_idx）；
  - K = 1 时单构象路径与集合路径输出精确恒等（误差 < 1e-6）；
  - 根据 configs/ablation_grid.yaml 一键实例化 Model A ～ Model F 全部 6 个消融变体。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_grad_checkpoint

from ..utils.colab_sync import load_yaml
from .boltzmann_pool import BoltzmannPool, VALID_POOL_MODES
from .decoupled_attention import DecoupledGraphAttentionLayer
from .guest_readout import InterfacialGuestReadout
from .physics_basis import PhysicsRadialBasis


class AtomRoleChemEmbedding(nn.Module):
    """主客体角色与局部电性联合原子初始嵌入层（技术方案 Eq. 44）。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        max_atomic_num: int = 100,
        num_atom_roles: int = 5,
        chem_feature_dim: int = 8,
        use_role_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.max_atomic_num = int(max_atomic_num)
        self.num_atom_roles = int(num_atom_roles)
        self.chem_feature_dim = int(chem_feature_dim)
        self.use_role_embedding = bool(use_role_embedding)

        elem_dim = self.hidden_dim // 2
        self.elem_emb = nn.Embedding(self.max_atomic_num, elem_dim)

        if self.use_role_embedding:
            role_dim = self.hidden_dim // 4
            self.role_emb = nn.Embedding(self.num_atom_roles, role_dim)
            in_dim = elem_dim + role_dim + self.chem_feature_dim
        else:
            self.role_emb = None
            in_dim = elem_dim

        self.proj = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(
        self,
        z: torch.Tensor,
        atom_role: torch.Tensor,
        chem_feat: torch.Tensor,
    ) -> torch.Tensor:
        z_clamped = z.long().clamp(min=0, max=self.max_atomic_num - 1)
        e_elem = self.elem_emb(z_clamped)

        if self.use_role_embedding and self.role_emb is not None:
            r_clamped = atom_role.long().clamp(min=0, max=self.num_atom_roles - 1)
            e_role = self.role_emb(r_clamped)
            fused = torch.cat([e_elem, e_role, chem_feat.to(e_elem.dtype)], dim=-1)
        else:
            fused = e_elem

        return self.proj(fused)


class HGEFormer(nn.Module):
    """HGE-Former：主客体解耦多构象周期图变换器。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_multiplier: float = 2.67,
        num_rbf: int = 32,
        envelope_p: int = 5,
        rc_hh: float = 5.0,
        rc_gg: float = 5.0,
        rc_hg: float = 8.0,
        rc_gh: float = 8.0,
        vdw_d0: float = 3.4,
        vdw_eps: float = 0.5,
        num_atom_roles: int = 5,
        chem_feature_dim: int = 8,
        dropout: float = 0.05,
        attention_dropout: float = 0.05,
        # 消融模块开关（Model A ~ Model F 受控变量）
        use_bessel_vdw: bool = True,
        use_role_embedding: bool = True,
        use_decoupled_attention: bool = True,
        use_guest_readout: bool = True,
        pool_mode: str = "boltzmann_gate",
        use_clash_gate: bool = True,
        beta_init: float = 0.15,
        beta_min: float = 0.01,
        grad_checkpointing: bool = False,
        auto_checkpoint_edges: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.pool_mode = str(pool_mode)
        self.use_bessel_vdw = bool(use_bessel_vdw)
        self.use_role_embedding = bool(use_role_embedding)
        self.use_decoupled_attention = bool(use_decoupled_attention)
        self.use_guest_readout = bool(use_guest_readout)
        self.use_clash_gate = bool(use_clash_gate)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.auto_checkpoint_edges = int(auto_checkpoint_edges)

        self.node_embedding = AtomRoleChemEmbedding(
            hidden_dim=self.hidden_dim,
            num_atom_roles=num_atom_roles,
            chem_feature_dim=chem_feature_dim,
            use_role_embedding=self.use_role_embedding,
        )

        self.radial_basis = PhysicsRadialBasis(
            num_rbf=num_rbf,
            envelope_p=envelope_p,
            rc_hh=rc_hh,
            rc_gg=rc_gg,
            rc_hg=rc_hg,
            rc_gh=rc_gh,
            vdw_d0=vdw_d0,
            vdw_eps=vdw_eps,
            use_bessel_vdw=self.use_bessel_vdw,
        )
        edge_dim = self.radial_basis.out_dim

        self.layers = nn.ModuleList(
            [
                DecoupledGraphAttentionLayer(
                    hidden_dim=self.hidden_dim,
                    edge_dim=edge_dim,
                    num_heads=num_heads,
                    ffn_multiplier=ffn_multiplier,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    use_decoupled_attention=self.use_decoupled_attention,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.readout = InterfacialGuestReadout(
            hidden_dim=self.hidden_dim,
            edge_dim=edge_dim,
            dropout=dropout,
            use_guest_readout=self.use_guest_readout,
        )

        if self.pool_mode in VALID_POOL_MODES:
            self.boltzmann_pool: Optional[BoltzmannPool] = BoltzmannPool(
                hidden_dim=self.hidden_dim,
                xi_dim=2,
                pool_mode=self.pool_mode,
                beta_init=beta_init,
                beta_min=beta_min,
                use_clash_gate=self.use_clash_gate,
                dropout=dropout,
            )
        elif self.pool_mode == "single":
            self.boltzmann_pool = None
        else:
            raise ValueError(
                f"pool_mode 必须为 'single' 或 {VALID_POOL_MODES}，当前为 '{self.pool_mode}'"
            )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "HGEFormer":
        """根据 hge_smoke.yaml / hge_full.yaml 完整配置字典实例化 HGEFormer。"""
        m = cfg.get("model", cfg)
        g = cfg.get("graph", {})
        return cls(
            hidden_dim=int(m.get("hidden_dim", 256)),
            num_layers=int(m.get("num_layers", 4)),
            num_heads=int(m.get("num_heads", 8)),
            ffn_multiplier=float(m.get("ffn_multiplier", 2.67)),
            num_rbf=int(m.get("num_rbf", 32)),
            envelope_p=int(m.get("envelope_p", 5)),
            rc_hh=float(g.get("rc_hh", 5.0)),
            rc_gg=float(g.get("rc_gg", 5.0)),
            rc_hg=float(g.get("rc_hg", 8.0)),
            rc_gh=float(g.get("rc_gh", 8.0)),
            vdw_d0=float(m.get("vdw_d0", 3.4)),
            vdw_eps=float(m.get("vdw_eps", 0.5)),
            num_atom_roles=int(g.get("num_atom_roles", 5)),
            chem_feature_dim=int(g.get("chem_feature_dim", 8)),
            dropout=float(m.get("dropout", 0.05)),
            attention_dropout=float(m.get("attention_dropout", 0.05)),
            use_bessel_vdw=bool(m.get("use_bessel_vdw", True)),
            use_role_embedding=bool(m.get("use_role_embedding", True)),
            use_decoupled_attention=bool(m.get("use_decoupled_attention", True)),
            use_guest_readout=bool(m.get("use_guest_readout", True)),
            pool_mode=str(m.get("pool_mode", "boltzmann_gate")),
            use_clash_gate=bool(m.get("use_clash_gate", True)),
            beta_init=float(m.get("beta_init", 0.15)),
            beta_min=float(m.get("beta_min", 0.01)),
            grad_checkpointing=bool(m.get("grad_checkpointing", False)),
            auto_checkpoint_edges=int(m.get("auto_checkpoint_edges", 0)),
        )

    @classmethod
    def from_ablation_variant(
        cls,
        ablation_cfg_or_path: Union[str, Path, Dict[str, Any]],
        variant_name: str,
        graph_cfg: Optional[Dict[str, Any]] = None,
    ) -> "HGEFormer":
        """根据 configs/ablation_grid.yaml 一键实例化 Model A ～ Model F 消融变体。"""
        cfg = (
            load_yaml(ablation_cfg_or_path)
            if isinstance(ablation_cfg_or_path, (str, Path))
            else dict(ablation_cfg_or_path)
        )
        shared = dict(cfg.get("shared_architecture", {}))
        models_dict = cfg.get("models", {})
        if variant_name not in models_dict:
            raise KeyError(
                f"消融配置中未找到变体 '{variant_name}'，可选项: {list(models_dict.keys())}"
            )
        variant = dict(models_dict[variant_name])
        merged_model = {**shared, **variant}
        return cls.from_config({"model": merged_model, "graph": graph_cfg or {}})

    def encode_single_conformer(
        self,
        batch: Any,
        return_atom_contributions: bool = False,
    ) -> Dict[str, Any]:
        """运行单构象物理场编码器，输出各复合物图的双单位结合能与客体池化表征。"""
        device = batch.z.device
        num_nodes = int(batch.z.shape[0])
        batch_idx = (
            batch.batch
            if hasattr(batch, "batch") and batch.batch is not None
            else torch.zeros((num_nodes,), dtype=torch.long, device=device)
        )

        h = self.node_embedding(batch.z, batch.atom_role, batch.chem_feat)

        edge_index = batch.edge_index
        edge_dist = batch.edge_dist
        edge_regime = batch.edge_regime
        num_edges = int(edge_dist.shape[0])

        # 一次性按交互域 (0:HH, 1:GG, 2:HG, 3:GH) 重排为连续内存切片，
        # 彻底消除全部注意力层与读出层中的 48+ 次布尔掩码 GPU↔CPU 同步与随机散射开销
        regime_slices: Optional[Tuple[Tuple[int, int], ...]] = None
        if num_edges > 0 and (self.use_decoupled_attention or self.use_guest_readout):
            perm = torch.argsort(edge_regime, stable=False)
            edge_index = edge_index[:, perm]
            edge_dist = edge_dist[perm]
            edge_regime = edge_regime[perm]
            counts = torch.bincount(edge_regime, minlength=4).tolist()
            c0, c1, c2, c3 = int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3])
            regime_slices = (
                (0, c0),
                (c0, c0 + c1),
                (c0 + c1, c0 + c1 + c2),
                (c0 + c1 + c2, c0 + c1 + c2 + c3),
            )

        edge_feat, edge_envelope = self.radial_basis(edge_dist, edge_regime)

        last_alpha = torch.zeros((num_edges,), dtype=h.dtype, device=device)
        auto_ckpt = (self.auto_checkpoint_edges > 0) and (num_edges > self.auto_checkpoint_edges)
        use_ckpt = (
            (self.grad_checkpointing or auto_ckpt)
            and self.training
            and torch.is_grad_enabled()
            and h.requires_grad
            and device.type == "cuda"
        )
        for layer in self.layers:
            if use_ckpt:
                h, last_alpha = torch_grad_checkpoint(
                    layer,
                    h,
                    batch.is_guest,
                    edge_index,
                    edge_feat,
                    edge_envelope,
                    edge_regime,
                    regime_slices,
                    use_reentrant=False,
                )
            else:
                h, last_alpha = layer(
                    h=h,
                    is_guest=batch.is_guest,
                    edge_index=edge_index,
                    edge_feat=edge_feat,
                    edge_envelope=edge_envelope,
                    edge_regime=edge_regime,
                    regime_slices=regime_slices,
                )

        gh_slice = regime_slices[3] if regime_slices is not None else None
        return self.readout(
            h=h,
            is_guest=batch.is_guest,
            batch=batch_idx,
            edge_index=edge_index,
            edge_feat=edge_feat,
            edge_regime=edge_regime,
            last_attn_weights=last_alpha,
            n_osda=batch.n_osda.view(-1),
            n_si=batch.n_si.view(-1),
            return_atom_contributions=return_atom_contributions,
            gh_slice=gh_slice,
        )

    def forward(
        self,
        batch: Any,
        return_atom_contributions: bool = False,
        return_pose_details: bool = False,
    ) -> Dict[str, Any]:
        """端到端前向传播：自动兼容 Stage 1 单构象批与 Stage 2 变长多构象集合批。"""
        single_out = self.encode_single_conformer(
            batch, return_atom_contributions=return_atom_contributions
        )

        has_sets = hasattr(batch, "set_batch_idx") and batch.set_batch_idx is not None
        if not has_sets:
            return single_out

        set_batch_idx = batch.set_batch_idx.long()
        num_sets = int(set_batch_idx.max().item()) + 1

        # 获取集合级 n_osda 与 n_si（用于满足精确热力学广延性换算）
        if hasattr(batch, "set_n_osda") and batch.set_n_osda is not None:
            set_n_osda = batch.set_n_osda.view(-1).to(single_out["y_osda"].dtype)
            set_n_si = batch.set_n_si.view(-1).to(single_out["y_osda"].dtype)
        else:
            # 按每个集合首个出现构象的 n_osda / n_si 提取
            first_idx = torch.zeros((num_sets,), dtype=torch.long, device=set_batch_idx.device)
            for s in range(num_sets):
                first_idx[s] = torch.nonzero(set_batch_idx == s, as_tuple=False)[0, 0]
            set_n_osda = batch.n_osda.view(-1)[first_idx].to(single_out["y_osda"].dtype)
            set_n_si = batch.n_si.view(-1)[first_idx].to(single_out["y_osda"].dtype)

        if self.boltzmann_pool is not None:
            pool_out = self.boltzmann_pool(
                pose_energies=single_out["y_osda"],
                pose_repr=single_out["h_guest_pool"],
                xi_clash=batch.xi_clash,
                set_batch_idx=set_batch_idx,
            )
            e_eff_osda = pool_out["e_eff"]
            e_eff_si = (set_n_osda.clamp_min(1.0) / set_n_si.clamp_min(1.0)) * e_eff_osda

            res: Dict[str, Any] = {
                "y_osda": e_eff_osda,
                "y_si": e_eff_si,
                "beta": pool_out["beta"],
                "weights": pool_out["weights"],
                "clash_scores": pool_out["clash_scores"],
                "set_mask": pool_out["mask"],
                "graph_repr": single_out["graph_repr"],
            }
            if return_pose_details:
                res["pose_y_osda"] = single_out["y_osda"]
                res["pose_y_si"] = single_out["y_si"]
            if return_atom_contributions and "atom_contributions" in single_out:
                res["atom_contributions"] = single_out["atom_contributions"]
            return res

        # 若为单构象变体（Model A ~ D）传入集合批，则按每集合首个构象输出（K=1 时精确恒等）
        first_idx = torch.zeros((num_sets,), dtype=torch.long, device=set_batch_idx.device)
        for s in range(num_sets):
            first_idx[s] = torch.nonzero(set_batch_idx == s, as_tuple=False)[0, 0]

        res_single: Dict[str, Any] = {
            "y_osda": single_out["y_osda"][first_idx],
            "y_si": single_out["y_si"][first_idx],
            "graph_repr": single_out["graph_repr"][first_idx],
        }
        if return_atom_contributions and "atom_contributions" in single_out:
            res_single["atom_contributions"] = single_out["atom_contributions"]
        return res_single

    def get_stage2_param_groups(
        self,
        backbone_lr: float = 5e-5,
        head_lr: float = 5e-4,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, Any]]:
        """返回 Stage 2 分层学习率参数组：底层骨干 0.1x 学习率，顶层读出与玻尔兹曼池化标准学习率。"""
        backbone_decay, backbone_nodecay = [], []
        head_decay, head_nodecay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_head = name.startswith(("readout.", "boltzmann_pool."))
            no_decay = (
                param.ndim <= 1
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "tilde_beta" in name
            )
            if is_head:
                (head_nodecay if no_decay else head_decay).append(param)
            else:
                (backbone_nodecay if no_decay else backbone_decay).append(param)

        groups: List[Dict[str, Any]] = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
        if backbone_nodecay:
            groups.append({"params": backbone_nodecay, "lr": backbone_lr, "weight_decay": 0.0})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
        if head_nodecay:
            groups.append({"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0})
        return groups
