"""Phase 3 数学不变量与全模型梯度单测脚本：
1. 物理径向基边界平滑性、d->0 无奇异性、vdW 跨界掩码与 1/d 退化；
2. K=1 时单构象路径与集合路径输出误差 < 1e-6（覆盖全部 5 种池化算子与端到端 HGEFormer）；
3. K=5 随机打乱构象顺序输出严格置换不变（误差 < 1e-6，含变长集合掩码）；
4. 客体原子级能量分解广延性守恒（sum_g eps_g / n_osda == y_osda，骨架原子贡献严格为 0）；
5. 从 ablation_grid.yaml 实例化 Model A ~ Model F 及从 baselines.yaml 实例化全部 7 组基线，
   验证前向输出与反向传播全部参数梯度零 NaN / Inf。
"""

from __future__ import annotations

import json
import math
import py_compile
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.downloaders import generate_offline_smoke_dataset
from src.data.lmdb_dataset import (
    RigidBodyPosePerturber,
    collate_multi_conformer_sets,
    collate_single_graphs,
    dict_to_graph_data,
)
from src.data.mic_graph_builder import MICGraphBuilder
from src.models import (
    BoltzmannPool,
    HGEFormer,
    PhysicsRadialBasis,
    VALID_POOL_MODES,
    XGBoostDescBaseline,
    build_crystal_baseline,
    polynomial_cutoff_envelope,
)
from src.utils.colab_sync import load_yaml


def _build_synthetic_graphs(num_samples: int = 16) -> List[Dict[str, Any]]:
    builder = MICGraphBuilder()
    graphs: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        manifest = generate_offline_smoke_dataset(Path(td) / "smoke", num_samples=num_samples, seed=42)
        with manifest.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                g = builder.build_from_arrays(
                    z=np.asarray(rec["z"], dtype=np.int64),
                    pos=np.asarray(rec["pos"], dtype=np.float64),
                    cell=np.asarray(rec["cell"], dtype=np.float64),
                    smiles=rec["smiles"],
                    zeolite_code=rec["zeolite_code"],
                    sample_id=rec["sample_id"],
                    y_osda=rec["binding_energy_osda"],
                    y_si=rec["binding_energy_si"],
                    n_osda=rec["n_osda"],
                    n_si=rec["n_si"],
                )
                graphs.append(g)
    return graphs


def test_syntax_and_naming_redlines() -> None:
    py_files = sorted((REPO_ROOT / "src").rglob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)

    forbidden = [
        "Modified Zeoformer",
        "Improved ECNU-Zeoformer",
        "在 Zeoformer 基础上改进",
        "TODO",
        "NotImplementedError",
    ]
    for pf in sorted((REPO_ROOT / "src" / "models").rglob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        for term in forbidden:
            assert term not in txt, f"{pf.name} 违规包含禁用词 '{term}'！"

    print(f"[PASS] 全仓 {len(py_files)} 个 .py 文件 py_compile 零错误且模型命名红线合规")


def test_physics_basis_properties() -> None:
    d_test = torch.tensor([0.0, 1.5, 3.4, 4.999, 5.0, 7.999, 8.0], dtype=torch.float32, requires_grad=True)
    rc = torch.tensor([5.0, 5.0, 8.0, 5.0, 5.0, 8.0, 8.0], dtype=torch.float32)
    u = polynomial_cutoff_envelope(d_test, rc, p=5)
    assert math.isclose(float(u[0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(u[4]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(u[6]), 0.0, abs_tol=1e-6)

    basis = PhysicsRadialBasis(num_rbf=32, envelope_p=5, use_bessel_vdw=True)
    regimes = torch.tensor([0, 1, 2, 0, 0, 3, 3], dtype=torch.long)
    ef, env = basis(d_test, regimes)
    assert ef.shape == (7, 34)
    assert torch.all(torch.isfinite(ef)) and torch.all(torch.isfinite(env))
    # HH/GG (regime < 2) 的 vdW 通道严格为 0；HG/GH (regime >= 2) 有界在 [0, 1]
    assert torch.all(ef[regimes < 2, -2:] == 0.0)
    assert torch.all((ef[regimes >= 2, -2:] >= 0.0) & (ef[regimes >= 2, -2:] <= 1.0))

    loss = ef.sum() + env.sum()
    loss.backward()
    assert d_test.grad is not None and torch.all(torch.isfinite(d_test.grad))

    # 消融模式 Model A: 1/d 标量编码
    basis_a = PhysicsRadialBasis(use_bessel_vdw=False)
    ef_a, _ = basis_a(d_test.detach(), regimes)
    assert ef_a.shape == (7, 1) and torch.all(torch.isfinite(ef_a))
    print("[PASS] PhysicsRadialBasis 平滑包络、零点安全 sinc、vdW 跨界掩码与梯度校验通过")


def test_k1_degeneration_and_k5_permutation_invariance(graphs: List[Dict[str, Any]]) -> None:
    torch.manual_seed(42)

    # 1. 独立测试 BoltzmannPool 全部 5 种聚合算子的 K=1 退化与 K=5 置换不变性
    bsz, hidden_dim = 4, 64
    e_k1 = torch.tensor([-142.3, -95.8, -176.1, -68.4], dtype=torch.float32)
    h_k1 = torch.randn(bsz, hidden_dim)
    xi_k1 = torch.tensor([[2.6, 3.1], [2.4, 2.9], [2.8, 3.3], [1.7, 2.2]], dtype=torch.float32)
    set_idx_k1 = torch.arange(bsz, dtype=torch.long)

    # 构造变长混合集合：集合0(K=5), 集合1(K=5), 集合2(K=3), 集合3(K=5)
    e_k5 = torch.randn(bsz, 5) * 25.0 - 120.0
    h_k5 = torch.randn(bsz, 5, hidden_dim)
    xi_k5 = torch.rand(bsz, 5, 2) * 1.8 + 1.5
    mask_var = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, False, False],
            [True, True, True, True, True],
        ],
        dtype=torch.bool,
    )

    for mode in VALID_POOL_MODES:
        pool = BoltzmannPool(hidden_dim=hidden_dim, pool_mode=mode, beta_init=0.15, beta_min=0.01)
        pool.eval()
        assert math.isclose(float(pool.beta.item()), 0.15, abs_tol=1e-5)

        # K = 1 精确退化检查
        out_k1 = pool(e_k1, h_k1, xi_k1, set_batch_idx=set_idx_k1)
        err_k1 = float((out_k1["e_eff"] - e_k1).abs().max().item())
        assert err_k1 < 1e-6, f"BoltzmannPool({mode}) K=1 退化误差超标: {err_k1}"
        assert torch.all(out_k1["clash_scores"] <= 1e-7)

        # K = 5（含变长掩码）随机打乱置换不变性检查
        out_orig = pool(e_k5, h_k5, xi_k5, mask=mask_var)
        # 对每一行独立施加不同的随机有效槽位排列
        e_perm = e_k5.clone()
        h_perm = h_k5.clone()
        xi_perm = xi_k5.clone()
        mask_perm = mask_var.clone()
        rng = np.random.default_rng(99)
        for b in range(bsz):
            p = torch.tensor(rng.permutation(5), dtype=torch.long)
            e_perm[b] = e_k5[b, p]
            h_perm[b] = h_k5[b, p]
            xi_perm[b] = xi_k5[b, p]
            mask_perm[b] = mask_var[b, p]

        out_perm = pool(e_perm, h_perm, xi_perm, mask=mask_perm)
        err_perm = float((out_orig["e_eff"] - out_perm["e_eff"]).abs().max().item())
        assert err_perm < 1e-6, f"BoltzmannPool({mode}) K=5 置换不变性误差超标: {err_perm}"
        w_sum_err = float((out_orig["weights"].sum(dim=1) - 1.0).abs().max().item())
        assert w_sum_err < 1e-6, f"BoltzmannPool({mode}) 权重和偏离 1: {w_sum_err}"

    # 2. 端到端完整 HGEFormer 校验 K=1 退化恒等性、K=5 置换不变性与原子级能量分解守恒
    model = HGEFormer(
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        pool_mode="boltzmann_gate",
        use_clash_gate=True,
    )
    model.eval()

    g_list = [dict_to_graph_data(g, prefer_pyg=False) for g in graphs[:4]]
    batch_single = collate_single_graphs(g_list)
    set_k1_items = [
        {
            "poses": [g_list[i]],
            "y_osda": float(graphs[i]["y_osda"]),
            "y_si": float(graphs[i]["y_si"]),
            "n_osda": float(graphs[i]["n_osda"]),
            "n_si": float(graphs[i]["n_si"]),
        }
        for i in range(4)
    ]
    batch_set_k1 = collate_multi_conformer_sets(set_k1_items)

    with torch.no_grad():
        out_single = model(batch_single, return_atom_contributions=True)
        out_set_k1 = model(batch_set_k1)

    diff_k1_osda = float((out_single["y_osda"] - out_set_k1["y_osda"]).abs().max().item())
    diff_k1_si = float((out_single["y_si"] - out_set_k1["y_si"]).abs().max().item())
    assert diff_k1_osda < 1e-6 and diff_k1_si < 1e-6, (
        f"端到端 HGEFormer K=1 退化不一致: osda={diff_k1_osda}, si={diff_k1_si}"
    )

    # 校验原子级能量贡献分解精确守恒与骨架原子零贡献
    ac = out_single["atom_contributions"]
    assert torch.all(ac["atom_energies"][~ac["guest_mask"]] == 0.0)
    reconstructed_osda = []
    for b in range(4):
        e_b = ac["atom_energies"][batch_single.batch == b].sum() / batch_single.n_osda[b]
        reconstructed_osda.append(float(e_b.item()))
    recon_err = float(
        (torch.tensor(reconstructed_osda) - out_single["y_osda"]).abs().max().item()
    )
    assert recon_err < 1e-5, f"原子级结合能分解求和误差过大: {recon_err}"

    # 构造 K=5 多构象集合并随机打乱每个集合内部顺序
    perturber = RigidBodyPosePerturber(max_trans_angstrom=0.35, max_rot_deg=12.0, clash_prob=0.2)
    rng_pose = np.random.default_rng(7)
    sets_orig = []
    sets_shuffled = []
    for i in range(3):
        poses = [graphs[i]] + [perturber.perturb(graphs[i], rng=rng_pose) for _ in range(4)]
        pose_objs = [dict_to_graph_data(p, prefer_pyg=False) for p in poses]
        perm = rng_pose.permutation(5).tolist()
        pose_objs_perm = [pose_objs[p] for p in perm]
        base_meta = {
            "y_osda": float(graphs[i]["y_osda"]),
            "y_si": float(graphs[i]["y_si"]),
            "n_osda": float(graphs[i]["n_osda"]),
            "n_si": float(graphs[i]["n_si"]),
        }
        sets_orig.append({"poses": pose_objs, **base_meta})
        sets_shuffled.append({"poses": pose_objs_perm, **base_meta})

    batch_k5_a = collate_multi_conformer_sets(sets_orig)
    batch_k5_b = collate_multi_conformer_sets(sets_shuffled)
    with torch.no_grad():
        out_k5_a = model(batch_k5_a)
        out_k5_b = model(batch_k5_b)

    diff_k5_osda = float((out_k5_a["y_osda"] - out_k5_b["y_osda"]).abs().max().item())
    diff_k5_si = float((out_k5_a["y_si"] - out_k5_b["y_si"]).abs().max().item())
    assert diff_k5_osda < 1e-6 and diff_k5_si < 1e-6, (
        f"端到端 HGEFormer K=5 置换不变性不满足: osda={diff_k5_osda}, si={diff_k5_si}"
    )

    print(
        f"[PASS] 数学不变量校验通过 | K=1 退化误差: OSDA={diff_k1_osda:.2e}, Si={diff_k1_si:.2e} | "
        f"K=5 置换误差: OSDA={diff_k5_osda:.2e}, Si={diff_k5_si:.2e} | 原子分解守恒误差={recon_err:.2e}"
    )


def _assert_forward_backward_clean(name: str, model: torch.nn.Module, batch: Any, is_set: bool = False) -> None:
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(batch)
    y_osda = out["y_osda"]
    y_si = out["y_si"]
    assert torch.all(torch.isfinite(y_osda)), f"{name} 前向 y_osda 含 NaN/Inf"
    assert torch.all(torch.isfinite(y_si)), f"{name} 前向 y_si 含 NaN/Inf"

    target_osda = batch.set_y_osda if is_set else batch.y_osda
    target_si = batch.set_y_si if is_set else batch.y_si
    loss = torch.nn.functional.huber_loss(y_osda, target_osda, delta=5.0) + torch.nn.functional.huber_loss(
        y_si, target_si, delta=5.0
    )
    assert torch.isfinite(loss), f"{name} 损失出现 NaN/Inf"
    loss.backward()

    grad_count = 0
    for pname, param in model.named_parameters():
        if param.grad is not None:
            assert torch.all(torch.isfinite(param.grad)), f"{name} 参数 {pname} 梯度含 NaN/Inf！"
            grad_count += 1
    assert grad_count > 0, f"{name} 未检测到任何有效反向梯度"


def test_ablation_model_A_to_F_and_all_7_baselines(graphs: List[Dict[str, Any]]) -> None:
    ablation_cfg = load_yaml(REPO_ROOT / "configs" / "ablation_grid.yaml")
    # 本地单测缩减宽度以秒级跑完全部 13 个模型的完整前向与反向传播
    ablation_cfg_fast = dict(ablation_cfg)
    ablation_cfg_fast["shared_architecture"] = dict(ablation_cfg["shared_architecture"])
    ablation_cfg_fast["shared_architecture"].update({"hidden_dim": 64, "num_layers": 2, "num_heads": 4})

    g_objs = [dict_to_graph_data(g, prefer_pyg=False) for g in graphs[:4]]
    batch_single = collate_single_graphs(g_objs)

    perturber = RigidBodyPosePerturber(max_trans_angstrom=0.35, max_rot_deg=12.0, clash_prob=0.25)
    rng = np.random.default_rng(2026)
    # 变长集合批次（集合 0: K=5, 集合 1: K=3），严格检验掩码下反向梯度零 NaN
    set_items = []
    for idx, k_len in [(0, 5), (1, 3)]:
        poses = [graphs[idx]] + [perturber.perturb(graphs[idx], rng=rng) for _ in range(k_len - 1)]
        set_items.append(
            {
                "poses": [dict_to_graph_data(p, prefer_pyg=False) for p in poses],
                "y_osda": float(graphs[idx]["y_osda"]),
                "y_si": float(graphs[idx]["y_si"]),
                "n_osda": float(graphs[idx]["n_osda"]),
                "n_si": float(graphs[idx]["n_si"]),
            }
        )
    batch_sets = collate_multi_conformer_sets(set_items)

    # 1. 验证 Model A ~ Model F 全部 6 个消融变体
    for variant in ("model_A", "model_B", "model_C", "model_D", "model_E", "model_F"):
        model = HGEFormer.from_ablation_variant(ablation_cfg_fast, variant)
        use_multi = bool(ablation_cfg["models"][variant]["use_multi_conformer"])
        _assert_forward_backward_clean(
            variant, model, batch_sets if use_multi else batch_single, is_set=use_multi
        )
        if variant == "model_F":
            assert model.boltzmann_pool is not None
            assert model.boltzmann_pool.tilde_beta.grad is not None
            assert torch.isfinite(model.boltzmann_pool.tilde_beta.grad)
            # 验证 Stage 2 分层学习率参数组构造正确
            pgroups = model.get_stage2_param_groups(backbone_lr=5e-5, head_lr=5e-4)
            assert len(pgroups) >= 2
    print("[PASS] 消融变体 Model A ~ Model F 前向输出与全部反向梯度零 NaN/Inf")

    # 2. 验证 6 组神经晶体图基线（从 baselines.yaml 加载）
    baselines_cfg = load_yaml(REPO_ROOT / "configs" / "baselines.yaml")
    fast_overrides = {
        "cgcnn": {"hidden_dim": 32, "num_layers": 2},
        "schnet": {"hidden_dim": 32, "num_filters": 32, "num_interactions": 2},
        "dimenet_pp": {"hidden_dim": 32, "out_emb_dim": 32, "int_emb_dim": 16, "num_blocks": 2, "max_num_neighbors": 8},
        "alignn": {"hidden_dim": 32, "num_alignn_layers": 2, "num_gcn_layers": 1, "max_num_neighbors": 8},
        "matformer": {"hidden_dim": 32, "num_layers": 2, "num_heads": 4},
        "periodic_gt": {"hidden_dim": 32, "num_layers": 2, "num_heads": 4},
    }
    for bname, ov in fast_overrides.items():
        bmodel = build_crystal_baseline(bname, baselines_cfg=baselines_cfg, override_params=ov)
        _assert_forward_backward_clean(f"baseline:{bname}", bmodel, batch_single, is_set=False)
    print("[PASS] 6 组神经晶体图基线 (CGCNN/SchNet/DimeNet++/ALIGNN/Matformer/Periodic-GT) 梯度零 NaN/Inf")

    # 3. 验证第 7 组手工描述符基线 XGBoost-Desc 训练、预测与持久化读写
    xgb_params = baselines_cfg["models"]["xgboost_desc"]["params"]
    xgb_model = XGBoostDescBaseline(params=xgb_params, seed=42)
    xgb_model.fit(graphs[:12], val_graphs=graphs[12:], smoke=True)
    preds = xgb_model.predict(graphs[12:])
    assert preds["y_osda"].shape == (4,) and np.all(np.isfinite(preds["y_osda"]))
    assert preds["y_si"].shape == (4,) and np.all(np.isfinite(preds["y_si"]))
    with tempfile.TemporaryDirectory() as td:
        saved = xgb_model.save(Path(td) / "xgb.pkl")
        reloaded = XGBoostDescBaseline.load(saved)
        preds2 = reloaded.predict(graphs[12:])
        assert np.allclose(preds["y_osda"], preds2["y_osda"])
    print(f"[PASS] 第 7 组基线 XGBoost-Desc (backend={xgb_model.backend_name}) 拟合/预测/持久化校验通过")


if __name__ == "__main__":
    test_syntax_and_naming_redlines()
    test_physics_basis_properties()
    syn_graphs = _build_synthetic_graphs(num_samples=16)
    test_k1_degeneration_and_k5_permutation_invariance(syn_graphs)
    test_ablation_model_A_to_F_and_all_7_baselines(syn_graphs)
    print("\n=== ALL PHASE 3 MODEL & INVARIANT CHECKS PASSED ===")
