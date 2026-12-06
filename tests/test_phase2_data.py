"""Phase 2 全面校验脚本：
1. 小晶胞（边长 7.5 Å < 2*r_c，含正交与三斜晶胞）MIC 跨界距离精确性与严格对称性；
2. 含氧 OSDA 与未弛豫位阻穿模场景下的主客体原子分割 100% 准确率；
3. Random / OSDA-Scaffold / Zeolite-Topology 配对级零泄露划分与冻结 JSON；
4. 离线物理验证集、字段对齐脚本、LMDB 读写、物理刚体微扰器与变长多构象集合 Collate。
"""

from __future__ import annotations

import itertools
import json
import math
import py_compile
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_reference_zeoformer import convert_records
from src.data.downloaders import (
    generate_offline_smoke_dataset,
    generate_offline_zeobind_smoke_smiles,
)
from src.data.lmdb_dataset import (
    MultiConformerSetLMDBDataset,
    RigidBodyPosePerturber,
    SingleConformerLMDBDataset,
    collate_multi_conformer_sets,
    collate_single_graphs,
    write_multi_pose_lmdb,
    write_single_lmdb,
)
from src.data.mic_graph_builder import (
    MICGraphBuilder,
    REGIME_GG,
    REGIME_GH,
    REGIME_HG,
    REGIME_HH,
    ROLE_GUEST_H,
    ROLE_GUEST_HEAVY,
    ROLE_GUEST_N,
    ROLE_HOST_O,
    ROLE_HOST_SI,
    _cell_from_lengths_angles,
    compute_mic_distances,
    segment_host_guest,
)
from src.data.splits import (
    canonicalize_smiles,
    compute_bemis_murcko_scaffold,
    generate_and_save_frozen_splits,
    load_frozen_splits,
    make_pair_key,
)


def _bruteforce_periodic_distances(pos: np.ndarray, cell: np.ndarray, r: int = 2) -> np.ndarray:
    """独立暴力参考实现：遍历 [-r, r]^3 共 (2r+1)^3 个整数周期镜像求最短欧氏距离。"""
    n = pos.shape[0]
    inv_cell = np.linalg.inv(cell)
    frac = pos @ inv_cell
    frac = frac - np.floor(frac)
    pos_wrapped = frac @ cell
    shifts = np.array(list(itertools.product(range(-r, r + 1), repeat=3)), dtype=np.float64)
    shift_cart = shifts @ cell  # [M, 3]

    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            diffs = (pos_wrapped[j] - pos_wrapped[i])[None, :] + shift_cart
            out[i, j] = float(np.min(np.linalg.norm(diffs, axis=1)))
    return out


def test_py_compile_all() -> None:
    targets = sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(
        (REPO_ROOT / "scripts").rglob("*.py")
    )
    assert len(targets) >= 10
    for pf in targets:
        py_compile.compile(str(pf), doraise=True)
    print(f"[PASS] py_compile 零语法错误，共检查 {len(targets)} 个 Python 文件")


def test_small_cell_mic_exactness_and_symmetry() -> None:
    """验证 1：小晶胞（7.5 Å 正交与三斜）下 MIC 跨界距离与暴力参考完全一致且严格对称。"""
    rng = np.random.default_rng(123)

    # 1A. 边长 7.5 Å 正交小单胞（7.5 < 2 * r_c = 16.0 Å）
    cell_cubic = np.diag([7.5, 7.5, 7.5])
    # 刻意在晶胞相对边界放置一对主客体原子（x=0.3 与 x=7.1，跨界最短距离应为 0.7 Å 而非 6.8 Å）
    pos_host = np.array(
        [
            [0.3, 3.75, 3.75],   # Host-Si 紧邻 x=0 晶面
            [1.91, 3.75, 3.75],  # Host-O (d_Si-O = 1.61 Å)
            [0.3, 5.36, 3.75],   # Host-O (d_Si-O = 1.61 Å)
            [0.3, 3.75, 5.36],   # Host-O (d_Si-O = 1.61 Å)
            [6.19, 3.75, 3.75],  # Host-O (跨 x=0 周期面与 Si 相距 1.61 Å!)
        ],
        dtype=np.float64,
    )
    # 客体原子靠近 x=7.1 晶面（跨界与 x=0.3 处 Host-Si 仅相距 0.7 Å，与 x=1.91 处 Host-O 相距 2.31 Å）
    pos_guest = np.array(
        [
            [7.1, 3.75, 3.75],   # Guest-N+ (与 Host-Si 跨界距 0.70 Å)
            [5.61, 3.75, 3.75],  # Guest-C
            [7.1, 2.26, 3.75],   # Guest-C
            [7.1, 3.75, 2.26],   # Guest-C
            [7.1, 5.24, 3.75],   # Guest-C
        ],
        dtype=np.float64,
    )
    pos_all = np.vstack([pos_host, pos_guest])
    z_all = np.array([14, 8, 8, 8, 8, 7, 6, 6, 6, 6], dtype=np.int64)

    dist_mic, vec_mic = compute_mic_distances(pos_all, cell_cubic, image_range=1)
    dist_ref = _bruteforce_periodic_distances(pos_all, cell_cubic, r=2)

    err_cubic = float(np.max(np.abs(dist_mic - dist_ref)))
    sym_err_cubic = float(np.max(np.abs(dist_mic - dist_mic.T)))
    assert err_cubic < 1e-12, f"7.5 Å 立方小单胞 MIC 误差过大: {err_cubic}"
    assert sym_err_cubic == 0.0, f"MIC 距离矩阵不严格对称: {sym_err_cubic}"
    # 明确核验跨界距离：Host-Si(0) 与 Guest-N(5) 应为 0.70 Å，Host-Si(0) 与跨界 Host-O(4) 应为 1.61 Å
    assert math.isclose(dist_mic[0, 5], 0.70, abs_tol=1e-12)
    assert math.isclose(dist_mic[5, 0], 0.70, abs_tol=1e-12)
    assert math.isclose(dist_mic[0, 4], 1.61, abs_tol=1e-12)
    assert np.allclose(np.linalg.norm(vec_mic, axis=-1), dist_mic, atol=1e-12)

    # 1B. 边长 7.5 × 7.8 × 7.2 Å 非正交三斜小单胞（α=78°, β=84°, γ=68°）
    cell_triclinic = _cell_from_lengths_angles(7.5, 7.8, 7.2, 78.0, 84.0, 68.0)
    frac_rand = rng.uniform(0.0, 1.0, size=(30, 3))
    pos_tri = frac_rand @ cell_triclinic
    dist_tri, vec_tri = compute_mic_distances(pos_tri, cell_triclinic, image_range=1)
    dist_tri_ref = _bruteforce_periodic_distances(pos_tri, cell_triclinic, r=2)
    err_tri = float(np.max(np.abs(dist_tri - dist_tri_ref)))
    sym_err_tri = float(np.max(np.abs(dist_tri - dist_tri.T)))
    assert err_tri < 1e-12, f"三斜小单胞 MIC 误差过大: {err_tri}"
    assert sym_err_tri == 0.0, f"三斜小单胞 MIC 不对称: {sym_err_tri}"

    # 1C. 完整建图验证 HG / GH 跨界通道对称性与双截断约束
    builder = MICGraphBuilder(rc_hh=5.0, rc_gg=5.0, rc_hg=8.0, rc_gh=8.0)
    g = builder.build_from_arrays(z_all, pos_all, cell_cubic, smiles="C[N+](C)(C)C", zeolite_code="SMALL75")
    ei = g["edge_index"]
    ed = g["edge_dist"]
    ev = g["edge_vec"]
    er = g["edge_regime"]

    assert np.allclose(np.linalg.norm(ev, axis=-1), ed, atol=1e-5)
    assert np.all(ed[er == REGIME_HH] < 5.0)
    assert np.all(ed[er == REGIME_GG] < 5.0)
    assert np.all(ed[er == REGIME_HG] < 8.0)
    assert np.all(ed[er == REGIME_GH] < 8.0)

    # 验证每一条 HG 边 (guest->host) 均有严格等距的反向 GH 边 (host->guest)
    hg_map = {(int(ei[0, e]), int(ei[1, e])): float(ed[e]) for e in np.flatnonzero(er == REGIME_HG)}
    gh_map = {(int(ei[1, e]), int(ei[0, e])): float(ed[e]) for e in np.flatnonzero(er == REGIME_GH)}
    assert hg_map.keys() == gh_map.keys() and len(hg_map) > 0
    for k in hg_map:
        assert math.isclose(hg_map[k], gh_map[k], abs_tol=1e-6)
    assert math.isclose(float(g["xi_clash"][0]), 0.70, abs_tol=1e-5)

    print(
        f"[PASS] 小晶胞 (7.5 Å 正交与三斜) MIC 精确性与对称性通过: "
        f"max_err_cubic={err_cubic:.2e}, max_err_triclinic={err_tri:.2e}, "
        f"HG/GH 对称边数={len(hg_map)}"
    )


def test_oxygen_guest_and_clash_segmentation() -> None:
    """验证 2：含氧 OSDA 的氧原子与穿模客体氢不被误判为分子筛骨架桥氧。"""
    cell = np.diag([14.0, 14.0, 14.0])
    # 骨架：1 个 SiO4 四面体单元位于 x ≈ 2.0
    host_z = [14, 8, 8, 8, 8]
    host_pos = [
        [2.0, 7.0, 7.0],
        [3.61, 7.0, 7.0],
        [1.46, 8.51, 7.0],
        [1.46, 6.24, 8.31],
        [1.46, 6.24, 5.69],
    ]
    # 客体：含氧季铵盐（季铵 N+ + 4 个 C + 1 个客体醚/醇氧 Guest-O + 1 个刻意靠近 Host-O 的位阻穿模 H）
    guest_z = [7, 6, 6, 6, 6, 8, 1]
    guest_pos = [
        [7.5, 7.0, 7.0],   # Guest-N+ (四配位)
        [6.01, 7.0, 7.0],  # Guest-C1 (d_N-C = 1.49)
        [8.99, 7.0, 7.0],  # Guest-C2 (d_N-C = 1.49)
        [7.5, 8.49, 7.0],  # Guest-C3 (d_N-C = 1.49)
        [7.5, 5.51, 7.0],  # Guest-C4 (d_N-C = 1.49)
        [10.42, 7.0, 7.0], # Guest-O  (与 Guest-C2 成键 1.43 Å，绝不可被判为 Host-O!)
        [4.75, 7.0, 7.0],  # Guest-H  (与 Guest-C1 成键 1.26 Å，同时与 Host-O 仅距 1.14 Å 模拟位阻穿模!)
    ]
    z_all = np.array(host_z + guest_z, dtype=np.int64)
    pos_all = np.array(host_pos + guest_pos, dtype=np.float64)

    dist, _ = compute_mic_distances(pos_all, cell)
    seg = segment_host_guest(z_all, dist)

    expected_roles = np.array(
        [
            ROLE_HOST_SI, ROLE_HOST_O, ROLE_HOST_O, ROLE_HOST_O, ROLE_HOST_O,
            ROLE_GUEST_N, ROLE_GUEST_HEAVY, ROLE_GUEST_HEAVY, ROLE_GUEST_HEAVY, ROLE_GUEST_HEAVY,
            ROLE_GUEST_HEAVY, ROLE_GUEST_H,
        ],
        dtype=np.int64,
    )
    assert np.array_equal(seg["atom_role"], expected_roles), (
        f"角色分割错误: got {seg['atom_role'].tolist()} vs expected {expected_roles.tolist()}"
    )
    assert seg["n_si"] == 1 and seg["n_osda_inferred"] == 1

    builder = MICGraphBuilder()
    g = builder.build_from_arrays(z_all, pos_all, cell, smiles="C[N+](C)(C)CO", zeolite_code="CHA")
    # 确认四配位季铵 N+ 形式电荷为 +1.0
    assert math.isclose(float(g["chem_feat"][5, 1]), 1.0, abs_tol=1e-6)
    print("[PASS] 含氧 OSDA 氧原子切分与位阻穿模 H 免疫校验 100% 准确 (N+ 形式电荷=+1.0)")


def test_zero_leakage_pair_level_splits() -> None:
    """验证 3：多装载度/多构象重复配对下，三种划分在 train/val/test 间严格零配对重叠。"""
    zeolites = ["CHA", "AEI", "MFI", "BEA", "LTA", "STT", "AFX", "ERI", "LEV", "MOR", "FER", "RTH"]
    osdas = [
        "C[N+](C)(C)C12CC3CC(CC(C3)C1)C2",
        "CC1CC(C)C[N+](C)(C)C1",
        "CC[N+](CC)(CC)CC",
        "CCC[N+](CCC)(CCC)CCC",
        "C[N+]1(C)CCOCC1",
        "CC[N+]1(CC)CCOCC1",
        "C[N+]1(C)CCCC1",
        "C[N+]1(C)CCCCC1",
        "C1CC[N+]2(C1)CCCC2",
        "C[N+]12CCC(CC1)CC2",
        "Cn1cc[n+](C)c1",
        "C[N+](C)(C)Cc1ccccc1",
    ]

    # 每个 (zeolite, osda) 配对故意插入 5 条不同装载度/构象记录，检验防泄露铁律
    records = []
    idx = 0
    for zc in zeolites:
        for smi in osdas:
            for pose_i in range(5):
                records.append(
                    {
                        "sample_id": f"pair_{idx:05d}",
                        "zeolite_code": zc,
                        "smiles": smi,
                        "loading": (pose_i % 3) + 1,
                        "pose_id": pose_i,
                    }
                )
                idx += 1

    with tempfile.TemporaryDirectory() as td:
        split_json = Path(td) / "splits_frozen_seed42.json"
        payload = generate_and_save_frozen_splits(records, split_json, ratios=(0.8, 0.1, 0.1), seed=42)
        reloaded = load_frozen_splits(split_json)
        assert reloaded["metadata"]["num_samples"] == len(records)

        for proto in ("random", "osda_scaffold", "zeolite_topology"):
            sp = reloaded["splits"][proto]
            assert len(sp["train"]) > 0 and len(sp["val"]) > 0 and len(sp["test"]) > 0
            # 独立复核零配对重叠
            pair_sets = {}
            scaf_sets = {}
            zeo_sets = {}
            for part in ("train", "val", "test"):
                pair_sets[part] = {
                    make_pair_key(records[i]["zeolite_code"], canonicalize_smiles(records[i]["smiles"]))
                    for i in sp[part]
                }
                scaf_sets[part] = {
                    compute_bemis_murcko_scaffold(records[i]["smiles"]) for i in sp[part]
                }
                zeo_sets[part] = {records[i]["zeolite_code"] for i in sp[part]}

            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                assert len(pair_sets[a] & pair_sets[b]) == 0, f"{proto}: {a}∩{b} 存在配对重叠！"
                if proto == "osda_scaffold":
                    assert len(scaf_sets[a] & scaf_sets[b]) == 0, f"osda_scaffold: {a}∩{b} 骨架泄露！"
                if proto == "zeolite_topology":
                    assert len(zeo_sets[a] & zeo_sets[b]) == 0, f"zeolite_topology: {a}∩{b} 拓扑泄露！"

        print(
            "[PASS] 三种配对级划分均严格零配对重叠 | "
            f"random={payload['verification']['random']['counts']}, "
            f"scaffold={payload['verification']['osda_scaffold']['counts']}, "
            f"zeolite={payload['verification']['zeolite_topology']['counts']}"
        )


def test_offline_generator_lmdb_perturbation_and_collate() -> None:
    """验证 4：离线物理数据生成、参考脚本字段对齐、刚体微扰键长守恒与 LMDB/Collate 全链路。"""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 4A. 生成 80 个离线物理复合物及微型虚拟库
        manifest_path = generate_offline_smoke_dataset(tmp / "offline_osdb", num_samples=80, seed=42)
        zb_csv = generate_offline_zeobind_smoke_smiles(tmp / "zb_smoke.csv", num_molecules=100, seed=42)
        assert zb_csv.exists()

        # 4B. 校验 scripts/export_reference_zeoformer.py 跨格式与单位换算
        aligned_path = tmp / "aligned.jsonl"
        stats = convert_records(manifest_path, aligned_path, energy_unit="kj_mol", max_records=60)
        assert stats["written"] == 60

        # 4C. 构建 MIC 图并检查零 NaN/Inf
        builder = MICGraphBuilder()
        graphs = []
        with aligned_path.open("r", encoding="utf-8") as fh:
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
                assert np.all(np.isfinite(g["chem_feat"]))
                assert np.all(np.isfinite(g["edge_dist"]))
                assert np.all(np.isfinite(g["xi_clash"]))
                # 核验每个离线样本均精确切分为 3*n_si 个骨架原子（SiO2）与 1 个完整客体连通分量
                n_host_atoms = int(np.sum(~g["is_guest"]))
                assert n_host_atoms == 3 * int(rec["n_si"]), (
                    f"{rec['sample_id']}: 骨架原子数异常 {n_host_atoms} != {3 * int(rec['n_si'])}"
                )
                g_cids = np.unique(g["guest_comp_ids"][g["is_guest"]])
                assert len(g_cids) == 1, f"{rec['sample_id']}: 客体应为 1 个完整分子，实得 {len(g_cids)}"
                graphs.append(g)

        mean_d_min = float(np.mean([g["xi_clash"][0] for g in graphs]))
        assert 2.0 <= mean_d_min <= 4.0, f"离线弛豫样本跨界最近邻均值异常: {mean_d_min:.3f} Å"

        # 4D. 校验 RigidBodyPosePerturber：骨架严格不动 + 客体分子内 GG 键长守恒 + 主客体跨界距离变化
        perturber = RigidBodyPosePerturber(
            max_trans_angstrom=0.35, max_rot_deg=12.0, clash_prob=0.0, graph_builder=builder
        )
        g0 = graphs[0]
        g_pert = perturber.perturb(g0, rng=np.random.default_rng(7))

        is_host = ~g0["is_guest"]
        assert np.allclose(g0["pos"][is_host], g_pert["pos"][is_host], atol=1e-6), "刚体微扰不应移动骨架原子！"

        # 客体分子内全部共价键长（d < 2.0 Å）与展开欧氏成对距离在刚体旋转平移下严格不变
        from src.data.lmdb_dataset import _unwrap_component_fractional

        d0, _ = compute_mic_distances(g0["pos"], g0["cell"])
        dp, _ = compute_mic_distances(g_pert["pos"], g_pert["cell"])
        g_idx = np.flatnonzero(g0["is_guest"])
        assert len(np.unique(g0["guest_comp_ids"][g_idx])) == 1, "单客体分子应为单一连通分量"

        d0_gg = d0[np.ix_(g_idx, g_idx)]
        dp_gg = dp[np.ix_(g_idx, g_idx)]
        cov_mask = (d0_gg > 0.4) & (d0_gg < 2.0)
        gg_cov_diff = float(np.max(np.abs(d0_gg[cov_mask] - dp_gg[cov_mask])))
        assert gg_cov_diff < 1e-4, f"刚体微扰破坏了客体共价键长: max_cov_diff={gg_cov_diff}"

        inv_cell = np.linalg.inv(np.asarray(g0["cell"], dtype=np.float64))
        f0 = (np.asarray(g0["pos"][g_idx], dtype=np.float64) @ inv_cell) % 1.0
        fp = (np.asarray(g_pert["pos"][g_idx], dtype=np.float64) @ inv_cell) % 1.0
        u0 = _unwrap_component_fractional(f0, np.asarray(g0["cell"], dtype=np.float64))
        up = _unwrap_component_fractional(fp, np.asarray(g0["cell"], dtype=np.float64))
        pair0 = np.linalg.norm(u0[:, None, :] - u0[None, :, :], axis=-1)
        pairp = np.linalg.norm(up[:, None, :] - up[None, :, :], axis=-1)
        gg_diff = float(np.max(np.abs(pair0 - pairp)))
        assert gg_diff < 1e-4, f"刚体微扰破坏了客体展开刚体几何: max_diff={gg_diff}"

        h_idx = np.flatnonzero(is_host)
        hg_diff = float(np.max(np.abs(d0[np.ix_(h_idx, g_idx)] - dp[np.ix_(h_idx, g_idx)])))
        assert hg_diff > 1e-2, f"刚体微扰未改变主客体相对位姿: max_hg_diff={hg_diff}"

        # 4E. 单构象 LMDB 读写 + DataLoader Collate
        single_lmdb = write_single_lmdb(graphs, tmp / "smoke_single.lmdb")
        ds_single = SingleConformerLMDBDataset(single_lmdb, prefer_pyg=False)
        try:
            assert len(ds_single) == 60
            loader = DataLoader(ds_single, batch_size=8, shuffle=False, collate_fn=collate_single_graphs)
            batch = next(iter(loader))
            assert batch.num_graphs == 8
            assert batch.xi_clash.shape == (8, 2)
            assert batch.y_osda.shape == (8,) and batch.y_si.shape == (8,)
            assert batch.chem_feat.shape[1] == 8
        finally:
            ds_single.close()

        # 4F. 多构象变长集合（动态子采样 K ∈ [3, 5]）+ 预构建多构象 LMDB + Collate
        ds_set_dyn = MultiConformerSetLMDBDataset(
            single_lmdb,
            k_poses=5,
            k_min_subsample=3,
            k_max_subsample=5,
            perturber=perturber,
            deterministic_seed=42,
            prefer_pyg=False,
        )
        try:
            items = [ds_set_dyn[i] for i in range(4)]
            set_batch = collate_multi_conformer_sets(items)
            bsz = 4
            k_max = int(set_batch.set_sizes.max().item())
            total_k = int(set_batch.set_sizes.sum().item())
            assert set_batch.num_graphs == total_k
            assert set_batch.set_batch_idx.shape == (total_k,)
            assert set_batch.set_mask.shape == (bsz, k_max)
            assert int(set_batch.set_mask.sum().item()) == total_k
            assert set_batch.set_y_osda.shape == (bsz,) and set_batch.set_y_si.shape == (bsz,)
        finally:
            ds_set_dyn.close()

        # 预构建多构象集合 LMDB 测试
        prebuilt_sets = [
            {
                "pair_key": f"{g['zeolite_code']}||{g['smiles']}",
                "zeolite_code": g["zeolite_code"],
                "smiles": g["smiles"],
                "y_osda": float(g["y_osda"]),
                "y_si": float(g["y_si"]),
                "n_osda": float(g["n_osda"]),
                "n_si": float(g["n_si"]),
                "poses": [g] + [perturber.perturb(g, rng=np.random.default_rng(100 + k)) for k in range(4)],
            }
            for g in graphs[:6]
        ]
        mp_lmdb = write_multi_pose_lmdb(prebuilt_sets, tmp / "multi_pose_k5.lmdb")
        ds_mp = MultiConformerSetLMDBDataset(mp_lmdb, k_poses=5, deterministic_seed=0, prefer_pyg=False)
        try:
            assert len(ds_mp) == 6
            mp_batch = collate_multi_conformer_sets([ds_mp[0], ds_mp[1], ds_mp[2]])
            assert mp_batch.num_graphs == 15
            assert mp_batch.set_mask.shape == (3, 5)
            assert bool(torch.all(mp_batch.set_mask))
        finally:
            ds_mp.close()

    print(
        f"[PASS] 离线物理验证集、刚体微扰 (GG 误差={gg_diff:.2e} Å, HG 变化={hg_diff:.3f} Å) "
        "与单/多构象 LMDB 批整理全链路通过"
    )


if __name__ == "__main__":
    test_py_compile_all()
    test_small_cell_mic_exactness_and_symmetry()
    test_oxygen_guest_and_clash_segmentation()
    test_zero_leakage_pair_level_splits()
    test_offline_generator_lmdb_perturbation_and_collate()
    print("\n=== ALL PHASE 2 DATA PIPELINE CHECKS PASSED ===")
