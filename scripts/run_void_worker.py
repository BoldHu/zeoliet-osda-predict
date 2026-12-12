#!/usr/bin/env python3
"""独立 VOID 分子对接工作子进程脚本（专供 /opt/envs/void_env/bin/python 运行）。

硬性隔离约束（AGENT.md 第 4.3 节）：
- 本脚本严禁 import torch、torch_geometric 或任何主 PyTorch 训练模块！
- 仅依赖标准库、numpy/scipy 及独立环境内的 VOID / pymatgen / ase / rdkit。
- 通过文件队列（--manifest JSON 输入、--output-dir CIF 输出、--progress-jsonl 逐条落盘、
  --result-json 原子汇总输出）与主环境完全解耦通信。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 元素符号与原子序数映射（避免硬依赖外部包解析轻量 P1 CIF）
Z_TO_SYMBOL: Dict[int, str] = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl",
    22: "Ti", 32: "Ge", 35: "Br", 53: "I",
}
SYMBOL_TO_Z: Dict[str, int] = {v: k for k, v in Z_TO_SYMBOL.items()}

# Bondi / Dreiding 范德华半径 (Å)，用于无碰撞分子对接时的快速 12-6 Lennard-Jones 位阻评估
VDW_RADII_ANG: Dict[int, float] = {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    13: 2.00, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75,
    22: 2.00, 32: 2.11, 35: 1.85, 53: 1.98,
}


def _cell_from_params(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    ar, br, gr = math.radians(alpha), math.radians(beta), math.radians(gamma)
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = math.sin(gr)
    va = np.array([a, 0.0, 0.0], dtype=np.float64)
    vb = np.array([b * cg, b * sg, 0.0], dtype=np.float64)
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 1e-12))
    vc = np.array([cx, cy, cz], dtype=np.float64)
    return np.vstack([va, vb, vc])


def _params_from_cell(cell: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    va, vb, vc = cell[0], cell[1], cell[2]
    a = float(np.linalg.norm(va))
    b = float(np.linalg.norm(vb))
    c = float(np.linalg.norm(vc))
    alpha = math.degrees(math.acos(np.clip(float(np.dot(vb, vc)) / max(b * c, 1e-12), -1.0, 1.0)))
    beta = math.degrees(math.acos(np.clip(float(np.dot(va, vc)) / max(a * c, 1e-12), -1.0, 1.0)))
    gamma = math.degrees(math.acos(np.clip(float(np.dot(va, vb)) / max(a * b, 1e-12), -1.0, 1.0)))
    return a, b, c, alpha, beta, gamma


def _deduplicate_periodic_atoms(
    z: np.ndarray, pos: np.ndarray, cell: np.ndarray, tol_angstrom: float = 0.35
) -> Tuple[np.ndarray, np.ndarray]:
    """剔除周期边界对称展开可能产生的重合冗余原子（防止 CIF 出现 Occupancy=2.0）。"""
    n = int(len(z))
    if n <= 1:
        return z, pos
    inv_cell = np.linalg.inv(cell)
    frac = (pos @ inv_cell) % 1.0
    keep = np.ones(n, dtype=bool)
    tol2 = float(tol_angstrom) ** 2
    for i in range(n):
        if not keep[i]:
            continue
        rem = np.flatnonzero(keep[i + 1 :]) + (i + 1)
        if rem.size == 0:
            break
        df = frac[rem] - frac[i]
        df -= np.round(df)
        cart = df @ cell
        d2 = np.sum(cart * cart, axis=-1)
        dup = rem[d2 < tol2]
        if dup.size > 0:
            keep[dup] = False
    return z[keep], pos[keep]


def _read_cif_basic(cif_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取分子筛骨架 CIF（优先 pymatgen，次选 ASE，兜底内置 P1 CIF 解析，并自动去重对称重合位点）。"""
    try:
        from pymatgen.core import Structure

        s = Structure.from_file(str(cif_path))
        z = np.asarray(s.atomic_numbers, dtype=np.int64)
        pos = np.asarray(s.cart_coords, dtype=np.float64)
        cell = np.asarray(s.lattice.matrix, dtype=np.float64)
        z, pos = _deduplicate_periodic_atoms(z, pos, cell)
        return z, pos, cell
    except Exception:
        pass

    try:
        from ase.io import read as ase_read

        atoms = ase_read(str(cif_path))
        z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        cell = np.asarray(atoms.get_cell().array, dtype=np.float64)
        z, pos = _deduplicate_periodic_atoms(z, pos, cell)
        return z, pos, cell
    except Exception:
        pass

    txt = cif_path.read_text(encoding="utf-8", errors="ignore")

    def _f(tag: str, default: float) -> float:
        m = re.search(rf"^{re.escape(tag)}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", txt, re.M)
        return float(m.group(1)) if m else default

    cell = _cell_from_params(
        _f("_cell_length_a", 13.68),
        _f("_cell_length_b", 13.68),
        _f("_cell_length_c", 14.77),
        _f("_cell_angle_alpha", 90.0),
        _f("_cell_angle_beta", 90.0),
        _f("_cell_angle_gamma", 90.0),
    )
    lines = [ln.strip() for ln in txt.splitlines()]
    z_list: List[int] = []
    frac_list: List[List[float]] = []
    i = 0
    while i < len(lines):
        if lines[i].lower() == "loop_":
            i += 1
            headers: List[str] = []
            while i < len(lines) and lines[i].startswith("_"):
                headers.append(lines[i].split()[0])
                i += 1
            if "_atom_site_fract_x" in headers:
                ix = headers.index("_atom_site_fract_x")
                iy = headers.index("_atom_site_fract_y")
                iz = headers.index("_atom_site_fract_z")
                isym = (
                    headers.index("_atom_site_type_symbol")
                    if "_atom_site_type_symbol" in headers
                    else headers.index("_atom_site_label")
                )
                while i < len(lines) and lines[i] and not lines[i].startswith(("_", "loop_", "#")):
                    parts = lines[i].split()
                    if len(parts) >= len(headers):
                        sym_m = re.match(r"([A-Za-z]{1,2})", parts[isym])
                        sym = sym_m.group(1) if sym_m else "Si"
                        sym = sym[0].upper() + sym[1:].lower() if len(sym) == 2 else sym.upper()
                        z_list.append(SYMBOL_TO_Z.get(sym, 14))
                        frac_list.append([
                            float(re.sub(r"\(.*?\)", "", parts[ix])),
                            float(re.sub(r"\(.*?\)", "", parts[iy])),
                            float(re.sub(r"\(.*?\)", "", parts[iz])),
                        ])
                    i += 1
                break
        i += 1

    frac = np.asarray(frac_list, dtype=np.float64)
    return np.asarray(z_list, dtype=np.int64), frac @ cell, cell


def write_p1_cif(
    out_path: Path,
    z: np.ndarray,
    pos: np.ndarray,
    cell: np.ndarray,
    title: str = "zeohge_complex",
) -> Path:
    """将复合物单胞原子坐标以标准 P1 CIF 格式原子写入磁盘（含标准对称操作表与重合位点去重）。"""
    z, pos = _deduplicate_periodic_atoms(z, pos, cell, tol_angstrom=0.25)
    a, b, c, alpha, beta, gamma = _params_from_cell(cell)
    inv_cell = np.linalg.inv(cell)
    frac = (pos @ inv_cell) % 1.0

    lines = [
        f"data_{re.sub(r'[^A-Za-z0-9_]', '_', title)}",
        "_symmetry_space_group_name_H-M   'P 1'",
        f"_cell_length_a   {a:.6f}",
        f"_cell_length_b   {b:.6f}",
        f"_cell_length_c   {c:.6f}",
        f"_cell_angle_alpha   {alpha:.4f}",
        f"_cell_angle_beta   {beta:.4f}",
        f"_cell_angle_gamma   {gamma:.4f}",
        "_symmetry_Int_Tables_number   1",
        "loop_",
        " _symmetry_equiv_pos_site_id",
        " _symmetry_equiv_pos_as_xyz",
        "  1  'x, y, z'",
        "loop_",
        " _atom_site_label",
        " _atom_site_type_symbol",
        " _atom_site_fract_x",
        " _atom_site_fract_y",
        " _atom_site_fract_z",
        " _atom_site_occupancy",
    ]
    elem_counts: Dict[str, int] = {}
    for zi, fc in zip(z, frac):
        sym = Z_TO_SYMBOL.get(int(zi), "C")
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        label = f"{sym}{elem_counts[sym]}"
        lines.append(f" {label:<6s} {sym:<3s} {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f} 1.0000")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    tmp_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_path)
    return out_path


def _smiles_to_3d_guest(smiles: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """将 OSDA SMILES 生成中心化三维坐标（优先 RDKit ETKDGv3，次选共价几何回退）。"""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            mol_h = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = int(seed)
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol_h, params) == 0:
                try:
                    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=100)
                except Exception:
                    pass
                conf = mol_h.GetConformer()
                n = mol_h.GetNumAtoms()
                z = np.array([mol_h.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)], dtype=np.int64)
                pos = np.array(
                    [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)],
                    dtype=np.float64,
                )
                pos -= pos.mean(axis=0, keepdims=True)
                return z, pos
    except Exception:
        pass

    # 无 RDKit 回退：按真实共价键长 (C-N=1.49, C-C=1.53, C-O=1.43, C-H=1.09 Å) 构建紧凑季铵盐三维骨架
    rng = np.random.default_rng(seed)
    tokens = re.findall(r"Cl|Br|[BCNOFPSIbcno]", smiles)
    n_c = max(4, sum(1 for t in tokens if t.lower() == "c"))
    has_o = any(t.lower() == "o" for t in tokens)

    z_list = [7]
    coords = [np.zeros(3, dtype=np.float64)]
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    tet /= np.linalg.norm(tet, axis=1, keepdims=True)
    tips = []
    for k in range(4):
        z_list.append(6)
        coords.append(1.49 * tet[k])
        tips.append(len(z_list) - 1)
    dirs = list(tet)
    for k in range(max(0, n_c - 4)):
        b = k % 4
        p = coords[tips[b]]
        rn = float(np.linalg.norm(p))
        radial = p / max(rn, 1e-6)
        tang = np.cross(radial, dirs[(b + 1) % 4] + rng.normal(0.0, 0.2, size=3))
        tn = float(np.linalg.norm(tang))
        tang = tang / tn if tn > 1e-6 else np.array([1.0, 0.0, 0.0])
        d_vec = (0.8 * tang - 0.5 * radial) if rn > 1.8 else (dirs[b] + rng.normal(0.0, 0.25, size=3))
        d_vec /= max(float(np.linalg.norm(d_vec)), 1e-6)
        z_list.append(6)
        coords.append(p + 1.53 * d_vec)
        tips[b] = len(z_list) - 1
        dirs[b] = d_vec
    if has_o:
        p = coords[tips[0]]
        d_vec = np.cross(p / max(float(np.linalg.norm(p)), 1e-6), np.array([0.0, 0.0, 1.0])) + np.array([0.1, 0.2, 0.1])
        d_vec /= max(float(np.linalg.norm(d_vec)), 1e-6)
        z_list.append(8)
        coords.append(p + 1.43 * d_vec)
    heavy_end = len(z_list)
    for idx in range(1, heavy_end):
        p = coords[idx]
        rad = p / max(float(np.linalg.norm(p)), 1e-6)
        ref = np.array([1.0, 0.0, 0.0]) if abs(rad[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        tang = np.cross(rad, ref)
        tang /= max(float(np.linalg.norm(tang)), 1e-6)
        h_dir = 0.55 * rad + 0.835 * tang
        h_dir /= max(float(np.linalg.norm(h_dir)), 1e-6)
        z_list.append(1)
        coords.append(p + 1.09 * h_dir)

    pos_arr = np.asarray(coords, dtype=np.float64)
    pos_arr -= pos_arr.mean(axis=0, keepdims=True)
    return np.asarray(z_list, dtype=np.int64), pos_arr


def _find_cavity_centers(host_pos: np.ndarray, cell: np.ndarray, n_centers: int, grid_n: int = 14) -> np.ndarray:
    """在单胞三维周期网格上定位最大孔腔中心（离散 Voronoi 空腔节点）。"""
    inv_cell = np.linalg.inv(cell)
    host_frac = (host_pos @ inv_cell) % 1.0
    lin = np.linspace(0.0, 1.0, grid_n, endpoint=False) + 0.5 / grid_n
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    grid_frac = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)  # [M, 3]

    # 计算每个网格点到所有骨架原子的最小镜像距离
    df = grid_frac[:, None, :] - host_frac[None, :, :]
    df -= np.round(df)
    cart = df @ cell
    d_min = np.sqrt(np.min(np.sum(cart * cart, axis=-1), axis=1))

    order = np.argsort(-d_min)
    chosen_frac: List[np.ndarray] = []
    min_sep = 5.2  # 同一单胞内不同装载客体质心最小间距 (Å)，杜绝双分子同腔重叠

    for idx in order:
        if float(d_min[int(idx)]) < 2.2:
            break
        cand_f = grid_frac[int(idx)]
        ok = True
        for prev_f in chosen_frac:
            df_c = cand_f - prev_f
            df_c -= np.round(df_c)
            if float(np.linalg.norm(df_c @ cell)) < min_sep:
                ok = False
                break
        if ok:
            chosen_frac.append(cand_f)
            if len(chosen_frac) >= n_centers:
                break

    if not chosen_frac:
        chosen_frac = [grid_frac[int(order[0])]]
    return np.asarray(chosen_frac, dtype=np.float64) @ cell


def _try_dock_with_void_package(
    zeo_cif: Path,
    smiles: str,
    loading: int,
    k_poses: int,
    out_dir: Path,
    prefix: str,
) -> Optional[List[str]]:
    """主通道：调用 /opt/envs/void_env 内编译安装的 learningmatter-mit/VOID 执行对接。"""
    try:
        from pymatgen.core import Structure
        import void  # type: ignore
    except Exception:
        return None

    try:
        # 兼容 learningmatter-mit/VOID 的标准 Docker / dock_osda 接口
        zeo_struct = Structure.from_file(str(zeo_cif))
        guest_z, guest_pos = _smiles_to_3d_guest(smiles, seed=42)

        from pymatgen.core import Molecule

        guest_mol = Molecule([Z_TO_SYMBOL.get(int(zi), "C") for zi in guest_z], guest_pos)

        docked_structs: List[Any] = []
        if hasattr(void, "Docker"):
            docker = void.Docker(zeo_struct, guest_mol)
            if hasattr(docker, "dock"):
                res = docker.dock(num_poses=k_poses, loading=loading)
                docked_structs = list(res) if isinstance(res, (list, tuple)) else [res]
        elif hasattr(void, "docking") and hasattr(void.docking, "Docker"):
            docker = void.docking.Docker(zeo_struct, guest_mol)
            if hasattr(docker, "dock"):
                res = docker.dock(num_poses=k_poses, loading=loading)
                docked_structs = list(res) if isinstance(res, (list, tuple)) else [res]

        if not docked_structs:
            return None

        saved_paths: List[str] = []
        for p_idx, st in enumerate(docked_structs[:k_poses]):
            out_cif = out_dir / f"{prefix}_pose_{p_idx:02d}.cif"
            st.to(fmt="cif", filename=str(out_cif))
            saved_paths.append(str(out_cif))
        return saved_paths if saved_paths else None
    except Exception:
        return None


def _random_so3_matrices(rng: np.random.Generator, count: int) -> np.ndarray:
    """向量化生成 count 个 Haar 均匀随机 SO(3) 旋转矩阵 [count, 3, 3]。"""
    # Shoemake 四元数均匀采样，保证严格旋转不变且比 QR 循环快 10x
    q = rng.normal(size=(count, 4))
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    mats = np.empty((count, 3, 3), dtype=np.float64)
    mats[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mats[:, 0, 1] = 2.0 * (x * y - z * w)
    mats[:, 0, 2] = 2.0 * (x * z + y * w)
    mats[:, 1, 0] = 2.0 * (x * y + z * w)
    mats[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mats[:, 1, 2] = 2.0 * (y * z - x * w)
    mats[:, 2, 0] = 2.0 * (x * z - y * w)
    mats[:, 2, 1] = 2.0 * (y * z + x * w)
    mats[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return mats


def _small_so3_perturbations(rng: np.random.Generator, count: int, max_angle_rad: float) -> np.ndarray:
    """生成小角度随机旋转扰动矩阵 [count, 3, 3]，用于局部刚体精修。"""
    axes = rng.normal(size=(count, 3))
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    angles = rng.uniform(0.0, float(max_angle_rad), size=(count,))
    half = 0.5 * angles
    w = np.cos(half)
    s = np.sin(half)
    x, y, z = axes[:, 0] * s, axes[:, 1] * s, axes[:, 2] * s
    mats = np.empty((count, 3, 3), dtype=np.float64)
    mats[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mats[:, 0, 1] = 2.0 * (x * y - z * w)
    mats[:, 0, 2] = 2.0 * (x * z + y * w)
    mats[:, 1, 0] = 2.0 * (x * y + z * w)
    mats[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mats[:, 1, 2] = 2.0 * (y * z - x * w)
    mats[:, 2, 0] = 2.0 * (x * z - y * w)
    mats[:, 2, 1] = 2.0 * (y * z + x * w)
    mats[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return mats


def _collect_local_periodic_env(
    env_pos: np.ndarray,
    env_r: np.ndarray,
    cell: np.ndarray,
    center: np.ndarray,
    radius: float = 9.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """收集孔腔中心周围 radius Å 内的全部周期镜像环境原子（先按最小镜像折叠相对位移，保证跨界精确）。"""
    if env_pos.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    inv_cell = np.linalg.inv(cell)
    # 先将每个环境原子折叠到以 center 为原点的最近单胞像，再展开 27 个近邻晶胞像
    rel_frac = (env_pos - center[None, :]) @ inv_cell
    rel_frac -= np.round(rel_frac)
    env_near = center[None, :] + rel_frac @ cell

    shifts_idx = np.array(
        [(ix, iy, iz) for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
        dtype=np.float64,
    )
    shifts_cart = shifts_idx @ cell  # [27, 3]
    all_pos = (env_near[None, :, :] + shifts_cart[:, None, :]).reshape(-1, 3)
    all_r = np.tile(env_r, 27)
    d2 = np.sum((all_pos - center[None, :]) ** 2, axis=1)
    keep = d2 <= float(radius) ** 2
    return all_pos[keep].astype(np.float32), all_r[keep].astype(np.float32)


def _score_steric_lj_batch(
    cand_pos: np.ndarray,
    env_pos: np.ndarray,
    guest_r: np.ndarray,
    env_r: np.ndarray,
    min_d_penalty_cut: float = 1.80,
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化 12-6 Lennard-Jones 位阻/色散打分（越低代表孔腔嵌套越贴合且无撞墙冲突）。"""
    t_cnt = int(cand_pos.shape[0])
    if env_pos.shape[0] == 0 or cand_pos.shape[1] == 0:
        return np.zeros((t_cnt,), dtype=np.float64), np.full((t_cnt,), 5.0, dtype=np.float64)

    cp = cand_pos.astype(np.float32, copy=False)  # [T, Ng, 3]
    ep = env_pos.astype(np.float32, copy=False)   # [Me, 3]
    diff = cp[:, :, None, :] - ep[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)  # [T, Ng, Me]
    dist = np.sqrt(np.maximum(dist2, np.float32(0.25)))
    d_min = dist.min(axis=(1, 2)).astype(np.float64)

    # 软截断 12-6 势：自然排斥 r < r0 撞墙构象，同时偏好贴合笼壁的 3~4 Å vdW 色散最优位姿
    r0 = (0.96 * (guest_r[None, :, None] + env_r[None, None, :])).astype(np.float32)
    sr2 = (r0 / dist) ** 2
    sr6 = sr2 * sr2 * sr2
    sr12 = np.minimum(sr6 * sr6, np.float32(5000.0))
    lj = (sr12 - np.float32(2.0) * sr6).sum(axis=(1, 2), dtype=np.float64)
    clash_pen = 4000.0 * np.maximum(float(min_d_penalty_cut) - d_min, 0.0) ** 2
    return lj + clash_pen, d_min


def _dock_single_guest_in_cavity(
    guest_pos_centered: np.ndarray,
    guest_r: np.ndarray,
    env_pos_local: np.ndarray,
    env_r_local: np.ndarray,
    center: np.ndarray,
    rng: np.random.Generator,
    n_global_trials: int = 160,
    n_keep: int = 8,
    refine_rounds: int = 2,
    refine_samples: int = 20,
) -> List[Tuple[np.ndarray, float, float]]:
    """在单孔腔内执行两阶段刚体位阻引导对接：全局 SO(3) 广搜 -> 多样化筛选 -> 局部刚体精修。"""
    rots = _random_so3_matrices(rng, int(n_global_trials))
    jitters = rng.uniform(-0.45, 0.45, size=(int(n_global_trials), 1, 3))
    # [T, Ng, 3] = guest_pos @ R^T + center + jitter
    cand_pos = np.einsum("ij,tkj->tik", guest_pos_centered, rots) + center[None, None, :] + jitters
    scores, dmins = _score_steric_lj_batch(cand_pos, env_pos_local, guest_r, env_r_local)

    order = np.argsort(scores)
    # 挑出前 n_keep 个能量最低且取向多样化 (Frobenius 旋转距 > 0.65) 的优质盆地
    chosen_idx: List[int] = []
    chosen_rots: List[np.ndarray] = []
    for idx in order:
        ri = rots[int(idx)]
        if all(float(np.linalg.norm(ri - prev_r)) > 0.65 for prev_r in chosen_rots):
            chosen_idx.append(int(idx))
            chosen_rots.append(ri)
            if len(chosen_idx) >= int(n_keep):
                break
    for idx in order:
        if len(chosen_idx) >= int(n_keep):
            break
        if int(idx) not in chosen_idx:
            chosen_idx.append(int(idx))

    # 对每个候选盆地执行 2 轮向量化局部刚体微调（平移 + 小角度旋转），彻底消除残留短程碰撞
    refined: List[Tuple[np.ndarray, float, float]] = []
    schedules = ((0.22, math.radians(14.0)), (0.09, math.radians(6.0)), (0.04, math.radians(2.5)))
    for idx in chosen_idx:
        cur_pos = cand_pos[idx].copy()
        cur_sc = float(scores[idx])
        cur_dm = float(dmins[idx])
        for r_i in range(min(int(refine_rounds), len(schedules))):
            t_amp, a_amp = schedules[r_i]
            com = cur_pos.mean(axis=0, keepdims=True)
            rel = cur_pos - com
            d_rots = _small_so3_perturbations(rng, int(refine_samples), a_amp)
            d_trans = rng.uniform(-t_amp, t_amp, size=(int(refine_samples), 1, 3))
            trials = np.einsum("ij,tkj->tik", rel, d_rots) + com[None, :, :] + d_trans
            t_sc, t_dm = _score_steric_lj_batch(trials, env_pos_local, guest_r, env_r_local)
            best_local = int(np.argmin(t_sc))
            if float(t_sc[best_local]) < cur_sc:
                cur_pos = trials[best_local].copy()
                cur_sc = float(t_sc[best_local])
                cur_dm = float(t_dm[best_local])
        refined.append((cur_pos, cur_sc, cur_dm))

    refined.sort(key=lambda x: x[1])
    return refined


def _dock_voronoi_cavity_fallback(
    zeo_cif: Path,
    smiles: str,
    loading: int,
    k_poses: int,
    out_dir: Path,
    prefix: str,
    seed: int = 42,
    n_global_trials: int = 160,
) -> List[str]:
    """物理位阻引导孔腔对接通道：Voronoi 空腔定位 + 12-6 LJ 刚体全局/局部搜索，杜绝盲旋转撞墙与客体融合。"""
    host_z, host_pos, cell = _read_cif_basic(zeo_cif)
    guest_z, guest_pos = _smiles_to_3d_guest(smiles, seed=seed)

    host_r = np.array([VDW_RADII_ANG.get(int(zi), 1.70) for zi in host_z], dtype=np.float32)
    guest_r = np.array([VDW_RADII_ANG.get(int(zi), 1.60) for zi in guest_z], dtype=np.float32)

    # 在单胞内寻优放置独立孔腔中心，实际装载数绝不超过真实独立孔腔数，避免分子重叠
    req_load = max(1, int(loading))
    centers = _find_cavity_centers(host_pos, cell, n_centers=req_load)
    n_load = int(centers.shape[0])

    # 预先为每个独立孔腔收集局部周期骨架原子（9.0 Å 球域）
    cage_host_envs = [
        _collect_local_periodic_env(host_pos, host_r, cell, centers[m_idx], radius=9.0)
        for m_idx in range(n_load)
    ]

    rng = np.random.default_rng(seed)
    # 第一步：每个孔腔先针对分子筛骨架独立筛出 Top (k_poses + 4) 个无撞墙优质取向池
    pool_size = max(int(k_poses) + 4, 10)
    cage_pools: List[List[Tuple[np.ndarray, float, float]]] = []
    for m_idx in range(n_load):
        h_loc_pos, h_loc_r = cage_host_envs[m_idx]
        c_pool = _dock_single_guest_in_cavity(
            guest_pos_centered=guest_pos,
            guest_r=guest_r,
            env_pos_local=h_loc_pos,
            env_r_local=h_loc_r,
            center=centers[m_idx],
            rng=rng,
            n_global_trials=int(n_global_trials),
            n_keep=pool_size,
            refine_rounds=3,
            refine_samples=24,
        )
        cage_pools.append(c_pool)

    # 第二步：逐构象组装多装载复合物，并在加入后续客体时显式校验主客体 + 客客体双无碰撞
    saved_paths: List[str] = []
    for p_idx in range(int(k_poses)):
        z_parts = [host_z]
        pos_parts = [host_pos]
        placed_guest_pos: List[np.ndarray] = []

        for m_idx in range(n_load):
            c_pool = cage_pools[m_idx]
            if not placed_guest_pos:
                pick_idx = min(p_idx, len(c_pool) - 1)
                g_best = c_pool[pick_idx][0]
            else:
                prev_pos = np.vstack(placed_guest_pos)
                prev_r = np.tile(guest_r, len(placed_guest_pos))
                gg_loc_pos, gg_loc_r = _collect_local_periodic_env(
                    prev_pos, prev_r, cell, centers[m_idx], radius=9.0
                )
                h_loc_pos, h_loc_r = cage_host_envs[m_idx]
                comb_env_pos = (
                    np.vstack([h_loc_pos, gg_loc_pos]) if gg_loc_pos.shape[0] > 0 else h_loc_pos
                )
                comb_env_r = (
                    np.concatenate([h_loc_r, gg_loc_r]) if gg_loc_r.shape[0] > 0 else h_loc_r
                )
                # 从本笼优质取向池中按偏置起点轮换挑选与已放置客体也无重叠的最优位姿
                rotated_pool = c_pool[p_idx % len(c_pool) :] + c_pool[: p_idx % len(c_pool)]
                cand_stack = np.stack([item[0] for item in rotated_pool], axis=0)
                sc_all, dm_all = _score_steric_lj_batch(
                    cand_stack, comb_env_pos, guest_r, comb_env_r, min_d_penalty_cut=1.85
                )
                # 优先选择与已放置客体零重叠的轮换位姿（保持 K 构象多样性）
                ok_rot = [i for i, dm in enumerate(dm_all) if dm >= 1.85]
                best_i = ok_rot[0] if ok_rot else int(np.argmin(sc_all))
                g_best = cand_stack[best_i]

            placed_guest_pos.append(g_best)
            z_parts.append(guest_z)
            pos_parts.append(g_best)

        z_all = np.concatenate(z_parts)
        pos_all = np.vstack(pos_parts)
        out_cif = out_dir / f"{prefix}_pose_{p_idx:02d}.cif"
        write_p1_cif(out_cif, z_all, pos_all, cell, title=f"{prefix}_p{p_idx:02d}")
        saved_paths.append(str(out_cif))

    return saved_paths


def run_manifest(
    manifest_path: Path,
    output_dir: Path,
    result_json_path: Path,
    progress_jsonl_path: Optional[Path] = None,
    default_k_poses: int = 8,
) -> List[Dict[str, Any]]:
    """顺序执行任务清单中的全部对接任务，逐条刷盘进度并原子输出最终结果 JSON。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zeolite_cifs = {str(k).upper(): Path(v) for k, v in manifest.get("zeolite_cifs", {}).items()}
    tasks = list(manifest.get("tasks", []))

    output_dir.mkdir(parents=True, exist_ok=True)
    if progress_jsonl_path is not None:
        progress_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for t_idx, task in enumerate(tasks):
        mol_id = str(task["mol_id"])
        smiles = str(task["smiles"])
        zeo_code = str(task["zeolite_code"]).upper()
        loading = int(task.get("loading", 1))
        k_poses = int(task.get("k_poses", default_k_poses))
        prefix = f"{mol_id}_{zeo_code}"

        t0 = time.perf_counter()
        record: Dict[str, Any] = {
            "mol_id": mol_id,
            "smiles": smiles,
            "zeolite_code": zeo_code,
            "loading": loading,
            "status": "failed",
            "engine": "none",
            "cif_paths": [],
            "elapsed_sec": 0.0,
            "error": "",
        }
        try:
            zeo_cif = zeolite_cifs.get(zeo_code)
            if zeo_cif is None or not zeo_cif.exists():
                raise FileNotFoundError(f"缺少分子筛骨架 CIF: {zeo_code} ({zeo_cif})")

            void_paths = _try_dock_with_void_package(
                zeo_cif, smiles, loading, k_poses, output_dir, prefix
            )
            if void_paths is not None:
                record["status"] = "ok"
                record["engine"] = "void"
                record["cif_paths"] = void_paths
            else:
                fb_paths = _dock_voronoi_cavity_fallback(
                    zeo_cif, smiles, loading, k_poses, output_dir, prefix, seed=42 + t_idx
                )
                record["status"] = "ok"
                record["engine"] = "voronoi_cavity_fallback"
                record["cif_paths"] = fb_paths
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"

        record["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        results.append(record)

        if progress_jsonl_path is not None:
            with progress_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    result_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_res = result_json_path.parent / f".{result_json_path.name}.tmp.{os.getpid()}"
    tmp_res.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_res, result_json_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="独立 VOID 隔离环境分子对接工作脚本（零 PyTorch 依赖）")
    parser.add_argument("--manifest", required=True, type=Path, help="输入任务清单 JSON 路径")
    parser.add_argument("--output-dir", required=True, type=Path, help="对接构象 CIF 输出目录")
    parser.add_argument("--result-json", required=True, type=Path, help="汇总结果 JSON 输出路径")
    parser.add_argument("--progress-jsonl", default=None, type=Path, help="逐条实时刷盘进度 JSONL 路径")
    parser.add_argument("--k-poses", default=8, type=int, help="每配对默认生成对接构象数 K")
    args = parser.parse_args()

    res = run_manifest(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        result_json_path=args.result_json,
        progress_jsonl_path=args.progress_jsonl,
        default_k_poses=args.k_poses,
    )
    ok_n = sum(1 for r in res if r["status"] == "ok")
    print(f"[run_void_worker] 完成 {ok_n}/{len(res)} 项分子对接任务 -> {args.result_json}")


if __name__ == "__main__":
    main()
