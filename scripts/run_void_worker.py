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


def _dock_voronoi_cavity_fallback(
    zeo_cif: Path,
    smiles: str,
    loading: int,
    k_poses: int,
    out_dir: Path,
    prefix: str,
    seed: int = 42,
) -> List[str]:
    """兜底通道：基于单胞三维 Voronoi 孔腔网格节点 + 均匀球面取向采样生成 K 个三维对接构象 CIF。"""
    host_z, host_pos, cell = _read_cif_basic(zeo_cif)
    guest_z, guest_pos = _smiles_to_3d_guest(smiles, seed=seed)

    # 在单胞内寻优放置独立孔腔中心，实际装载数绝不超过真实独立孔腔数，避免分子重叠
    req_load = max(1, int(loading))
    centers = _find_cavity_centers(host_pos, cell, n_centers=req_load)
    n_load = int(centers.shape[0])

    rng = np.random.default_rng(seed)
    saved_paths: List[str] = []

    for p_idx in range(k_poses):
        z_parts = [host_z]
        pos_parts = [host_pos]
        for m_idx in range(n_load):
            # 生成均匀随机 SO(3) 旋转矩阵与微幅孔腔平移扰动
            q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q_mat) < 0:
                q_mat[:, 0] *= -1.0
            jitter = rng.uniform(-0.30, 0.30, size=(1, 3))
            g_placed = guest_pos @ q_mat.T + centers[m_idx : m_idx + 1] + jitter
            z_parts.append(guest_z)
            pos_parts.append(g_placed)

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
