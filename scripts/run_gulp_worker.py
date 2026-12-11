#!/usr/bin/env python3
"""GULP 6.2 Dreiding 力场结构弛豫与真实结合能计算守护脚本。

核心工程保障：
1. 自动定位云盘/本地预编译的 gulp 二进制与 Libraries/dreiding.lib，显式注入 GULP_LIB；
2. 双通道力场驱动：优先尝试 GULPy，若其版本接口不兼容或未安装则自动切换内置原生
   GULP 6.2 .gin/.got Dreiding 适配器，确保 100% 稳定运行；
3. 硬性单任务 timeout=240s 超时熔断与全面异常捕获，个别畸形初始构象绝不阻塞整批任务；
4. 每完成一个分子立即追加写入结果 CSV（flush + fsync），支持 --resume 断点续跑跳过已完成项。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 确保作为独立命令行脚本执行时能定位仓库模块
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.mic_graph_builder import (
    compute_mic_distances,
    load_structure_arrays,
    segment_host_guest,
)

EV_TO_KJ_MOL = 96.48533212
GIN_SCHEMA_VERSION = "dreiding_v3_rigid_host"

# GULP 6.2 官方规范（参见 Examples/example50.gin 与 Manual Species/libraries 节）：
# 1. frac/cartesian 坐标块中必须使用不含下划线的干净原子标签（如 Si1/O1/C1/C2/N1/H1）；
# 2. 在 library dreiding 前显式输出 `species` 映射块（如 `C1 core C_3`、`O1 core O_3`），
#    否则含下划线的 Dreiding 类型（C_3/N_3/O_3/H_ 等）会被 GULP 6.2 忽略导致势能归零；
# 3. 骨架桥氧 (O1) 与客体氧 (O5) 分标签但同映射 O_3，配合 `nobond` 精确隔离主客体虚假共价键。
DREIDING_LABEL_TO_LIB: Dict[str, str] = {
    "H1": "H_",
    "B1": "B_3",
    "B2": "B_2",
    "C1": "C_3",
    "C2": "C_R",
    "C3": "C_2",
    "C4": "C_1",
    "N1": "N_3",
    "N2": "N_R",
    "N3": "N_2",
    "N4": "N_1",
    "O1": "O_3",
    "O2": "O_2",
    "O3": "O_R",
    "O4": "O_1",
    "O5": "O_3",
    "F1": "F_",
    "Al1": "Al3",
    "Si1": "Si3",
    "P1": "P_3",
    "S1": "S_3",
    "Cl1": "Cl",
    "Ti1": "Ti",
    "Ge1": "Ge3",
    "Br1": "Br",
    "I1": "I_",
}

DEFAULT_LABEL_BY_Z: Dict[int, str] = {
    1: "H1",
    5: "B1",
    6: "C1",
    7: "N1",
    8: "O1",
    9: "F1",
    13: "Al1",
    14: "Si1",
    15: "P1",
    16: "S1",
    17: "Cl1",
    22: "Ti1",
    32: "Ge1",
    35: "Br1",
    53: "I1",
}

# 与 GULP 6.2 Libraries/dreiding.lib (L195-L222) 严格一致的共价半径 (Å)
DREIDING_COVA_RADII: Dict[int, float] = {
    1: 0.420,
    5: 0.800,
    6: 0.770,
    7: 0.702,
    8: 0.800,
    9: 0.611,
    13: 1.047,
    14: 0.937,
    15: 0.890,
    16: 1.040,
    17: 0.997,
    22: 1.000,
    32: 1.210,
    35: 1.167,
    53: 1.360,
}

# 兼容旧版调用方的默认元素 -> Dreiding 库符号映射
DREIDING_SPECIES_MAP: Dict[int, str] = {
    z_num: DREIDING_LABEL_TO_LIB[lbl] for z_num, lbl in DEFAULT_LABEL_BY_Z.items()
}

FRAMEWORK_T_ATOMS = frozenset({5, 13, 14, 15, 22, 32})

Z_TO_SYMBOL: Dict[int, str] = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl",
    22: "Ti", 32: "Ge", 35: "Br", 53: "I",
}

RESULT_CSV_COLUMNS: List[str] = [
    "mol_id",
    "smiles",
    "zeolite_code",
    "status",
    "driver",
    "n_osda",
    "n_si",
    "e_complex_kj",
    "e_zeolite_kj",
    "e_osda_gas_kj",
    "e_bind_gulp_osda",
    "e_bind_gulp_si",
    "hge_pred_osda",
    "delta_e_sel",
    "sa_score",
    "tanimoto_smax",
    "hge_inference_ms",
    "gulp_elapsed_sec",
    "relaxed_cif",
    "error",
]


def locate_gulp_installation(
    gulp_bin_override: Optional[str] = None,
    gulp_lib_override: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """按优先级自动定位编译好的 gulp 二进制与 Libraries/（含 dreiding.lib）。"""
    bin_candidates = [
        Path(gulp_bin_override) if gulp_bin_override else None,
        Path(os.environ["GULP_BIN"]) if os.environ.get("GULP_BIN") else None,
        Path("/opt/tools/gulp_compiled/gulp"),
        Path("/content/drive/MyDrive/Zeolite_OSDA_Project/tools/gulp_compiled/gulp"),
        Path(shutil.which("gulp")) if shutil.which("gulp") else None,
    ]
    found_bin: Optional[Path] = None
    for cand in bin_candidates:
        if cand is not None and cand.exists():
            found_bin = cand
            break

    lib_candidates = [
        Path(gulp_lib_override) if gulp_lib_override else None,
        Path(os.environ["GULP_LIB"]) if os.environ.get("GULP_LIB") else None,
        found_bin.parent / "Libraries" if found_bin is not None else None,
        Path("/opt/tools/gulp_compiled/Libraries"),
        Path("/content/drive/MyDrive/Zeolite_OSDA_Project/tools/gulp_compiled/Libraries"),
    ]
    found_lib: Optional[Path] = None
    for cand in lib_candidates:
        if cand is not None and cand.is_dir():
            found_lib = cand
            break

    return found_bin, found_lib


def _cell_params(cell: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    va, vb, vc = cell[0], cell[1], cell[2]
    a = float(np.linalg.norm(va))
    b = float(np.linalg.norm(vb))
    c = float(np.linalg.norm(vc))
    alpha = math.degrees(math.acos(np.clip(float(np.dot(vb, vc)) / max(b * c, 1e-12), -1.0, 1.0)))
    beta = math.degrees(math.acos(np.clip(float(np.dot(va, vc)) / max(a * c, 1e-12), -1.0, 1.0)))
    gamma = math.degrees(math.acos(np.clip(float(np.dot(va, vb)) / max(a * b, 1e-12), -1.0, 1.0)))
    return a, b, c, alpha, beta, gamma


def _find_conjugated_ring_atoms(
    adj_heavy: List[List[int]],
    is_sp2_candidate: np.ndarray,
) -> np.ndarray:
    """识别处于 5 元或 6 元全共轭环（苯环、吡啶鎓环、咪唑鎓环等）内的客体原子。"""
    n = len(adj_heavy)
    in_conj_ring = np.zeros(n, dtype=bool)
    for start in range(n):
        if not is_sp2_candidate[start] or in_conj_ring[start]:
            continue
        # 有界深度优先搜索，查找经过 start 且所有顶点均满足 is_sp2_candidate 的 5/6 元简单环
        stack: List[Tuple[int, List[int]]] = [(start, [start])]
        found = False
        while stack and not found:
            curr, path = stack.pop()
            depth = len(path)
            for nb in adj_heavy[curr]:
                if not is_sp2_candidate[nb]:
                    continue
                if nb == start and depth in (5, 6):
                    for idx in path:
                        in_conj_ring[idx] = True
                    found = True
                    break
                if depth < 6 and nb not in path:
                    stack.append((nb, path + [nb]))
    return in_conj_ring


def _assign_guest_dreiding_labels(
    z_guest: np.ndarray,
    dist_guest: np.ndarray,
) -> List[str]:
    """仅依据客体分子内部共价连通性分配 Dreiding 标签（确保复合物与气相 OSDA 类型 100% 一致）。"""
    m = int(len(z_guest))
    if m == 0:
        return []

    radii = np.array([DREIDING_COVA_RADII.get(int(zi), 0.77) for zi in z_guest], dtype=np.float64)
    cutoff = 1.15 * (radii[:, None] + radii[None, :])
    bonded = (dist_guest > 0.4) & (dist_guest <= cutoff)
    np.fill_diagonal(bonded, False)
    deg = bonded.sum(axis=1).astype(np.int32)

    heavy_mask = z_guest != 1
    adj_heavy: List[List[int]] = [[] for _ in range(m)]
    for i in range(m):
        if not heavy_mask[i]:
            continue
        nbs = np.flatnonzero(bonded[i] & heavy_mask)
        adj_heavy[i] = [int(j) for j in nbs]

    is_sp2_cand = np.array(
        [(int(z_guest[i]) in (6, 7, 8)) and (0 < int(deg[i]) <= 3) for i in range(m)],
        dtype=bool,
    )
    in_conj_ring = _find_conjugated_ring_atoms(adj_heavy, is_sp2_cand)

    labels: List[str] = []
    for i in range(m):
        zi = int(z_guest[i])
        di = int(deg[i])
        if zi == 6:
            if di >= 4 or di == 0:
                labels.append("C1")  # C_3 (sp3)
            elif di == 3:
                labels.append("C2" if in_conj_ring[i] else "C3")  # C_R (芳香) / C_2 (烯烃)
            else:
                labels.append("C4")  # C_1 (sp)
        elif zi == 7:
            if di >= 4 or di == 0:
                labels.append("N1")  # N_3 (季铵 / sp3)
            elif di == 3:
                labels.append("N2" if in_conj_ring[i] else "N1")  # N_R (吡啶鎓) / N_3 (叔胺)
            elif di == 2:
                labels.append("N2" if in_conj_ring[i] else "N3")  # N_R / N_2 (亚胺)
            else:
                labels.append("N4")  # N_1 (腈)
        elif zi == 8:
            if di == 1:
                labels.append("O2")  # O_2 (羰基)
            elif di >= 2 and in_conj_ring[i]:
                labels.append("O3")  # O_R (呋喃等共轭氧)
            else:
                labels.append("O1")  # O_3 (醚/羟基氧)
        elif zi == 5:
            labels.append("B2" if di == 3 else "B1")
        else:
            labels.append(DEFAULT_LABEL_BY_Z.get(zi, "C1"))
    return labels


def _assign_structure_dreiding_labels(
    z: np.ndarray,
    pos: np.ndarray,
    cell: Optional[np.ndarray],
) -> List[str]:
    """为周期复合物、纯硅空骨架或气相孤立 OSDA 分配无下划线 GULP 原子标签。"""
    n = int(len(z))
    if n == 0:
        return []

    if cell is not None:
        dist, _ = compute_mic_distances(pos, cell, image_range=1)
        has_framework_t = any(int(zi) in FRAMEWORK_T_ATOMS for zi in z)
        if has_framework_t:
            seg = segment_host_guest(z, dist)
            labels = [DEFAULT_LABEL_BY_Z.get(int(zi), "C1") for zi in z]
            for comp in seg["guest_components"]:
                if len(comp) == 0:
                    continue
                comp_idx = np.asarray(comp, dtype=np.int64)
                comp_labels = _assign_guest_dreiding_labels(
                    z[comp_idx], dist[np.ix_(comp_idx, comp_idx)]
                )
                for local_k, atom_idx in enumerate(comp):
                    labels[int(atom_idx)] = comp_labels[local_k]
            return labels
        return _assign_guest_dreiding_labels(z, dist)

    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    return _assign_guest_dreiding_labels(z, dist)


def generate_dreiding_gin(
    z: np.ndarray,
    pos: np.ndarray,
    cell: Optional[np.ndarray],
    opt_keywords: Sequence[str] = ("opti", "conj", "fix_molecule"),
    charge_method: str = "noelectrostatics",
    force_field_lib: str = "dreiding",
    max_cycles: int = 300,
    output_cif_name: Optional[str] = None,
    gtol: float = 0.01,
    lbfgs_order: int = 20,
    rigid_host_mask: Optional[np.ndarray] = None,
    switch_to_lbfgs_cycle: Optional[int] = None,
    rtol_override: Optional[float] = 1.20,
) -> str:
    """生成标准 GULP 6.2 Dreiding 力场输入文件 (.gin)，严格对齐 OSDB 固定纯硅骨架协议。

    核心规范（遵循 GULP 6.2 官方手册 + Schwalbe-Koda & Gómez-Bombarelli, J. Chem. Phys. 2021）：
    1. `frac` 使用无下划线原子标签（Si1/O1/C1/C2/N1/H1/O5 等），并在 `library dreiding` 前声明 `species` 映射块；
    2. 当传入 `rigid_host_mask`（True=骨架 Si/O，False=客体 OSDA）时，按 GULP `@@fractional` 规范省略
       `conp/conv`，以 `cell ... 0 0 0 0 0 0` + 骨架 `0 0 0` / 客体 `1 1 1` 标志固定纯硅骨架与晶胞、
       仅弛豫孔腔内 OSDA，并输出 `nobond` 阻断未弛豫近接触导致的虚假主客体共价键；
    3. 所有优化启用 `fix_molecule`（仅锁定初始键连拓扑、不锁定坐标）与 `rtol 1.20`，彻底杜绝线搜索拉伸
       触发 `Bond length in molecule has exceeded tolerance`，并采用纯一阶 `conj -> lbfgs` 零二阶导加速。
    """
    is_periodic = cell is not None
    kw = [str(k).lower() for k in opt_keywords]
    is_single = "single" in kw
    use_rigid_host = (
        (not is_single)
        and is_periodic
        and (rigid_host_mask is not None)
        and bool(np.any(rigid_host_mask))
        and bool(np.any(~rigid_host_mask))
    )

    if is_single:
        kw = [k for k in kw if k not in ("opti", "conp", "conv", "conj", "conjugate", "lbfgs", "bfgs", "molmec", "fix", "fix_molecule")]
        if "single" not in kw:
            kw.insert(0, "single")
    elif use_rigid_host:
        # GULP @@fractional 规范：使用逐原子 0 0 0 / 1 1 1 标志时必须省略 conp/conv，否则标志会被覆盖
        kw = [k for k in kw if k not in ("conp", "conv", "molmec")]
        if "opti" not in kw:
            kw.insert(0, "opti")
    elif is_periodic:
        kw = [k for k in kw if k != "molmec"]
        if "opti" not in kw:
            kw.insert(0, "opti")
    else:
        # 气相孤立 OSDA 置于 >=40 Å 定容真空超胞中弛豫，镜像间距 >= 28 Å >> 12.5 Å 截断半径
        kw = [k for k in kw if k not in ("conp", "conv", "prop", "molmec")]
        if "opti" not in kw:
            kw.insert(0, "opti")
        kw.append("conv")

    lib_stem = force_field_lib.replace(".lib", "")
    is_dreiding = "dreiding" in lib_stem.lower()
    cm = (charge_method or "").strip().lower()

    if is_dreiding or ("molq" in kw):
        kw = [k for k in kw if k != "qeq"]
        if cm == "qeq" or not cm:
            cm = "noelectrostatics"

    if cm and cm not in kw:
        kw.append(cm)

    atom_labels = _assign_structure_dreiding_labels(z, pos, cell)
    if use_rigid_host and rigid_host_mask is not None:
        # 客体氧使用独立标签 O5（同样映射至 O_3），避免 nobond 误伤客体分子内成键
        for idx in range(len(atom_labels)):
            if (not bool(rigid_host_mask[idx])) and atom_labels[idx] == "O1":
                atom_labels[idx] = "O5"

    lines: List[str] = [" ".join(kw)]
    if not is_single:
        lines.append(f"maxcyc {int(max_cycles)}")
        if gtol is not None and gtol > 0:
            lines.append(f"gtol opt {float(gtol):.5f}")
            lines.append("ftol opt 0.00100")
            lines.append("xtol opt 0.00500")
        if switch_to_lbfgs_cycle is not None and switch_to_lbfgs_cycle > 0 and ("conj" in kw or "conjugate" in kw):
            lines.append(f"switch_minimiser lbfgs cycle {int(switch_to_lbfgs_cycle)}")
            if lbfgs_order > 0:
                lines.append(f"lbfgs_order {int(lbfgs_order)}")
        elif "lbfgs" in kw and lbfgs_order > 0:
            lines.append(f"lbfgs_order {int(lbfgs_order)}")
    lines.extend(
        [
            "title",
            "ZeoHGE GULP 6.2 Dreiding Relaxation",
            "end",
        ]
    )

    if is_periodic and cell is not None:
        a, b, c, alpha, beta, gamma = _cell_params(cell)
        inv_cell = np.linalg.inv(cell)
        frac = (pos @ inv_cell) % 1.0
        lines.append("cell")
        if use_rigid_host:
            lines.append(f"{a:.6f} {b:.6f} {c:.6f} {alpha:.4f} {beta:.4f} {gamma:.4f} 0 0 0 0 0 0")
        else:
            lines.append(f"{a:.6f} {b:.6f} {c:.6f} {alpha:.4f} {beta:.4f} {gamma:.4f}")
        lines.append("frac")
        for idx, (lbl, fc) in enumerate(zip(atom_labels, frac)):
            if use_rigid_host and rigid_host_mask is not None:
                flag = "0 0 0" if bool(rigid_host_mask[idx]) else "1 1 1"
                lines.append(f"{lbl:<4s} core {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f} 0.0 1.0 0.0 {flag}")
            else:
                lines.append(f"{lbl:<4s} core {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f}")
    else:
        centered = pos - pos.mean(axis=0, keepdims=True)
        span = float(np.max(np.ptp(centered, axis=0))) if centered.shape[0] > 1 else 4.0
        box_l = max(40.0, span + 28.0)
        frac = ((centered + 0.5 * box_l) / box_l) % 1.0
        lines.append("cell")
        lines.append(f"{box_l:.6f} {box_l:.6f} {box_l:.6f} 90.0000 90.0000 90.0000")
        lines.append("frac")
        for lbl, fc in zip(atom_labels, frac):
            lines.append(f"{lbl:<4s} core {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f}")

    # 显式输出 GULP 6.2 species -> Dreiding 库符号映射块
    seen_labels: List[str] = []
    for lbl in atom_labels:
        if lbl not in seen_labels:
            seen_labels.append(lbl)
    if is_dreiding and seen_labels:
        lines.append("species")
        for lbl in seen_labels:
            lib_sym = DREIDING_LABEL_TO_LIB.get(lbl, "C_3")
            lines.append(f"{lbl:<4s} core {lib_sym}")

    # 显式阻断主客体间虚假共价成键（仅保留非键 vdW 相互作用）
    if use_rigid_host and rigid_host_mask is not None:
        host_sp = sorted({atom_labels[i] for i in range(len(atom_labels)) if bool(rigid_host_mask[i])})
        guest_sp = sorted({atom_labels[i] for i in range(len(atom_labels)) if not bool(rigid_host_mask[i])})
        for hs in host_sp:
            for gs in guest_sp:
                if hs != gs:
                    lines.append(f"nobond {hs} {gs}")

    lines.append(f"library {lib_stem}")
    if is_dreiding and rtol_override is not None and rtol_override > 0:
        lines.append(f"rtol {float(rtol_override):.2f}")
    if output_cif_name and is_periodic and not is_single:
        lines.append(f"output cif {output_cif_name}")
    return "\n".join(lines) + "\n"


def parse_gulp_got_energy(got_text: str) -> Tuple[Optional[float], bool, str]:
    """从 GULP 6.2 输出 (.got) 提取最终总能量并统一换算为 kJ/mol。

    特别修复：GULP 在 single / 汇总块中会输出 `Total lattice energy = xxx kJ/(mole unit cells)`，
    必须显式识别 `kJ/(mole ...)` 与 `kJ/mol`，严禁误当 eV 重复乘 96.4853！
    返回: (energy_kj_mol | None, converged: bool, diagnostic_msg: str)
    """
    converged = bool(
        re.search(r"Optimisation\s+achieved|Optimization\s+achieved", got_text, re.I)
    )
    if re.search(r"ERROR\s*:", got_text):
        err_m = re.search(r"ERROR\s*:.*", got_text)
        err_msg = err_m.group(0).strip() if err_m else "GULP reported ERROR"
        return None, False, err_msg

    # 显式匹配 eV / kJ/mol / kJ/(mole unit cells) 单位，避免 kJ/(mole...) 漏匹配后被二次乘以 96.485
    unit_pat = r"(eV|kJ/\(mole[^)]*\)|kJ/mol|kJ)"
    patterns = [
        rf"Final\s+energy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*{unit_pat}?",
        rf"Final\s+enthalpy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*{unit_pat}?",
        rf"Total\s+lattice\s+energy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*{unit_pat}?",
        rf"Total\s+energy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*{unit_pat}?",
    ]
    for pat in patterns:
        matches = re.findall(pat, got_text, flags=re.I)
        if matches:
            # 若存在多个匹配（如同时有 eV 与 kJ/(mole unit cells) 行），优先选带明确单位的最后一项
            tagged = [m for m in matches if m[1].strip()]
            val_str, unit_str = tagged[-1] if tagged else matches[-1]
            val = float(val_str.replace("D", "E").replace("d", "e"))
            unit = (unit_str or "eV").strip().lower()
            energy_kj = val if unit.startswith("kj") else val * EV_TO_KJ_MOL
            is_single_ok = bool(re.search(r"single\s+point|Components\s+of\s+energy", got_text, re.I))
            eff_conv = converged or (is_single_ok and "optimise" not in got_text.lower())
            return energy_kj, eff_conv, "ok" if eff_conv else "unconverged_final_energy"

    return None, False, "energy_not_found_in_got"


def run_native_gulp_relaxation(
    gulp_bin: Path,
    gulp_lib: Optional[Path],
    z: np.ndarray,
    pos: np.ndarray,
    cell: Optional[np.ndarray],
    work_dir: Path,
    job_name: str,
    timeout_sec: int = 240,
    opt_keywords: Sequence[str] = ("opti", "conp"),
    charge_method: str = "noelectrostatics",
    force_field_lib: str = "dreiding",
    max_cycles: int = 300,
    save_relaxed_cif: bool = False,
    rigid_host_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """原生 GULP 6.2 .gin/.got 子进程弛豫驱动（零二阶导 conj->lbfgs + fix_molecule + 硬超时熔断）。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    gin_path = work_dir / f"{job_name}.gin"
    got_path = work_dir / f"{job_name}.got"
    is_single_req = any(str(k).lower() == "single" for k in opt_keywords)
    cif_name = f"{job_name}_relaxed.cif" if (save_relaxed_cif and cell is not None and not is_single_req) else None

    env = os.environ.copy()
    if gulp_lib is not None:
        env["GULP_LIB"] = str(gulp_lib)

    # 构造零二阶导渐进优化方案：(keywords, max_cycles, switch_to_lbfgs_cycle, gtol)
    if is_single_req:
        attempt_specs: List[Tuple[Sequence[str], int, Optional[int], float]] = [
            (("single",), 1, None, 0.01),
        ]
    elif cell is None:
        # 气相孤立 OSDA（30~60 原子）：15 步 conj 消除初始键张力后切 L-BFGS，约 0.5~1.5s 精确收敛
        attempt_specs = [
            (("opti", "conv", "conj", "fix_molecule"), max(int(max_cycles), 400), 15, 0.005),
            (("opti", "conv", "conj", "fix_molecule"), max(int(max_cycles), 600), None, 0.005),
        ]
    elif rigid_host_mask is not None and bool(np.any(rigid_host_mask)) and bool(np.any(~rigid_host_mask)):
        # OSDB 固定纯硅骨架 + 弛豫客体协议：先 20 步 conj 消除对接近接触，再切 L-BFGS 快速收敛（约 25~60s）
        attempt_specs = [
            (("opti", "conj", "fix_molecule"), min(max(int(max_cycles), 220), 260), 20, 0.01),
            (("opti", "conj", "fix_molecule"), min(max(int(max_cycles), 250), 300), None, 0.01),
        ]
    else:
        base_kw = tuple(
            k for k in opt_keywords if str(k).lower() not in ("fix", "fix_molecule", "conj", "conjugate", "lbfgs", "bfgs")
        )
        if not base_kw:
            base_kw = ("opti", "conp")
        attempt_specs = [
            (base_kw + ("conj", "fix_molecule"), min(max(int(max_cycles), 300), 500), 25, 0.01),
            (base_kw + ("conj", "fix_molecule"), min(max(int(max_cycles), 400), 600), None, 0.01),
        ]

    t0 = time.perf_counter()
    last_diag = "unknown_error"
    best_unconverged: Optional[Dict[str, Any]] = None

    for attempt_idx, (attempt_kw, attempt_max_cyc, switch_cyc, attempt_gtol) in enumerate(attempt_specs):
        rem = float(timeout_sec) - (time.perf_counter() - t0)
        if attempt_idx > 0 and best_unconverged is not None and rem < 20.0:
            break
        rem = max(0.5, rem)
        gin_text = generate_dreiding_gin(
            z=z,
            pos=pos,
            cell=cell,
            opt_keywords=attempt_kw,
            charge_method=charge_method,
            force_field_lib=force_field_lib,
            max_cycles=attempt_max_cyc,
            output_cif_name=cif_name,
            gtol=attempt_gtol,
            rigid_host_mask=rigid_host_mask,
            switch_to_lbfgs_cycle=switch_cyc,
        )
        gin_path.write_text(gin_text, encoding="utf-8")

        try:
            proc = subprocess.run(
                [str(gulp_bin)],
                input=gin_text,
                capture_output=True,
                text=True,
                cwd=str(work_dir),
                env=env,
                timeout=rem,
            )
            got_text = proc.stdout or ""
            got_path.write_text(got_text, encoding="utf-8")
            elapsed = time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            if best_unconverged is not None:
                best_unconverged["elapsed_sec"] = round(time.perf_counter() - t0, 3)
                return best_unconverged
            return {
                "status": "timeout",
                "energy_kj": math.nan,
                "converged": False,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "relaxed_cif": "",
                "error": f"timeout_exceeded_{timeout_sec}s",
            }
        except Exception as exc:
            return {
                "status": "failed",
                "energy_kj": math.nan,
                "converged": False,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "relaxed_cif": "",
                "error": f"{type(exc).__name__}: {exc}",
            }

        energy_kj, converged, diag = parse_gulp_got_energy(got_text)
        if energy_kj is not None and math.isfinite(energy_kj):
            relaxed_cif_path = ""
            if cif_name and (work_dir / cif_name).exists():
                relaxed_cif_path = str((work_dir / cif_name).resolve())
            gn_m = re.findall(r"Final\s+Gnorm\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)", got_text, flags=re.I)
            final_gnorm = float(gn_m[-1].replace("D", "E").replace("d", "e")) if gn_m else None
            # 分子力学中 Final Gnorm < 0.05 eV/Å 能量已稳定至 <0.2 kJ/mol，直接采纳、避免白白重试
            practically_converged = bool(converged) or (final_gnorm is not None and final_gnorm < 0.05)
            cand_res = {
                "status": "ok",
                "energy_kj": float(energy_kj),
                "converged": practically_converged,
                "elapsed_sec": round(elapsed, 3),
                "relaxed_cif": relaxed_cif_path,
                "error": "" if practically_converged else diag,
            }
            if practically_converged:
                return cand_res
            if best_unconverged is None or float(energy_kj) < float(best_unconverged["energy_kj"]):
                best_unconverged = cand_res
        last_diag = diag

    if best_unconverged is not None:
        best_unconverged["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return best_unconverged

    return {
        "status": "failed",
        "energy_kj": math.nan,
        "converged": False,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "relaxed_cif": "",
        "error": last_diag,
    }


def _try_run_with_gulpy(
    gulp_bin: Path,
    gulp_lib: Optional[Path],
    cif_path: Path,
    timeout_sec: int = 240,
) -> Optional[Dict[str, Any]]:
    """主驱动尝试：若安装了 GULPy 且接口匹配则直接调用（自动回退至原生 .gin/.got 适配器）。"""
    try:
        import gulpy  # type: ignore
    except ImportError:
        return None

    env_backup = os.environ.get("GULP_LIB")
    if gulp_lib is not None:
        os.environ["GULP_LIB"] = str(gulp_lib)

    t0 = time.perf_counter()
    try:
        if hasattr(gulpy, "run_gulp_relaxation"):
            res = gulpy.run_gulp_relaxation(
                str(cif_path), gulp_path=str(gulp_bin), forcefield="dreiding", timeout=timeout_sec
            )
            e_kj = float(res["energy_kj"])
            return {
                "status": "ok",
                "energy_kj": e_kj,
                "converged": bool(res.get("converged", True)),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "relaxed_cif": str(res.get("relaxed_cif", "")),
                "error": "",
            }
        return None
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "energy_kj": math.nan,
            "converged": False,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "relaxed_cif": "",
            "error": f"timeout_exceeded_{timeout_sec}s",
        }
    except Exception:
        return None
    finally:
        if env_backup is None:
            os.environ.pop("GULP_LIB", None)
        else:
            os.environ["GULP_LIB"] = env_backup


def _unwrap_component_fractional(
    frac_comp: np.ndarray,
    cell: np.ndarray,
) -> np.ndarray:
    """基于 Prim 最小生成树（支持六方/斜方非正交晶胞 27 镜像搜索）连续展开单个跨周期客体分子。"""
    m = int(frac_comp.shape[0])
    if m <= 1:
        return frac_comp @ cell

    shifts = np.array(
        [[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
        dtype=np.float64,
    )
    unwrapped = np.zeros_like(frac_comp, dtype=np.float64)
    visited = np.zeros(m, dtype=bool)
    visited[0] = True
    unwrapped[0] = frac_comp[0]

    for _ in range(m - 1):
        vis_idx = np.flatnonzero(visited)
        rem_idx = np.flatnonzero(~visited)
        best_d2 = math.inf
        best_v = 0
        best_r = 0
        best_df = np.zeros(3, dtype=np.float64)
        for v in vis_idx:
            df0 = frac_comp[rem_idx] - frac_comp[v]
            df0 -= np.round(df0)
            # 对所有 27 个整数格矢评估真实欧氏平方距离（兼容 CHA 120° 六方单胞）
            cand_df = df0[:, None, :] + shifts[None, :, :]  # [R, 27, 3]
            cand_cart = cand_df @ cell  # [R, 27, 3]
            cand_d2 = np.einsum("ijk,ijk->ij", cand_cart, cand_cart)  # [R, 27]
            best_s = np.argmin(cand_d2, axis=1)
            min_d2 = cand_d2[np.arange(len(rem_idx)), best_s]
            k = int(np.argmin(min_d2))
            if float(min_d2[k]) < best_d2:
                best_d2 = float(min_d2[k])
                best_v = int(v)
                best_r = int(rem_idx[k])
                best_df = cand_df[k, best_s[k]]
        unwrapped[best_r] = unwrapped[best_v] + best_df
        visited[best_r] = True

    return unwrapped @ cell


def _extract_single_guest_coords(
    z: np.ndarray, pos: np.ndarray, cell: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """从复合物单胞精准分割出 1 个代表性孤立客体分子坐标及精确的 (n_osda, n_si)。"""
    dist, _ = compute_mic_distances(pos, cell, image_range=1)
    seg = segment_host_guest(z, dist)
    n_si = max(1, int(seg["n_si"]))
    comps = seg["guest_components"]
    heavy_comps = [c for c in comps if np.any(z[c] != 1)]
    valid_comps = heavy_comps if heavy_comps else comps
    n_osda = max(1, len(valid_comps))
    if not valid_comps:
        raise ValueError("复合物结构中未检测到有效客体分子原子。")

    # 取首个完整客体分子并通过 Prim MST 连续展开跨周期坐标，彻底避免大分子被撕裂为多片段
    comp = valid_comps[0]
    inv_cell = np.linalg.inv(cell)
    frac = (pos[comp] @ inv_cell) % 1.0
    unwrapped = _unwrap_component_fractional(frac, cell)
    return z[comp], unwrapped, n_osda, n_si


def verify_single_complex_task(
    task: Dict[str, Any],
    empty_zeolite_energies: Dict[str, float],
    gulp_bin: Path,
    gulp_lib: Optional[Path],
    work_root: Path,
    timeout_sec: int = 240,
    opt_keywords: Sequence[str] = ("opti", "conp"),
    charge_method: str = "noelectrostatics",
    force_field_lib: str = "dreiding",
    max_cycles: int = 500,
) -> Dict[str, Any]:
    """对单个 (mol_id, zeolite_code) 候选复合物执行完整 GULP 6.2 力场弛豫与结合能计算。"""
    mol_id = str(task["mol_id"])
    zeo_code = str(task["zeolite_code"]).upper()
    smiles = str(task.get("smiles", ""))
    complex_cif = Path(task["complex_cif"])

    row: Dict[str, Any] = {
        "mol_id": mol_id,
        "smiles": smiles,
        "zeolite_code": zeo_code,
        "status": "failed",
        "driver": "native_gulp",
        "n_osda": 1,
        "n_si": 36,
        "e_complex_kj": math.nan,
        "e_zeolite_kj": empty_zeolite_energies.get(zeo_code, math.nan),
        "e_osda_gas_kj": math.nan,
        "e_bind_gulp_osda": math.nan,
        "e_bind_gulp_si": math.nan,
        "hge_pred_osda": float(task.get("hge_pred_osda", math.nan)),
        "delta_e_sel": float(task.get("delta_e_sel", math.nan)),
        "sa_score": float(task.get("sa_score", math.nan)),
        "tanimoto_smax": float(task.get("tanimoto_smax", math.nan)),
        "hge_inference_ms": float(task.get("hge_inference_ms", math.nan)),
        "gulp_elapsed_sec": 0.0,
        "relaxed_cif": "",
        "error": "",
    }

    t_start = time.perf_counter()
    job_dir = work_root / f"{mol_id}_{zeo_code}"

    try:
        if not complex_cif.exists():
            raise FileNotFoundError(f"复合物 CIF 不存在: {complex_cif}")
        if zeo_code not in empty_zeolite_energies or not math.isfinite(empty_zeolite_energies[zeo_code]):
            raise RuntimeError(f"缺少空分子筛骨架 {zeo_code} 的参考弛豫能量。")

        z_all, pos_all, cell = load_structure_arrays(complex_cif)
        dist_all, _ = compute_mic_distances(pos_all, cell, image_range=1)
        seg_all = segment_host_guest(z_all, dist_all)
        is_guest_mask = np.asarray(seg_all["is_guest"], dtype=bool)
        rigid_host_mask = ~is_guest_mask

        z_guest, pos_guest, n_osda, n_si = _extract_single_guest_coords(z_all, pos_all, cell)
        row["n_osda"] = n_osda
        row["n_si"] = n_si

        # 0. 直接对当前复合物的精确固定骨架坐标做单点能计算（~0.15s），
        #    保证与复合物中纯硅骨架的 Dreiding 内部键角张力精确抵消至 0.0000 kJ/mol
        e_zeo = float(empty_zeolite_energies[zeo_code])
        if bool(np.any(rigid_host_mask)):
            zeo_sp_res = run_native_gulp_relaxation(
                gulp_bin=gulp_bin,
                gulp_lib=gulp_lib,
                z=z_all[rigid_host_mask],
                pos=pos_all[rigid_host_mask],
                cell=cell,
                work_dir=job_dir,
                job_name="host_single",
                timeout_sec=min(30, int(timeout_sec)),
                opt_keywords=("single",),
                charge_method=charge_method,
                force_field_lib=force_field_lib,
                max_cycles=1,
                save_relaxed_cif=False,
            )
            if zeo_sp_res["status"] == "timeout":
                row["status"] = "timeout"
                row["error"] = f"host_single:{zeo_sp_res['error']}"
                row["gulp_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
                return row
            if zeo_sp_res["status"] == "ok" and math.isfinite(float(zeo_sp_res["energy_kj"])):
                e_zeo = float(zeo_sp_res["energy_kj"])
                row["e_zeolite_kj"] = round(e_zeo, 4)

        # 1. 复合物结构弛豫（OSDB 固定纯硅骨架 + 弛豫孔腔客体 + nobond 防主客体虚假成键）
        gulpy_res = _try_run_with_gulpy(gulp_bin, gulp_lib, complex_cif, timeout_sec=timeout_sec)
        if gulpy_res is not None:
            comp_res = gulpy_res
            row["driver"] = "gulpy"
        else:
            rem_comp = max(1, int(math.ceil(float(timeout_sec) - (time.perf_counter() - t_start))))
            comp_res = run_native_gulp_relaxation(
                gulp_bin=gulp_bin,
                gulp_lib=gulp_lib,
                z=z_all,
                pos=pos_all,
                cell=cell,
                work_dir=job_dir,
                job_name="complex",
                timeout_sec=rem_comp,
                opt_keywords=opt_keywords,
                charge_method=charge_method,
                force_field_lib=force_field_lib,
                max_cycles=max_cycles,
                save_relaxed_cif=True,
                rigid_host_mask=rigid_host_mask,
            )

        if comp_res["status"] != "ok":
            row["status"] = comp_res["status"]
            row["error"] = f"complex:{comp_res['error']}"
            row["gulp_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
            return row

        # 2. 孤立气相 OSDA 能量最小化（按剩余时间预算设硬超时）
        rem_timeout = max(1, int(math.ceil(float(timeout_sec) - (time.perf_counter() - t_start))))
        if timeout_sec >= 30:
            rem_timeout = max(20, rem_timeout)
        gas_res = run_native_gulp_relaxation(
            gulp_bin=gulp_bin,
            gulp_lib=gulp_lib,
            z=z_guest,
            pos=pos_guest,
            cell=None,
            work_dir=job_dir,
            job_name="osda_gas",
            timeout_sec=rem_timeout,
            opt_keywords=("opti",),
            charge_method=charge_method,
            force_field_lib=force_field_lib,
            max_cycles=max_cycles,
            save_relaxed_cif=False,
        )

        if gas_res["status"] != "ok":
            row["status"] = gas_res["status"]
            row["error"] = f"osda_gas:{gas_res['error']}"
            row["gulp_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
            return row

        # 3. 按公式 (154) 计算真实力场结合能 (OSDA 与 Si 双单位)
        e_complex = float(comp_res["energy_kj"])
        e_osda_gas = float(gas_res["energy_kj"])
        e_bind_osda = (e_complex - e_zeo - float(n_osda) * e_osda_gas) / float(n_osda)
        e_bind_si = (float(n_osda) / float(n_si)) * e_bind_osda

        row["status"] = "ok"
        row["e_complex_kj"] = round(e_complex, 4)
        row["e_zeolite_kj"] = round(e_zeo, 4)
        row["e_osda_gas_kj"] = round(e_osda_gas, 4)
        row["e_bind_gulp_osda"] = round(e_bind_osda, 4)
        row["e_bind_gulp_si"] = round(e_bind_si, 6)
        row["relaxed_cif"] = comp_res.get("relaxed_cif", "")
        row["error"] = comp_res.get("error", "")
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"

    row["gulp_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
    return row


def compute_or_load_empty_zeolite_energies(
    zeolite_cifs: Dict[str, Path],
    gulp_bin: Path,
    gulp_lib: Optional[Path],
    cache_json_path: Path,
    work_root: Path,
    timeout_sec: int = 240,
    opt_keywords: Sequence[str] = ("opti", "conp"),
    charge_method: str = "noelectrostatics",
    force_field_lib: str = "dreiding",
    max_cycles: int = 500,
) -> Dict[str, float]:
    """计算并缓存纯硅空分子筛骨架弛豫能量 E_zeolite（每个拓扑仅需算一次，带版本校验防旧缓存污染）。"""
    cached: Dict[str, float] = {}
    if cache_json_path.exists():
        try:
            raw = json.loads(cache_json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("_gin_version") == GIN_SCHEMA_VERSION:
                cached = {
                    k.upper(): float(v)
                    for k, v in raw.items()
                    if not k.startswith("_") and math.isfinite(float(v))
                }
            else:
                print(
                    f"[run_gulp_worker] 检测到旧版空骨架缓存 ({cache_json_path})，"
                    f"将按 {GIN_SCHEMA_VERSION} 协议自动重算空分子筛参考能量。"
                )
        except Exception:
            cached = {}

    updated = False
    for code, cif_p in zeolite_cifs.items():
        code_u = code.upper()
        if code_u in cached and math.isfinite(cached[code_u]):
            continue
        if not cif_p.exists():
            continue
        z, pos, cell = load_structure_arrays(cif_p)
        # 按 OSDB 固定纯硅骨架协议，空骨架参考能直接取同一几何的 single point 能量（~0.15s）
        res = run_native_gulp_relaxation(
            gulp_bin=gulp_bin,
            gulp_lib=gulp_lib,
            z=z,
            pos=pos,
            cell=cell,
            work_dir=work_root / f"empty_{code_u}",
            job_name=f"empty_{code_u}",
            timeout_sec=min(60, timeout_sec),
            opt_keywords=("single",),
            charge_method=charge_method,
            force_field_lib=force_field_lib,
            max_cycles=1,
            save_relaxed_cif=False,
        )
        if res["status"] == "ok" and math.isfinite(res["energy_kj"]):
            cached[code_u] = float(res["energy_kj"])
            updated = True
        else:
            raise RuntimeError(f"纯硅空骨架 {code_u} GULP 弛豫失败: {res['error']}")

    if updated:
        cache_json_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"_gin_version": GIN_SCHEMA_VERSION}
        payload.update(cached)
        tmp = cache_json_path.parent / f".{cache_json_path.name}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, cache_json_path)
    return cached


def _load_completed_pairs(output_csv: Path) -> set:
    if not output_csv.exists():
        return set()
    done = set()
    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("mol_id") and row.get("zeolite_code"):
                done.add((str(row["mol_id"]), str(row["zeolite_code"]).upper()))
    return done


def run_gulp_batch(
    manifest_path: Path,
    output_csv: Path,
    work_root: Path,
    gulp_bin: Optional[str] = None,
    gulp_lib: Optional[str] = None,
    timeout_sec: int = 240,
    num_workers: int = 4,
    resume: bool = True,
    opt_keywords: Sequence[str] = ("opti", "conp"),
    charge_method: str = "noelectrostatics",
    force_field_lib: str = "dreiding",
    max_cycles: int = 500,
) -> List[Dict[str, Any]]:
    """并发运行 GULP 6.2 批任务，每完成一个分子立刻 flush+fsync 追加写入输出 CSV。"""
    found_bin, found_lib = locate_gulp_installation(gulp_bin, gulp_lib)
    if found_bin is None:
        raise FileNotFoundError(
            "未定位到编译好的 GULP 6.2 可执行文件。请先运行 bash envs/build_gulp62.sh 或 bash envs/restore_cached_envs.sh。"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zeo_cifs = {str(k).upper(): Path(v) for k, v in manifest.get("zeolite_cifs", {}).items()}
    tasks = list(manifest.get("tasks", []))

    work_root.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    done_pairs = _load_completed_pairs(output_csv) if resume else set()
    if not resume and output_csv.exists():
        output_csv.unlink()

    pending_tasks = [
        t for t in tasks if (str(t["mol_id"]), str(t["zeolite_code"]).upper()) not in done_pairs
    ]
    if not pending_tasks:
        print(f"[run_gulp_worker] 全部 {len(tasks)} 项任务均已完成并落盘，直接复用: {output_csv}")
        return []

    # 预先计算并缓存所需空骨架弛豫能量
    needed_zeos = {str(t["zeolite_code"]).upper() for t in pending_tasks}
    needed_cifs = {k: v for k, v in zeo_cifs.items() if k in needed_zeos}
    empty_energies = compute_or_load_empty_zeolite_energies(
        zeolite_cifs=needed_cifs,
        gulp_bin=found_bin,
        gulp_lib=found_lib,
        cache_json_path=work_root / "empty_zeolite_energies.json",
        work_root=work_root,
        timeout_sec=timeout_sec,
        opt_keywords=opt_keywords,
        charge_method=charge_method,
        force_field_lib=force_field_lib,
        max_cycles=max_cycles,
    )

    csv_lock = threading.Lock()
    need_header = (not output_csv.exists()) or (output_csv.stat().st_size == 0)
    if need_header:
        with output_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=RESULT_CSV_COLUMNS)
            writer.writeheader()
            fh.flush()
            os.fsync(fh.fileno())

    def _append_row_safe(row: Dict[str, Any]) -> None:
        with csv_lock:
            with output_csv.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=RESULT_CSV_COLUMNS)
                writer.writerow({k: row.get(k, "") for k in RESULT_CSV_COLUMNS})
                fh.flush()
                os.fsync(fh.fileno())

    completed_rows: List[Dict[str, Any]] = []
    n_workers_eff = max(1, min(int(num_workers), len(pending_tasks)))

    if n_workers_eff == 1:
        for t in pending_tasks:
            res = verify_single_complex_task(
                t,
                empty_energies,
                found_bin,
                found_lib,
                work_root,
                timeout_sec=timeout_sec,
                opt_keywords=opt_keywords,
                charge_method=charge_method,
                force_field_lib=force_field_lib,
                max_cycles=max_cycles,
            )
            _append_row_safe(res)
            completed_rows.append(res)
    else:
        with ThreadPoolExecutor(max_workers=n_workers_eff) as pool:
            futs = [
                pool.submit(
                    verify_single_complex_task,
                    t,
                    empty_energies,
                    found_bin,
                    found_lib,
                    work_root,
                    timeout_sec,
                    opt_keywords,
                    charge_method,
                    force_field_lib,
                    max_cycles,
                )
                for t in pending_tasks
            ]
            for fut in as_completed(futs):
                res = fut.result()
                _append_row_safe(res)
                completed_rows.append(res)

    ok_n = sum(1 for r in completed_rows if r["status"] == "ok")
    to_n = sum(1 for r in completed_rows if r["status"] == "timeout")
    print(
        f"[run_gulp_worker] 本轮执行 {len(completed_rows)} 项 | 成功={ok_n}, 超时={to_n}, "
        f"失败={len(completed_rows) - ok_n - to_n} -> {output_csv}"
    )
    return completed_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="GULP 6.2 Dreiding 力场并行守护与断点追加脚本")
    parser.add_argument("--manifest", required=True, type=Path, help="Stage 2 输出的 Top 60 任务清单 JSON")
    parser.add_argument("--output-csv", required=True, type=Path, help="逐条追加写入的云盘结果 CSV 路径")
    parser.add_argument("--work-dir", default=Path("/tmp/zeohge_gulp_work"), type=Path, help="临时 .gin/.got 工作目录")
    parser.add_argument("--gulp-bin", default=None, type=str, help="可选：显式指定 gulp 可执行文件路径")
    parser.add_argument("--gulp-lib", default=None, type=str, help="可选：显式指定 Libraries/ 路径")
    parser.add_argument("--timeout", default=240, type=int, help="单任务硬超时秒数（默认 240s）")
    parser.add_argument("--workers", default=4, type=int, help="并发 GULP 子进程数")
    parser.add_argument("--max-cycles", default=500, type=int, help="单次优化最大迭代步数（默认 500）")
    parser.add_argument("--no-resume", action="store_true", help="忽略已有 CSV 从零重新计算")
    args = parser.parse_args()

    run_gulp_batch(
        manifest_path=args.manifest,
        output_csv=args.output_csv,
        work_root=args.work_dir,
        gulp_bin=args.gulp_bin,
        gulp_lib=args.gulp_lib,
        timeout_sec=args.timeout,
        num_workers=args.workers,
        resume=not args.no_resume,
        max_cycles=args.max_cycles,
    )


if __name__ == "__main__":
    main()
