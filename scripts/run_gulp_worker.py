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

# GULP 6.2 dreiding.lib 对应标准原子类型标签
DREIDING_SPECIES_MAP: Dict[int, str] = {
    1: "H_",
    5: "B_3",
    6: "C_3",
    7: "N_3",
    8: "O_3",
    9: "F_",
    13: "Al3",
    14: "Si3",
    15: "P_3",
    16: "S_3",
    17: "Cl",
    22: "Ti",
    32: "Ge3",
    35: "Br",
    53: "I_",
}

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


def generate_dreiding_gin(
    z: np.ndarray,
    pos: np.ndarray,
    cell: Optional[np.ndarray],
    opt_keywords: Sequence[str] = ("opti", "conp"),
    charge_method: str = "noelectrostatics",
    force_field_lib: str = "dreiding",
    max_cycles: int = 500,
    output_cif_name: Optional[str] = None,
) -> str:
    """生成标准 GULP 6.2 Dreiding 力场结构弛豫输入文件 (.gin)。

    注意：
    1. GULP 6.2 的 dreiding.lib 内置键连排除机制，严禁同时使用 qeq（会触发 Coulomb subtraction 冲突）；
    2. 对无限三维周期分子筛骨架不可强加 molmec（会导致 GULP 将整块周期骨架当作单分子展开并触发
       Bond length in molecule has exceeded tolerance），直接由 library dreiding 管理键连与非键项。
    """
    is_periodic = cell is not None
    kw = [str(k).lower() for k in opt_keywords]
    if is_periodic:
        # 周期骨架严禁强行注入 molmec，防止无限共价骨架跨边界被误判为断键分子
        kw = [k for k in kw if k != "molmec"]
    else:
        # 气相孤立 OSDA 置于 40x40x40 Å 定容真空超胞中按标准 cell+frac 弛豫：
        # 周期镜像间距 > 30 Å >> Dreiding 截断半径，物理上与无限真空严格等价，
        # 且完全规避 GULP 6.2 非周期 cartesian 输入块解析报错
        kw = [k for k in kw if k not in ("conp", "conv", "prop", "molmec")]
        kw.append("conv")
    if not kw:
        kw = ["opti", "conv"] if not is_periodic else ["opti"]
    if "opti" not in kw and "single" not in kw:
        kw.insert(0, "opti")

    lib_stem = force_field_lib.replace(".lib", "")
    is_dreiding = "dreiding" in lib_stem.lower()
    cm = (charge_method or "").strip().lower()

    # 防御性清洗：dreiding 模式下严禁同时传入 qeq，自动切换为 noelectrostatics
    if is_dreiding or ("molq" in kw):
        kw = [k for k in kw if k != "qeq"]
        if cm == "qeq" or not cm:
            cm = "noelectrostatics"

    if cm and cm not in kw:
        kw.append(cm)

    lines: List[str] = [
        " ".join(kw),
        f"maxcyc {int(max_cycles)}",
        "title",
        "ZeoHGE GULP 6.2 Dreiding Relaxation",
        "end",
    ]

    if is_periodic and cell is not None:
        a, b, c, alpha, beta, gamma = _cell_params(cell)
        inv_cell = np.linalg.inv(cell)
        frac = (pos @ inv_cell) % 1.0
        lines.append("cell")
        lines.append(f"{a:.6f} {b:.6f} {c:.6f} {alpha:.4f} {beta:.4f} {gamma:.4f}")
        lines.append("frac")
        for zi, fc in zip(z, frac):
            sp = DREIDING_SPECIES_MAP.get(int(zi), Z_TO_SYMBOL.get(int(zi), "C_3"))
            lines.append(f"{sp:<4s} core {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f}")
    else:
        centered = pos - pos.mean(axis=0, keepdims=True)
        # 动态确保真空盒边长 >= 40 Å 且至少比分子跨度大 28 Å
        span = float(np.max(np.ptp(centered, axis=0))) if centered.shape[0] > 1 else 4.0
        box_l = max(40.0, span + 28.0)
        frac = ((centered + 0.5 * box_l) / box_l) % 1.0
        lines.append("cell")
        lines.append(f"{box_l:.6f} {box_l:.6f} {box_l:.6f} 90.0000 90.0000 90.0000")
        lines.append("frac")
        for zi, fc in zip(z, frac):
            sp = DREIDING_SPECIES_MAP.get(int(zi), Z_TO_SYMBOL.get(int(zi), "C_3"))
            lines.append(f"{sp:<4s} core {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f}")

    lib_stem = force_field_lib.replace(".lib", "")
    lines.append(f"library {lib_stem}")
    if output_cif_name and is_periodic:
        lines.append(f"output cif {output_cif_name}")
    return "\n".join(lines) + "\n"


def parse_gulp_got_energy(got_text: str) -> Tuple[Optional[float], bool, str]:
    """从 GULP 6.2 输出 (.got) 提取最终总能量并统一换算为 kJ/mol。

    返回: (energy_kj_mol | None, converged: bool, diagnostic_msg: str)
    """
    converged = bool(
        re.search(r"Optimisation\s+achieved|Optimization\s+achieved", got_text, re.I)
    )
    if re.search(r"ERROR\s*:", got_text):
        err_m = re.search(r"ERROR\s*:.*", got_text)
        err_msg = err_m.group(0).strip() if err_m else "GULP reported ERROR"
        return None, False, err_msg

    # 按优先顺序匹配最终弛豫能量或总晶格能（兼容周期晶胞与气相分子的 eV / kJ/mol 输出）
    patterns = [
        r"Final\s+energy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*(eV|kJ/mol|kj/mol)?",
        r"Final\s+enthalpy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*(eV|kJ/mol|kj/mol)?",
        r"Total\s+lattice\s+energy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*(eV|kJ/mol|kj/mol)?",
        r"Total\s+energy\s*=\s*([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)\s*(eV|kJ/mol|kj/mol)?",
    ]
    for pat in patterns:
        matches = re.findall(pat, got_text, flags=re.I)
        if matches:
            val_str, unit_str = matches[-1]
            val = float(val_str.replace("D", "E").replace("d", "e"))
            unit = (unit_str or "eV").strip().lower()
            energy_kj = val if "kj" in unit else val * EV_TO_KJ_MOL
            return energy_kj, converged, "ok" if converged else "unconverged_final_energy"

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
    max_cycles: int = 500,
    save_relaxed_cif: bool = False,
) -> Dict[str, Any]:
    """原生 GULP 6.2 .gin/.got 子进程弛豫驱动（强制 timeout 超时熔断，异常时自动回退 conv / fix）。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    gin_path = work_dir / f"{job_name}.gin"
    got_path = work_dir / f"{job_name}.got"
    cif_name = f"{job_name}_relaxed.cif" if (save_relaxed_cif and cell is not None) else None

    env = os.environ.copy()
    if gulp_lib is not None:
        env["GULP_LIB"] = str(gulp_lib)

    # 三级渐进稳健策略：conp -> conv -> conv+fix（锁定初始键连防止三维骨架误报断键）
    kw_attempts: List[Sequence[str]] = [tuple(opt_keywords)]
    if cell is not None:
        if any(str(k).lower() == "conp" for k in opt_keywords):
            conv_kw = tuple("conv" if str(k).lower() == "conp" else k for k in opt_keywords)
            kw_attempts.append(conv_kw)
            kw_attempts.append(conv_kw + ("fix",))
        else:
            kw_attempts.append(tuple(opt_keywords) + ("fix",))
    else:
        kw_attempts.append(tuple(opt_keywords) + ("fix",))

    t0 = time.perf_counter()
    last_diag = "unknown_error"
    for attempt_kw in kw_attempts:
        rem = max(0.5, float(timeout_sec) - (time.perf_counter() - t0))
        gin_text = generate_dreiding_gin(
            z=z,
            pos=pos,
            cell=cell,
            opt_keywords=attempt_kw,
            charge_method=charge_method,
            force_field_lib=force_field_lib,
            max_cycles=max_cycles,
            output_cif_name=cif_name,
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
            return {
                "status": "ok",
                "energy_kj": float(energy_kj),
                "converged": bool(converged),
                "elapsed_sec": round(elapsed, 3),
                "relaxed_cif": relaxed_cif_path,
                "error": "" if converged else diag,
            }
        last_diag = diag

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

    # 取首个完整客体分子并展开跨周期坐标供气相孤立弛豫
    comp = valid_comps[0]
    inv_cell = np.linalg.inv(cell)
    frac = (pos[comp] @ inv_cell) % 1.0
    # 相对锚点原子展开分数位移
    df = frac - frac[0:1]
    df -= np.round(df)
    unwrapped = (frac[0:1] + df) @ cell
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
        z_guest, pos_guest, n_osda, n_si = _extract_single_guest_coords(z_all, pos_all, cell)
        row["n_osda"] = n_osda
        row["n_si"] = n_si

        # 1. 复合物结构弛豫（先尝试 GULPy，否则原生 .gin/.got 驱动）
        gulpy_res = _try_run_with_gulpy(gulp_bin, gulp_lib, complex_cif, timeout_sec=timeout_sec)
        if gulpy_res is not None:
            comp_res = gulpy_res
            row["driver"] = "gulpy"
        else:
            comp_res = run_native_gulp_relaxation(
                gulp_bin=gulp_bin,
                gulp_lib=gulp_lib,
                z=z_all,
                pos=pos_all,
                cell=cell,
                work_dir=job_dir,
                job_name="complex",
                timeout_sec=timeout_sec,
                opt_keywords=opt_keywords,
                charge_method=charge_method,
                force_field_lib=force_field_lib,
                max_cycles=max_cycles,
                save_relaxed_cif=True,
            )

        if comp_res["status"] != "ok":
            row["status"] = comp_res["status"]
            row["error"] = f"complex:{comp_res['error']}"
            row["gulp_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
            return row

        # 2. 孤立气相 OSDA 能量最小化（按剩余时间预算设硬超时）
        rem_timeout = max(20, int(timeout_sec - (time.perf_counter() - t_start)))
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
        e_zeo = float(empty_zeolite_energies[zeo_code])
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
    """计算并缓存纯硅空分子筛骨架弛豫能量 E_zeolite（每个拓扑仅需算一次）。"""
    cached: Dict[str, float] = {}
    if cache_json_path.exists():
        try:
            cached = {k.upper(): float(v) for k, v in json.loads(cache_json_path.read_text(encoding="utf-8")).items()}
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
        res = run_native_gulp_relaxation(
            gulp_bin=gulp_bin,
            gulp_lib=gulp_lib,
            z=z,
            pos=pos,
            cell=cell,
            work_dir=work_root / f"empty_{code_u}",
            job_name=f"empty_{code_u}",
            timeout_sec=timeout_sec,
            opt_keywords=opt_keywords,
            charge_method=charge_method,
            force_field_lib=force_field_lib,
            max_cycles=max_cycles,
            save_relaxed_cif=False,
        )
        if res["status"] == "ok" and math.isfinite(res["energy_kj"]):
            cached[code_u] = float(res["energy_kj"])
            updated = True
        else:
            raise RuntimeError(f"纯硅空骨架 {code_u} GULP 弛豫失败: {res['error']}")

    if updated:
        cache_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_json_path.parent / f".{cache_json_path.name}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(cached, indent=2) + "\n", encoding="utf-8")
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
    )


if __name__ == "__main__":
    main()
