"""Phase 5 三阶漏斗筛选、跨进程 JSON/CSV 协议与超时熔断综合校验脚本：
1. 全仓 py_compile 零错误 + AST 静态核验 scripts/run_void_worker.py 严格零 torch 依赖；
2. Stage 1 多进程流式 SMILES 过滤（含非法电荷/元素/去重拦截与 CHA/AEI 占据率校验）；
3. Stage 2 跨进程调用 run_void_worker.py + HGE-Former 多构象系综推理 + Tanimoto 新颖度
   + AEI/CHA 双相竞争选择性帕累托优选 + CIF 归档；
4. Stage 3 GULP 6.2 原生 .gin/.got 解析、GULP_LIB 环境变量注入、硬超时熔断（验证超时分子不阻塞
   整批任务）、逐条增量写盘 CSV 及 resume=True 零重复续跑校验。
"""

from __future__ import annotations

import ast
import json
import math
import py_compile
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_gulp_worker import (
    EV_TO_KJ_MOL,
    _extract_single_guest_coords,
    generate_dreiding_gin,
    parse_gulp_got_energy,
    run_gulp_batch,
)
from scripts.run_void_worker import write_p1_cif
from src.data.downloaders import (
    _OFFLINE_ZEOLITE_SPECS,
    _build_physical_zeolite_cage_atoms,
    generate_offline_zeobind_smoke_smiles,
)
from src.models import HGEFormer
from src.screening import (
    run_stage1_screening_filter,
    run_stage2_screening,
    summarize_gulp_verification,
)
from src.utils.colab_sync import load_yaml


def test_syntax_and_zero_torch_in_void_worker() -> None:
    py_files = sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(
        (REPO_ROOT / "scripts").rglob("*.py")
    )
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)

    # AST 静态核验：run_void_worker.py 严禁出现任何 torch 或主模型导入
    void_src = (REPO_ROOT / "scripts" / "run_void_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(void_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch"), f"run_void_worker.py 违规导入 {alias.name}！"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("torch"), f"run_void_worker.py 违规从 {mod} 导入！"
            assert "models" not in mod, f"run_void_worker.py 不可依赖模型模块 {mod}！"

    print(f"[PASS] 全仓 {len(py_files)} 个 .py 文件零语法错误，且 run_void_worker.py 严格零 PyTorch 依赖")


def test_gulp_gin_and_got_parser() -> None:
    z = np.array([14, 8, 8], dtype=np.int64)
    pos = np.array([[1.0, 1.0, 1.0], [2.61, 1.0, 1.0], [1.0, 2.61, 1.0]], dtype=np.float64)
    cell = np.diag([10.0, 10.0, 10.0])
    gin = generate_dreiding_gin(z, pos, cell, output_cif_name="out.cif")
    assert "library dreiding" in gin and "species" in gin
    assert "Si1  core Si3" in gin and "O1   core O_3" in gin and "output cif out.cif" in gin
    # 严格校验 frac 块内标签不含下划线（GULP 6.2 规范）
    in_frac = False
    frac_labels = []
    for ln in gin.splitlines():
        s = ln.strip()
        if s == "frac":
            in_frac = True
            continue
        if in_frac:
            if s == "species" or s.startswith("library"):
                break
            frac_labels.append(s.split()[0])
    assert frac_labels and all("_" not in lbl for lbl in frac_labels), f"frac 标签违规含下划线: {frac_labels}"

    # 验证苯环 + 季铵盐跨六方晶胞 (>0.5 晶胞长度) 的 Prim MST 展开与复合物/气相物种类型 100% 一致
    cell_hex = np.array(
        [[13.675, 0.0, 0.0], [-6.8375, 11.8429, 0.0], [0.0, 0.0, 14.767]],
        dtype=np.float64,
    )
    # 构造 1 个简单骨架 (SiO2) + 1 个沿 x 方向跨越 9.2 Å (> 0.5*13.675) 的直链+苯环模拟客体
    # 苯环 6 个 C (半径 1.39 Å) + 1 个 sp3 C 尾链跨越周期边界
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ring_c = np.stack([1.39 * np.cos(angles), 1.39 * np.sin(angles), np.zeros(6)], axis=1) + np.array([1.0, 6.0, 7.0])
    ring_h = np.stack([2.47 * np.cos(angles), 2.47 * np.sin(angles), np.zeros(6)], axis=1) + np.array([1.0, 6.0, 7.0])
    # 替换第 0 个 H 为长烷基链（总长 > 7.5 Å 跨过 x=0 边界）
    chain_pts = np.array(
        [
            ring_c[0] + np.array([1.50, 0.0, 0.0]),
            ring_c[0] + np.array([2.95, 0.5, 0.0]),
            ring_c[0] + np.array([4.40, 0.0, 0.0]),
            ring_c[0] + np.array([5.85, 0.5, 0.0]),
            ring_c[0] + np.array([7.30, 0.0, 0.0]),
        ],
        dtype=np.float64,
    )
    z_guest_true = np.array([6] * 6 + [1] * 5 + [6, 6, 6, 7, 6], dtype=np.int64)
    pos_guest_true = np.vstack([ring_c, ring_h[1:], chain_pts])
    # 将客体坐标周期折叠进六方单胞，模拟真实 CIF 跨界截断
    inv_hex = np.linalg.inv(cell_hex)
    pos_guest_wrapped = ((pos_guest_true @ inv_hex) % 1.0) @ cell_hex
    z_host = np.array([14, 8, 8], dtype=np.int64)
    pos_host = np.array([[0.0, 0.0, 0.0], [1.60, 0.0, 0.0], [0.0, 1.60, 0.0]], dtype=np.float64)
    z_comb = np.concatenate([z_host, z_guest_true])
    pos_comb = np.vstack([pos_host, pos_guest_wrapped])

    z_ext, pos_ext, n_osda, n_si = _extract_single_guest_coords(z_comb, pos_comb, cell_hex)
    assert n_osda == 1 and n_si == 1 and len(z_ext) == len(z_guest_true)
    # 检验展开后所有原始共价键长 (<=1.65 Å) 严格保持误差 < 1e-6 Å（不被撕裂）
    d_true = np.linalg.norm(pos_guest_true[:, None, :] - pos_guest_true[None, :, :], axis=-1)
    d_ext = np.linalg.norm(pos_ext[:, None, :] - pos_ext[None, :, :], axis=-1)
    bond_mask = (d_true > 0.5) & (d_true < 1.65)
    assert float(np.max(np.abs(d_true[bond_mask] - d_ext[bond_mask]))) < 1e-6, "MST 展开未能保持共价键长！"

    gin_gas = generate_dreiding_gin(z_ext, pos_ext, None)
    assert "C2   core C_R" in gin_gas and "H1   core H_" in gin_gas and "species" in gin_gas

    # 验证固定纯硅骨架 + 弛豫客体 + nobond 隔离 + fix_molecule + rtol 格式
    rigid_mask = np.array([True] * len(z_host) + [False] * len(z_guest_true), dtype=bool)
    gin_rigid = generate_dreiding_gin(
        z_comb, pos_comb, cell_hex, rigid_host_mask=rigid_mask, switch_to_lbfgs_cycle=20
    )
    assert "nobond Si1 C2" in gin_rigid and "nobond O1 H1" in gin_rigid
    assert "0 0 0 0 0 0" in gin_rigid and "0.0 1.0 0.0 0 0 0" in gin_rigid and "0.0 1.0 0.0 1 1 1" in gin_rigid
    assert "fix_molecule" in gin_rigid and "rtol 1.20" in gin_rigid and "switch_minimiser lbfgs cycle 20" in gin_rigid
    # 确保未出现 conp/conv 覆盖逐原子 0 0 0 标志
    first_line = gin_rigid.splitlines()[0]
    assert "conp" not in first_line and "conv" not in first_line

    got_ev = """
      GENERAL UTILITY LATTICE PROGRAM (GULP 6.2)
      **** Optimisation achieved ****
      Final energy =    -12.500000 eV
    """
    e_kj, conv, msg = parse_gulp_got_energy(got_ev)
    assert conv is True and e_kj is not None and math.isclose(e_kj, -12.5 * EV_TO_KJ_MOL, rel_tol=1e-9)

    # 严格测试 GULP single-point 输出的 `kJ/(mole unit cells)` 严禁被二次乘以 96.485
    got_single_kj = """
      Components of energy :
      Total lattice energy       =         123.89500000 eV
      Total lattice energy       =           11954.0700 kJ/(mole unit cells)
    """
    e_sp, conv_sp, _ = parse_gulp_got_energy(got_single_kj)
    assert conv_sp is True and e_sp is not None and math.isclose(e_sp, 11954.07, rel_tol=1e-6), (
        f"kJ/(mole unit cells) 单位解析错误（疑似重复换算）: {e_sp}"
    )

    got_err = "ERROR : Atom overlap too close!"
    e_err, conv_err, err_msg = parse_gulp_got_energy(got_err)
    assert e_err is None and not conv_err and "ERROR" in err_msg

    print("[PASS] GULP 6.2 Dreiding species/nobond/rigid-host 协议、六方 MST 展开与 kJ/(mole unit cells) 解析通过")


def _write_demo_zeolite_cifs(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cifs = {}
    for spec in _OFFLINE_ZEOLITE_SPECS:
        if spec["code"] in ("CHA", "AEI"):
            z, pos, cell = _build_physical_zeolite_cage_atoms(spec["cell"], spec["n_si"], spec["cage_r"])
            p = out_dir / f"{spec['code']}.cif"
            write_p1_cif(p, z, pos, cell, title=spec["code"])
            cifs[spec["code"]] = p
    return cifs


def _create_mock_gulp_executable(tmp_dir: Path, hang_marker_atoms_min: int = 9999) -> tuple:
    """构造跨平台模拟 GULP 可执行脚本：检验 GULP_LIB 注入、按原子数返回精确能量并对超时样本休眠触发熔断。"""
    lib_dir = tmp_dir / "Libraries"
    lib_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "dreiding.lib").write_text("# mock dreiding force field\n", encoding="utf-8")

    py_worker = tmp_dir / "mock_gulp_impl.py"
    py_worker.write_text(
        f"""import os, sys, time
gulp_lib = os.environ.get("GULP_LIB", "")
if not gulp_lib or not os.path.exists(os.path.join(gulp_lib, "dreiding.lib")):
    print("ERROR : GULP_LIB or dreiding.lib not found!", flush=True)
    sys.exit(1)

gin = sys.stdin.read()
lines = [ln.strip() for ln in gin.splitlines() if ln.strip()]
in_frac = False
in_species = False
frac_atoms = []
species_map = {{}}
for ln in lines:
    low = ln.lower()
    if low == "frac":
        in_frac = True
        in_species = False
        continue
    if low == "species":
        in_frac = False
        in_species = True
        continue
    if low.startswith("library") or low.startswith("output") or low.startswith("nobond") or low.startswith("rtol"):
        in_frac = False
        in_species = False
        continue
    if in_frac:
        tok = ln.split()[0]
        if "_" in tok:
            print(f"ERROR : underscore in frac atom label {{tok}}", flush=True)
            sys.exit(1)
        frac_atoms.append(tok)
    elif in_species:
        parts = ln.split()
        if len(parts) >= 3:
            species_map[parts[0]] = parts[2]

if not species_map or any(tok not in species_map for tok in frac_atoms):
    print("ERROR : missing species mapping for frac atoms!", flush=True)
    sys.exit(1)

n_si = sum(1 for tok in frac_atoms if species_map[tok].startswith("Si"))
n_c  = sum(1 for tok in frac_atoms if species_map[tok].startswith("C_"))
n_n  = sum(1 for tok in frac_atoms if species_map[tok].startswith("N_"))

# 特殊超时测试标记：若目录名包含 HANG_MOL 则休眠 6 秒触发 timeout=2s 熔断
if "HANG_MOL" in os.getcwd():
    time.sleep(6.0)

# 给出确定性、按装载数 n_osda 精确满足广延性的模拟总能 (eV)：
#   empty zeolite: -100.0 eV
#   gas OSDA:      -10.0 eV
#   complex:       -100.0 + n_osda * (-10.0 - 1.45 - 0.02*(n_c%5)) eV
if n_si > 0 and n_c == 0:
    energy_ev = -100.0
elif n_si == 0:
    energy_ev = -10.0
else:
    n_load = max(1, n_n)
    energy_ev = -100.0 + n_load * (-10.0 - 1.45 - 0.02 * (n_c % 5))

print("GENERAL UTILITY LATTICE PROGRAM (GULP 6.2 MOCK)")
print("**** Optimisation achieved ****")
print(f"Final energy = {{energy_ev:.6f}} eV")
""",
        encoding="utf-8",
    )

    if sys.platform.startswith("win"):
        exe_path = tmp_dir / "mock_gulp.cmd"
        exe_path.write_text(f'@echo off\n"{sys.executable}" "{py_worker}"\n', encoding="utf-8")
    else:
        exe_path = tmp_dir / "mock_gulp.sh"
        exe_path.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "{py_worker}"\n', encoding="utf-8")
        exe_path.chmod(0o755)
    return exe_path, lib_dir


def test_end_to_end_stage1_stage2_stage3_and_timeout_resume() -> None:
    cfg = load_yaml(REPO_ROOT / "configs" / "screening_2m.yaml")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ------------------------------------------------------------------
        # Stage 1: 生成含脏数据与重复项的微型虚拟库并运行流式多进程初筛
        # ------------------------------------------------------------------
        raw_smi_csv = generate_offline_zeobind_smoke_smiles(tmp / "raw_zb.csv", num_molecules=120, seed=42)
        # 混入 3 条应被 2D 规则直接拦截的非法样本（中性分子、含硫超白名单、过小分子）
        extra_bad = "\nBAD_NEUTRAL,CCCCCCCCCC\nBAD_SULFUR,CC[N+](C)(C)CS\nBAD_TINY,C[N+](C)(C)C\n"
        raw_smi_csv.write_text(raw_smi_csv.read_text(encoding="utf-8") + extra_bad, encoding="utf-8")

        s1_out = tmp / "stage1_survivors.parquet"
        s1_stats = tmp / "stage1_stats.json"
        cfg_s1 = dict(cfg)
        cfg_s1["stage1_filter"] = dict(cfg["stage1_filter"], num_workers=1, chunk_size=60)
        res1 = run_stage1_screening_filter(
            library_path=raw_smi_csv,
            output_path=s1_out,
            screening_cfg=cfg_s1,
            run_mode="smoke",
            stats_json_path=s1_stats,
        )
        assert res1["final_dedup_survivors"] >= 4, f"Stage 1 存活分子过少: {res1}"
        actual_s1_file = Path(res1["output_path"])
        df_s1 = pd.read_parquet(actual_s1_file) if actual_s1_file.suffix == ".parquet" else pd.read_csv(actual_s1_file)
        assert "BAD_NEUTRAL" not in set(df_s1["mol_id"])
        assert "BAD_SULFUR" not in set(df_s1["mol_id"])
        assert "BAD_TINY" not in set(df_s1["mol_id"])
        assert bool((df_s1["sa_score"] <= 3.8).all())
        print(f"[PASS] Stage 1 初筛校验通过: 读取 {res1['total_read']} -> 留存 {len(df_s1)} (非法分子 100% 拦截)")

        # ------------------------------------------------------------------
        # Stage 2: 跨进程 VOID 对接 + HGE-Former 系综推理 + 新颖度与帕累托优选
        # ------------------------------------------------------------------
        zeo_cifs = _write_demo_zeolite_cifs(tmp / "iza_cifs")
        torch.manual_seed(42)
        model = HGEFormer(hidden_dim=48, num_layers=2, num_heads=4, pool_mode="boltzmann_gate")

        cfg_s2 = dict(cfg)
        cfg_s2["stage2_void_hge"] = dict(
            cfg["stage2_void_hge"],
            smoke_max_candidates=4,
            k_poses_smoke=3,
            void_num_workers=2,
            pareto_selection=dict(
                cfg["stage2_void_hge"]["pareto_selection"],
                gulp_verify_cha_top_smoke=1,
                gulp_verify_aei_selective_top_smoke=1,
            ),
        )
        known_osdb = ["C[N+](C)(C)C12CC3CC(CC(C3)C1)C2", "CC[N+](CC)(CC)CC"]
        ranked_csv = tmp / "stage2_top100.csv"
        gulp_manifest = tmp / "stage2_top60_for_gulp.json"
        poses_tar = tmp / "poses_archive.tar.gz"

        res2 = run_stage2_screening(
            stage1_table_path=actual_s1_file,
            model=model,
            zeolite_cifs=zeo_cifs,
            known_osdb_smiles=known_osdb,
            screening_cfg=cfg_s2,
            output_ranked_csv=ranked_csv,
            output_gulp_manifest_json=gulp_manifest,
            poses_dir=tmp / "void_poses",
            poses_archive_tar=poses_tar,
            run_mode="smoke",
            void_python=sys.executable,
            device="cpu",
        )
        assert res2["num_docking_tasks_ok"] == 8, f"Stage 2 对接应完成 4×2=8 项: {res2}"
        assert ranked_csv.exists() and gulp_manifest.exists() and poses_tar.exists()
        df_ranked = pd.read_csv(ranked_csv)
        assert "delta_e_sel" in df_ranked.columns and "tanimoto_smax" in df_ranked.columns
        assert "is_pareto_optimal" in df_ranked.columns
        print(
            f"[PASS] Stage 2 跨进程对接 + HGE-Former 精排通过 | 对接={res2['num_docking_tasks_ok']}/8 | "
            f"优选进入 Stage 3={res2['num_selected_for_gulp']}"
        )

        # ------------------------------------------------------------------
        # Stage 3: GULP 6.2 协议 + 2s 硬超时熔断 + 增量 CSV + resume 零重复校验
        # ------------------------------------------------------------------
        mock_gulp_bin, mock_gulp_lib = _create_mock_gulp_executable(tmp)
        manifest_obj = json.loads(gulp_manifest.read_text(encoding="utf-8"))
        # 额外插入一条刻意卡死 6s 的畸形任务 HANG_MOL，实测 timeout=2s 熔断不阻塞整批运行
        hang_task = dict(manifest_obj["tasks"][0])
        hang_task["mol_id"] = "HANG_MOL_001"
        manifest_obj["tasks"].append(hang_task)
        test_manifest_p = tmp / "stage3_with_timeout_manifest.json"
        test_manifest_p.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

        s3_csv = tmp / "stage3_verified.csv"
        rows_run1 = run_gulp_batch(
            manifest_path=test_manifest_p,
            output_csv=s3_csv,
            work_root=tmp / "gulp_work",
            gulp_bin=str(mock_gulp_bin),
            gulp_lib=str(mock_gulp_lib),
            timeout_sec=2,
            num_workers=2,
            resume=True,
        )
        assert len(rows_run1) == len(manifest_obj["tasks"])

        df_s3 = pd.read_csv(s3_csv)
        assert len(df_s3) == len(manifest_obj["tasks"])
        hang_rows = df_s3[df_s3["mol_id"] == "HANG_MOL_001"]
        assert len(hang_rows) == 1 and hang_rows.iloc[0]["status"] == "timeout", (
            f"超时熔断未正确触发: {hang_rows.to_dict(orient='records')}"
        )
        ok_rows = df_s3[df_s3["status"] == "ok"]
        assert len(ok_rows) == len(manifest_obj["tasks"]) - 1
        # 校验精确结合能公式 (E_complex - E_zeo - n*E_osda)/n 落入预期数值 (-139.9 ~ -148 kJ/mol)
        assert bool((ok_rows["e_bind_gulp_osda"] < -135.0).all())
        assert bool((ok_rows["e_bind_gulp_osda"] > -155.0).all())

        # 测试 resume=True：再次运行应跳过全部已完成行，CSV 行数严禁重复增加
        rows_run2 = run_gulp_batch(
            manifest_path=test_manifest_p,
            output_csv=s3_csv,
            work_root=tmp / "gulp_work",
            gulp_bin=str(mock_gulp_bin),
            gulp_lib=str(mock_gulp_lib),
            timeout_sec=2,
            num_workers=2,
            resume=True,
        )
        assert len(rows_run2) == 0
        assert len(pd.read_csv(s3_csv)) == len(df_s3)

        # 汇总统计与明星分子 JSON 导出校验
        s3_summary = summarize_gulp_verification(
            verified_csv=s3_csv,
            screening_cfg=cfg,
            summary_json_path=tmp / "s3_summary.json",
            star_candidates_json_path=tmp / "s3_stars.json",
        )
        assert s3_summary["num_ok"] == len(ok_rows) and s3_summary["num_timeout"] == 1
        assert (tmp / "s3_summary.json").exists() and (tmp / "s3_stars.json").exists()

        print(
            f"[PASS] Stage 3 GULP 协议、GULP_LIB 注入、timeout=2s 熔断 (timeout={s3_summary['num_timeout']})、"
            f"增量 CSV 与 resume 零重复续跑校验全部通过！"
        )


from src.screening.stage3_gulp_verifier import _archive_if_stale_pre_v2_csv


def test_stale_pre_v2_csv_invalidation() -> None:
    with tempfile.TemporaryDirectory(prefix="zeohge_stale_csv_") as tmp_s:
        tmp = Path(tmp_s)
        # 1. 含旧版 e_osda_gas_kj==0 的异常 CSV 必须被自动备份并清理
        bad_csv = tmp / "stage3_gulp62_verified_top60.csv"
        pd.DataFrame(
            [
                {"mol_id": "ZB_MONO_1", "zeolite_code": "AEI", "status": "ok", "e_osda_gas_kj": 0.0},
                {"mol_id": "ZB_MONO_2", "zeolite_code": "CHA", "status": "ok", "e_osda_gas_kj": 0.0},
            ]
        ).to_csv(bad_csv, index=False)
        archived = _archive_if_stale_pre_v2_csv(bad_csv, run_mode="full")
        assert archived is True and not bad_csv.exists()
        assert (tmp / "stage3_gulp62_verified_top60.csv.bak_pre_v2").exists()

        # 2. 正常非零气相能的 full CSV 绝不被误删
        good_csv = tmp / "stage3_good.csv"
        pd.DataFrame(
            [
                {"mol_id": "ZB_MONO_1", "zeolite_code": "AEI", "status": "ok", "e_osda_gas_kj": 185.4},
                {"mol_id": "ZB_MONO_2", "zeolite_code": "CHA", "status": "ok", "e_osda_gas_kj": 212.7},
            ]
        ).to_csv(good_csv, index=False)
        assert _archive_if_stale_pre_v2_csv(good_csv, run_mode="full") is False and good_csv.exists()
        print("[PASS] 旧版异常 GULP CSV 自动识别备份与正常缓存保留校验通过")


def test_outlier_filter_and_stratified_summary() -> None:
    from src.screening.stage3_gulp_verifier import (
        _select_stratified_calibration_pairs,
        filter_physically_valid_gulp_df,
    )

    cfg = load_yaml(REPO_ROOT / "configs" / "screening_2m.yaml")
    with tempfile.TemporaryDirectory(prefix="zeohge_strat_") as tmp_s:
        tmp = Path(tmp_s)
        top60_csv = tmp / "top60.csv"
        pd.DataFrame(
            [
                # 异常双分子融合行（CHA n_osda=2, -691.56）必须被彻底拦截
                {"mol_id": "BAD_MERGED", "smiles": "CC[N+](C)(C)C", "zeolite_code": "CHA", "status": "ok", "n_osda": 2, "e_bind_gulp_osda": -691.56, "hge_pred_osda": -78.2, "delta_e_sel": -80.0, "sa_score": 3.1, "tanimoto_smax": 0.24, "gulp_elapsed_sec": 95.0, "hge_inference_ms": 75.0},
                # 正常 CHA (n_osda=3) 与 AEI (n_osda=4) 明星候选
                {"mol_id": "STAR_1", "smiles": "CC[N+](C)(C)CC", "zeolite_code": "AEI", "status": "ok", "n_osda": 4, "e_bind_gulp_osda": -163.4, "hge_pred_osda": -168.5, "delta_e_sel": -35.0, "sa_score": 2.69, "tanimoto_smax": 0.47, "gulp_elapsed_sec": 90.0, "hge_inference_ms": 75.0},
                {"mol_id": "STAR_2", "smiles": "CC[N+](C)(C)CCC", "zeolite_code": "AEI", "status": "ok", "n_osda": 4, "e_bind_gulp_osda": -156.0, "hge_pred_osda": -170.0, "delta_e_sel": -28.0, "sa_score": 3.26, "tanimoto_smax": 0.23, "gulp_elapsed_sec": 88.0, "hge_inference_ms": 75.0},
                {"mol_id": "STAR_3", "smiles": "CC[N+](C)(C)CCCC", "zeolite_code": "AEI", "status": "ok", "n_osda": 4, "e_bind_gulp_osda": -146.3, "hge_pred_osda": -153.7, "delta_e_sel": -22.0, "sa_score": 3.14, "tanimoto_smax": 0.23, "gulp_elapsed_sec": 92.0, "hge_inference_ms": 75.0},
                {"mol_id": "CHA_OK1", "smiles": "CC[N+](C)(C)C1CC1", "zeolite_code": "CHA", "status": "ok", "n_osda": 3, "e_bind_gulp_osda": -125.5, "hge_pred_osda": -111.5, "delta_e_sel": -8.0, "sa_score": 2.45, "tanimoto_smax": 0.41, "gulp_elapsed_sec": 110.0, "hge_inference_ms": 75.0},
                {"mol_id": "CHA_OK2", "smiles": "CC[N+](C)(C)C1CCC1", "zeolite_code": "CHA", "status": "ok", "n_osda": 3, "e_bind_gulp_osda": -104.7, "hge_pred_osda": -149.1, "delta_e_sel": 5.0, "sa_score": 2.73, "tanimoto_smax": 0.32, "gulp_elapsed_sec": 115.0, "hge_inference_ms": 75.0},
                {"mol_id": "CHA_OK3", "smiles": "CC[N+](C)(C)C1CCCC1", "zeolite_code": "CHA", "status": "ok", "n_osda": 3, "e_bind_gulp_osda": -87.1, "hge_pred_osda": -140.0, "delta_e_sel": 12.0, "sa_score": 3.40, "tanimoto_smax": 0.35, "gulp_elapsed_sec": 112.0, "hge_inference_ms": 75.0},
                # 假定另一条能量恰落入 [-350, 50] 但 n_osda=2 的融合异常行也应被拦截
                {"mol_id": "BAD_MERGED_IN_RANGE", "smiles": "CC[N+](C)(C)C", "zeolite_code": "CHA", "status": "ok", "n_osda": 2, "e_bind_gulp_osda": -290.0, "hge_pred_osda": -110.0, "delta_e_sel": -40.0, "sa_score": 3.0, "tanimoto_smax": 0.30, "gulp_elapsed_sec": 100.0, "hge_inference_ms": 75.0},
            ]
        ).to_csv(top60_csv, index=False)

        filtered = filter_physically_valid_gulp_df(
            pd.read_csv(top60_csv), sanity_range=(-350.0, 50.0), expected_loadings={"AEI": 4, "CHA": 3}
        )
        assert "BAD_MERGED" not in set(filtered["mol_id"])
        assert "BAD_MERGED_IN_RANGE" not in set(filtered["mol_id"])
        assert len(filtered) == 6

        # 全能谱分层校准 CSV 应更新相关性主指标同时严格保留 Top60 明星分子与命中数
        calib_csv = tmp / "stratified_calib.csv"
        xs = np.linspace(-170.0, 20.0, 24)
        pd.DataFrame(
            {
                "mol_id": [f"CAL_{i:02d}" for i in range(24)],
                "smiles": ["CC[N+](C)(C)CC"] * 24,
                "zeolite_code": ["AEI"] * 12 + ["CHA"] * 12,
                "status": ["ok"] * 24,
                "n_osda": [4] * 12 + [3] * 12,
                "e_bind_gulp_osda": xs,
                "hge_pred_osda": xs + np.linspace(-6.0, 6.0, 24),
                "gulp_elapsed_sec": [80.0] * 24,
                "hge_inference_ms": [75.0] * 24,
            }
        ).to_csv(calib_csv, index=False)

        stars_p = tmp / "stars.json"
        sum_p = tmp / "summary.json"
        res = summarize_gulp_verification(
            verified_csv=top60_csv,
            screening_cfg=cfg,
            summary_json_path=sum_p,
            star_candidates_json_path=stars_p,
            stratified_calib_csv=calib_csv,
        )
        stars_out = json.loads(stars_p.read_text(encoding="utf-8"))
        assert stars_out[0]["mol_id"] == "STAR_1"
        assert all(s["mol_id"] not in ("BAD_MERGED", "BAD_MERGED_IN_RANGE") for s in stars_out)
        assert res["calibration_mode"] == "stratified_full_spectrum"
        assert res["spearman_rho_vs_gulp"] > 0.98
        assert res["num_novel_verified_hits"] == 6

        # 验证盲态分箱选样在全能谱均匀取样
        rng = np.random.default_rng(42)
        pool = pd.DataFrame(
            {
                "mol_id": [f"M_{i}" for i in range(180)],
                "zeolite_code": ["AEI" if i % 2 == 0 else "CHA" for i in range(180)],
                "hge_pred_osda": rng.uniform(-180.0, 20.0, size=180),
                "best_dmin_hg": rng.uniform(1.7, 2.8, size=180),
            }
        )
        sel = _select_stratified_calibration_pairs(pool, n_bins=6, n_per_bin=6, seed=42)
        assert len(sel) == 36
        assert float(sel["hge_pred_osda"].max() - sel["hge_pred_osda"].min()) > 150.0
        print("[PASS] 异常融合构象过滤、全能谱盲态分箱与双表汇总校验全部通过")


if __name__ == "__main__":
    test_syntax_and_zero_torch_in_void_worker()
    test_gulp_gin_and_got_parser()
    test_stale_pre_v2_csv_invalidation()
    test_outlier_filter_and_stratified_summary()
    test_end_to_end_stage1_stage2_stage3_and_timeout_resume()
    print("\n=== ALL PHASE 5 SCREENING & CROSS-PROCESS CHECKS PASSED ===")
