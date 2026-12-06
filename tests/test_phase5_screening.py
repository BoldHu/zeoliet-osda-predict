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
    assert "library dreiding" in gin and "Si3" in gin and "O_3" in gin and "output cif out.cif" in gin

    got_ev = """
      GENERAL UTILITY LATTICE PROGRAM (GULP 6.2)
      **** Optimisation achieved ****
      Final energy =    -12.500000 eV
    """
    e_kj, conv, msg = parse_gulp_got_energy(got_ev)
    assert conv is True and e_kj is not None and math.isclose(e_kj, -12.5 * EV_TO_KJ_MOL, rel_tol=1e-9)

    got_err = "ERROR : Atom overlap too close!"
    e_err, conv_err, err_msg = parse_gulp_got_energy(got_err)
    assert e_err is None and not conv_err and "ERROR" in err_msg

    print("[PASS] GULP 6.2 Dreiding .gin 生成与 .got 能量/错误解析器校验通过")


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
n_si = sum(1 for ln in lines if ln.startswith("Si3"))
n_c  = sum(1 for ln in lines if ln.startswith("C_3"))
n_n  = sum(1 for ln in lines if ln.startswith("N_3"))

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


if __name__ == "__main__":
    test_syntax_and_zero_torch_in_void_worker()
    test_gulp_gin_and_got_parser()
    test_end_to_end_stage1_stage2_stage3_and_timeout_resume()
    print("\n=== ALL PHASE 5 SCREENING & CROSS-PROCESS CHECKS PASSED ===")
