"""第三阶：GULP 6.2 Dreiding 力场弛豫闭环验证调度器与统计汇总（Stage 3 Verifier）。

对应技术方案第 2.4 (3) 节与第 5.2 节：
1. 调用 scripts/run_gulp_worker.py（或在进程内直接调用其并行守护接口）对 Stage 2 筛出的
   Top 60 候选复合物执行 Dreiding 力场能量最小化（单任务硬超时 timeout=240s）；
2. 逐条实时追加结果至云盘 stage3_gulp62_verified_top60.csv，支持断连重连后零重复续跑；
3. 自动汇总 HGE-Former 预测结合能与 GULP 6.2 实测结合能的一致性指标（MAE、RMSE、R²、Spearman ρ）、
   单体系计算加速比（GULP 耗时 / HGE-Former 推理耗时），并甄选 Top 6 明星新型季铵盐候选分子供图 7 展示。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..utils.colab_sync import atomic_save_json, get_repo_root, load_yaml
from ..utils.metrics import mae, r2_score, rmse, spearman_rho

PathLike = Union[str, Path]


def summarize_gulp_verification(
    verified_csv: PathLike,
    screening_cfg: Optional[Dict[str, Any]] = None,
    summary_json_path: Optional[PathLike] = None,
    star_candidates_json_path: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """汇总 Stage 3 GULP 6.2 力场验证结果，计算预测-实测一致性、加速比与 Top 6 明星候选分子。"""
    csv_p = Path(verified_csv)
    if not csv_p.exists():
        raise FileNotFoundError(f"GULP 验证结果 CSV 不存在: {csv_p}")

    df = pd.read_csv(csv_p)
    s3 = (screening_cfg or {}).get("stage3_gulp", {})
    s2 = (screening_cfg or {}).get("stage2_void_hge", {})
    s1 = (screening_cfg or {}).get("stage1_filter", {})

    sanity_range = s3.get("sanity_energy_range_osda", [-350.0, 50.0])
    e_lo, e_hi = float(sanity_range[0]), float(sanity_range[1])
    max_smax = float(s2.get("max_tanimoto_smax", 0.55))
    max_sa = float(s1.get("max_sa_score", 3.8))
    top_stars = int(s3.get("star_candidates_top_n", 6))

    n_total = int(len(df))
    n_ok = int((df["status"] == "ok").sum()) if "status" in df.columns else 0
    n_timeout = int((df["status"] == "timeout").sum()) if "status" in df.columns else 0
    n_failed = n_total - n_ok - n_timeout

    ok_df = df[df["status"] == "ok"].copy() if n_ok > 0 else pd.DataFrame()
    if not ok_df.empty:
        ok_df = ok_df[
            np.isfinite(ok_df["e_bind_gulp_osda"])
            & (ok_df["e_bind_gulp_osda"] >= e_lo)
            & (ok_df["e_bind_gulp_osda"] <= e_hi)
        ].copy()

    summary: Dict[str, Any] = {
        "verified_csv": str(csv_p),
        "num_total": n_total,
        "num_ok": n_ok,
        "num_physically_valid": int(len(ok_df)),
        "num_timeout": n_timeout,
        "num_failed": n_failed,
        "mae_osda_vs_gulp": math.nan,
        "rmse_osda_vs_gulp": math.nan,
        "r2_osda_vs_gulp": math.nan,
        "spearman_rho_vs_gulp": math.nan,
        "mean_gulp_sec": math.nan,
        "mean_hge_ms": math.nan,
        "speedup_factor": math.nan,
        "num_novel_verified_hits": 0,
    }

    star_records: List[Dict[str, Any]] = []
    if not ok_df.empty:
        # 预测值 vs GULP 实测值定量一致性
        valid_pair = ok_df[np.isfinite(ok_df["hge_pred_osda"])]
        if len(valid_pair) >= 2:
            yt = valid_pair["e_bind_gulp_osda"].to_numpy(dtype=np.float64)
            yp = valid_pair["hge_pred_osda"].to_numpy(dtype=np.float64)
            summary["mae_osda_vs_gulp"] = round(mae(yt, yp), 4)
            summary["rmse_osda_vs_gulp"] = round(rmse(yt, yp), 4)
            summary["r2_osda_vs_gulp"] = round(r2_score(yt, yp), 4)
            summary["spearman_rho_vs_gulp"] = round(spearman_rho(yt, yp), 4)

        mean_gulp_s = float(ok_df["gulp_elapsed_sec"].dropna().mean())
        mean_hge_ms = float(ok_df["hge_inference_ms"].dropna().mean()) if "hge_inference_ms" in ok_df.columns else math.nan
        summary["mean_gulp_sec"] = round(mean_gulp_s, 3)
        if math.isfinite(mean_hge_ms) and mean_hge_ms > 0.0:
            summary["mean_hge_ms"] = round(mean_hge_ms, 3)
            summary["speedup_factor"] = round(mean_gulp_s / (mean_hge_ms / 1000.0), 1)

        novel_mask = (
            (ok_df["tanimoto_smax"].fillna(1.0) < max_smax)
            & (ok_df["sa_score"].fillna(10.0) <= max_sa)
            & (ok_df["e_bind_gulp_osda"] < -60.0)
        )
        summary["num_novel_verified_hits"] = int(novel_mask.sum())

        # 按 GULP 实测结合能由强到弱排序选取 Top 6 明星分子
        star_df = ok_df.sort_values(by="e_bind_gulp_osda", ascending=True).head(top_stars)
        star_records = star_df.to_dict(orient="records")

    summary["star_candidates_count"] = len(star_records)

    if summary_json_path is not None:
        atomic_save_json(summary_json_path, summary)
    if star_candidates_json_path is not None:
        atomic_save_json(star_candidates_json_path, star_records)

    print(
        f"[Stage3-GULP] 验证完成: ok={n_ok}/{n_total} (timeout={n_timeout}, failed={n_failed}) | "
        f"vs GULP MAE={summary['mae_osda_vs_gulp']} kJ/mol, ρ={summary['spearman_rho_vs_gulp']} | "
        f"加速比={summary['speedup_factor']}x | 明星新分子={len(star_records)}"
    )
    return summary


def run_stage3_gulp_verification(
    gulp_manifest_json: PathLike,
    output_csv: PathLike,
    screening_cfg: Union[str, Path, Dict[str, Any]],
    work_dir: PathLike = "/tmp/zeohge_gulp_work",
    gulp_bin: Optional[PathLike] = None,
    gulp_lib: Optional[PathLike] = None,
    run_mode: str = "full",
    resume: bool = True,
    use_subprocess_worker: bool = True,
    summary_json_path: Optional[PathLike] = None,
    star_candidates_json_path: Optional[PathLike] = None,
    poses_archive_tar: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """端到端调度 Stage 3 GULP 6.2 力场弛豫验证与统计汇总（支持跨 Colab 会话自动解包云盘 CIF 归档）。"""
    cfg = (
        load_yaml(screening_cfg)
        if isinstance(screening_cfg, (str, Path))
        else dict(screening_cfg)
    )
    s3 = cfg.get("stage3_gulp", {})
    timeout_sec = int(s3.get("task_timeout_sec", 240))
    req_workers = int(s3.get("num_workers", -1))
    num_workers = (os.cpu_count() or 2) if req_workers <= 0 else req_workers
    max_cycles = int(s3.get("max_opt_cycles", 500))
    opt_keywords = tuple(s3.get("opt_keywords", ["opti", "conp"]))
    charge_method = str(s3.get("charge_method", "noelectrostatics"))
    force_field_lib = str(s3.get("force_field_lib", "dreiding.lib"))

    manifest_p = Path(gulp_manifest_json)
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    tasks = list(manifest_data.get("tasks", []))

    # 跨会话自动恢复 Top 60 对接 CIF：若本地路径不存在且云盘归档存在，自动解压并重映射 complex_cif 路径
    needs_unpack = any(not Path(str(t.get("complex_cif", ""))).exists() for t in tasks)
    remapped = False
    if needs_unpack and poses_archive_tar is not None and Path(poses_archive_tar).exists():
        extract_dir = Path(work_dir) / "extracted_top60_poses"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(poses_archive_tar, "r:gz") as tf:
            tf.extractall(extract_dir)
        new_tasks = []
        for t in tasks:
            tc = dict(t)
            orig_p = Path(str(tc.get("complex_cif", "")))
            if not orig_p.exists():
                cand_name = str(tc.get("complex_cif_name") or orig_p.name)
                cand_p = extract_dir / cand_name
                if cand_p.exists():
                    tc["complex_cif"] = str(cand_p)
                    remapped = True
            new_tasks.append(tc)
        tasks = new_tasks
        manifest_data = dict(manifest_data)
        manifest_data["tasks"] = tasks
        print(f"[Stage3-GULP] 已从云盘归档解包 Top 60 对接构象至本地: {extract_dir}")

    # smoke 模式下裁剪待验证复合物数量，控制 5 分钟内跑完
    if run_mode == "smoke":
        limit = int(s3.get("smoke_max_complexes", 2))
        manifest_data = dict(manifest_data)
        manifest_data["tasks"] = tasks[:limit]
        effective_manifest = Path(work_dir) / "stage3_smoke_manifest.json"
        atomic_save_json(effective_manifest, manifest_data)
    elif remapped:
        effective_manifest = Path(work_dir) / "stage3_remapped_manifest.json"
        atomic_save_json(effective_manifest, manifest_data)
    else:
        effective_manifest = manifest_p

    if use_subprocess_worker:
        worker_script = get_repo_root() / "scripts" / "run_gulp_worker.py"
        cmd = [
            sys.executable,
            str(worker_script),
            "--manifest", str(effective_manifest),
            "--output-csv", str(output_csv),
            "--work-dir", str(work_dir),
            "--timeout", str(timeout_sec),
            "--workers", str(num_workers),
        ]
        if gulp_bin is not None:
            cmd.extend(["--gulp-bin", str(gulp_bin)])
        if gulp_lib is not None:
            cmd.extend(["--gulp-lib", str(gulp_lib)])
        if not resume:
            cmd.append("--no-resume")
        subprocess.run(cmd, check=True)
    else:
        from scripts.run_gulp_worker import run_gulp_batch

        run_gulp_batch(
            manifest_path=effective_manifest,
            output_csv=Path(output_csv),
            work_root=Path(work_dir),
            gulp_bin=str(gulp_bin) if gulp_bin else None,
            gulp_lib=str(gulp_lib) if gulp_lib else None,
            timeout_sec=timeout_sec,
            num_workers=num_workers,
            resume=resume,
            opt_keywords=opt_keywords,
            charge_method=charge_method,
            force_field_lib=force_field_lib,
            max_cycles=max_cycles,
        )

    return summarize_gulp_verification(
        verified_csv=output_csv,
        screening_cfg=cfg,
        summary_json_path=summary_json_path,
        star_candidates_json_path=star_candidates_json_path,
    )
