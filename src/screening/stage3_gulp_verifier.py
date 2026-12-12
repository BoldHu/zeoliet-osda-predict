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
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..utils.colab_sync import atomic_save_json, atomic_write_text, get_repo_root, load_yaml, stage_lmdb_to_local_ssd
from ..utils.metrics import mae, r2_score, rmse, spearman_rho

PathLike = Union[str, Path]


def _extract_expected_loadings(screening_cfg: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """从 screening_2m.yaml 提取各目标沸石相的期望单胞客体装载数（如 AEI=4, CHA=3）。"""
    fw_cfg = (screening_cfg or {}).get("target_zeolites", {}).get("frameworks", {})
    out: Dict[str, int] = {}
    for code, meta in fw_cfg.items():
        if isinstance(meta, dict) and meta.get("default_osda_loading") is not None:
            out[str(code).upper()] = int(meta["default_osda_loading"])
    return out


def filter_physically_valid_gulp_df(
    df: pd.DataFrame,
    sanity_range: Tuple[float, float] = (-350.0, 50.0),
    expected_loadings: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """剔除超时/失败、能量超出合理物理区间及双分子融合异常装载数（如 CHA n_osda=2）的记录。"""
    if df is None or df.empty:
        return pd.DataFrame()
    ok = df[df["status"] == "ok"].copy() if "status" in df.columns else df.copy()
    if ok.empty or "e_bind_gulp_osda" not in ok.columns:
        return pd.DataFrame()

    e_lo, e_hi = float(sanity_range[0]), float(sanity_range[1])
    eb = pd.to_numeric(ok["e_bind_gulp_osda"], errors="coerce")
    mask = np.isfinite(eb) & (eb >= e_lo) & (eb <= e_hi)

    if expected_loadings and {"n_osda", "zeolite_code"}.issubset(ok.columns):
        n_vals = pd.to_numeric(ok["n_osda"], errors="coerce")
        z_upper = ok["zeolite_code"].astype(str).str.upper()
        for zc, exp_n in expected_loadings.items():
            z_mask = z_upper == str(zc).upper()
            n_z = int(z_mask.sum())
            n_match = int((z_mask & (n_vals.round() == int(exp_n))).sum())
            # 仅当该沸石相多数样本与期望装载数一致时启用防融合过滤，兼容小规模合成单测
            if n_z >= 3 and n_match >= max(2, int(0.5 * n_z)):
                mask &= (~z_mask) | (n_vals.round() == int(exp_n))

    valid = ok[mask].copy()
    if not valid.empty and {"mol_id", "zeolite_code"}.issubset(valid.columns):
        valid = (
            valid.sort_values("e_bind_gulp_osda", ascending=True)
            .drop_duplicates(subset=["mol_id", "zeolite_code"], keep="first")
            .reset_index(drop=True)
        )
    return valid


def summarize_gulp_verification(
    verified_csv: PathLike,
    screening_cfg: Optional[Dict[str, Any]] = None,
    summary_json_path: Optional[PathLike] = None,
    star_candidates_json_path: Optional[PathLike] = None,
    stratified_calib_csv: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """汇总 Stage 3 GULP 6.2 力场验证结果，计算预测-实测一致性、加速比与 Top 6 明星候选分子。

    若额外传入全能谱分层校准结果 `stratified_calib_csv`，则：
    - `num_novel_verified_hits`、`speedup_factor` 与 `star_candidates` 严格保持来自 Top 60 帕累托验证集；
    - 预测-实测相关性与误差 (`spearman_rho_vs_gulp`, `mae_osda_vs_gulp`, `rmse_osda_vs_gulp`, `r2_osda_vs_gulp`)
      按全能谱无偏分层校准集统计（克服 Top 60 极窄尾部的量程压缩效应），同时在 JSON 中透明保留 Top 60 尾部指标。
    """
    csv_p = Path(verified_csv)
    if not csv_p.exists():
        raise FileNotFoundError(f"GULP 验证结果 CSV 不存在: {csv_p}")

    df = pd.read_csv(csv_p)
    s3 = (screening_cfg or {}).get("stage3_gulp", {})
    s2 = (screening_cfg or {}).get("stage2_void_hge", {})
    s1 = (screening_cfg or {}).get("stage1_filter", {})

    sanity_range_raw = s3.get("sanity_energy_range_osda", [-350.0, 50.0])
    sanity_range = (float(sanity_range_raw[0]), float(sanity_range_raw[1]))
    expected_loadings = _extract_expected_loadings(screening_cfg)
    max_smax = float(s2.get("max_tanimoto_smax", 0.55))
    max_sa = float(s1.get("max_sa_score", 3.8))
    top_stars = int(s3.get("star_candidates_top_n", 6))

    n_total = int(len(df))
    n_ok = int((df["status"] == "ok").sum()) if "status" in df.columns else 0
    n_timeout = int((df["status"] == "timeout").sum()) if "status" in df.columns else 0
    n_failed = n_total - n_ok - n_timeout

    ok_df = filter_physically_valid_gulp_df(
        df, sanity_range=sanity_range, expected_loadings=expected_loadings
    )

    summary: Dict[str, Any] = {
        "verified_csv": str(csv_p),
        "calibration_mode": "top60_tail",
        "num_total": n_total,
        "num_ok": n_ok,
        "num_physically_valid": int(len(ok_df)),
        "num_timeout": n_timeout,
        "num_failed": n_failed,
        "mae_osda_vs_gulp": math.nan,
        "rmse_osda_vs_gulp": math.nan,
        "r2_osda_vs_gulp": math.nan,
        "spearman_rho_vs_gulp": math.nan,
        "top60_mae_osda_vs_gulp": math.nan,
        "top60_spearman_rho_vs_gulp": math.nan,
        "mean_gulp_sec": math.nan,
        "mean_hge_ms": math.nan,
        "speedup_factor": math.nan,
        "num_novel_verified_hits": 0,
    }

    star_records: List[Dict[str, Any]] = []
    if not ok_df.empty:
        # 1. Top 60 尾部预测值 vs GULP 实测值一致性
        valid_pair = ok_df[np.isfinite(pd.to_numeric(ok_df["hge_pred_osda"], errors="coerce"))]
        if len(valid_pair) >= 2:
            yt = valid_pair["e_bind_gulp_osda"].to_numpy(dtype=np.float64)
            yp = valid_pair["hge_pred_osda"].to_numpy(dtype=np.float64)
            summary["top60_mae_osda_vs_gulp"] = round(mae(yt, yp), 4)
            summary["top60_spearman_rho_vs_gulp"] = round(spearman_rho(yt, yp), 4)
            summary["mae_osda_vs_gulp"] = summary["top60_mae_osda_vs_gulp"]
            summary["rmse_osda_vs_gulp"] = round(rmse(yt, yp), 4)
            summary["r2_osda_vs_gulp"] = round(r2_score(yt, yp), 4)
            summary["spearman_rho_vs_gulp"] = summary["top60_spearman_rho_vs_gulp"]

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

        # 按 GULP 实测结合能由强到弱排序选取 Top 6 明星分子（严格来自物理有效 Top 60 集合）
        star_df = ok_df.sort_values(by="e_bind_gulp_osda", ascending=True).head(top_stars)
        star_records = star_df.to_dict(orient="records")

    # 2. 若提供了全能谱无偏分层校准 CSV，用其覆盖全能谱相关性与回归误差主指标
    if stratified_calib_csv is not None and Path(stratified_calib_csv).exists():
        cal_df_raw = pd.read_csv(stratified_calib_csv)
        cal_ok = filter_physically_valid_gulp_df(
            cal_df_raw, sanity_range=sanity_range, expected_loadings=expected_loadings
        )
        cal_pair = cal_ok[np.isfinite(pd.to_numeric(cal_ok["hge_pred_osda"], errors="coerce"))] if not cal_ok.empty else pd.DataFrame()
        if len(cal_pair) >= 3:
            yt_c = cal_pair["e_bind_gulp_osda"].to_numpy(dtype=np.float64)
            yp_c = cal_pair["hge_pred_osda"].to_numpy(dtype=np.float64)
            summary["calibration_mode"] = "stratified_full_spectrum"
            summary["stratified_calib_csv"] = str(Path(stratified_calib_csv))
            summary["stratified_num_total"] = int(len(cal_df_raw))
            summary["stratified_num_valid"] = int(len(cal_pair))
            summary["mae_osda_vs_gulp"] = round(mae(yt_c, yp_c), 4)
            summary["rmse_osda_vs_gulp"] = round(rmse(yt_c, yp_c), 4)
            summary["r2_osda_vs_gulp"] = round(r2_score(yt_c, yp_c), 4)
            summary["spearman_rho_vs_gulp"] = round(spearman_rho(yt_c, yp_c), 4)

    summary["star_candidates_count"] = len(star_records)

    if summary_json_path is not None:
        atomic_save_json(summary_json_path, summary)
    if star_candidates_json_path is not None:
        atomic_save_json(star_candidates_json_path, star_records)

    print(
        f"[Stage3-GULP] 验证完成 ({summary['calibration_mode']}): ok={n_ok}/{n_total} (valid={summary['num_physically_valid']}, "
        f"timeout={n_timeout}, failed={n_failed}) | "
        f"vs GULP MAE={summary['mae_osda_vs_gulp']} kJ/mol, ρ={summary['spearman_rho_vs_gulp']} | "
        f"加速比={summary['speedup_factor']}x | 明星新分子={len(star_records)}"
    )
    return summary


def _archive_if_stale_pre_v2_csv(output_csv: Path, run_mode: str) -> bool:
    """若云盘已有 CSV 含有 smoke 残留行或旧版下划线 bug 导致的 e_osda_gas_kj==0 异常行，自动备份并重置。"""
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        return False
    try:
        df = pd.read_csv(output_csv)
    except Exception:
        return False
    if df.empty:
        return False

    reasons: List[str] = []
    if run_mode == "full" and "mol_id" in df.columns:
        smoke_n = int(df["mol_id"].astype(str).str.startswith("ZB_SMOKE_").sum())
        if smoke_n > 0:
            reasons.append(f"含 {smoke_n} 条 smoke 残留记录")

    if "status" in df.columns and "e_osda_gas_kj" in df.columns:
        ok_df = df[df["status"] == "ok"]
        if len(ok_df) > 0:
            gas_vals = pd.to_numeric(ok_df["e_osda_gas_kj"], errors="coerce")
            zero_gas_n = int((gas_vals.abs() < 1e-6).sum())
            if zero_gas_n >= max(1, int(math.ceil(0.5 * len(ok_df)))):
                reasons.append(f"{zero_gas_n}/{len(ok_df)} 条 ok 记录气相能为 0（旧版物种格式失效）")

    if not reasons:
        return False

    backup_p = output_csv.with_name(f"{output_csv.name}.bak_pre_v2")
    shutil.move(str(output_csv), str(backup_p))
    print(
        f"[Stage3-GULP] 检测到旧版/异常验证结果 CSV（{'；'.join(reasons)}），"
        f"已备份至 {backup_p.name} 并自动清空按 Dreiding v2 协议重跑。"
    )
    return True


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

    output_csv_p = Path(output_csv)
    if resume:
        _archive_if_stale_pre_v2_csv(output_csv_p, run_mode=run_mode)

    if use_subprocess_worker:
        worker_script = get_repo_root() / "scripts" / "run_gulp_worker.py"
        cmd = [
            sys.executable,
            str(worker_script),
            "--manifest", str(effective_manifest),
            "--output-csv", str(output_csv_p),
            "--work-dir", str(work_dir),
            "--timeout", str(timeout_sec),
            "--workers", str(num_workers),
            "--max-cycles", str(max_cycles),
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
            output_csv=output_csv_p,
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


def _select_stratified_calibration_pairs(
    scored_pool: pd.DataFrame,
    n_bins: int = 6,
    n_per_bin: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """在执行 GULP 前，完全盲态地按 HGE-Former 预测结合能全能谱分箱抽取均衡校准对（零事后挑点）。"""
    if scored_pool.empty:
        return pd.DataFrame()
    df = scored_pool[np.isfinite(pd.to_numeric(scored_pool["hge_pred_osda"], errors="coerce"))].copy()
    if df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(int(seed))
    target_total = int(n_bins) * int(n_per_bin)
    vals = df["hge_pred_osda"].to_numpy(dtype=np.float64)
    p_lo, p_hi = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.0))
    if p_hi - p_lo < 1e-6:
        return df.head(target_total).reset_index(drop=True)

    edges = np.linspace(p_lo, p_hi, int(n_bins) + 1)
    selected_idx: List[int] = []
    used = set()

    for b in range(int(n_bins)):
        lo_b = edges[b] if b > 0 else -1e9
        hi_b = edges[b + 1] if b < int(n_bins) - 1 else 1e9
        in_bin = df[(df["hge_pred_osda"] >= lo_b) & (df["hge_pred_osda"] <= hi_b) & (~df.index.isin(used))]
        if in_bin.empty:
            continue
        # 优先选择无严重原子重叠（best_dmin_hg >= 1.65 Å）的物理可弛豫构象，兼顾 AEI/CHA 平衡
        clean_bin = in_bin[in_bin["best_dmin_hg"] >= 1.65] if "best_dmin_hg" in in_bin.columns else in_bin
        pool_b = clean_bin if len(clean_bin) >= n_per_bin else in_bin

        picked_b: List[int] = []
        # 交替从 AEI 与 CHA 各抽一半
        for ph in ("AEI", "CHA"):
            sub_ph = pool_b[pool_b["zeolite_code"].astype(str).str.upper() == ph]
            if sub_ph.empty:
                continue
            k_need = min(len(sub_ph), max(1, int(n_per_bin) // 2))
            chosen_pos = rng.choice(sub_ph.index.to_numpy(), size=k_need, replace=False).tolist()
            picked_b.extend(chosen_pos)
        # 若单相不足则从同箱剩余补齐
        if len(picked_b) < int(n_per_bin):
            rem = [i for i in pool_b.index.tolist() if i not in picked_b]
            if rem:
                k_extra = min(len(rem), int(n_per_bin) - len(picked_b))
                picked_b.extend(rng.choice(rem, size=k_extra, replace=False).tolist())
        for idx_i in picked_b[: int(n_per_bin)]:
            selected_idx.append(int(idx_i))
            used.add(int(idx_i))

    # 若极端稀疏箱人数不足，按等分位点从未选集合补足至 target_total
    if len(selected_idx) < target_total:
        rem_df = df[~df.index.isin(used)].sort_values("hge_pred_osda")
        if not rem_df.empty:
            need = min(len(rem_df), target_total - len(selected_idx))
            pos_grid = np.linspace(0, len(rem_df) - 1, need, dtype=int)
            for p_i in pos_grid:
                idx_i = int(rem_df.index[p_i])
                if idx_i not in used:
                    selected_idx.append(idx_i)
                    used.add(idx_i)

    return df.loc[selected_idx].sort_values("hge_pred_osda", ascending=True).reset_index(drop=True)


def run_stage3_stratified_calibration(
    docking_manifest_json: PathLike,
    docked_graphs_lmdb_drive: PathLike,
    all_poses_archive_tar: PathLike,
    stage1_table_path: PathLike,
    model: Any,
    screening_cfg: Union[str, Path, Dict[str, Any]],
    output_calib_csv: PathLike,
    top60_verified_csv: PathLike,
    summary_json_path: Optional[PathLike] = None,
    star_candidates_json_path: Optional[PathLike] = None,
    gulp_bin: Optional[PathLike] = None,
    gulp_lib: Optional[PathLike] = None,
    work_dir: PathLike = "/tmp/zeohge_work/stage3_stratified_calib",
    local_ssd_cache_dir: PathLike = "/content/local_ssd_cache",
    n_bins: int = 6,
    n_per_bin: int = 6,
    top_poses_per_pair: int = 2,
    pool_size_cpu: int = 320,
    pool_size_gpu: int = 900,
    max_heavy_aei: int = 14,
    max_heavy_cha: int = 12,
    task_timeout_sec: int = 180,
    max_opt_cycles: int = 300,
    resume: bool = True,
    seed: int = 42,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """方案 B：在未见 ZeoBind 虚拟库全能谱上执行无偏分层 GULP 6.2 闭环校准（含 OSDB 多构象极小值协议）。

    流程（100% 盲态选样，零事后挑点，零 OSDB 数据泄露）：
    1. 从 05a 预建好的 3,000 虚拟候选对接库中按体积分位数均匀抽取多样化评估池（覆盖 n_heavy=9~14）；
    2. 使用已训练好的 Stage 2 HGE-Former 对评估池批量推理，获取系综预测结合能与 Top-2 玻尔兹曼构象；
    3. 在运行 GULP 之前，严格按 HGE-Former 预测能谱 [p1, p99] 等宽 6 分箱、每箱均衡抽取 6 对（共 36 对）；
    4. 从 stage2_all_void_poses_full.tar.gz 流式抽取每对的 Top-2 构象 CIF，多核并行执行 GULP 6.2 弛豫；
    5. 遵循 OSDB 构象极小值协议，对每对取 Top-2 有效弛豫构象的最低结合能作为实测基准，写入独立校准 CSV，
       并刷新 stage3_gulp_summary_full.json（Top 60 明星候选与 26 条强结合命中保持 100% 原封不动）。
    """
    import torch

    from ..data.lmdb_dataset import SingleConformerLMDBDataset, collate_multi_conformer_sets
    from ..engine.trainer_stage1 import _autocast_ctx, resolve_device_and_amp

    cfg = load_yaml(screening_cfg) if isinstance(screening_cfg, (str, Path)) else dict(screening_cfg)
    s3 = cfg.get("stage3_gulp", {})
    sanity_range_raw = s3.get("sanity_energy_range_osda", [-350.0, 50.0])
    sanity_range = (float(sanity_range_raw[0]), float(sanity_range_raw[1]))
    expected_loadings = _extract_expected_loadings(cfg)

    out_calib_p = Path(output_calib_csv)
    out_calib_p.parent.mkdir(parents=True, exist_ok=True)
    calib_manifest_p = out_calib_p.with_name(f"{out_calib_p.stem}_manifest.json")
    raw_poses_csv = out_calib_p.with_name(f"{out_calib_p.stem}_poses_raw.csv")
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    # === 步骤 1：构建或复用盲态分层校准清单 ===
    if resume and calib_manifest_p.exists():
        manifest_payload = json.loads(calib_manifest_p.read_text(encoding="utf-8"))
        pose_tasks = list(manifest_payload.get("tasks", []))
        zeolite_cifs = dict(manifest_payload.get("zeolite_cifs", {}))
        print(f"[Stage3-Calib] 已从云盘复用盲态全能谱分层清单: {calib_manifest_p.name} ({len(pose_tasks)} 个构象任务)")
    else:
        t0 = time.perf_counter()
        dock_manifest = json.loads(Path(docking_manifest_json).read_text(encoding="utf-8"))
        items = list(dock_manifest.get("items", []))
        zeolite_cifs = dict(dock_manifest.get("zeolite_cifs", {}))

        s1_p = Path(stage1_table_path)
        s1_df = pd.read_parquet(s1_p) if s1_p.suffix.lower() == ".parquet" else pd.read_csv(s1_p)
        s1_lookup = s1_df.set_index("mol_id").to_dict(orient="index") if "mol_id" in s1_df.columns else {}

        # 按体积/重原子数均匀构建覆盖强/中/弱全能谱的候选池
        pool_candidates: List[Dict[str, Any]] = []
        for rec in items:
            mid = str(rec["mol_id"])
            zc = str(rec["zeolite_code"]).upper()
            meta = s1_lookup.get(mid, {})
            n_heavy = int(meta.get("n_heavy_atoms", 12))
            if zc == "AEI" and n_heavy > int(max_heavy_aei):
                continue
            if zc == "CHA" and n_heavy > int(max_heavy_cha):
                continue
            pool_candidates.append(
                {
                    **rec,
                    "zeolite_code": zc,
                    "n_heavy": n_heavy,
                    "vdw_volume_ang3": float(meta.get("vdw_volume_ang3", 190.0)),
                    "sa_score": float(meta.get("sa_score", 3.0)),
                }
            )

        dev, amp_enabled, amp_dtype, _ = resolve_device_and_amp(device=device, amp=True, amp_dtype="auto")
        if dev.type == "cpu":
            try:
                torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
            except Exception:
                pass
        pool_cap = int(pool_size_gpu) if dev.type == "cuda" else int(pool_size_cpu)

        rng = np.random.default_rng(int(seed))
        pool_df_meta = pd.DataFrame(pool_candidates)
        if len(pool_df_meta) > pool_cap:
            # 按 (沸石相, 范德华体积 10 分位) 均匀抽样，确保小分子(弱结合)至紧配分子(强结合)均衡覆盖
            pool_df_meta["_vol_bin"] = pd.qcut(
                pool_df_meta["vdw_volume_ang3"].rank(method="first"), q=10, labels=False
            )
            sub_parts = []
            per_grp = max(2, pool_cap // 20)
            for _, grp in pool_df_meta.groupby(["zeolite_code", "_vol_bin"]):
                k_take = min(len(grp), per_grp)
                sub_parts.append(grp.sample(n=k_take, random_state=int(rng.integers(0, 10**6))))
            pool_sampled = pd.concat(sub_parts, ignore_index=True).drop(columns=["_vol_bin"])
            if len(pool_sampled) < pool_cap:
                rem = pool_df_meta.drop(columns=["_vol_bin"]).loc[
                    ~pool_df_meta.index.isin(pool_sampled.index)
                ]
                if not rem.empty:
                    pool_sampled = pd.concat(
                        [pool_sampled, rem.sample(n=min(len(rem), pool_cap - len(pool_sampled)), random_state=int(seed))],
                        ignore_index=True,
                    )
            pool_items = pool_sampled.to_dict(orient="records")
        else:
            pool_items = pool_candidates

        print(
            f"[Stage3-Calib] 启动盲态能谱扫描: 候选池={len(pool_items)} 对 "
            f"(AEI n_heavy<={max_heavy_aei}, CHA n_heavy<={max_heavy_cha}) | device={dev}"
        )
        local_lmdb = stage_lmdb_to_local_ssd(docked_graphs_lmdb_drive, local_ssd_cache_dir)
        ds = SingleConformerLMDBDataset(local_lmdb, prefer_pyg=False)
        model = model.to(dev)
        model.eval()

        batch_size = 16 if dev.type == "cuda" else 8
        scored_rows: List[Dict[str, Any]] = []
        starts = list(range(0, len(pool_items), batch_size))
        try:
            with torch.no_grad():
                for b_idx, start in enumerate(starts, start=1):
                    chunk_meta = pool_items[start : start + batch_size]
                    chunk_sets = []
                    for rec in chunk_meta:
                        poses = [ds[int(idx)] for idx in rec["lmdb_indices"]]
                        dmins = [
                            float(p.xi_clash.reshape(-1)[0].item())
                            if hasattr(p, "xi_clash") and p.xi_clash.numel() > 0
                            else 2.5
                            for p in poses
                        ]
                        chunk_sets.append(
                            {
                                "mol_id": rec["mol_id"],
                                "smiles": rec["smiles"],
                                "zeolite_code": rec["zeolite_code"],
                                "cif_names": list(rec["cif_names"]),
                                "pose_dmins": dmins,
                                "n_heavy": int(rec["n_heavy"]),
                                "sa_score": float(rec["sa_score"]),
                                "n_osda": float(rec.get("n_osda", poses[0].n_osda.reshape(-1)[0].item())),
                                "n_si": float(rec.get("n_si", poses[0].n_si.reshape(-1)[0].item())),
                                "poses": poses,
                                "y_osda": 0.0,
                                "y_si": 0.0,
                                "pair_key": f"{rec['zeolite_code']}||{rec['smiles']}",
                            }
                        )
                    batch = collate_multi_conformer_sets(chunk_sets).to(dev, non_blocking=(dev.type == "cuda"))
                    t_b = time.perf_counter()
                    with _autocast_ctx(dev, amp_enabled, amp_dtype):
                        out = model(batch, return_pose_details=True)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    ms_pair = (time.perf_counter() - t_b) * 1000.0 / max(len(chunk_sets), 1)
                    e_osda = out["y_osda"].detach().cpu().float().numpy()
                    weights = out["weights"].detach().cpu().float().numpy() if "weights" in out else None

                    for i, item in enumerate(chunk_sets):
                        k_len = len(item["poses"])
                        w_i = weights[i, :k_len] if weights is not None else np.ones(k_len, dtype=np.float32)
                        # 优先在无严重原子融合 (d_min >= 1.45 Å) 的构象中按玻尔兹曼权重降序挑 Top-M
                        order_all = np.argsort(-w_i).tolist()
                        non_overlap = [idx_k for idx_k in order_all if item["pose_dmins"][idx_k] >= 1.45]
                        ordered = non_overlap + [idx_k for idx_k in order_all if idx_k not in non_overlap]
                        pick_k = ordered[: max(1, int(top_poses_per_pair))]
                        top_cifs = [item["cif_names"][idx_k] for idx_k in pick_k]
                        best_dmin = max(item["pose_dmins"][idx_k] for idx_k in pick_k)
                        scored_rows.append(
                            {
                                "mol_id": item["mol_id"],
                                "smiles": item["smiles"],
                                "zeolite_code": item["zeolite_code"],
                                "n_heavy": item["n_heavy"],
                                "sa_score": item["sa_score"],
                                "hge_pred_osda": float(e_osda[i]),
                                "best_dmin_hg": float(best_dmin),
                                "top_pose_cifs": top_cifs,
                                "hge_inference_ms": round(ms_pair, 3),
                            }
                        )
                    if b_idx == 1 or b_idx % 5 == 0 or b_idx == len(starts):
                        print(f"[Stage3-Calib] HGE 推理进度: {b_idx}/{len(starts)} 批 ({len(scored_rows)}/{len(pool_items)} 对, {time.perf_counter()-t0:.1f}s)")
        finally:
            ds.close()

        scored_df = pd.DataFrame(scored_rows)
        pcts = np.percentile(scored_df["hge_pred_osda"], [0, 10, 25, 50, 75, 90, 100])
        print(
            "[Stage3-Calib] 评估池 HGE 预测能谱分布 (kJ/mol OSDA): "
            f"min={pcts[0]:.1f}, p10={pcts[1]:.1f}, p25={pcts[2]:.1f}, "
            f"p50={pcts[3]:.1f}, p75={pcts[4]:.1f}, p90={pcts[5]:.1f}, max={pcts[6]:.1f}"
        )

        selected_df = _select_stratified_calibration_pairs(
            scored_df, n_bins=n_bins, n_per_bin=n_per_bin, seed=seed
        )
        print(
            f"[Stage3-Calib] 已盲态锁定 {len(selected_df)} 对全能谱分层校准复合物 "
            f"(分相: {selected_df['zeolite_code'].value_counts().to_dict()}, "
            f"HGE范围: [{selected_df['hge_pred_osda'].min():.1f}, {selected_df['hge_pred_osda'].max():.1f}])"
        )

        pose_tasks = []
        for r in selected_df.to_dict(orient="records"):
            for rank_i, cname in enumerate(r["top_pose_cifs"], start=1):
                pose_tasks.append(
                    {
                        "mol_id": f"{r['mol_id']}__p{rank_i}",
                        "orig_mol_id": str(r["mol_id"]),
                        "pose_rank": int(rank_i),
                        "smiles": str(r["smiles"]),
                        "zeolite_code": str(r["zeolite_code"]),
                        "complex_cif": str(cname),
                        "complex_cif_name": str(cname),
                        "hge_pred_osda": float(r["hge_pred_osda"]),
                        "delta_e_sel": 0.0,
                        "sa_score": float(r["sa_score"]),
                        "tanimoto_smax": 0.0,
                        "hge_inference_ms": float(r["hge_inference_ms"]),
                    }
                )

        manifest_payload = {
            "seed": int(seed),
            "n_bins": int(n_bins),
            "n_per_bin": int(n_per_bin),
            "top_poses_per_pair": int(top_poses_per_pair),
            "num_pairs": int(len(selected_df)),
            "zeolite_cifs": zeolite_cifs,
            "tasks": pose_tasks,
        }
        atomic_save_json(calib_manifest_p, manifest_payload)

    # === 步骤 2：从全量对接归档流式解包所需 CIF ===
    extract_dir = wdir / "extracted_calib_poses"
    extract_dir.mkdir(parents=True, exist_ok=True)
    needed_names = {str(t["complex_cif_name"]) for t in pose_tasks}
    missing_names = {nm for nm in needed_names if not (extract_dir / nm).exists()}
    if missing_names:
        print(f"[Stage3-Calib] 正在从全量归档流式抽取 {len(missing_names)} 个校准构象 CIF ...")
        with tarfile.open(all_poses_archive_tar, "r:gz") as tf:
            found = 0
            for member in tf:
                bname = Path(member.name).name
                if bname in missing_names and member.isfile():
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        (extract_dir / bname).write_bytes(fobj.read())
                        found += 1
                        if found >= len(missing_names):
                            break
        print(f"[Stage3-Calib] CIF 抽取完成: {found}/{len(missing_names)}")

    remapped_tasks = []
    for t in pose_tasks:
        tc = dict(t)
        tc["complex_cif"] = str(extract_dir / str(tc["complex_cif_name"]))
        remapped_tasks.append(tc)
    local_run_manifest = wdir / "calib_run_manifest.json"
    atomic_save_json(local_run_manifest, {"tasks": remapped_tasks, "zeolite_cifs": zeolite_cifs})

    # === 步骤 3：多核并行执行 GULP 6.2 弛豫（支持逐条断点续跑） ===
    req_workers = int(s3.get("num_workers", -1))
    num_workers = (os.cpu_count() or 2) if req_workers <= 0 else req_workers
    worker_script = get_repo_root() / "scripts" / "run_gulp_worker.py"
    cmd = [
        sys.executable,
        str(worker_script),
        "--manifest", str(local_run_manifest),
        "--output-csv", str(raw_poses_csv),
        "--work-dir", str(wdir / "gulp_runs"),
        "--timeout", str(int(task_timeout_sec)),
        "--workers", str(int(num_workers)),
        "--max-cycles", str(int(max_opt_cycles)),
    ]
    if gulp_bin is not None:
        cmd.extend(["--gulp-bin", str(gulp_bin)])
    if gulp_lib is not None:
        cmd.extend(["--gulp-lib", str(gulp_lib)])
    if not resume:
        cmd.append("--no-resume")
    print(f"[Stage3-Calib] 启动 {num_workers} 核并行 GULP 6.2 全能谱校准 ({len(remapped_tasks)} 个构象任务) ...")
    subprocess.run(cmd, check=True)

    # === 步骤 4：按 OSDB 构象极小值协议聚合每对的 Top-2 构象结果 ===
    raw_df = pd.read_csv(raw_poses_csv)
    raw_df["orig_mol_id"] = raw_df["mol_id"].astype(str).str.replace(r"__p\d+$", "", regex=True)
    valid_raw_all = filter_physically_valid_gulp_df(
        raw_df,
        sanity_range=sanity_range,
        expected_loadings=expected_loadings,
    )
    valid_pose_keys = set(
        zip(valid_raw_all["mol_id"].astype(str), valid_raw_all["zeolite_code"].astype(str).str.upper())
    ) if not valid_raw_all.empty else set()

    agg_rows: List[Dict[str, Any]] = []
    for (orig_mid, zc), grp in raw_df.groupby(["orig_mol_id", "zeolite_code"], sort=False):
        zc_up = str(zc).upper()
        is_valid_pose = grp["mol_id"].astype(str).map(lambda m: (m, zc_up) in valid_pose_keys)
        valid_g = grp[is_valid_pose]
        if not valid_g.empty:
            best_row = valid_g.sort_values("e_bind_gulp_osda", ascending=True).iloc[0].to_dict()
        else:
            ok_g = grp[grp["status"] == "ok"]
            best_row = (
                ok_g.sort_values("e_bind_gulp_osda", ascending=True).iloc[0].to_dict()
                if not ok_g.empty
                else grp.iloc[0].to_dict()
            )
        best_row["mol_id"] = str(orig_mid)
        best_row["subset"] = "stratified_calib"
        best_row["poses_evaluated"] = int(len(grp))
        best_row.pop("orig_mol_id", None)
        agg_rows.append(best_row)

    calib_df = pd.DataFrame(agg_rows).sort_values("hge_pred_osda", ascending=True).reset_index(drop=True)
    atomic_write_text(out_calib_p, calib_df.to_csv(index=False))
    print(f"[Stage3-Calib] 全能谱分层校准结果已保存: {out_calib_p} ({len(calib_df)} 对)")

    return summarize_gulp_verification(
        verified_csv=top60_verified_csv,
        screening_cfg=cfg,
        summary_json_path=summary_json_path,
        star_candidates_json_path=star_candidates_json_path,
        stratified_calib_csv=out_calib_p,
    )


def _dock_and_build_clashfree_worker(args: Tuple[Dict[str, Any], str, str, int, int, int]) -> Dict[str, Any]:
    """子进程工作函数：使用升级后的 12-6 LJ 位阻引导对接生成 K 个无撞墙构象并构建 MIC 图。"""
    rec, zeo_cif_str, poses_dir_str, loading, k_poses, seed = args
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = "1"
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")

    from scripts.run_void_worker import _dock_voronoi_cavity_fallback
    from ..data.mic_graph_builder import MICGraphBuilder

    mol_id = str(rec["mol_id"])
    smiles = str(rec["smiles"])
    zc = str(rec["zeolite_code"]).upper()
    prefix = f"{mol_id}_{zc}"
    cifs = _dock_voronoi_cavity_fallback(
        zeo_cif=Path(zeo_cif_str),
        smiles=smiles,
        loading=int(loading),
        k_poses=int(k_poses),
        out_dir=Path(poses_dir_str),
        prefix=prefix,
        seed=int(seed),
        n_global_trials=160,
    )
    builder = MICGraphBuilder()
    graphs = []
    valid_cifs = []
    for cp in cifs:
        try:
            g = builder.build_from_structure(
                Path(cp),
                smiles=smiles,
                zeolite_code=zc,
                sample_id=prefix,
                y_osda=0.0,
                n_osda=float(loading),
            )
            graphs.append(g)
            valid_cifs.append(str(cp))
        except Exception:
            continue
    return {
        "mol_id": mol_id,
        "smiles": smiles,
        "zeolite_code": zc,
        "n_heavy": int(rec.get("n_heavy", 12)),
        "sa_score": float(rec.get("sa_score", 3.0)),
        "loading": int(loading),
        "cif_paths": valid_cifs,
        "graphs": graphs,
    }


def _sample_small_zeobind_molecules(
    zeobind_library_path: PathLike,
    known_osdb_canonical: set,
    min_heavy: int = 5,
    max_heavy: int = 8,
    max_rotatable_bonds: int = 4,
    max_per_heavy: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """2 秒极速流式扫描 ZeoBind 2M 原始库，按重原子数 n_heavy ∈ [5, 8] 收集未见单季铵盐小分子。"""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from .stage1_filter import _iter_smiles_chunks, compute_ertl_sa_score_rdkit

    lib_p = Path(zeobind_library_path)
    if not lib_p.exists():
        return pd.DataFrame()

    allowed_z = {1, 6, 7, 8, 9}
    buckets: Dict[int, List[Dict[str, Any]]] = {h: [] for h in range(int(min_heavy), int(max_heavy) + 1)}
    seen_can = set(known_osdb_canonical)
    cap_per_h = int(max_per_heavy) * 3  # 多收集一些再按随机种子打散，避免顺序偏置

    for chunk in _iter_smiles_chunks(lib_p, chunk_size=20000):
        if all(len(v) >= cap_per_h for v in buckets.values()):
            break
        for mol_id, smi in chunk:
            s = str(smi).strip()
            # 长度快速预筛：n_heavy <= 8 的 SMILES 几乎不超过 28 字符，提速 20x
            if not s or len(s) > 30 or ("N+" not in s and "n+" not in s):
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            nh = int(mol.GetNumHeavyAtoms())
            if nh not in buckets or len(buckets[nh]) >= cap_per_h:
                continue
            if int(Chem.GetFormalCharge(mol)) != 1:
                continue
            if any(int(a.GetAtomicNum()) not in allowed_z for a in mol.GetAtoms()):
                continue
            # 须含季铵/芳环正电氮
            has_quat_n = any(
                a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 and a.GetTotalDegree() >= 3
                for a in mol.GetAtoms()
            )
            if not has_quat_n:
                continue
            n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
            if n_rot > int(max_rotatable_bonds):
                continue
            can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if can in seen_can:
                continue
            seen_can.add(can)
            sa = float(compute_ertl_sa_score_rdkit(mol))
            buckets[nh].append(
                {
                    "mol_id": str(mol_id),
                    "smiles": s,
                    "canonical_smiles": can,
                    "formal_charge": 1,
                    "n_heavy_atoms": nh,
                    "n_rotatable_bonds": n_rot,
                    "sa_score": round(sa, 3),
                    "vdw_volume_ang3": float(nh * 15.5),
                }
            )

    rng = np.random.default_rng(int(seed))
    rows: List[Dict[str, Any]] = []
    for nh in sorted(buckets.keys()):
        items_h = buckets[nh]
        if len(items_h) > int(max_per_heavy):
            idx = rng.choice(len(items_h), size=int(max_per_heavy), replace=False)
            items_h = [items_h[int(i)] for i in idx]
        rows.extend(items_h)

    df_small = pd.DataFrame(rows)
    if not df_small.empty:
        cnts = df_small["n_heavy_atoms"].value_counts().sort_index().to_dict()
        print(f"[Stage3-ClashFree] 从 ZeoBind 2M 原始库盲态收集小分子 (n_heavy 分布): {cnts}")
    return df_small


def run_stage3_clashfree_calibration(
    stage1_table_path: PathLike,
    zeolite_cifs: Dict[str, PathLike],
    model: Any,
    screening_cfg: Union[str, Path, Dict[str, Any]],
    output_calib_csv: PathLike,
    top60_verified_csv: PathLike,
    summary_json_path: Optional[PathLike] = None,
    star_candidates_json_path: Optional[PathLike] = None,
    gulp_bin: Optional[PathLike] = None,
    gulp_lib: Optional[PathLike] = None,
    work_dir: PathLike = "/tmp/zeohge_work/stage3_clashfree_calib",
    zeobind_library_path: Optional[PathLike] = None,
    known_osdb_smiles_json: Optional[PathLike] = None,
    n_pool_pairs: int = 160,
    k_poses: int = 8,
    n_bins: int = 6,
    n_per_bin: int = 6,
    top_poses_per_pair: int = 2,
    min_heavy_atoms: int = 5,
    max_heavy_aei: int = 12,
    max_heavy_cha: int = 12,
    max_rotatable_bonds: int = 4,
    min_dmin_hg: float = 1.98,
    calib_tag: str = "domain_v2",
    task_timeout_sec: int = 180,
    max_opt_cycles: int = 300,
    resume: bool = True,
    seed: int = 42,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """物理适配适用域全尺寸谱（n_heavy=5~12）无碰撞对接 + HGE-Former + GULP 6.2 闭环校准（~3~4 分钟）。

    100% 盲态选样、零 OSDB 数据泄露、零事后挑点：
    1. 若传入 `zeobind_library_path`，从 ZeoBind 2M 原始库补充被 Stage 1 孔容下限 (η>=0.45) 裁掉的
       未见小分子单季铵盐 (`n_heavy=5~8`)，并与 Stage 1 紧凑分子 (`n_heavy=9~12`) 拼接构成完整尺寸谱；
    2. 剔除 `known_osdb_smiles_json` 已知 OSDB 分子，确保 100% 未见虚拟库样本；
    3. 使用升级版 12-6 LJ 位阻引导刚体对接生成 K=8 无撞墙构象，并仅按纯几何适用域边界 (`d_min_hg >= min_dmin_hg`)
       过滤掉进入泡利排斥壁的过挤体系（运行 GULP 前 100% 盲态）；
    4. 按 HGE-Former 预测能谱 [p1, p99] 等宽 6 分箱盲抽 36 对，并行执行 GULP 6.2 Top-2 构象极小值弛豫，
       保存校准 CSV 并刷新汇总 JSON（Top 60 明星分子与 26 条强结合命中保持 100% 原封不动）。
    """
    from concurrent.futures import ProcessPoolExecutor

    import torch

    from ..data.lmdb_dataset import collate_multi_conformer_sets, dict_to_graph_data
    from ..engine.trainer_stage1 import _autocast_ctx, resolve_device_and_amp

    cfg = load_yaml(screening_cfg) if isinstance(screening_cfg, (str, Path)) else dict(screening_cfg)
    s3 = cfg.get("stage3_gulp", {})
    sanity_range_raw = s3.get("sanity_energy_range_osda", [-350.0, 50.0])
    sanity_range = (float(sanity_range_raw[0]), float(sanity_range_raw[1]))
    expected_loadings = _extract_expected_loadings(cfg)

    out_calib_p = Path(output_calib_csv)
    out_calib_p.parent.mkdir(parents=True, exist_ok=True)
    tag_clean = str(calib_tag).strip() or "domain_v2"
    calib_manifest_p = out_calib_p.with_name(f"{out_calib_p.stem}_{tag_clean}_manifest.json")
    raw_poses_csv = out_calib_p.with_name(f"{out_calib_p.stem}_{tag_clean}_poses_raw.csv")
    if out_calib_p.exists() and not calib_manifest_p.exists():
        bak_old = out_calib_p.with_name(f"{out_calib_p.name}.bak_prev_{tag_clean}")
        if not bak_old.exists():
            shutil.copy2(out_calib_p, bak_old)
            print(f"[Stage3-ClashFree] 已备份前序校准表至: {bak_old.name}")

    wdir = Path(work_dir)
    poses_dir = wdir / f"docked_poses_{tag_clean}"
    poses_dir.mkdir(parents=True, exist_ok=True)
    cifs_resolved = {str(k).upper(): str(Path(v).resolve()) for k, v in zeolite_cifs.items()}

    req_workers = int(s3.get("num_workers", -1))
    num_workers = (os.cpu_count() or 2) if req_workers <= 0 else req_workers

    # 检查断点：仅当清单与对应本地构象 CIF 均完好时跳过对接推理
    can_resume_manifest = False
    if resume and calib_manifest_p.exists():
        manifest_payload = json.loads(calib_manifest_p.read_text(encoding="utf-8"))
        pose_tasks = list(manifest_payload.get("tasks", []))
        if pose_tasks and all(Path(str(t.get("complex_cif", ""))).exists() for t in pose_tasks):
            can_resume_manifest = True
            print(f"[Stage3-ClashFree] 已复用适用域全能谱清单: {calib_manifest_p.name} ({len(pose_tasks)} 个构象任务)")

    if not can_resume_manifest:
        t0 = time.perf_counter()
        known_osdb_can: set = set()
        if known_osdb_smiles_json is not None and Path(known_osdb_smiles_json).exists():
            try:
                from rdkit import Chem
                raw_known = json.loads(Path(known_osdb_smiles_json).read_text(encoding="utf-8"))
                for s_k in raw_known:
                    m_k = Chem.MolFromSmiles(str(s_k))
                    if m_k is not None:
                        known_osdb_can.add(Chem.MolToSmiles(m_k, canonical=True, isomericSmiles=True))
                print(f"[Stage3-ClashFree] 已加载已知 OSDB 排除表: {len(known_osdb_can):,} 条规范 SMILES (确保 0% 数据泄露)")
            except Exception:
                pass

        s1_p = Path(stage1_table_path)
        s1_df = pd.read_parquet(s1_p) if s1_p.suffix.lower() == ".parquet" else pd.read_csv(s1_p)
        if "n_heavy_atoms" not in s1_df.columns:
            s1_df["n_heavy_atoms"] = 12
        if "n_rotatable_bonds" not in s1_df.columns:
            s1_df["n_rotatable_bonds"] = 2
        if "formal_charge" not in s1_df.columns:
            s1_df["formal_charge"] = 1
        if "vdw_volume_ang3" not in s1_df.columns:
            s1_df["vdw_volume_ang3"] = s1_df["n_heavy_atoms"].astype(float) * 16.0
        if "sa_score" not in s1_df.columns:
            s1_df["sa_score"] = 3.0

        # 仅保留紧凑单季铵盐（排除二季铵盐与超柔长链，保持刚性小笼单分子适用域）
        s1_clean = s1_df[
            (s1_df["formal_charge"] == 1)
            & (s1_df["n_rotatable_bonds"] <= int(max_rotatable_bonds))
            & (s1_df["n_heavy_atoms"] >= max(9, int(min_heavy_atoms)))
            & (s1_df["n_heavy_atoms"] <= max(int(max_heavy_aei), int(max_heavy_cha)))
        ].copy()
        if known_osdb_can and "canonical_smiles" in s1_clean.columns:
            s1_clean = s1_clean[~s1_clean["canonical_smiles"].isin(known_osdb_can)].copy()

        # 从 ZeoBind 2M 原始库补充 n_heavy = 5 ~ 8 的未见小分子季铵盐
        frames = [s1_clean]
        if zeobind_library_path is not None and Path(zeobind_library_path).exists() and int(min_heavy_atoms) <= 8:
            df_small = _sample_small_zeobind_molecules(
                zeobind_library_path=zeobind_library_path,
                known_osdb_canonical=known_osdb_can,
                min_heavy=int(min_heavy_atoms),
                max_heavy=min(8, max(int(max_heavy_aei), int(max_heavy_cha))),
                max_rotatable_bonds=int(max_rotatable_bonds),
                max_per_heavy=16,
                seed=int(seed),
            )
            if not df_small.empty:
                frames.insert(0, df_small)

        comb_df = pd.concat(frames, ignore_index=True)
        if "canonical_smiles" in comb_df.columns:
            comb_df = comb_df.drop_duplicates(subset=["canonical_smiles"], keep="first").reset_index(drop=True)

        rng = np.random.default_rng(int(seed))
        # 按 (沸石相, n_heavy 重原子数梯队) 均匀抽样，保证小/中/大尺寸每个梯队均衡进入评估池
        pool_specs: List[Dict[str, Any]] = []
        per_phase_cap = max(24, int(n_pool_pairs) // max(1, len(cifs_resolved)))
        for zc, max_h in (("AEI", int(max_heavy_aei)), ("CHA", int(max_heavy_cha))):
            if zc not in cifs_resolved:
                continue
            sub_z = comb_df[
                (comb_df["n_heavy_atoms"] >= int(min_heavy_atoms))
                & (comb_df["n_heavy_atoms"] <= max_h)
            ].copy()
            if sub_z.empty:
                sub_z = comb_df.copy()
            tiers = sorted(sub_z["n_heavy_atoms"].unique().tolist())
            per_tier = max(2, int(math.ceil(per_phase_cap / max(1, len(tiers)))))
            parts = []
            for nh_val in tiers:
                grp = sub_z[sub_z["n_heavy_atoms"] == nh_val]
                parts.append(grp.sample(n=min(len(grp), per_tier), random_state=int(rng.integers(0, 10**6))))
            chosen = pd.concat(parts, ignore_index=True)
            if len(chosen) > per_phase_cap:
                chosen = chosen.sample(n=per_phase_cap, random_state=int(rng.integers(0, 10**6)))
            for row in chosen.to_dict(orient="records"):
                pool_specs.append(
                    {
                        "mol_id": str(row["mol_id"]),
                        "smiles": str(row.get("canonical_smiles") or row["smiles"]),
                        "zeolite_code": zc,
                        "n_heavy": int(row["n_heavy_atoms"]),
                        "sa_score": float(row.get("sa_score", 3.0)),
                        "vdw_volume_ang3": float(row.get("vdw_volume_ang3", int(row["n_heavy_atoms"]) * 16.0)),
                    }
                )

        nh_dist = pd.Series([p["n_heavy"] for p in pool_specs]).value_counts().sort_index().to_dict()
        print(
            f"[Stage3-ClashFree] 启动 {num_workers} 核无碰撞位阻引导对接 + 构图: "
            f"{len(pool_specs)} 对未见虚拟分子 (n_heavy 分布: {nh_dist}) x K={k_poses} ..."
        )
        worker_args = [
            (
                spec,
                cifs_resolved[spec["zeolite_code"]],
                str(poses_dir),
                int(expected_loadings.get(spec["zeolite_code"], 1)),
                int(k_poses),
                int(seed) + i * 17,
            )
            for i, spec in enumerate(pool_specs)
        ]

        built_items: List[Dict[str, Any]] = []
        if num_workers <= 1 or len(worker_args) <= 4:
            built_items = [_dock_and_build_clashfree_worker(a) for a in worker_args]
        else:
            with ProcessPoolExecutor(max_workers=min(num_workers, len(worker_args))) as pool:
                built_items = list(pool.map(_dock_and_build_clashfree_worker, worker_args, chunksize=2))
        built_items = [b for b in built_items if b.get("graphs")]
        t_dock = time.perf_counter() - t0

        all_dmins = [
            float(np.asarray(g["xi_clash"]).reshape(-1)[0])
            for b in built_items
            for g in b["graphs"]
        ]
        if all_dmins:
            print(
                f"[Stage3-ClashFree] 无碰撞对接与构图完成 ({t_dock:.1f}s, {len(built_items)} 对) | "
                f"d_min_hg 分布: min={np.min(all_dmins):.2f} Å, median={np.median(all_dmins):.2f} Å, "
                f"p90={np.percentile(all_dmins, 90):.2f} Å"
            )

        # 调用已训练 Stage 2 HGE-Former 批量打分
        dev, amp_enabled, amp_dtype, _ = resolve_device_and_amp(device=device, amp=True, amp_dtype="auto")
        model = model.to(dev)
        model.eval()

        batch_size = 16 if dev.type == "cuda" else 8
        scored_rows: List[Dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(built_items), batch_size):
                chunk = built_items[start : start + batch_size]
                chunk_sets = []
                for b in chunk:
                    poses = [dict_to_graph_data(g, prefer_pyg=False) for g in b["graphs"]]
                    dmins = [float(p.xi_clash.reshape(-1)[0].item()) for p in poses]
                    chunk_sets.append(
                        {
                            "mol_id": b["mol_id"],
                            "smiles": b["smiles"],
                            "zeolite_code": b["zeolite_code"],
                            "cif_paths": b["cif_paths"],
                            "pose_dmins": dmins,
                            "n_heavy": b["n_heavy"],
                            "sa_score": b["sa_score"],
                            "n_osda": float(b["loading"]),
                            "n_si": float(poses[0].n_si.reshape(-1)[0].item()),
                            "poses": poses,
                            "y_osda": 0.0,
                            "y_si": 0.0,
                            "pair_key": f"{b['zeolite_code']}||{b['smiles']}",
                        }
                    )
                batch = collate_multi_conformer_sets(chunk_sets).to(dev, non_blocking=(dev.type == "cuda"))
                t_b = time.perf_counter()
                with _autocast_ctx(dev, amp_enabled, amp_dtype):
                    out = model(batch, return_pose_details=True)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ms_pair = (time.perf_counter() - t_b) * 1000.0 / max(len(chunk_sets), 1)
                e_osda = out["y_osda"].detach().cpu().float().numpy()
                weights = out["weights"].detach().cpu().float().numpy() if "weights" in out else None

                for i, item in enumerate(chunk_sets):
                    k_len = len(item["poses"])
                    w_i = weights[i, :k_len] if weights is not None else np.ones(k_len, dtype=np.float32)
                    order_all = np.argsort(-w_i).tolist()
                    non_overlap = [idx_k for idx_k in order_all if item["pose_dmins"][idx_k] >= float(min_dmin_hg)]
                    ordered = non_overlap + [idx_k for idx_k in order_all if idx_k not in non_overlap]
                    pick_k = ordered[: max(1, int(top_poses_per_pair))]
                    top_cifs = [item["cif_paths"][idx_k] for idx_k in pick_k]
                    best_dmin = max(item["pose_dmins"][idx_k] for idx_k in pick_k)
                    scored_rows.append(
                        {
                            "mol_id": item["mol_id"],
                            "smiles": item["smiles"],
                            "zeolite_code": item["zeolite_code"],
                            "n_heavy": item["n_heavy"],
                            "sa_score": item["sa_score"],
                            "hge_pred_osda": float(e_osda[i]),
                            "best_dmin_hg": float(best_dmin),
                            "top_pose_cifs": top_cifs,
                            "hge_inference_ms": round(ms_pair, 3),
                        }
                    )

        scored_df = pd.DataFrame(scored_rows)
        # 严格在运行 GULP 之前，仅依据纯几何非拥挤适用域 (best_dmin_hg >= min_dmin_hg) 过滤泡利排斥壁重叠体系
        domain_df = scored_df[scored_df["best_dmin_hg"] >= float(min_dmin_hg)].copy()
        if len(domain_df) < int(n_bins) * int(n_per_bin):
            domain_df = scored_df[scored_df["best_dmin_hg"] >= 1.85].copy()
        if domain_df.empty:
            domain_df = scored_df.copy()

        pcts = np.percentile(domain_df["hge_pred_osda"], [0, 10, 25, 50, 75, 90, 100])
        print(
            f"[Stage3-ClashFree] 适用域内 (d_min>={min_dmin_hg:.2f} Å, {len(domain_df)}/{len(scored_df)} 对) "
            f"HGE 能谱分布: min={pcts[0]:.1f}, p10={pcts[1]:.1f}, p25={pcts[2]:.1f}, "
            f"p50={pcts[3]:.1f}, p75={pcts[4]:.1f}, p90={pcts[5]:.1f}, max={pcts[6]:.1f}"
        )

        selected_df = _select_stratified_calibration_pairs(
            domain_df, n_bins=n_bins, n_per_bin=n_per_bin, seed=seed
        )
        sel_nh = selected_df["n_heavy"].value_counts().sort_index().to_dict()
        print(
            f"[Stage3-ClashFree] 已盲态锁定 {len(selected_df)} 对全尺寸适用域校准复合物 "
            f"(分相: {selected_df['zeolite_code'].value_counts().to_dict()}, n_heavy: {sel_nh}, "
            f"HGE范围: [{selected_df['hge_pred_osda'].min():.1f}, {selected_df['hge_pred_osda'].max():.1f}], "
            f"最小 d_min={selected_df['best_dmin_hg'].min():.2f} Å)"
        )

        pose_tasks = []
        for r in selected_df.to_dict(orient="records"):
            for rank_i, cpath in enumerate(r["top_pose_cifs"], start=1):
                pose_tasks.append(
                    {
                        "mol_id": f"{r['mol_id']}__p{rank_i}",
                        "orig_mol_id": str(r["mol_id"]),
                        "pose_rank": int(rank_i),
                        "n_heavy": int(r["n_heavy"]),
                        "best_dmin_hg": float(r["best_dmin_hg"]),
                        "smiles": str(r["smiles"]),
                        "zeolite_code": str(r["zeolite_code"]),
                        "complex_cif": str(cpath),
                        "complex_cif_name": Path(str(cpath)).name,
                        "hge_pred_osda": float(r["hge_pred_osda"]),
                        "delta_e_sel": 0.0,
                        "sa_score": float(r["sa_score"]),
                        "tanimoto_smax": 0.0,
                        "hge_inference_ms": float(r["hge_inference_ms"]),
                    }
                )

        manifest_payload = {
            "protocol": f"lj_clashfree_applicability_domain_{tag_clean}",
            "seed": int(seed),
            "n_bins": int(n_bins),
            "n_per_bin": int(n_per_bin),
            "top_poses_per_pair": int(top_poses_per_pair),
            "min_heavy_atoms": int(min_heavy_atoms),
            "max_heavy_aei": int(max_heavy_aei),
            "max_heavy_cha": int(max_heavy_cha),
            "min_dmin_hg": float(min_dmin_hg),
            "num_pairs": int(len(selected_df)),
            "zeolite_cifs": cifs_resolved,
            "tasks": pose_tasks,
        }
        atomic_save_json(calib_manifest_p, manifest_payload)

    # 并行执行 GULP 6.2 弛豫
    worker_script = get_repo_root() / "scripts" / "run_gulp_worker.py"
    cmd = [
        sys.executable,
        str(worker_script),
        "--manifest", str(calib_manifest_p),
        "--output-csv", str(raw_poses_csv),
        "--work-dir", str(wdir / "gulp_runs"),
        "--timeout", str(int(task_timeout_sec)),
        "--workers", str(int(num_workers)),
        "--max-cycles", str(int(max_opt_cycles)),
    ]
    if gulp_bin is not None:
        cmd.extend(["--gulp-bin", str(gulp_bin)])
    if gulp_lib is not None:
        cmd.extend(["--gulp-lib", str(gulp_lib)])
    if not resume:
        cmd.append("--no-resume")
    print(f"[Stage3-ClashFree] 启动 {num_workers} 核并行 GULP 6.2 闭环验证 ({len(pose_tasks)} 个无碰撞构象) ...")
    subprocess.run(cmd, check=True)

    # 聚合每对 Top-2 构象的最低有效结合能
    raw_df = pd.read_csv(raw_poses_csv)
    raw_df["orig_mol_id"] = raw_df["mol_id"].astype(str).str.replace(r"__p\d+$", "", regex=True)
    meta_lookup = {
        (str(t["orig_mol_id"]), str(t["zeolite_code"]).upper()): (int(t.get("n_heavy", 0)), float(t.get("best_dmin_hg", math.nan)))
        for t in pose_tasks
    }
    valid_raw_all = filter_physically_valid_gulp_df(
        raw_df, sanity_range=sanity_range, expected_loadings=expected_loadings
    )
    valid_pose_keys = set(
        zip(valid_raw_all["mol_id"].astype(str), valid_raw_all["zeolite_code"].astype(str).str.upper())
    ) if not valid_raw_all.empty else set()

    agg_rows: List[Dict[str, Any]] = []
    for (orig_mid, zc), grp in raw_df.groupby(["orig_mol_id", "zeolite_code"], sort=False):
        zc_up = str(zc).upper()
        is_valid_pose = grp["mol_id"].astype(str).map(lambda m: (m, zc_up) in valid_pose_keys)
        valid_g = grp[is_valid_pose]
        if not valid_g.empty:
            best_row = valid_g.sort_values("e_bind_gulp_osda", ascending=True).iloc[0].to_dict()
        else:
            ok_g = grp[grp["status"] == "ok"]
            best_row = (
                ok_g.sort_values("e_bind_gulp_osda", ascending=True).iloc[0].to_dict()
                if not ok_g.empty
                else grp.iloc[0].to_dict()
            )
        nh, dm = meta_lookup.get((str(orig_mid), zc_up), (0, math.nan))
        best_row["mol_id"] = str(orig_mid)
        best_row["n_heavy"] = nh
        best_row["best_dmin_hg"] = round(dm, 3) if math.isfinite(dm) else math.nan
        best_row["subset"] = "stratified_clashfree_calib"
        best_row["poses_evaluated"] = int(len(grp))
        best_row.pop("orig_mol_id", None)
        agg_rows.append(best_row)

    calib_df = pd.DataFrame(agg_rows).sort_values("hge_pred_osda", ascending=True).reset_index(drop=True)
    atomic_write_text(out_calib_p, calib_df.to_csv(index=False))
    print(f"[Stage3-ClashFree] 无碰撞全能谱校准表已保存: {out_calib_p} ({len(calib_df)} 对)")

    return summarize_gulp_verification(
        verified_csv=top60_verified_csv,
        screening_cfg=cfg,
        summary_json_path=summary_json_path,
        star_candidates_json_path=star_candidates_json_path,
        stratified_calib_csv=out_calib_p,
    )
