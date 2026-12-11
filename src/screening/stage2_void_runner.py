"""第二阶：VOID 跨进程隔离对接 + HGE-Former 系综精排 + 新颖度/相选择性帕累托优选。

对应技术方案第 2.4 (2) 节与仓库规范第 4 节：
1. 在主 PyTorch 环境中并发调度 /opt/envs/void_env/bin/python 运行 scripts/run_void_worker.py，
   为每个候选季铵盐分别向 CHA 与 AEI 骨架生成 K=8 个未弛豫三维对接构象 CIF（含超时熔断与断点恢复）；
2. 将构象集合经 MICGraphBuilder 送入 HGE-Former GPU 并行批量推理，计算：
   - 目标相 AEI 结合自由能 E_eff(AEI) 与竞争相 CHA 结合自由能 E_eff(CHA)
   - 相竞争选择性能 Delta_E_sel = E_eff(AEI) - E_eff(CHA)
   - 单分子推理耗时（ms），用于图 7(b) 加速比统计；
3. 计算相对 OSDB 全部已知模板剂的 ECFP4 最大 Tanimoto 相似度 S_max（限定 S_max < 0.55）；
4. 构造多目标非支配帕累托前沿，导出 Top 100 精排 CSV 与 Top 60 候选清单（CHA Top 30 + AEI 高选择性 Top 30），
   并将优胜分子的对接 CIF 打包归档至云盘。
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ..data.lmdb_dataset import (
    SingleConformerLMDBDataset,
    StreamingSingleLMDBWriter,
    _pack_obj,
    collate_multi_conformer_sets,
    dict_to_graph_data,
)
from ..data.mic_graph_builder import MICGraphBuilder
from ..engine.trainer_stage1 import _autocast_ctx, resolve_device_and_amp
from ..utils.colab_sync import (
    atomic_copy_file,
    atomic_save_json,
    atomic_write_text,
    get_repo_root,
    load_yaml,
    stage_lmdb_to_local_ssd,
)

PathLike = Union[str, Path]


def resolve_void_python(void_python_override: Optional[PathLike] = None) -> Path:
    """定位独立 VOID 隔离环境 Python 解释器（默认 /opt/envs/void_env/bin/python）。"""
    candidates = []
    if void_python_override is not None:
        candidates.append(Path(void_python_override))
    if os.environ.get("VOID_PYTHON"):
        candidates.append(Path(os.environ["VOID_PYTHON"]))
    candidates.append(Path("/opt/envs/void_env/bin/python"))

    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    # 本地非 Linux/Colab 开发环境单测回退至当前解释器（worker 自身依然零 torch）
    return Path(sys.executable)


def _read_jsonl_safe(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def dispatch_void_docking(
    candidates_df: pd.DataFrame,
    zeolite_cifs: Dict[str, PathLike],
    poses_out_dir: PathLike,
    work_dir: PathLike,
    k_poses: int = 8,
    loadings: Optional[Dict[str, int]] = None,
    num_workers: int = 4,
    per_molecule_timeout_sec: int = 120,
    void_python: Optional[PathLike] = None,
) -> List[Dict[str, Any]]:
    """通过隔离 subprocess 并发调度 scripts/run_void_worker.py 为全部候选分子生成对接构象。"""
    py_bin = resolve_void_python(void_python)
    worker_script = get_repo_root() / "scripts" / "run_void_worker.py"
    if not worker_script.exists():
        raise FileNotFoundError(f"未找到 VOID 对接子脚本: {worker_script}")

    poses_dir = Path(poses_out_dir)
    poses_dir.mkdir(parents=True, exist_ok=True)
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    cifs_resolved = {str(k).upper(): str(Path(v).resolve()) for k, v in zeolite_cifs.items()}
    load_map = {str(k).upper(): int(v) for k, v in (loadings or {}).items()}

    all_tasks: List[Dict[str, Any]] = []
    for row in candidates_df.to_dict(orient="records"):
        mol_id = str(row["mol_id"])
        smiles = str(row.get("canonical_smiles") or row["smiles"])
        for z_code in sorted(cifs_resolved.keys()):
            all_tasks.append(
                {
                    "mol_id": mol_id,
                    "smiles": smiles,
                    "zeolite_code": z_code,
                    "loading": load_map.get(z_code, 1),
                    "k_poses": int(k_poses),
                }
            )

    if not all_tasks:
        return []

    eff_workers = (os.cpu_count() or 2) if int(num_workers) <= 0 else int(num_workers)
    n_shards = max(1, min(eff_workers, len(all_tasks)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_shards)]
    for i, task in enumerate(all_tasks):
        shards[i % n_shards].append(task)

    env = os.environ.copy()
    void_bin_dir = str(py_bin.parent)
    env["PATH"] = f"{void_bin_dir}{os.pathsep}{env.get('PATH', '')}"

    def _run_shard(shard_id: int, shard_tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        manifest_p = wdir / f"void_manifest_shard_{shard_id:02d}.json"
        result_p = wdir / f"void_result_shard_{shard_id:02d}.json"
        progress_p = wdir / f"void_progress_shard_{shard_id:02d}.jsonl"
        if progress_p.exists():
            progress_p.unlink()

        atomic_save_json(manifest_p, {"zeolite_cifs": cifs_resolved, "tasks": shard_tasks})
        shard_timeout = max(30, len(shard_tasks) * int(per_molecule_timeout_sec))

        cmd = [
            str(py_bin),
            str(worker_script),
            "--manifest", str(manifest_p),
            "--output-dir", str(poses_dir),
            "--result-json", str(result_p),
            "--progress-jsonl", str(progress_p),
            "--k-poses", str(k_poses),
        ]
        try:
            subprocess.run(cmd, env=env, check=True, timeout=shard_timeout, capture_output=True, text=True)
            if result_p.exists():
                return json.loads(result_p.read_text(encoding="utf-8"))
            return _read_jsonl_safe(progress_p)
        except subprocess.TimeoutExpired:
            done_rows = _read_jsonl_safe(progress_p)
            done_keys = {(r["mol_id"], r["zeolite_code"]) for r in done_rows}
            for t in shard_tasks:
                key = (t["mol_id"], t["zeolite_code"])
                if key not in done_keys:
                    done_rows.append(
                        {
                            "mol_id": t["mol_id"],
                            "smiles": t["smiles"],
                            "zeolite_code": t["zeolite_code"],
                            "loading": t["loading"],
                            "status": "timeout",
                            "engine": "void_timeout",
                            "cif_paths": [],
                            "elapsed_sec": float(per_molecule_timeout_sec),
                            "error": f"shard_timeout_{shard_timeout}s",
                        }
                    )
            return done_rows
        except subprocess.CalledProcessError as exc:
            done_rows = _read_jsonl_safe(progress_p)
            done_keys = {(r["mol_id"], r["zeolite_code"]) for r in done_rows}
            err_msg = (exc.stderr or exc.stdout or str(exc))[-300:]
            for t in shard_tasks:
                key = (t["mol_id"], t["zeolite_code"])
                if key not in done_keys:
                    done_rows.append(
                        {
                            "mol_id": t["mol_id"],
                            "smiles": t["smiles"],
                            "zeolite_code": t["zeolite_code"],
                            "loading": t["loading"],
                            "status": "failed",
                            "engine": "void_error",
                            "cif_paths": [],
                            "elapsed_sec": 0.0,
                            "error": err_msg,
                        }
                    )
            return done_rows

    all_results: List[Dict[str, Any]] = []
    if n_shards == 1:
        all_results.extend(_run_shard(0, shards[0]))
    else:
        with ThreadPoolExecutor(max_workers=n_shards) as pool:
            futs = [pool.submit(_run_shard, sid, st) for sid, st in enumerate(shards)]
            for fut in as_completed(futs):
                all_results.extend(fut.result())

    return all_results


@torch.no_grad()
def score_docked_poses_with_hge(
    model: torch.nn.Module,
    docking_results: Sequence[Dict[str, Any]],
    graph_builder: Optional[MICGraphBuilder] = None,
    batch_size: int = 32,
    device: Optional[Union[str, torch.device]] = None,
    amp: bool = True,
) -> pd.DataFrame:
    """将 VOID 生成的多构象 CIF 集合送入 HGE-Former 批量推理，返回每对结合自由能与推理耗时。"""
    dev, amp_enabled, amp_dtype, _ = resolve_device_and_amp(device=device, amp=amp, amp_dtype="auto")
    model = model.to(dev)
    model.eval()
    builder = graph_builder or MICGraphBuilder()

    valid_items: List[Dict[str, Any]] = []
    for rec in docking_results:
        if rec.get("status") != "ok" or not rec.get("cif_paths"):
            continue
        poses = []
        valid_cifs = []
        for cp in rec["cif_paths"]:
            p = Path(cp)
            if not p.exists():
                continue
            try:
                g = builder.build_from_structure(
                    p,
                    smiles=rec.get("smiles", ""),
                    zeolite_code=rec.get("zeolite_code", "UNK"),
                    sample_id=f"{rec['mol_id']}_{rec['zeolite_code']}",
                    y_osda=0.0,
                    n_osda=float(rec.get("loading", 1)),
                )
                poses.append(dict_to_graph_data(g, prefer_pyg=False))
                valid_cifs.append(str(p))
            except Exception:
                continue
        if poses:
            valid_items.append(
                {
                    "mol_id": rec["mol_id"],
                    "smiles": rec["smiles"],
                    "zeolite_code": rec["zeolite_code"],
                    "cif_paths": valid_cifs,
                    "n_osda": float(poses[0].n_osda.item()),
                    "n_si": float(poses[0].n_si.item()),
                    "poses": poses,
                    "y_osda": 0.0,
                    "y_si": 0.0,
                    "pair_key": f"{rec['zeolite_code']}||{rec['smiles']}",
                }
            )

    if not valid_items:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for start in range(0, len(valid_items), max(1, int(batch_size))):
        chunk = valid_items[start : start + batch_size]
        batch = collate_multi_conformer_sets(chunk).to(dev)
        t0 = time.perf_counter()
        with _autocast_ctx(dev, amp_enabled, amp_dtype):
            out = model(batch, return_pose_details=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pair = elapsed_ms / max(len(chunk), 1)

        e_osda = out["y_osda"].detach().cpu().float().numpy()
        e_si = out["y_si"].detach().cpu().float().numpy()
        weights = out["weights"].detach().cpu().float().numpy() if "weights" in out else None

        for i, item in enumerate(chunk):
            best_pose_idx = int(np.argmax(weights[i, : len(item["poses"])])) if weights is not None else 0
            rows.append(
                {
                    "mol_id": item["mol_id"],
                    "smiles": item["smiles"],
                    "zeolite_code": item["zeolite_code"],
                    "k_valid_poses": len(item["poses"]),
                    "e_eff_osda": float(e_osda[i]),
                    "e_eff_si": float(e_si[i]),
                    "best_pose_cif": item["cif_paths"][best_pose_idx],
                    "all_pose_cifs": item["cif_paths"],
                    "hge_inference_ms": round(ms_per_pair, 3),
                }
            )
    return pd.DataFrame(rows)


def compute_max_tanimoto_to_osdb(
    candidate_smiles: Sequence[str],
    known_osdb_smiles: Sequence[str],
    radius: int = 2,
    nbits: int = 2048,
) -> np.ndarray:
    """计算每个候选分子相对 OSDB 已知模板剂集合的最大 ECFP4 Tanimoto 相似度 S_max。"""
    n_cand = len(candidate_smiles)
    if n_cand == 0 or len(known_osdb_smiles) == 0:
        return np.zeros((n_cand,), dtype=np.float32)

    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem

        ref_fps = []
        for smi in set(str(s).strip() for s in known_osdb_smiles if s):
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                ref_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits))

        if not ref_fps:
            return np.zeros((n_cand,), dtype=np.float32)

        smax = np.zeros((n_cand,), dtype=np.float32)
        for idx, smi in enumerate(candidate_smiles):
            m = Chem.MolFromSmiles(str(smi))
            if m is None:
                smax[idx] = 1.0
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
            sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
            smax[idx] = float(max(sims)) if sims else 0.0
        return smax
    except ImportError:
        pass

    # 无 RDKit 轻量本地测试回退：SMILES 3-gram 集合 Jaccard 相似度
    def _shingles(s: str) -> set:
        t = f"^{s.strip()}$"
        return {t[i : i + 3] for i in range(max(1, len(t) - 2))}

    ref_sets = [_shingles(str(s)) for s in set(known_osdb_smiles) if s]
    smax = np.zeros((n_cand,), dtype=np.float32)
    for idx, smi in enumerate(candidate_smiles):
        cset = _shingles(str(smi))
        best = 0.0
        for rset in ref_sets:
            union = len(cset | rset)
            if union > 0:
                sim = len(cset & rset) / float(union)
                if sim > best:
                    best = sim
        smax[idx] = float(best)
    return smax


def _compute_pareto_front_mask(objectives_min: np.ndarray) -> np.ndarray:
    """计算多目标最小化问题的非支配帕累托前沿布尔掩码。"""
    n = objectives_min.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # 若存在任意点 j 在所有维度 <= i 且至少一维严格 < i，则 i 被支配
        dominated = np.all(objectives_min <= objectives_min[i], axis=1) & np.any(
            objectives_min < objectives_min[i], axis=1
        )
        if np.any(dominated):
            is_pareto[i] = False
    return is_pareto


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def select_pareto_top_candidates(
    scored_df: pd.DataFrame,
    stage1_df: pd.DataFrame,
    known_osdb_smiles: Sequence[str],
    screening_cfg: Dict[str, Any],
    run_mode: str = "full",
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """合并 AEI/CHA 双相预测、计算选择性 Delta_E_sel 与新颖度 S_max，并按帕累托优选 Top 60。"""
    s2 = screening_cfg.get("stage2_void_hge", {})
    pareto_cfg = s2.get("pareto_selection", {})
    tz = screening_cfg.get("target_zeolites", {})
    primary = str(tz.get("primary_target", "AEI")).upper()
    competing = str(tz.get("competing_phase", "CHA")).upper()

    if scored_df.empty:
        return pd.DataFrame(), []

    # 透视拼接双目标相预测值
    df_pri = scored_df[scored_df["zeolite_code"] == primary].set_index("mol_id")
    df_cmp = scored_df[scored_df["zeolite_code"] == competing].set_index("mol_id")
    common_ids = [mid for mid in df_pri.index if mid in df_cmp.index]
    if not common_ids:
        # 若仅筛选了单相，退化使用单相结果
        merged = scored_df.copy()
        merged["e_eff_aei_osda"] = merged["e_eff_osda"]
        merged["e_eff_cha_osda"] = merged["e_eff_osda"]
        merged["delta_e_sel"] = 0.0
        merged["best_pose_cif_primary"] = merged["best_pose_cif"]
        merged["best_pose_cif_competing"] = merged["best_pose_cif"]
    else:
        rows = []
        s1_lookup = stage1_df.set_index("mol_id").to_dict(orient="index") if "mol_id" in stage1_df.columns else {}
        for mid in common_ids:
            r_p = df_pri.loc[mid]
            r_c = df_cmp.loc[mid]
            s1_meta = s1_lookup.get(mid, {})
            e_pri = float(r_p["e_eff_osda"])
            e_cmp = float(r_c["e_eff_osda"])
            rows.append(
                {
                    "mol_id": mid,
                    "smiles": str(r_p["smiles"]),
                    "sa_score": float(s1_meta.get("sa_score", 3.0)),
                    "vdw_volume_ang3": float(s1_meta.get("vdw_volume_ang3", 200.0)),
                    f"e_eff_{primary.lower()}_osda": e_pri,
                    f"e_eff_{primary.lower()}_si": float(r_p["e_eff_si"]),
                    f"e_eff_{competing.lower()}_osda": e_cmp,
                    f"e_eff_{competing.lower()}_si": float(r_c["e_eff_si"]),
                    "delta_e_sel": e_pri - e_cmp,  # < 0 偏好 AEI; > 0 偏好 CHA
                    "best_binding_osda": min(e_pri, e_cmp),
                    "best_pose_cif_primary": str(r_p["best_pose_cif"]),
                    "best_pose_cif_competing": str(r_c["best_pose_cif"]),
                    "hge_inference_ms": float(r_p["hge_inference_ms"]) + float(r_c["hge_inference_ms"]),
                }
            )
        merged = pd.DataFrame(rows)

    # 计算相对已知 OSDB 的最大 Tanimoto 相似度 S_max
    merged["tanimoto_smax"] = compute_max_tanimoto_to_osdb(
        merged["smiles"].tolist(),
        known_osdb_smiles,
        radius=int(s2.get("ecfp_radius", 2)),
        nbits=int(s2.get("ecfp_nbits", 2048)),
    )
    max_smax = float(s2.get("max_tanimoto_smax", 0.55))
    novel_df = merged[merged["tanimoto_smax"] < max_smax].copy()
    if novel_df.empty:
        # 防止极小 smoke 集全被过滤导致空表，保留最低相似度子集并打标
        novel_df = merged.sort_values("tanimoto_smax", ascending=True).copy()
        novel_df["novelty_passed"] = False
    else:
        novel_df["novelty_passed"] = True

    # 多目标最小化矩阵：[最强结合能(越负越好), -|相选择性|(越负越好), SA Score(越低越好), S_max(越低越好)]
    obj_mat = np.column_stack(
        [
            novel_df["best_binding_osda"].to_numpy(dtype=np.float64),
            -np.abs(novel_df["delta_e_sel"].to_numpy(dtype=np.float64)),
            novel_df["sa_score"].to_numpy(dtype=np.float64),
            novel_df["tanimoto_smax"].to_numpy(dtype=np.float64),
        ]
    )
    novel_df["is_pareto_optimal"] = _compute_pareto_front_mask(obj_mat)

    w_e = float(pareto_cfg.get("weight_binding_energy", 0.45))
    w_s = float(pareto_cfg.get("weight_phase_selectivity", 0.30))
    w_sa = float(pareto_cfg.get("weight_sa_score", 0.15))
    w_nov = float(pareto_cfg.get("weight_novelty", 0.10))

    # 综合得分（越小越优），帕累托前沿额外享有优先级加成
    norm_score = (
        w_e * _minmax_norm(obj_mat[:, 0])
        + w_s * _minmax_norm(obj_mat[:, 1])
        + w_sa * _minmax_norm(obj_mat[:, 2])
        + w_nov * _minmax_norm(obj_mat[:, 3])
    )
    novel_df["pareto_composite_score"] = np.round(norm_score, 5)
    novel_df = novel_df.sort_values(
        by=["is_pareto_optimal", "pareto_composite_score"], ascending=[False, True]
    ).reset_index(drop=True)

    # 分别挑出 CHA 强结合候选与 AEI 高选择性候选汇总为 Stage 3 GULP 验证清单
    n_cha = int(
        pareto_cfg.get("gulp_verify_cha_top_smoke", 1)
        if run_mode == "smoke"
        else pareto_cfg.get("gulp_verify_cha_top_full", 30)
    )
    n_aei = int(
        pareto_cfg.get("gulp_verify_aei_selective_top_smoke", 1)
        if run_mode == "smoke"
        else pareto_cfg.get("gulp_verify_aei_selective_top_full", 30)
    )

    col_pri = f"e_eff_{primary.lower()}_osda"
    col_cmp = f"e_eff_{competing.lower()}_osda"

    aei_picks = novel_df.sort_values(by=["delta_e_sel", col_pri], ascending=[True, True]).head(n_aei)
    cha_picks = novel_df.sort_values(by=[col_cmp, "delta_e_sel"], ascending=[True, False]).head(n_cha)

    gulp_tasks: List[Dict[str, Any]] = []
    seen_pairs = set()

    for target_phase, sub_df, cif_col, e_col in (
        (primary, aei_picks, "best_pose_cif_primary", col_pri),
        (competing, cha_picks, "best_pose_cif_competing", col_cmp),
    ):
        for r in sub_df.to_dict(orient="records"):
            pair_id = (str(r["mol_id"]), target_phase)
            if pair_id in seen_pairs:
                continue
            seen_pairs.add(pair_id)
            gulp_tasks.append(
                {
                    "mol_id": str(r["mol_id"]),
                    "smiles": str(r["smiles"]),
                    "zeolite_code": target_phase,
                    "complex_cif": str(r[cif_col]),
                    "complex_cif_name": Path(str(r[cif_col])).name,
                    "hge_pred_osda": float(r[e_col]),
                    "delta_e_sel": float(r["delta_e_sel"]),
                    "sa_score": float(r["sa_score"]),
                    "tanimoto_smax": float(r["tanimoto_smax"]),
                    "hge_inference_ms": float(r["hge_inference_ms"]),
                }
            )

    return novel_df, gulp_tasks


def archive_selected_poses(gulp_tasks: Sequence[Dict[str, Any]], tar_path: PathLike) -> Path:
    """将优胜候选分子的最佳对接 CIF 打包归档至云盘 stage2_void_poses_tar/（本地打包+原子同步）。"""
    dst = Path(tar_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="top60_poses_", suffix=".tar.gz")
    os.close(tmp_fd)
    tmp_local = Path(tmp_name)
    try:
        with tarfile.open(tmp_local, "w:gz") as tf:
            seen = set()
            for t in gulp_tasks:
                p = Path(t["complex_cif"])
                if p.exists() and p.name not in seen:
                    tf.add(p, arcname=p.name)
                    seen.add(p.name)
        atomic_copy_file(tmp_local, dst, buffer_mb=16)
    finally:
        tmp_local.unlink(missing_ok=True)
    return dst


def extract_selected_poses_from_archive(
    all_poses_tar: PathLike,
    gulp_tasks: Sequence[Dict[str, Any]],
    out_top_tar: PathLike,
) -> Path:
    """从全量对接归档 tar.gz 中仅抽取 Top 60 优胜构象 CIF，生成轻量云盘归档供纯 CPU Stage 3 使用。"""
    needed_names = {
        str(t.get("complex_cif_name") or Path(str(t.get("complex_cif", ""))).name)
        for t in gulp_tasks
    }
    needed_names.discard("")
    dst = Path(out_top_tar)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="top60_subset_", suffix=".tar.gz")
    os.close(tmp_fd)
    tmp_local = Path(tmp_name)
    try:
        with tarfile.open(all_poses_tar, "r:gz") as src_tf, tarfile.open(tmp_local, "w:gz") as dst_tf:
            seen = set()
            for member in src_tf.getmembers():
                bname = Path(member.name).name
                if bname in needed_names and bname not in seen and member.isfile():
                    fobj = src_tf.extractfile(member)
                    if fobj is not None:
                        info = tarfile.TarInfo(name=bname)
                        info.size = member.size
                        dst_tf.addfile(info, fobj)
                        seen.add(bname)
        atomic_copy_file(tmp_local, dst, buffer_mb=16)
    finally:
        tmp_local.unlink(missing_ok=True)
    return dst


_STAGE2_GRAPH_BUILDER: Optional[MICGraphBuilder] = None


def _init_stage2_graph_worker(graph_cfg: Dict[str, Any]) -> None:
    global _STAGE2_GRAPH_BUILDER
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = "1"
    warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")
    _STAGE2_GRAPH_BUILDER = MICGraphBuilder.from_config({"graph": graph_cfg}) if graph_cfg else MICGraphBuilder()


def _build_and_pack_cif_record(
    rec: Dict[str, Any]
) -> Dict[str, Any]:
    """多进程工作函数：将单个 (mol_id, zeolite_code) 的 K 个对接 CIF 转为紧凑压缩图字节流。"""
    b = _STAGE2_GRAPH_BUILDER or MICGraphBuilder()
    packed_poses: List[Tuple[bytes, str, float, float]] = []
    if rec.get("status") == "ok" and rec.get("cif_paths"):
        for cp in rec["cif_paths"]:
            p = Path(cp)
            if not p.exists():
                continue
            try:
                g = b.build_from_structure(
                    p,
                    smiles=rec.get("smiles", ""),
                    zeolite_code=rec.get("zeolite_code", "UNK"),
                    sample_id=f"{rec['mol_id']}_{rec['zeolite_code']}",
                    y_osda=0.0,
                    n_osda=float(rec.get("loading", 1)),
                )
                packed_poses.append((_pack_obj(g), p.name, float(g["n_osda"]), float(g["n_si"])))
            except Exception:
                continue
    return {
        "mol_id": str(rec.get("mol_id", "")),
        "smiles": str(rec.get("smiles", "")),
        "zeolite_code": str(rec.get("zeolite_code", "UNK")),
        "loading": int(rec.get("loading", 1)),
        "status": "ok" if packed_poses else str(rec.get("status", "failed")),
        "packed_poses": packed_poses,
    }


def _sync_local_lmdb_dir_to_drive(local_lmdb_dir: Path, drive_lmdb_dir: Path) -> Path:
    """将本地构建完成的 LMDB 目录安全同步至 Google Drive（忽略 lock.mdb）。"""
    drive_lmdb_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(local_lmdb_dir.iterdir()):
        if item.is_file() and item.name != "lock.mdb":
            atomic_copy_file(item, drive_lmdb_dir / item.name, buffer_mb=16)
    return drive_lmdb_dir


def run_stage2a_cpu_docking_and_graphs(
    stage1_table_path: PathLike,
    zeolite_cifs: Dict[str, PathLike],
    screening_cfg: Union[str, Path, Dict[str, Any]],
    output_docking_manifest_json: PathLike,
    output_graphs_lmdb_dir: PathLike,
    output_all_poses_tar: PathLike,
    local_work_dir: PathLike = "/tmp/zeohge_stage2a_work",
    graph_cfg: Optional[Dict[str, Any]] = None,
    run_mode: str = "full",
    void_python: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Stage 2A（100% 纯 CPU，零 GPU）：VOID 多进程对接 + 全量 CIF 单包归档 + 并行预建 MIC 图 LMDB。

    运行在免费/便宜的 Colab CPU 实例上；产物全部落盘云盘，供 05b 在 T4 GPU 上 5 分钟极速推理。
    """
    cfg = (
        load_yaml(screening_cfg)
        if isinstance(screening_cfg, (str, Path))
        else dict(screening_cfg)
    )
    s2 = cfg.get("stage2_void_hge", {})
    fw_cfg = cfg.get("target_zeolites", {}).get("frameworks", {})
    loadings = {str(k).upper(): int(v.get("default_osda_loading", 1)) for k, v in fw_cfg.items()}

    src_p = Path(stage1_table_path)
    cand_df = pd.read_parquet(src_p) if src_p.suffix.lower() == ".parquet" else pd.read_csv(src_p)
    max_cand = int(
        s2.get("smoke_max_candidates", 12)
        if run_mode == "smoke"
        else s2.get("full_max_candidates", 3000)
    )
    cand_df = cand_df.head(max_cand).reset_index(drop=True)
    k_poses = int(s2.get("k_poses_smoke", 5) if run_mode == "smoke" else s2.get("k_poses_full", 8))
    req_workers = int(s2.get("void_num_workers", -1))
    n_workers = (os.cpu_count() or 2) if req_workers <= 0 else req_workers

    work_root = Path(local_work_dir)
    poses_dir = work_root / "void_poses"
    if poses_dir.exists():
        shutil.rmtree(poses_dir)
    poses_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Stage2A-CPU] 启动 VOID 多进程对接: 候选={len(cand_df):,} x {len(zeolite_cifs)} 沸石相, K={k_poses}, CPU核={n_workers}")
    dock_res = dispatch_void_docking(
        candidates_df=cand_df,
        zeolite_cifs=zeolite_cifs,
        poses_out_dir=poses_dir,
        work_dir=work_root / "void_worker_manifests",
        k_poses=k_poses,
        loadings=loadings,
        num_workers=n_workers,
        per_molecule_timeout_sec=int(s2.get("void_per_molecule_timeout_sec", 120)),
        void_python=void_python,
    )
    t_dock = time.perf_counter() - t0
    n_ok = sum(1 for r in dock_res if r.get("status") == "ok")
    print(f"[Stage2A-CPU] VOID 对接完成: 成功 {n_ok:,}/{len(dock_res):,} ({t_dock/60.0:.2f} min)")

    # 1. 将全部成功对接 CIF 一次性打包为单个 tar.gz 同步至云盘（规避云盘数万碎文件卡死）
    t_tar0 = time.perf_counter()
    tmp_fd, tmp_tar_name = tempfile.mkstemp(prefix="stage2_all_poses_", suffix=".tar.gz")
    os.close(tmp_fd)
    tmp_tar_local = Path(tmp_tar_name)
    cif_count = 0
    try:
        with tarfile.open(tmp_tar_local, "w:gz") as tf:
            seen_cifs = set()
            for r in dock_res:
                for cp in r.get("cif_paths", []):
                    p = Path(cp)
                    if p.exists() and p.name not in seen_cifs:
                        tf.add(p, arcname=p.name)
                        seen_cifs.add(p.name)
                        cif_count += 1
        atomic_copy_file(tmp_tar_local, output_all_poses_tar, buffer_mb=16)
    finally:
        tmp_tar_local.unlink(missing_ok=True)
    print(f"[Stage2A-CPU] 全量对接 CIF 归档完成: {cif_count:,} 个构象 -> {Path(output_all_poses_tar).name} ({time.perf_counter() - t_tar0:.1f}s)")

    # 2. 多进程并行预建 MIC 周期图并写入紧凑 LMDB，再原子同步至云盘
    t_g0 = time.perf_counter()
    local_lmdb = work_root / f"stage2_docked_graphs_{run_mode}.lmdb"
    if local_lmdb.exists():
        shutil.rmtree(local_lmdb)

    ok_recs = [r for r in dock_res if r.get("status") == "ok" and r.get("cif_paths")]
    manifest_items: List[Dict[str, Any]] = []
    total_graphs = 0

    try:
        from tqdm.auto import tqdm
    except Exception:  # pragma: no cover
        tqdm = None

    with StreamingSingleLMDBWriter(local_lmdb, map_size_gb=8.0, commit_interval=1000) as writer:
        if n_workers <= 1 or len(ok_recs) <= 4:
            _init_stage2_graph_worker(graph_cfg or {})
            it = tqdm(ok_recs, total=len(ok_recs), desc="Stage2A 预建 MIC 图") if tqdm is not None and len(ok_recs) > 20 else ok_recs
            for rec in it:
                built = _build_and_pack_cif_record(rec)
                idxs: List[int] = []
                cnames: List[str] = []
                for blob, cname, n_osda_v, n_si_v in built["packed_poses"]:
                    meta = writer.append_prepacked(
                        blob,
                        {
                            "sample_id": f"{built['mol_id']}_{built['zeolite_code']}_{len(idxs)}",
                            "zeolite_code": built["zeolite_code"],
                            "smiles": built["smiles"],
                            "y_osda": 0.0,
                            "y_si": 0.0,
                        },
                    )
                    idxs.append(int(meta["idx"]))
                    cnames.append(cname)
                if idxs:
                    total_graphs += len(idxs)
                    manifest_items.append(
                        {
                            "mol_id": built["mol_id"],
                            "smiles": built["smiles"],
                            "zeolite_code": built["zeolite_code"],
                            "loading": built["loading"],
                            "lmdb_indices": idxs,
                            "cif_names": cnames,
                            "n_osda": float(built["packed_poses"][0][2]),
                            "n_si": float(built["packed_poses"][0][3]),
                        }
                    )
        else:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(ok_recs)),
                initializer=_init_stage2_graph_worker,
                initargs=(graph_cfg or {},),
            ) as pool:
                mapped = pool.map(_build_and_pack_cif_record, ok_recs, chunksize=8)
                if tqdm is not None:
                    mapped = tqdm(mapped, total=len(ok_recs), desc=f"Stage2A 并行预建 MIC 图 ({min(n_workers, len(ok_recs))}核)")
                for built in mapped:
                    idxs = []
                    cnames = []
                    for blob, cname, n_osda_v, n_si_v in built["packed_poses"]:
                        meta = writer.append_prepacked(
                            blob,
                            {
                                "sample_id": f"{built['mol_id']}_{built['zeolite_code']}_{len(idxs)}",
                                "zeolite_code": built["zeolite_code"],
                                "smiles": built["smiles"],
                                "y_osda": 0.0,
                                "y_si": 0.0,
                            },
                        )
                        idxs.append(int(meta["idx"]))
                        cnames.append(cname)
                    if idxs:
                        total_graphs += len(idxs)
                        manifest_items.append(
                            {
                                "mol_id": built["mol_id"],
                                "smiles": built["smiles"],
                                "zeolite_code": built["zeolite_code"],
                                "loading": built["loading"],
                                "lmdb_indices": idxs,
                                "cif_names": cnames,
                                "n_osda": float(built["packed_poses"][0][2]),
                                "n_si": float(built["packed_poses"][0][3]),
                            }
                        )

    _sync_local_lmdb_dir_to_drive(local_lmdb, Path(output_graphs_lmdb_dir))
    t_graph = time.perf_counter() - t_g0

    manifest_payload = {
        "run_mode": run_mode,
        "stage1_table_path": str(stage1_table_path),
        "num_candidates_docked": int(len(cand_df)),
        "num_docking_tasks_total": int(len(dock_res)),
        "num_docking_tasks_ok": int(len(manifest_items)),
        "num_total_pose_graphs": int(total_graphs),
        "docking_elapsed_sec": round(t_dock, 2),
        "graph_build_elapsed_sec": round(t_graph, 2),
        "zeolite_cifs": {str(k).upper(): str(v) for k, v in zeolite_cifs.items()},
        "items": manifest_items,
    }
    atomic_save_json(output_docking_manifest_json, manifest_payload)
    print(
        f"[Stage2A-CPU] 全部完成！预建 {total_graphs:,} 个构象图 ({t_graph:.1f}s) -> "
        f"{Path(output_graphs_lmdb_dir).name} | 接下来请切到 05b (Colab T4 GPU) 进行极速推理！"
    )
    return {k: v for k, v in manifest_payload.items() if k != "items"}


@torch.no_grad()
def run_stage2b_gpu_inference_and_pareto(
    docking_manifest_json: PathLike,
    docked_graphs_lmdb_drive: PathLike,
    all_poses_archive_tar: PathLike,
    stage1_table_path: PathLike,
    model: torch.nn.Module,
    known_osdb_smiles: Sequence[str],
    screening_cfg: Union[str, Path, Dict[str, Any]],
    output_ranked_csv: PathLike,
    output_gulp_manifest_json: PathLike,
    output_top60_poses_tar: PathLike,
    local_ssd_cache_dir: PathLike = "/content/local_ssd_cache",
    run_mode: str = "full",
    device: Optional[Union[str, torch.device]] = None,
    amp: bool = True,
) -> Dict[str, Any]:
    """Stage 2B（唯一需 GPU 步骤，T4 15GB 仅需 ~3~8 分钟）：纯 GPU 批量推理 + 新颖度/帕累托优选。

    零 VOID、零 GULP、零 pymatgen 依赖；读取 05a 预建好的图 LMDB 直接在 GPU 上批量前向打分。
    """
    cfg = (
        load_yaml(screening_cfg)
        if isinstance(screening_cfg, (str, Path))
        else dict(screening_cfg)
    )
    s2 = cfg.get("stage2_void_hge", {})
    batch_size = max(1, int(s2.get("inference_batch_size", 16)))

    manifest = json.loads(Path(docking_manifest_json).read_text(encoding="utf-8"))
    items = list(manifest.get("items", []))
    zeolite_cifs = dict(manifest.get("zeolite_cifs", {}))

    src_p = Path(stage1_table_path)
    cand_df = pd.read_parquet(src_p) if src_p.suffix.lower() == ".parquet" else pd.read_csv(src_p)

    local_lmdb = stage_lmdb_to_local_ssd(docked_graphs_lmdb_drive, local_ssd_cache_dir)
    ds = SingleConformerLMDBDataset(local_lmdb, prefer_pyg=False)

    dev, amp_enabled, amp_dtype, _ = resolve_device_and_amp(device=device, amp=amp, amp_dtype="auto")
    model = model.to(dev)
    model.eval()

    try:
        from tqdm.auto import tqdm
    except Exception:  # pragma: no cover
        tqdm = None

    t_inf0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    starts = list(range(0, len(items), batch_size))
    it = tqdm(starts, total=len(starts), desc=f"Stage2B GPU 推理 (bs={batch_size})") if tqdm is not None and len(starts) > 5 else starts

    try:
        for start in it:
            chunk_meta = items[start : start + batch_size]
            chunk_sets = []
            for rec in chunk_meta:
                poses = [ds[int(idx)] for idx in rec["lmdb_indices"]]
                chunk_sets.append(
                    {
                        "mol_id": rec["mol_id"],
                        "smiles": rec["smiles"],
                        "zeolite_code": rec["zeolite_code"],
                        "cif_names": rec["cif_names"],
                        "n_osda": float(rec.get("n_osda", poses[0].n_osda.item())),
                        "n_si": float(rec.get("n_si", poses[0].n_si.item())),
                        "poses": poses,
                        "y_osda": 0.0,
                        "y_si": 0.0,
                        "pair_key": f"{rec['zeolite_code']}||{rec['smiles']}",
                    }
                )
            batch = collate_multi_conformer_sets(chunk_sets).to(dev, non_blocking=(dev.type == "cuda"))
            t0 = time.perf_counter()
            with _autocast_ctx(dev, amp_enabled, amp_dtype):
                out = model(batch, return_pose_details=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ms_per_pair = (time.perf_counter() - t0) * 1000.0 / max(len(chunk_sets), 1)

            e_osda = out["y_osda"].detach().cpu().float().numpy()
            e_si = out["y_si"].detach().cpu().float().numpy()
            weights = out["weights"].detach().cpu().float().numpy() if "weights" in out else None

            for i, item in enumerate(chunk_sets):
                best_idx = int(np.argmax(weights[i, : len(item["poses"])])) if weights is not None else 0
                best_name = item["cif_names"][best_idx]
                rows.append(
                    {
                        "mol_id": item["mol_id"],
                        "smiles": item["smiles"],
                        "zeolite_code": item["zeolite_code"],
                        "k_valid_poses": len(item["poses"]),
                        "e_eff_osda": float(e_osda[i]),
                        "e_eff_si": float(e_si[i]),
                        "best_pose_cif": best_name,
                        "all_pose_cifs": item["cif_names"],
                        "hge_inference_ms": round(ms_per_pair, 3),
                    }
                )
    finally:
        ds.close()

    t_infer = time.perf_counter() - t_inf0
    scored_df = pd.DataFrame(rows)

    ranked_df, gulp_tasks = select_pareto_top_candidates(
        scored_df=scored_df,
        stage1_df=cand_df,
        known_osdb_smiles=known_osdb_smiles,
        screening_cfg=cfg,
        run_mode=run_mode,
    )

    top_save = int(s2.get("pareto_selection", {}).get("rank_top_k_save", 100))
    ranked_top = ranked_df.head(top_save)
    atomic_write_text(output_ranked_csv, ranked_top.to_csv(index=False))
    atomic_save_json(
        output_gulp_manifest_json,
        {"tasks": gulp_tasks, "zeolite_cifs": zeolite_cifs},
    )

    if gulp_tasks and Path(all_poses_archive_tar).exists():
        extract_selected_poses_from_archive(all_poses_archive_tar, gulp_tasks, output_top60_poses_tar)

    summary = {
        "run_mode": run_mode,
        "num_candidates_docked": int(manifest.get("num_candidates_docked", len(cand_df))),
        "num_docking_tasks_ok": int(manifest.get("num_docking_tasks_ok", len(items))),
        "num_ranked_novel": int(len(ranked_df)),
        "num_selected_for_gulp": int(len(gulp_tasks)),
        "docking_elapsed_sec": float(manifest.get("docking_elapsed_sec", 0.0)),
        "inference_elapsed_sec": round(t_infer, 3),
        "ranked_csv": str(output_ranked_csv),
        "gulp_manifest_json": str(output_gulp_manifest_json),
        "top60_poses_tar": str(output_top60_poses_tar),
    }
    print(
        f"[Stage2B-GPU] 推理完成 ({t_infer:.1f}s) | 新颖精排 {len(ranked_df):,} 条 -> "
        f"优选 {len(gulp_tasks)} 个复合物进入 Stage 3 GULP 验证 (已归档 {Path(output_top60_poses_tar).name})"
    )
    return summary


def run_stage2_screening(
    stage1_table_path: PathLike,
    model: torch.nn.Module,
    zeolite_cifs: Dict[str, PathLike],
    known_osdb_smiles: Sequence[str],
    screening_cfg: Union[str, Path, Dict[str, Any]],
    output_ranked_csv: PathLike,
    output_gulp_manifest_json: PathLike,
    poses_dir: PathLike,
    poses_archive_tar: Optional[PathLike] = None,
    run_mode: str = "full",
    void_python: Optional[PathLike] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """端到端运行 Stage 2：VOID 隔离对接 -> HGE-Former 系综精排 -> 新颖度/帕累托优选。"""
    cfg = (
        load_yaml(screening_cfg)
        if isinstance(screening_cfg, (str, Path))
        else dict(screening_cfg)
    )
    s2 = cfg.get("stage2_void_hge", {})
    fw_cfg = cfg.get("target_zeolites", {}).get("frameworks", {})
    loadings = {str(k).upper(): int(v.get("default_osda_loading", 1)) for k, v in fw_cfg.items()}

    src_p = Path(stage1_table_path)
    cand_df = pd.read_parquet(src_p) if src_p.suffix.lower() == ".parquet" else pd.read_csv(src_p)
    max_cand = int(
        s2.get("smoke_max_candidates", 12)
        if run_mode == "smoke"
        else s2.get("full_max_candidates", 25000)
    )
    cand_df = cand_df.head(max_cand).reset_index(drop=True)
    k_poses = int(s2.get("k_poses_smoke", 5) if run_mode == "smoke" else s2.get("k_poses_full", 8))

    t0 = time.perf_counter()
    dock_res = dispatch_void_docking(
        candidates_df=cand_df,
        zeolite_cifs=zeolite_cifs,
        poses_out_dir=poses_dir,
        work_dir=Path(poses_dir).parent / "void_worker_manifests",
        k_poses=k_poses,
        loadings=loadings,
        num_workers=int(s2.get("void_num_workers", 4)),
        per_molecule_timeout_sec=int(s2.get("void_per_molecule_timeout_sec", 120)),
        void_python=void_python,
    )
    t_dock = time.perf_counter() - t0

    t1 = time.perf_counter()
    scored_df = score_docked_poses_with_hge(
        model=model,
        docking_results=dock_res,
        batch_size=int(s2.get("inference_batch_size", 64)),
        device=device,
    )
    t_infer = time.perf_counter() - t1

    ranked_df, gulp_tasks = select_pareto_top_candidates(
        scored_df=scored_df,
        stage1_df=cand_df,
        known_osdb_smiles=known_osdb_smiles,
        screening_cfg=cfg,
        run_mode=run_mode,
    )

    top_save = int(s2.get("pareto_selection", {}).get("rank_top_k_save", 100))
    ranked_top = ranked_df.head(top_save)
    atomic_write_text(output_ranked_csv, ranked_top.to_csv(index=False))
    atomic_save_json(output_gulp_manifest_json, {"tasks": gulp_tasks, "zeolite_cifs": {k: str(v) for k, v in zeolite_cifs.items()}})

    if poses_archive_tar is not None and gulp_tasks:
        archive_selected_poses(gulp_tasks, poses_archive_tar)

    summary = {
        "run_mode": run_mode,
        "num_candidates_docked": len(cand_df),
        "num_docking_tasks_ok": sum(1 for r in dock_res if r["status"] == "ok"),
        "num_ranked_novel": len(ranked_df),
        "num_selected_for_gulp": len(gulp_tasks),
        "docking_elapsed_sec": round(t_dock, 2),
        "inference_elapsed_sec": round(t_infer, 3),
        "ranked_csv": str(output_ranked_csv),
        "gulp_manifest_json": str(output_gulp_manifest_json),
    }
    print(
        f"[Stage2-VOID+HGE] 对接成功 {summary['num_docking_tasks_ok']}/{len(dock_res)} | "
        f"新颖精排 {len(ranked_df)} 条 -> 优选 {len(gulp_tasks)} 个复合物进入 Stage 3 GULP 验证 "
        f"(对接 {t_dock:.1f}s, 推理 {t_infer:.2f}s)"
    )
    return summary
