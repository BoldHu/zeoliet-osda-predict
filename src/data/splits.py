"""严格防泄露数据集划分器（Random / OSDA-Scaffold OOD / Zeolite-Topology OOD）。

防泄露铁律（AGENT.md 第 2.3 节）：
- 无论采用何种划分协议，最小不可分割单元均为 (zeolite_code, canonical_smiles) 配对。
- 同一配对下的不同装载度（Loading）或不同对接构象绝对不会跨 train / val / test 拆分。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..utils.colab_sync import atomic_save_json

PathLike = Union[str, Path]


def canonicalize_smiles(smiles: str) -> str:
    """将 SMILES 规范化为标准 Canonical SMILES（优先使用 RDKit）。"""
    smi = str(smiles or "").strip()
    if not smi:
        return ""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            return str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    except ImportError:
        pass
    return smi


def make_pair_key(zeolite_code: str, canonical_smiles: str) -> str:
    """构造配对级防泄露唯一主键：(zeolite_code, canonical_smiles)。"""
    return f"{str(zeolite_code).strip().upper()}||{canonical_smiles}"


def compute_bemis_murcko_scaffold(canonical_smiles: str) -> str:
    """计算 OSDA 分子的 Bemis-Murcko 母核骨架标识。

    - 含环分子返回 RDKit MurckoScaffoldSmiles（无手性区分，强化跨母核外推难度）；
    - 无环开链季铵盐（Murcko 骨架为空）以自身规范 SMILES 作为独立分组，
      避免所有开链分子被粗暴合并为单一超大桶。
    """
    smi = canonicalize_smiles(canonical_smiles)
    if not smi:
        return "EMPTY_SMILES"

    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if scaf and scaf.strip():
                return str(scaf.strip())
            return f"ACYCLIC::{smi}"
    except ImportError:
        pass

    # 无 RDKit 轻量本地测试回退：提取环闭数字区段或芳香核作为骨架近似
    ring_digits = re.findall(r"[0-9]", smi)
    if not ring_digits:
        return f"ACYCLIC::{smi}"
    # 去掉外围短支链标记，保留环闭骨架核心结构
    core = re.sub(r"\([A-Za-z0-9+=\-#]+\)", "", smi)
    core = re.sub(r"^[A-Z][a-z]?(?=[A-Z0-9\[])", "", core)
    return f"RING_CORE::{core}"


def _assign_groups_to_splits(
    group_to_indices: Dict[str, List[int]],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, List[int]]:
    """在严禁拆散任何分组的前提下，将分组按目标比例分配至 train / val / test。"""
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios 必须为和等于 1.0 的三元组，当前为 {ratios}")

    group_names = sorted(group_to_indices.keys())
    n_groups = len(group_names)
    if n_groups < 3:
        raise ValueError(f"有效分组数不足 3 个（当前 {n_groups}），无法切分为 train/val/test。")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_groups)
    shuffled_groups = [group_names[int(i)] for i in perm]

    total_samples = sum(len(v) for v in group_to_indices.values())
    targets = {
        "train": ratios[0] * total_samples,
        "val": ratios[1] * total_samples,
        "test": ratios[2] * total_samples,
    }
    counts = {"train": 0, "val": 0, "test": 0}
    assigned: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    # 为确保极端不均衡分布下三个子集均非空，先按小尺寸偏好为 val 和 test 各预留 1 个随机组
    remaining = list(shuffled_groups)
    for split_name in ("test", "val"):
        # 在候选组中挑选一个规模不大于 2*target 的首个随机组（否则选最小组）
        chosen_idx = None
        for idx, g in enumerate(remaining):
            if len(group_to_indices[g]) <= max(1.0, 2.0 * targets[split_name]):
                chosen_idx = idx
                break
        if chosen_idx is None:
            chosen_idx = int(np.argmin([len(group_to_indices[g]) for g in remaining]))
        g_pick = remaining.pop(chosen_idx)
        assigned[split_name].extend(group_to_indices[g_pick])
        counts[split_name] += len(group_to_indices[g_pick])

    # 其余分组按“当前相对缺口最大”原则依次填入，兼顾随机性与目标比例精度
    for g in remaining:
        idxs = group_to_indices[g]
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
        )
        assigned[best_split].extend(idxs)
        counts[best_split] += len(idxs)

    for s in assigned:
        assigned[s].sort()
    return assigned


def verify_split_no_leakage(
    records: Sequence[Dict[str, Any]],
    split_indices: Dict[str, List[int]],
    protocol: str,
) -> Dict[str, Any]:
    """硬核校验划分结果是否存在样本重复、配对泄露或 OOD 分组泄露。"""
    n_total = len(records)
    train_set = set(split_indices["train"])
    val_set = set(split_indices["val"])
    test_set = set(split_indices["test"])

    # 1. 索引完整性与互斥性检查
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise AssertionError(f"[{protocol}] 发现跨子集重复样本索引！")
    if len(train_set) + len(val_set) + len(test_set) != n_total:
        raise AssertionError(
            f"[{protocol}] 划分索引总数 ({len(train_set)+len(val_set)+len(test_set)}) "
            f"与总样本数 ({n_total}) 不一致！"
        )

    def _collect_keys(idxs: Sequence[int], mode: str) -> set:
        keys = set()
        for i in idxs:
            rec = records[i]
            zeo = str(rec.get("zeolite_code", "")).strip().upper()
            can_smi = rec.get("canonical_smiles") or canonicalize_smiles(str(rec.get("smiles", "")))
            if mode == "pair":
                keys.add(make_pair_key(zeo, can_smi))
            elif mode == "scaffold":
                keys.add(compute_bemis_murcko_scaffold(can_smi))
            elif mode == "zeolite":
                keys.add(zeo)
        return keys

    # 2. 强制校验 (zeolite_code, canonical_smiles) 零配对重叠（全协议适用）
    pair_sets = {s: _collect_keys(split_indices[s], "pair") for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = pair_sets[a] & pair_sets[b]
        if overlap:
            raise AssertionError(
                f"[{protocol}] 检测到配对泄露！{a} 与 {b} 重叠配对数: {len(overlap)}"
            )

    # 3. 协议专属 OOD 零重叠检查
    if protocol == "osda_scaffold":
        scaf_sets = {s: _collect_keys(split_indices[s], "scaffold") for s in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = scaf_sets[a] & scaf_sets[b]
            if overlap:
                raise AssertionError(
                    f"[osda_scaffold] 检测到分子骨架泄露！{a} 与 {b} 重叠骨架数: {len(overlap)}"
                )
    elif protocol == "zeolite_topology":
        zeo_sets = {s: _collect_keys(split_indices[s], "zeolite") for s in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = zeo_sets[a] & zeo_sets[b]
            if overlap:
                raise AssertionError(
                    f"[zeolite_topology] 检测到分子筛拓扑泄露！{a} 与 {b} 重叠拓扑数: {len(overlap)}"
                )

    return {
        "protocol": protocol,
        "counts": {s: len(split_indices[s]) for s in ("train", "val", "test")},
        "unique_pairs": {s: len(pair_sets[s]) for s in ("train", "val", "test")},
        "pair_overlap_verified_zero": True,
    }


def build_all_splits(
    records: Sequence[Dict[str, Any]],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, Any]:
    """一次性生成并校验 random、osda_scaffold 与 zeolite_topology 三套冻结划分。"""
    # 预先规范化 SMILES，避免重复 RDKit 解析
    enriched: List[Dict[str, str]] = []
    pair_groups: Dict[str, List[int]] = defaultdict(list)
    scaffold_groups: Dict[str, List[int]] = defaultdict(list)
    zeolite_groups: Dict[str, List[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        zeo = str(rec.get("zeolite_code", "UNK")).strip().upper()
        can_smi = rec.get("canonical_smiles") or canonicalize_smiles(str(rec.get("smiles", "")))
        pkey = make_pair_key(zeo, can_smi)
        scaf = compute_bemis_murcko_scaffold(can_smi)

        enriched.append(
            {
                "zeolite_code": zeo,
                "canonical_smiles": can_smi,
                "pair_key": pkey,
                "scaffold": scaf,
            }
        )
        pair_groups[pkey].append(idx)
        scaffold_groups[scaf].append(idx)
        zeolite_groups[zeo].append(idx)

    split_random = _assign_groups_to_splits(pair_groups, ratios=ratios, seed=seed)
    split_scaffold = _assign_groups_to_splits(scaffold_groups, ratios=ratios, seed=seed + 101)
    split_zeolite = _assign_groups_to_splits(zeolite_groups, ratios=ratios, seed=seed + 202)

    summaries = {
        "random": verify_split_no_leakage(enriched, split_random, "random"),
        "osda_scaffold": verify_split_no_leakage(enriched, split_scaffold, "osda_scaffold"),
        "zeolite_topology": verify_split_no_leakage(enriched, split_zeolite, "zeolite_topology"),
    }

    return {
        "metadata": {
            "seed": int(seed),
            "ratios": list(ratios),
            "num_samples": len(records),
            "num_unique_pairs": len(pair_groups),
            "num_unique_scaffolds": len(scaffold_groups),
            "num_unique_zeolites": len(zeolite_groups),
        },
        "verification": summaries,
        "splits": {
            "random": split_random,
            "osda_scaffold": split_scaffold,
            "zeolite_topology": split_zeolite,
        },
    }


def generate_and_save_frozen_splits(
    records: Sequence[Dict[str, Any]],
    output_path: PathLike,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, Any]:
    """生成全套配对级防泄露划分并原子导出为冻结 JSON（splits_frozen_seed42.json）。"""
    payload = build_all_splits(records, ratios=ratios, seed=seed)
    atomic_save_json(output_path, payload, indent=2)
    print(
        f"[splits] 已导出冻结划分 JSON: {output_path} "
        f"(总样本={payload['metadata']['num_samples']}, "
        f"唯一配对={payload['metadata']['num_unique_pairs']}, "
        f"唯一骨架={payload['metadata']['num_unique_scaffolds']}, "
        f"唯一拓扑={payload['metadata']['num_unique_zeolites']})"
    )
    return payload


def load_frozen_splits(path: PathLike) -> Dict[str, Any]:
    """读取已冻结的数据划分 JSON 文件。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"冻结划分文件不存在: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)
