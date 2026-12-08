#!/usr/bin/env python3
"""开发期数据字段对齐转换工具（仅用于解析 Zenodo 15696430 / 15657107 与 OSDB 原始表）。

用途边界声明：
- 本脚本仅作为开发阶段读取公开数据集字段、统一列名与能量单位的预处理工具，
  严禁被 src/models/ 中的任何模型模块导入或依赖。
- 输出为 ZeoHGE 统一中间清单格式（JSONL），供后续 MICGraphBuilder 与 LMDB 管线读取。
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

EV_TO_KJ_MOL = 96.48533212

# 公开数据集中常见的多套列名同义词映射（兼容 OSDB、Zenodo 15657107 AllData.zip 与自定义表）
FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "sample_id": ("sample_id", "crystal_id", "id", "uid", "complex_id", "index", "name"),
    "zeolite_code": ("zeolite_code", "Zeolite", "zeolite", "framework", "iza_code", "topology", "zeo"),
    "smiles": ("smiles", "SMILES", "osda_smiles", "canonical_smiles", "ligand_smiles", "guest_smiles", "InChI_SMILES"),
    "binding_energy_osda": (
        "binding_energy_osda",
        "cal",
        "binding_osda",
        "E_bind_osda",
        "binding_energy",
        "templating_energy",
        "Binding (OSDA)",
        "energy_osda",
        "target",
    ),
    "binding_energy_si": (
        "binding_energy_si",
        "binding_si",
        "E_bind_si",
        "Binding (SiO2)",
        "energy_si",
    ),
    "n_osda": ("n_osda", "Loading", "loading", "num_osda", "osda_loading"),
    "n_si": ("n_si", "num_si", "n_t_atoms", "si_count"),
    "cif_path": ("cif_path", "structure_path", "file", "cif_file", "filename"),
    "cif_str": ("cif_str", "cif", "structure_cif", "cif_string"),
}


def _pick_first(row: Dict[str, Any], aliases: Tuple[str, ...]) -> Any:
    for key in aliases:
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, float) and math.isnan(val):
                continue
            if isinstance(val, str) and not val.strip():
                continue
            return val
    return None


def _detect_text_encoding(file_path: Path) -> str:
    """全文件快速检测可用文本编码（UTF-8-SIG -> UTF-8 -> GB18030 -> Latin-1），杜绝流式读取中途编码报错。"""
    raw = file_path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin1"


def _read_csv_records_safe(
    input_path: Path, sep: str, chunksize: int = 20000
) -> Iterable[Dict[str, Any]]:
    """流式读取 CSV/TSV，自动兼容 UTF-8 / UTF-8-SIG / GB18030(GBK) / Latin-1 编码。

    说明：Zenodo 15657107 `Expanded candidate OSDA database/osda.csv` 含中文全角冒号 GBK 字节 `0xa3 0xba`，
    若仅按默认 UTF-8 读取会在解析表头时触发 `UnicodeDecodeError`。
    """
    enc = _detect_text_encoding(input_path)
    for chunk in pd.read_csv(
        input_path,
        sep=sep,
        encoding=enc,
        chunksize=chunksize,
        low_memory=False,
    ):
        for rec in chunk.to_dict(orient="records"):
            yield rec


def _iter_raw_records(input_path: Path, exclude_smoke: bool = False) -> Iterable[Dict[str, Any]]:
    """支持读取 CSV / TSV / Parquet / JSON / JSONL / Pickle 格式的原始数据集表。"""
    if input_path.is_dir():
        candidates = sorted(
            p for p in input_path.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and "__MACOSX" not in p.parts
            and p.suffix.lower() in {".jsonl", ".json", ".csv", ".tsv", ".parquet", ".pkl"}
            and (not exclude_smoke or "offline_smoke_osdb" not in p.parts)
        )
        if not candidates:
            raise FileNotFoundError(f"目录内未发现可解析的数据表文件: {input_path}")
        for fp in candidates:
            try:
                yield from _iter_raw_records(fp, exclude_smoke=exclude_smoke)
            except Exception as exc:
                print(f"[export_reference] 警告：跳过无法解析的辅助文件 {fp.name} ({type(exc).__name__}: {exc})")
        return

    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        with input_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif suffix == ".json":
        # 自动识别逐行 JSONL（如正版 MIT OSDB 1.64 GB `osdb.json`）与单文档 JSON 数组/字典
        with input_path.open("r", encoding="utf-8", errors="replace") as fh:
            first_nonempty = ""
            second_nonempty = ""
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                if not first_nonempty:
                    first_nonempty = s
                else:
                    second_nonempty = s
                    break

        is_jsonl = False
        if first_nonempty.startswith("{") and first_nonempty.endswith("}") and second_nonempty.startswith("{"):
            try:
                json.loads(first_nonempty)
                is_jsonl = True
            except Exception:
                is_jsonl = False

        if is_jsonl:
            with input_path.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    s = ln.strip()
                    if s:
                        yield json.loads(s)
        else:
            with input_path.open("r", encoding="utf-8", errors="replace") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        yield item
            elif isinstance(data, dict):
                # 兼容 {sample_id: {...}} 字典结构
                for k, v in data.items():
                    if isinstance(v, dict):
                        rec = dict(v)
                        rec.setdefault("sample_id", str(k))
                        yield rec
    elif suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        yield from _read_csv_records_safe(input_path, sep=sep)
    elif suffix == ".parquet":
        df = pd.read_parquet(input_path)
        for rec in df.to_dict(orient="records"):
            yield rec
    elif suffix in {".pkl", ".pickle"}:
        with input_path.open("rb") as fh:
            obj = pickle.load(fh)
        if isinstance(obj, pd.DataFrame):
            for rec in obj.to_dict(orient="records"):
                yield rec
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    yield item
    else:
        raise ValueError(f"不支持的原始数据后缀: {suffix}")


def convert_records(
    input_path: Path,
    output_jsonl: Path,
    cif_dir: Optional[Path] = None,
    energy_unit: str = "kj_mol",
    max_records: Optional[int] = None,
    exclude_smoke: bool = False,
) -> Dict[str, Any]:
    """将外部原始数据表标准化对齐为 ZeoHGE 统一 JSONL 清单（自动按 sample_id 去重并兼容 Zenodo 15657107 字段）。"""
    scale = EV_TO_KJ_MOL if energy_unit.lower() == "ev" else 1.0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # 若提供了 CIF 目录，预索引文件名以便按 sample_id / crystal_id 关联
    cif_index: Dict[str, str] = {}
    if cif_dir is not None and cif_dir.is_dir():
        for cp in cif_dir.rglob("*.cif"):
            if exclude_smoke and "offline_smoke_osdb" in cp.parts:
                continue
            cif_index[cp.stem] = str(cp.resolve())
            cif_index[cp.name] = str(cp.resolve())

    total_read = 0
    written = 0
    skipped = 0
    zeolites_seen = set()
    seen_sids = set()

    with output_jsonl.open("w", encoding="utf-8") as fout:
        for idx, raw in enumerate(_iter_raw_records(input_path, exclude_smoke=exclude_smoke)):
            if max_records is not None and written >= max_records:
                break
            total_read += 1

            sid = str(_pick_first(raw, FIELD_ALIASES["sample_id"]) or f"rec_{idx:07d}").strip()
            if sid in seen_sids:
                skipped += 1
                continue

            zeo = str(_pick_first(raw, FIELD_ALIASES["zeolite_code"]) or "").strip().upper()
            # 兼容 Zenodo 15657107 (crystal_id="AFR_4772_2", "MWW_3874_2") 自动提取前缀拓扑码
            if not zeo and "_" in sid:
                prefix = sid.split("_", 1)[0].strip().upper().lstrip("*-")
                if 2 <= len(prefix) <= 5 and prefix.isalnum():
                    zeo = prefix
            smi = str(_pick_first(raw, FIELD_ALIASES["smiles"]) or "").strip()

            e_osda_raw = _pick_first(raw, FIELD_ALIASES["binding_energy_osda"])
            e_si_raw = _pick_first(raw, FIELD_ALIASES["binding_energy_si"])
            n_osda_raw = _pick_first(raw, FIELD_ALIASES["n_osda"])
            n_si_raw = _pick_first(raw, FIELD_ALIASES["n_si"])

            try:
                e_osda = float(e_osda_raw) * scale if e_osda_raw is not None else None
                e_si = float(e_si_raw) * scale if e_si_raw is not None else None
                n_osda = float(n_osda_raw) if n_osda_raw is not None else None
                n_si = float(n_si_raw) if n_si_raw is not None else None
            except (TypeError, ValueError):
                skipped += 1
                continue

            # 尝试在双单位之间互推补全
            if e_osda is None and e_si is not None and n_osda and n_si:
                e_osda = e_si * (n_si / n_osda)
            if e_si is None and e_osda is not None and n_osda and n_si:
                e_si = e_osda * (n_osda / n_si)

            if (
                not zeo
                or not smi
                or (e_osda is None and e_si is None)
                or (e_osda is not None and not math.isfinite(e_osda))
                or (e_si is not None and not math.isfinite(e_si))
            ):
                skipped += 1
                continue

            # 兼容正版 MIT OSDB `nxyz` ([N, 4] = [Z, x, y, z]) + `lattice` ([3, 3]) 格式
            parsed_z = None
            parsed_pos = None
            parsed_cell = None
            if "z" in raw and "pos" in raw and "cell" in raw:
                parsed_z = raw["z"]
                parsed_pos = raw["pos"]
                parsed_cell = raw["cell"]
            elif "nxyz" in raw and "lattice" in raw:
                nxyz_raw = raw.get("nxyz")
                lat_raw = raw.get("lattice")
                if (
                    isinstance(nxyz_raw, list)
                    and len(nxyz_raw) >= 4
                    and isinstance(lat_raw, list)
                    and len(lat_raw) == 3
                ):
                    try:
                        parsed_z = [int(round(float(a[0]))) for a in nxyz_raw]
                        parsed_pos = [
                            [round(float(a[1]), 5), round(float(a[2]), 5), round(float(a[3]), 5)]
                            for a in nxyz_raw
                        ]
                        parsed_cell = [
                            [round(float(v), 6) for v in row]
                            for row in lat_raw
                        ]
                        if any(len(row) != 3 for row in parsed_cell):
                            parsed_z = parsed_pos = parsed_cell = None
                    except (TypeError, ValueError, IndexError):
                        parsed_z = parsed_pos = parsed_cell = None

            cif_str = _pick_first(raw, FIELD_ALIASES["cif_str"])
            cif_path_val = _pick_first(raw, FIELD_ALIASES["cif_path"])
            resolved_cif_path = None
            if parsed_z is None:
                if cif_path_val is not None:
                    cand = Path(str(cif_path_val))
                    if cand.exists():
                        resolved_cif_path = str(cand.resolve())
                    elif str(cif_path_val) in cif_index:
                        resolved_cif_path = cif_index[str(cif_path_val)]
                    elif cand.name in cif_index:
                        resolved_cif_path = cif_index[cand.name]
                elif sid in cif_index:
                    resolved_cif_path = cif_index[sid]

            if resolved_cif_path is None and cif_str is None and parsed_z is None:
                skipped += 1
                continue

            aligned: Dict[str, Any] = {
                "sample_id": sid,
                "zeolite_code": zeo,
                "smiles": smi,
                "binding_energy_osda": e_osda,
                "binding_energy_si": e_si,
                "n_osda": n_osda,
                "n_si": n_si,
            }
            if resolved_cif_path is not None:
                aligned["cif_path"] = resolved_cif_path
            if cif_str is not None:
                aligned["cif_str"] = str(cif_str)
            if parsed_z is not None and parsed_pos is not None and parsed_cell is not None:
                aligned["z"] = parsed_z
                aligned["pos"] = parsed_pos
                aligned["cell"] = parsed_cell

            fout.write(json.dumps(aligned, ensure_ascii=False) + "\n")
            seen_sids.add(sid)
            zeolites_seen.add(zeo)
            written += 1

    stats = {
        "input": str(input_path),
        "output": str(output_jsonl),
        "total_read": total_read,
        "written": written,
        "skipped": skipped,
        "unique_zeolites": len(zeolites_seen),
    }
    print(
        f"[export_reference] 对齐完成: 读取 {total_read} 条, 输出 {written} 条, "
        f"跳过 {skipped} 条, 覆盖分子筛拓扑 {len(zeolites_seen)} 种 -> {output_jsonl}"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将 Zenodo 15696430 / 15657107 / OSDB 原始字段统一对齐至 ZeoHGE JSONL 清单"
    )
    parser.add_argument("--input", required=True, type=Path, help="原始数据文件或目录路径")
    parser.add_argument("--output", required=True, type=Path, help="输出的标准化 JSONL 路径")
    parser.add_argument("--cif-dir", default=None, type=Path, help="可选：存放 CIF 结构的目录")
    parser.add_argument(
        "--energy-unit",
        choices=["kj_mol", "ev"],
        default="kj_mol",
        help="原始结合能单位（默认 kj_mol；若为 ev 则自动乘以 96.4853 换算）",
    )
    parser.add_argument("--max-records", default=None, type=int, help="可选：限制最大导出条数")
    args = parser.parse_args()

    convert_records(
        input_path=args.input,
        output_jsonl=args.output,
        cif_dir=args.cif_dir,
        energy_unit=args.energy_unit,
        max_records=args.max_records,
    )


if __name__ == "__main__":
    main()
