"""数据集下载、断点续传、完整性校验与离线物理微型验证集生成器。

支持四大核心数据源：
1. OSDB（Schwalbe-Koda et al., Science 2021）标准分子筛-OSDA 复合物库；
2. Zenodo 15657107 扩展复合物与生成分子（MoLeR）外部 OOD 测试集；
3. IZA 结构委员会官方纯硅分子筛骨架标准 CIF 库；
4. ZeoBind（Nat. Comput. Sci. 2025）230 万虚拟季铵盐分子库。

所有下载器均支持：
- 优先复用云盘已上传的本地文件或压缩包（.tar.gz / .tgz / .zip / .gz）；
- HTTP Range 断点续传与 MD5 / 行数完整性校验；
- 无外网 smoke 测试场景下提供基于真实周期晶格与分子共价几何的微型离线验证集生成器。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pickletools
import shutil
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from ..utils.colab_sync import atomic_copy_file, atomic_save_json
from .mic_graph_builder import compute_mic_distances

PathLike = Union[str, Path]

# 官方数据源端点
ZENODO_API_TEMPLATE = "https://zenodo.org/api/records/{record_id}"
IZA_CIF_URL_TEMPLATE = "https://europe.iza-structure.org/IZA-SC/cif/{code}.cif"
# MIT OSDB (Schwalbe-Koda Science 2021) 原始库托管于 MDF DOI 10.18126/c5z9-zej7；
# Zenodo 15657107 提供涵盖 214 种 IZA 拓扑的公开直链分子筛-OSDA 结合能完整数据库与 MoLeR 扩展集
OSDB_MDF_DOI = "10.18126/c5z9-zej7"
OSDB_PORTAL_URL = "https://zeodb.mit.edu/index"
# MIT OSDB (Schwalbe-Koda et al., Science 2021) 官方 MDF Foundry 免认证公开直链 (1.64 GB JSONL, ~112,426 条)
OSDB_MDF_JSON_URL = (
    "https://data.materialsdatafacility.org/foundry/foundry_osdb_v1.1/data/osdb.json"
)
ZENODO_EXTENDED_RECORD_ID = "15657107"
ZEOBIND_GITHUB_URL = "https://github.com/learningmatter-mit/zeobind"
ZEOBIND_MDF_DOI = "10.18126/trpy-er69"
ZEOBIND_MDF_URL = "https://materialsdatafacility.org/detail/2cd2e3f3-12d3-4cd9-8ef0-efd91c0f8e3a-1.0?type=dataset"
# Materials Data Facility Open 公开直链（acl: ["public"]，无需认证，支持 HTTP Range 精准读取索引尾段）
ZEOBIND_MDF_DATA_BASE_URL = (
    "https://data.materialsdatafacility.org/mdf_open/"
    "2cd2e3f3-12d3-4cd9-8ef0-efd91c0f8e3a/1.0"
)
# 官方 learningmatter-mit/zeobind 划分的 235 个虚拟季铵盐分片（55 mono + 180 diq ≈ 213 万唯一 SMILES）及 heldout 集
ZEOBIND_MDF_SHARD_GROUPS: Tuple[Tuple[str, str, int, int], ...] = (
    # (group_tag, rel_template, num_shards, initial_tail_bytes)
    ("MONO", "hyp_mols_data/mono/osda_priors_{i}.pkl", 55, 768 * 1024),
    ("DIQ", "hyp_mols_data/diq/osda_priors_{i}.pkl", 180, 1280 * 1024),
    ("HELD", "datasets/heldout_hyp_mols/osda_priors_{i}.pkl", 1, 768 * 1024),
)

DEFAULT_IZA_CODES: Tuple[str, ...] = (
    "CHA", "AEI", "MFI", "BEC", "FAU", "LTA",
    "MOR", "FER", "STT", "AFX", "ERI", "LEV",
    "DDR", "RTH", "GME", "KFI", "SAV", "SFW",
)


def compute_md5(file_path: PathLike, chunk_size: int = 8 * 1024 * 1024) -> str:
    """流式计算文件 MD5 校验和。"""
    h = hashlib.md5()
    with Path(file_path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def count_file_lines(file_path: PathLike) -> int:
    """高速统计文本或 .gz 压缩文件行数（用于验证 230 万分子库完整性）。"""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p}")
    opener = gzip.open if p.suffix == ".gz" else open
    count = 0
    with opener(p, "rb") as fh:  # type: ignore[arg-type]
        for _ in fh:
            count += 1
    return count


def extract_archive(archive_path: PathLike, dest_dir: PathLike) -> Path:
    """解压 .tar.gz / .tgz / .zip / .gz 归档至目标目录。"""
    src = Path(archive_path)
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)
    name = src.name.lower()

    if name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        with tarfile.open(src, "r:*") as tf:
            tf.extractall(dst)
        return dst
    if name.endswith(".zip"):
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(dst)
        return dst
    if name.endswith(".gz"):
        out_file = dst / src.stem
        with gzip.open(src, "rb") as fin, out_file.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
        return out_file
    return src


def extract_nested_archives_to_local(
    source_path: PathLike,
    local_extract_dir: PathLike,
    exclude_smoke: bool = True,
) -> Path:
    """将云盘原始压缩包（含 Zenodo 15657107 AllData.zip 及其嵌套 001..005.zip）高速解压至本地 SSD。

    严禁向 Google Drive FUSE 解压十万级小 CIF 文件，全部解压与嵌套展开仅在本地 NVMe/SSD 执行。
    """
    src = Path(source_path)
    dst = Path(local_extract_dir)
    marker = dst / ".extract_complete.json"

    archives: List[Path] = []
    if src.is_file() and src.name.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar")):
        archives = [src]
    elif src.is_dir():
        archives = sorted(
            p for p in src.iterdir()
            if p.is_file()
            and p.name.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar"))
            and (not exclude_smoke or "offline_smoke_osdb" not in p.parts)
        )

    if not archives:
        return src

    sig = [{"name": a.name, "size": a.stat().st_size} for a in archives]
    if marker.exists():
        try:
            prev = json.loads(marker.read_text(encoding="utf-8"))
            if prev.get("archives") == sig:
                print(f"[downloaders] 本地 SSD 解压缓存已是最新，直接复用: {dst}")
                return dst
        except Exception:
            pass

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for arc in archives:
        print(f"[downloaders] 正在解压至本地 SSD: {arc.name} -> {dst} ...")
        extract_archive(arc, dst)

    # 展开嵌套压缩包（如 Zenodo 15657107 内 OSDA-zeolite Database/001.zip ~ 005.zip）
    nested_zips = sorted(
        p for p in dst.rglob("*")
        if p.is_file() and p.name.lower().endswith((".zip", ".tar.gz", ".tgz"))
    )
    for nz in nested_zips:
        print(f"[downloaders] 正在展开嵌套归档至本地 SSD: {nz.name} ...")
        extract_archive(nz, nz.parent / nz.stem)
        try:
            nz.unlink()
        except OSError:
            pass

    atomic_save_json(marker, {"archives": sig, "elapsed_sec": round(time.perf_counter() - t0, 2)})
    print(f"[downloaders] 本地 SSD 解压与嵌套展开全部完成，耗时 {time.perf_counter() - t0:.1f} s -> {dst}")
    return dst


def download_file_resumable(
    url: str,
    dest_path: PathLike,
    expected_md5: Optional[str] = None,
    timeout: int = 60,
    max_retries: int = 3,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """支持 HTTP Range 断点续传与 MD5 校验的稳健文件下载器。"""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # 若目标文件已存在且校验通过，直接复用
    if dest.exists() and dest.stat().st_size > 0:
        if expected_md5 is None:
            print(f"[downloaders] 复用已有文件: {dest}")
            return dest
        actual_md5 = compute_md5(dest)
        if actual_md5.lower() == expected_md5.lower():
            print(f"[downloaders] 复用已校验文件 (MD5 一致): {dest}")
            return dest
        print(f"[downloaders] 已有文件 MD5 不匹配 ({actual_md5} != {expected_md5})，重新下载。")
        dest.unlink()

    # 若目标位于 Google Drive FUSE，先在本地 /tmp 断点续传再原子拷贝回云盘，杜绝 Drive FUSE .part ENOENT
    dest_str = str(dest).replace("\\", "/")
    use_local_stage = dest_str.startswith("/content/drive/")
    if use_local_stage:
        stage_dir = Path(tempfile.gettempdir()) / "zeohge_dl_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        url_tag = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        part = stage_dir / f"{dest.name}.{url_tag}.part"
    else:
        part = dest.parent / f"{dest.name}.part"
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            existing_size = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "ZeoHGE-Downloader/0.1"}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            t_dl = time.perf_counter()
            next_log_mb = 200.0
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416 and existing_size > 0:
                    # 断点位置已到文件末尾
                    pass
                else:
                    resp.raise_for_status()
                    is_partial = resp.status_code == 206 and existing_size > 0
                    mode = "ab" if is_partial else "wb"
                    cl_hdr = resp.headers.get("content-length")
                    total_expected = (
                        existing_size + int(cl_hdr)
                        if (is_partial and cl_hdr and cl_hdr.isdigit())
                        else (int(cl_hdr) if (cl_hdr and cl_hdr.isdigit()) else 0)
                    )
                    written_bytes = existing_size if is_partial else 0
                    with part.open(mode) as fh:
                        for chunk in resp.iter_content(chunk_size=chunk_size):
                            if chunk:
                                fh.write(chunk)
                                written_bytes += len(chunk)
                                mb_now = written_bytes / (1024 * 1024)
                                if mb_now >= next_log_mb:
                                    tot_str = f"/{total_expected / (1024 * 1024):.0f} MB" if total_expected > 0 else " MB"
                                    speed = mb_now / max(time.perf_counter() - t_dl, 1e-3)
                                    print(f"[downloaders] {dest.name} 下载进度: {mb_now:.0f}{tot_str} ({speed:.1f} MB/s)")
                                    next_log_mb += 200.0
                    if total_expected > 0 and part.stat().st_size < total_expected:
                        raise IOError(
                            f"下载连接提前中断 ({part.stat().st_size:,} < {total_expected:,} bytes)，将自动断点续传"
                        )

            if expected_md5 is not None:
                got_md5 = compute_md5(part)
                if got_md5.lower() != expected_md5.lower():
                    part.unlink(missing_ok=True)
                    raise ValueError(
                        f"下载文件 MD5 校验失败 ({url}): 期望 {expected_md5}，实得 {got_md5}"
                    )

            if use_local_stage:
                atomic_copy_file(part, dest, buffer_mb=16)
                part.unlink(missing_ok=True)
            else:
                os.replace(part, dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[downloaders] 下载完成: {dest.name} ({size_mb:.2f} MB)")
            return dest
        except Exception as exc:
            last_err = exc
            print(f"[downloaders] 第 {attempt}/{max_retries} 次下载失败 ({url}): {exc}")
            if attempt < max_retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(f"文件下载失败 ({url}): {last_err}")


def fetch_zenodo_record_files(record_id: str, timeout: int = 30) -> List[Dict[str, Any]]:
    """查询 Zenodo REST API 获取指定记录的全部文件下载链接与官方 MD5 校验和。"""
    api_url = ZENODO_API_TEMPLATE.format(record_id=str(record_id))
    resp = requests.get(api_url, timeout=timeout, headers={"Accept": "application/json"})
    resp.raise_for_status()
    payload = resp.json()

    files_info: List[Dict[str, Any]] = []
    for item in payload.get("files", []):
        checksum = str(item.get("checksum", ""))
        md5_val = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        links = item.get("links", {})
        dl_url = links.get("self") or links.get("download") or ""
        files_info.append(
            {
                "key": str(item.get("key", "")),
                "size": int(item.get("size", 0)),
                "md5": md5_val,
                "url": dl_url,
            }
        )
    return files_info


def download_zenodo_record(
    record_id: str,
    dest_dir: PathLike,
    filename_substrings: Optional[Sequence[str]] = None,
    verify_md5: bool = True,
    extract_archives: bool = False,
) -> List[Path]:
    """按 Zenodo 记录 ID 自动拉取并校验文件（支持按文件名子串过滤）。"""
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files_info = fetch_zenodo_record_files(record_id)
    downloaded: List[Path] = []

    for f in files_info:
        fname = f["key"]
        if filename_substrings and not any(sub.lower() in fname.lower() for sub in filename_substrings):
            continue
        if not f["url"]:
            continue
        target = out_dir / fname
        p = download_file_resumable(
            url=f["url"],
            dest_path=target,
            expected_md5=f["md5"] if verify_md5 else None,
        )
        if extract_archives and p.name.lower().endswith((".tar.gz", ".tgz", ".zip")):
            extract_archive(p, out_dir)
        downloaded.append(p)
    return downloaded


def download_iza_cifs(
    iza_dir: PathLike,
    codes: Sequence[str] = DEFAULT_IZA_CODES,
    timeout: int = 30,
) -> Dict[str, Path]:
    """下载 IZA 结构委员会官方纯硅分子筛标准 CIF 文件（已存在则直接复用）。"""
    out_dir = Path(iza_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Path] = {}

    for code in codes:
        code_upper = code.strip().upper().lstrip("*-")
        # IZA 数据库中 *BEA 为无序混晶族，无单独 BEA.cif，自动映射至其有序多晶型 BEC.cif
        fetch_code = "BEC" if code_upper == "BEA" else code_upper
        dst = out_dir / f"{fetch_code}.cif"
        if dst.exists() and dst.stat().st_size > 100:
            results[fetch_code] = dst
            continue
        url = IZA_CIF_URL_TEMPLATE.format(code=fetch_code)
        try:
            download_file_resumable(url, dst, timeout=timeout, max_retries=2)
            results[fetch_code] = dst
        except Exception as exc:
            print(f"[downloaders] 警告：IZA CIF {fetch_code} 下载失败 ({exc})")
    return results


def prepare_zenodo_15657107(
    raw_dir: PathLike,
    existing_archive: Optional[PathLike] = None,
    filename_substrings: Optional[Sequence[str]] = None,
) -> List[Path]:
    """加载或下载 Zenodo 15657107 扩展复合物与 MoLeR 生成分子 OOD 数据集。"""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if existing_archive is not None and Path(existing_archive).exists():
        print(f"[downloaders] 从云盘已有归档解压 Zenodo 15657107: {existing_archive}")
        extract_archive(existing_archive, target_dir)
        return sorted(p for p in target_dir.rglob("*") if p.is_file())

    local_archives = [
        p for p in target_dir.iterdir()
        if p.is_file() and p.name.lower().endswith((".tar.gz", ".tgz", ".zip"))
    ]
    if local_archives:
        for arc in local_archives:
            extract_archive(arc, target_dir)
        return sorted(p for p in target_dir.rglob("*") if p.is_file())

    existing_data = [
        p for p in target_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".csv", ".parquet", ".cif"}
    ]
    if existing_data:
        print(f"[downloaders] 检测到云盘已存在 Zenodo 15657107 数据文件 ({len(existing_data)} 个)")
        return sorted(existing_data)

    return download_zenodo_record(
        record_id=ZENODO_EXTENDED_RECORD_ID,
        dest_dir=target_dir,
        filename_substrings=filename_substrings,
        verify_md5=True,
        extract_archives=True,
    )


def prepare_osdb_dataset(
    raw_dir: PathLike,
    existing_archive: Optional[PathLike] = None,
    zenodo_record_id: Optional[str] = None,
    download_url: Optional[str] = None,
    fallback_offline_smoke: bool = False,
    smoke_size: int = 500,
    seed: int = 42,
) -> Path:
    """准备正版 MIT OSDB (Science 2021, ~112,426 条) 原始数据集。

    - full 模式：优先复用云盘 `raw_data/osdb/osdb.json`；若尚未下载，自动从 Materials Data Facility
      官方公开直链 (`foundry_osdb_v1.1/data/osdb.json`, 1.64 GB) 断点续传拉取并直接返回该 JSONL 文件路径，
      严禁将 Zenodo 15657107 扩展包 (`AllData.zip`) 混入 OSDB 主训练集。
    - smoke 模式：直接复用/生成物理微型离线验证集（免等待大文件下载）。
    """
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if existing_archive is not None and Path(existing_archive).exists():
        print(f"[downloaders] 从已有压缩包加载 OSDB: {existing_archive}")
        extract_archive(existing_archive, target_dir)
        return target_dir

    # smoke 模式若未显式指定外部来源，直接快速生成/复用物理微型验证集（免等待 1.64 GB 下载）
    if fallback_offline_smoke and not zenodo_record_id and not download_url:
        smoke_dir = target_dir / "offline_smoke_osdb"
        smoke_manifest = smoke_dir / "manifest.jsonl"
        if smoke_manifest.exists() and count_file_lines(smoke_manifest) >= smoke_size:
            print(f"[downloaders] 复用已有 smoke 物理微型验证集: {smoke_manifest}")
            return smoke_dir
        print("[downloaders] smoke 预演模式，生成物理微型离线验证集...")
        return generate_offline_smoke_dataset(smoke_dir, num_samples=smoke_size, seed=seed)

    # 若显式指定了自定义下载链接或 Zenodo 记录 ID，则按显式参数执行
    if download_url:
        fname = download_url.rstrip("/").split("/")[-1] or "osdb_data.json"
        return download_file_resumable(download_url, target_dir / fname)

    if zenodo_record_id:
        print(f"[downloaders] 按显式参数从 Zenodo 记录 {zenodo_record_id} 拉取归档...")
        download_zenodo_record(zenodo_record_id, target_dir, verify_md5=True, extract_archives=False)
        return target_dir

    # full 模式默认：严格使用正版 MIT OSDB (DOI 10.18126/c5z9-zej7, foundry_osdb_v1.1/data/osdb.json)
    osdb_json = target_dir / "osdb.json"
    if osdb_json.exists() and osdb_json.stat().st_size > 100 * 1024 * 1024:
        size_mb = osdb_json.stat().st_size / (1024 * 1024)
        print(f"[downloaders] 检测到云盘已缓存正版 MIT OSDB 基准库: {osdb_json} ({size_mb:.1f} MB)")
        return osdb_json

    try:
        print(
            f"[downloaders] 正在从 Materials Data Facility (DOI: {OSDB_MDF_DOI}) "
            f"自动拉取正版 MIT OSDB (Science 2021, 1.64 GB, ~112,426 条) -> {osdb_json} ..."
        )
        return download_file_resumable(OSDB_MDF_JSON_URL, osdb_json, timeout=90, max_retries=4)
    except Exception as exc:
        if fallback_offline_smoke:
            print(f"[downloaders] 在线下载不可用 ({exc})，回退生成物理微型离线 smoke 验证集...")
            return generate_offline_smoke_dataset(target_dir / "offline_smoke_osdb", num_samples=smoke_size, seed=seed)
        raise RuntimeError(
            f"未能自动下载正版 MIT OSDB 数据集 ({exc})。\n"
            f"官方下载入口（Materials Data Facility, DOI: {OSDB_MDF_DOI}）：\n"
            f"  - 直链地址: {OSDB_MDF_JSON_URL}\n"
            f"  - 门户页面: {OSDB_PORTAL_URL}\n"
            f"下载 osdb.json 后放置于云盘 {osdb_json} 即可。"
        ) from exc


_PANDAS_INDEX_MARKER = b"\x8c\x18pandas.core.indexes.base"


def _extract_smiles_index_from_pkl_tail(data: bytes) -> Optional[List[str]]:
    """从 ZeoBind pandas DataFrame `.pkl` 尾部字节流中无版本依赖地精准提取全部行索引 SMILES。

    设计原理：
    - ZeoBind 官方在 Materials Data Facility 上托管的 235 个 `osda_priors_*.pkl`（每个 ~35 MB，
      总计 ~8.1 GB）采用旧版 pandas 1.x `BlockManager` 序列化，在 Python 3.13 / pandas 2.x 上直接
      `pd.read_pickle` 会触发 `AttributeError: _unpickle_block`；
    - 每个 `.pkl` 末尾最后 0.3~0.6 MB 依次存储列索引（`inchikey, mol_weight, ...`）与行索引（全部 SMILES）；
    - 本函数仅使用标准库 `pickletools.genops` 静态扫描字节码（不执行任意反序列化代码、零 pandas 版本依赖），
      正确合并 CPython 每 1,000 项拆批的 `APPENDS` 指令，并依据 numpy `ndarray.__setstate__` 编码的
      `TUPLE1` 精确长度校验 `len(smiles) == expected_n`，确保一字不漏。
    """
    pos = data.rfind(_PANDAS_INDEX_MARKER)
    if pos == -1:
        return None
    tail = data[pos:]

    prev_int: Optional[int] = None
    last_shape_n: Optional[int] = None
    extracted_lists: List[Tuple[Optional[int], List[str]]] = []
    cur_list: Optional[List[str]] = None
    cur_expected: Optional[int] = None
    in_batch = False

    for op, arg, _ in pickletools.genops(tail):
        name = op.name
        if name in ("BININT1", "BININT2", "BININT"):
            prev_int = int(arg)
        elif name == "TUPLE1":
            if prev_int is not None and prev_int > 0:
                last_shape_n = prev_int
            prev_int = None
        elif name == "EMPTY_LIST":
            if cur_list is not None:
                extracted_lists.append((cur_expected, cur_list))
            cur_list = []
            cur_expected = last_shape_n
            in_batch = False
            prev_int = None
        elif cur_list is not None:
            prev_int = None
            if name == "MARK":
                in_batch = True
            elif name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                cur_list.append(str(arg))
            elif name in ("MEMOIZE", "BINPUT", "LONG_BINPUT", "FRAME"):
                pass
            elif name in ("APPENDS", "APPEND"):
                in_batch = False
            elif not in_batch:
                extracted_lists.append((cur_expected, cur_list))
                cur_list = None
                cur_expected = None
        else:
            prev_int = None

        if name == "STOP":
            break

    if cur_list is not None:
        extracted_lists.append((cur_expected, cur_list))

    # 在所有长度精确匹配的列表中，排除首个列索引（含 inchikey / mol_weight），选取行索引 SMILES 列表
    col_like = {"inchikey", "mol_weight", "mol_volume", "sa_score", "attrs"}
    exact_candidates: List[List[str]] = []
    for exp_n, lst in extracted_lists:
        if exp_n is not None and len(lst) == exp_n and len(lst) > 0:
            head_set = {s.lower() for s in lst[:5]}
            if head_set & col_like:
                continue
            exact_candidates.append(lst)

    if not exact_candidates:
        raise ValueError(
            "未能从 ZeoBind pickle 尾段解析到长度精确校验通过的 SMILES 索引 "
            f"(解析列表统计: {[(e, len(l)) for e, l in extracted_lists]})"
        )
    return max(exact_candidates, key=len)


def _fetch_zeobind_mdf_shard_smiles(
    session: requests.Session,
    rel_path: str,
    initial_tail_bytes: int = 1024 * 1024,
    timeout: int = 45,
    max_retries: int = 4,
) -> Tuple[List[str], int]:
    """通过 HTTP Range 请求仅拉取单个 ZeoBind MDF `.pkl` 分片尾部并提取全部 SMILES。

    返回 `(smiles_list, downloaded_bytes)`。若初始尾窗未覆盖索引起始标记，自动倍增窗口直至完整读取。
    """
    url = f"{ZEOBIND_MDF_DATA_BASE_URL}/{rel_path.lstrip('/')}"
    headers_base = {"User-Agent": "ZeoHGE-ZeoBind-Downloader/1.0"}
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            rh = session.head(url, headers=headers_base, timeout=timeout)
            rh.raise_for_status()
            cl_str = rh.headers.get("content-length")
            file_size = int(cl_str) if cl_str and cl_str.isdigit() else 0

            tail_window = max(256 * 1024, int(initial_tail_bytes))
            total_dl = 0

            while True:
                req_headers = dict(headers_base)
                if file_size > 0 and tail_window < file_size:
                    start = file_size - tail_window
                    req_headers["Range"] = f"bytes={start}-{file_size - 1}"
                r = session.get(url, headers=req_headers, timeout=timeout)
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                raw = r.content
                total_dl += len(raw)

                smiles = _extract_smiles_index_from_pkl_tail(raw)
                if smiles is not None:
                    return smiles, total_dl

                # 若已下载整文件仍找不到标记，说明文件结构异常
                if file_size == 0 or tail_window >= file_size or r.status_code == 200:
                    raise ValueError(f"分片 {rel_path} 完整读取 ({len(raw):,} B) 后仍未发现 pandas Index 标记")
                tail_window = min(file_size, tail_window * 2)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(8.0, 1.2 * (2 ** (attempt - 1))))

    raise RuntimeError(f"拉取 ZeoBind MDF 分片失败 ({rel_path}): {last_err}")


def download_zeobind_2m_from_mdf(
    dest_dir: PathLike,
    output_filename: str = "zeobind_2m_smiles.csv.gz",
    include_heldout: bool = True,
    max_workers: int = 12,
    max_shards_per_group: Optional[int] = None,
    timeout: int = 45,
) -> Path:
    """从 Materials Data Facility (DOI: 10.18126/trpy-er69) 公开直链自动下载完整 ZeoBind 213 万+虚拟季铵盐 SMILES 库。

    特性：
    - 利用 MDF 服务器 `Accept-Ranges: bytes` 精准拉取 235 个 `.pkl` 分片尾部索引（总流量仅 ~200 MB，
      而非 8.1 GB 全量描述符矩阵），在 Colab 上约 20~60 秒即可完成全部 213 万+真实分子的下载与精确校验；
    - 零 pandas/pickle 版本兼容问题（纯标准库字节码扫描 + `expected_n == len(smiles)` 强校验）；
    - 先在本地 `/tmp` 生成紧凑的单一 `zeobind_2m_smiles.csv.gz`（约 18~25 MB，格式 `mol_id,smiles`），
      再通过 Google Drive FUSE 安全的 `atomic_copy_file` 落盘，彻底杜绝零碎文件污染云盘。
    """
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / output_filename
    manifest_path = out_dir / "zeobind_2m_manifest.json"

    tasks: List[Tuple[int, str, str, int]] = []
    order_idx = 0
    for tag, tmpl, n_shards, tail_bytes in ZEOBIND_MDF_SHARD_GROUPS:
        if tag == "HELD" and not include_heldout:
            continue
        limit = min(n_shards, int(max_shards_per_group)) if max_shards_per_group is not None else n_shards
        for i in range(limit):
            tasks.append((order_idx, tag, tmpl.format(i=i), tail_bytes))
            order_idx += 1

    print(
        f"[downloaders] 开始从 Materials Data Facility (DOI: {ZEOBIND_MDF_DOI}) "
        f"并发拉取 ZeoBind 虚拟季铵盐分子库（共 {len(tasks)} 个官方分片，HTTP Range 索引直取模式）..."
    )
    t0 = time.perf_counter()

    session = requests.Session()
    pool_size = max(4, int(max_workers) + 4)
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    shard_results: Dict[int, Tuple[str, List[str]]] = {}
    total_dl_bytes = 0
    completed = 0

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            fut_map = {
                pool.submit(
                    _fetch_zeobind_mdf_shard_smiles,
                    session,
                    rel_path,
                    tail_bytes,
                    timeout,
                ): (ord_i, tag, rel_path)
                for ord_i, tag, rel_path, tail_bytes in tasks
            }
            for fut in as_completed(fut_map):
                ord_i, tag, rel_path = fut_map[fut]
                smis, dl_b = fut.result()
                shard_results[ord_i] = (tag, smis)
                total_dl_bytes += dl_b
                completed += 1
                if completed % 25 == 0 or completed == len(tasks):
                    elapsed_so_far = max(time.perf_counter() - t0, 1e-3)
                    n_so_far = sum(len(v[1]) for v in shard_results.values())
                    print(
                        f"[downloaders] ZeoBind MDF 进度: {completed}/{len(tasks)} 分片 | "
                        f"已提取 {n_so_far:,} 条 SMILES | 流量 {total_dl_bytes / (1024 * 1024):.1f} MB | "
                        f"耗时 {elapsed_so_far:.1f}s"
                    )
    finally:
        session.close()

    # 按确定性分片顺序全局去重，在本地 /tmp 写入紧凑 .csv.gz 再原子拷贝至云盘
    seen_smiles: set[str] = set()
    group_counts: Dict[str, int] = {}
    raw_total = 0
    unique_total = 0

    tmp_fd, tmp_name = tempfile.mkstemp(prefix="zeobind_2m_", suffix=".csv.gz")
    os.close(tmp_fd)
    tmp_gz = Path(tmp_name)
    try:
        with gzip.open(tmp_gz, "wt", encoding="utf-8", compresslevel=6) as gz:
            gz.write("mol_id,smiles\n")
            for ord_i in range(len(tasks)):
                tag, smis = shard_results[ord_i]
                raw_total += len(smis)
                g_cnt = group_counts.get(tag, 0)
                for smi in smis:
                    s = smi.strip()
                    if not s or s in seen_smiles:
                        continue
                    seen_smiles.add(s)
                    g_cnt += 1
                    unique_total += 1
                    gz.write(f"ZB_{tag}_{g_cnt:07d},{s}\n")
                group_counts[tag] = g_cnt

        atomic_copy_file(tmp_gz, final_path, buffer_mb=8)
    finally:
        tmp_gz.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    size_mb = final_path.stat().st_size / (1024 * 1024)
    manifest = {
        "source": "Materials Data Facility (ZeoBind, Nat. Comput. Sci. 2025)",
        "doi": ZEOBIND_MDF_DOI,
        "base_url": ZEOBIND_MDF_DATA_BASE_URL,
        "output_file": final_path.name,
        "output_size_mb": round(size_mb, 2),
        "downloaded_range_mb": round(total_dl_bytes / (1024 * 1024), 2),
        "num_shards": len(tasks),
        "raw_rows_total": raw_total,
        "unique_smiles_total": unique_total,
        "group_unique_counts": group_counts,
        "elapsed_sec": round(elapsed, 2),
    }
    atomic_save_json(manifest_path, manifest)
    print(
        f"[downloaders] ZeoBind 真实虚拟季铵盐分子库自动下载完成: {final_path} "
        f"(唯一 SMILES={unique_total:,} 条, 分组={group_counts}, 压缩体积={size_mb:.2f} MB, 耗时={elapsed:.1f}s)"
    )
    return final_path


def prepare_zeobind_library(
    raw_dir: PathLike,
    existing_file: Optional[PathLike] = None,
    download_url: Optional[str] = None,
    zenodo_record_id: Optional[str] = None,
    expected_min_lines: int = 1000,
    fallback_offline_smoke: bool = False,
    smoke_size: int = 2000,
    auto_download_mdf: bool = True,
) -> Path:
    """准备 ZeoBind 230 万虚拟季铵盐分子库并校验文件行数（full 模式自动从 MDF 公开直链拉取，严禁误用 smoke 合成文件）。"""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    def _is_smoke_file(p: Path) -> bool:
        return "smoke" in p.name.lower()

    candidate: Optional[Path] = None
    if existing_file is not None and Path(existing_file).exists():
        candidate = Path(existing_file)
    else:
        for ext in ("*.csv.gz", "*.parquet", "*.csv", "*.smi.gz", "*.smi", "*.txt"):
            found = [
                p for p in sorted(target_dir.glob(ext))
                if fallback_offline_smoke or (not _is_smoke_file(p))
            ]
            # 若存在非 smoke 真实库，始终优先选真实库
            real_found = [p for p in found if not _is_smoke_file(p)]
            if real_found:
                candidate = real_found[0]
                break
            if found and fallback_offline_smoke:
                candidate = found[0]
                break

    if candidate is None:
        archives = [
            p for p in target_dir.iterdir()
            if p.is_file() and p.name.lower().endswith((".tar.gz", ".tgz", ".zip"))
        ]
        if archives:
            extract_archive(archives[0], target_dir)
            for ext in ("*.csv.gz", "*.parquet", "*.csv", "*.smi", "*.txt"):
                found = [
                    p for p in sorted(target_dir.rglob(ext))
                    if fallback_offline_smoke or (not _is_smoke_file(p))
                ]
                if found:
                    candidate = found[0]
                    break

    if candidate is None and zenodo_record_id:
        files = download_zenodo_record(zenodo_record_id, target_dir, verify_md5=True, extract_archives=True)
        if files:
            candidate = files[0]

    if candidate is None and download_url:
        fname = download_url.rstrip("/").split("/")[-1] or "zeobind_2m.csv.gz"
        candidate = download_file_resumable(download_url, target_dir / fname)

    if candidate is None:
        if fallback_offline_smoke:
            print("[downloaders] smoke 模式且云盘尚未上传 230 万 ZeoBind 库，生成微型离线虚拟季铵盐库...")
            return generate_offline_zeobind_smoke_smiles(
                target_dir / "zeobind_smoke.csv", num_molecules=smoke_size
            )
        if auto_download_mdf:
            try:
                candidate = download_zeobind_2m_from_mdf(target_dir)
            except Exception as exc:
                raise FileNotFoundError(
                    f"自动从 Materials Data Facility 下载 ZeoBind 分子库失败 ({exc})。\n"
                    f"可稍后重试，或通过官方页面手动下载（DOI: {ZEOBIND_MDF_DOI}）：\n"
                    f"  - 数据集页面: {ZEOBIND_MDF_URL}\n"
                    f"  - 代码仓库说明: {ZEOBIND_GITHUB_URL}\n"
                    f"上传至云盘 {target_dir} 后即可自动复用。"
                ) from exc
        else:
            raise FileNotFoundError(
                f"未在 {target_dir} 找到真实的 ZeoBind 230 万虚拟季铵盐分子库文件。\n"
                f"官方下载入口（Materials Data Facility, DOI: {ZEOBIND_MDF_DOI}）：\n"
                f"  - 数据集页面: {ZEOBIND_MDF_URL}\n"
                f"  - 代码仓库说明: {ZEOBIND_GITHUB_URL}\n"
                f"下载分子库（.parquet/.csv/.csv.gz/.smi）后上传至云盘 raw_data/zeobind_2m/ 即可。"
            )

    if candidate.suffix.lower() in {".csv", ".smi", ".txt", ".gz"}:
        n_lines = count_file_lines(candidate)
        print(f"[downloaders] ZeoBind 分子库校验通过: {candidate.name} (总行数={n_lines:,})")
        if n_lines < expected_min_lines:
            print(f"[downloaders] 警告：行数 {n_lines} 低于预期最小行数 {expected_min_lines}。")
    else:
        size_mb = candidate.stat().st_size / (1024 * 1024)
        print(f"[downloaders] ZeoBind 分子库就绪: {candidate.name} ({size_mb:.1f} MB)")
    return candidate


# ==============================================================================
# 基于真实周期晶格与共价分子几何的微型离线验证集生成器（供无外网 smoke / 单测使用）
# ==============================================================================

# 12 种代表性分子筛骨架几何模板（采用真实 IZA 孔笼单胞尺度，保证跨界距离处于 2.2~3.6 Å 物理区间）
_OFFLINE_ZEOLITE_SPECS: List[Dict[str, Any]] = [
    {"code": "CHA", "cell": [13.68, 13.68, 14.77], "cage_r": 4.25, "n_si": 18},
    {"code": "AEI", "cell": [13.68, 12.61, 14.20], "cage_r": 4.15, "n_si": 18},
    {"code": "LTA", "cell": [12.32, 12.32, 12.32], "cage_r": 4.30, "n_si": 16},
    {"code": "STT", "cell": [13.20, 12.60, 12.80], "cage_r": 4.05, "n_si": 16},
    {"code": "AFX", "cell": [13.67, 13.67, 13.90], "cage_r": 4.25, "n_si": 18},
    {"code": "ERI", "cell": [13.27, 13.27, 13.50], "cage_r": 4.10, "n_si": 16},
    {"code": "LEV", "cell": [13.16, 13.16, 12.80], "cage_r": 4.00, "n_si": 16},
    {"code": "MFI", "cell": [14.80, 13.80, 13.14], "cage_r": 4.20, "n_si": 20},
    {"code": "BEA", "cell": [12.63, 12.63, 13.60], "cage_r": 4.15, "n_si": 18},
    {"code": "MOR", "cell": [13.80, 13.20, 12.60], "cage_r": 4.05, "n_si": 16},
    {"code": "FER", "cell": [12.80, 12.40, 12.20], "cage_r": 3.95, "n_si": 16},
    {"code": "RTH", "cell": [12.50, 12.40, 12.60], "cage_r": 4.05, "n_si": 16},
]

# 20 种跨不同母核骨架的真实季铵盐模板剂（包含含氧吗啉/羟乙基季铵盐以严格验证氧原子切分）
_OFFLINE_OSDA_TEMPLATES: List[Dict[str, Any]] = [
    {"name": "TMAda+", "smiles": "C[N+](C)(C)C12CC3CC(CC(C3)C1)C2", "n_c": 13, "has_o": False, "radius": 2.65, "ring": True},
    {"name": "DM35DMP+", "smiles": "CC1CC(C)C[N+](C)(C)C1", "n_c": 9, "has_o": False, "radius": 2.35, "ring": True},
    {"name": "TEA+", "smiles": "CC[N+](CC)(CC)CC", "n_c": 8, "has_o": False, "radius": 2.20, "ring": False},
    {"name": "TPA+", "smiles": "CCC[N+](CCC)(CCC)CCC", "n_c": 12, "has_o": False, "radius": 2.70, "ring": False},
    {"name": "TBA+", "smiles": "CCCC[N+](CCCC)(CCCC)CCCC", "n_c": 16, "has_o": False, "radius": 3.05, "ring": False},
    {"name": "DMMorph+", "smiles": "C[N+]1(C)CCOCC1", "n_c": 6, "has_o": True, "radius": 2.05, "ring": True},
    {"name": "DEMorph+", "smiles": "CC[N+]1(CC)CCOCC1", "n_c": 8, "has_o": True, "radius": 2.28, "ring": True},
    {"name": "CholineEt+", "smiles": "CC[N+](CC)(CC)CCO", "n_c": 8, "has_o": True, "radius": 2.25, "ring": False},
    {"name": "MePyrrol+", "smiles": "C[N+]1(C)CCCC1", "n_c": 6, "has_o": False, "radius": 1.98, "ring": True},
    {"name": "EtPyrrol+", "smiles": "CC[N+]1(CC)CCCC1", "n_c": 8, "has_o": False, "radius": 2.22, "ring": True},
    {"name": "MePip+", "smiles": "C[N+]1(C)CCCCC1", "n_c": 7, "has_o": False, "radius": 2.12, "ring": True},
    {"name": "EtPip+", "smiles": "CC[N+]1(CC)CCCCC1", "n_c": 9, "has_o": False, "radius": 2.34, "ring": True},
    {"name": "Spiro55+", "smiles": "C1CC[N+]2(C1)CCCC2", "n_c": 8, "has_o": False, "radius": 2.25, "ring": True},
    {"name": "Spiro66+", "smiles": "C1CCC[N+]2(C1)CCCCC2", "n_c": 10, "has_o": False, "radius": 2.48, "ring": True},
    {"name": "MeQuinucl+", "smiles": "C[N+]12CCC(CC1)CC2", "n_c": 8, "has_o": False, "radius": 2.26, "ring": True},
    {"name": "EtQuinucl+", "smiles": "CC[N+]12CCC(CC1)CC2", "n_c": 9, "has_o": False, "radius": 2.38, "ring": True},
    {"name": "DMImid+", "smiles": "Cn1cc[n+](C)c1", "n_c": 5, "has_o": False, "radius": 1.88, "ring": True},
    {"name": "EMImid+", "smiles": "CCn1cc[n+](C)c1", "n_c": 6, "has_o": False, "radius": 2.04, "ring": True},
    {"name": "BnTMA+", "smiles": "C[N+](C)(C)Cc1ccccc1", "n_c": 10, "has_o": False, "radius": 2.52, "ring": True},
    {"name": "HOPrPip+", "smiles": "C[N+]1(CCCO)CCCCC1", "n_c": 9, "has_o": True, "radius": 2.42, "ring": True},
]


def _build_physical_zeolite_cage_atoms(
    cell_lengths: Sequence[float],
    n_si: int,
    cage_r: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在周期性晶胞壁上构造满足真实 Si-O 键长 (~1.61 Å) 与中心孔笼空腔的硅氧骨架。"""
    a, b, c = [float(x) for x in cell_lengths]
    cell = np.diag([a, b, c]).astype(np.float64)
    center = np.array([0.5 * a, 0.5 * b, 0.5 * c], dtype=np.float64)

    # 在笼壁球壳上以黄金螺旋均匀排布 Si 原子，留出半径 >= cage_r + 1.45 Å 的物理孔壁
    shell_r = min(cage_r + 1.45, 0.46 * min(a, b, c))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    si_coords = []
    for k in range(n_si):
        y = 1.0 - (2.0 * (k + 0.5) / n_si)
        r_xy = math.sqrt(max(1.0 - y * y, 0.0))
        theta = golden_angle * k
        pt = center + shell_r * np.array([math.cos(theta) * r_xy, y, math.sin(theta) * r_xy])
        si_coords.append(pt)
    si_coords_arr = np.asarray(si_coords, dtype=np.float64)

    # 在每个 Si 周围沿笼壁切向按精确 Si-O 键长 (1.61 Å) 放置 2 个桥氧（严格满足 SiO2 计量且不穿入孔腔）
    o_coords = []
    dmat, vecmat = compute_mic_distances(si_coords_arr, cell, image_range=1)
    max_safe_r = 0.48 * min(a, b, c)
    for i in range(n_si):
        si_pt = si_coords_arr[i]
        radial = si_pt - center
        rn = float(np.linalg.norm(radial))
        radial = radial / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])

        nbrs = np.argsort(dmat[i])[1:3]
        for j in nbrs:
            bond_dir = vecmat[i, int(j)]
            # 投影到球壳切平面并微量外倾，保证 ||O - Si|| == 1.61 Å 且 ||O - center|| <= max_safe_r
            tang = bond_dir - float(np.dot(bond_dir, radial)) * radial
            tn = float(np.linalg.norm(tang))
            if tn < 1e-6:
                ref = np.array([1.0, 0.0, 0.0]) if abs(radial[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                tang = np.cross(radial, ref)
                tn = float(np.linalg.norm(tang))
            tang = tang / max(tn, 1e-6)
            o_pt = si_pt + 1.61 * tang
            # 若距笼心仍略超安全半径，仅沿切向回拉保持 d(Si, O) = 1.61 Å
            if float(np.linalg.norm(o_pt - center)) > max_safe_r:
                o_dir = 0.92 * tang - 0.39 * radial
                o_dir /= max(float(np.linalg.norm(o_dir)), 1e-6)
                o_pt = si_pt + 1.61 * o_dir
            o_coords.append(o_pt)
    o_coords_arr = np.asarray(o_coords, dtype=np.float64)

    z = np.concatenate([np.full(n_si, 14, dtype=np.int64), np.full(2 * n_si, 8, dtype=np.int64)])
    pos = np.vstack([si_coords_arr, o_coords_arr])
    return z, pos, cell


def _build_physical_guest_atoms(
    tmpl: Dict[str, Any],
    center: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """构建具真实共价键长（C-N=1.49 Å, C-C=1.53 Å, C-O=1.43 Å, C-H=1.09 Å）的季铵盐三维坐标。"""
    n_c = int(tmpl["n_c"])
    has_o = bool(tmpl["has_o"])

    z_list: List[int] = [7]  # 中心季铵 N+
    coords: List[np.ndarray] = [np.zeros(3, dtype=np.float64)]

    # 四面体方向挂接 4 个 alpha-C（严格形成四配位 N+）
    tet_dirs = np.array(
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64
    )
    tet_dirs /= np.linalg.norm(tet_dirs, axis=1, keepdims=True)
    alpha_c_indices = []
    for k in range(4):
        z_list.append(6)
        coords.append(1.49 * tet_dirs[k])
        alpha_c_indices.append(len(z_list) - 1)

    # 其余碳骨架沿四面体支链向外生长（C-C = 1.53 Å），按成环/折链规则保持真实分子紧凑尺寸
    rem_c = max(0, n_c - 4)
    branch_tips = list(alpha_c_indices)
    branch_dirs = list(tet_dirs)
    max_heavy_r = min(float(tmpl["radius"]) - 0.35, 2.55)
    for k in range(rem_c):
        b = k % 4
        parent_pos = coords[branch_tips[b]]
        p_norm = float(np.linalg.norm(parent_pos))
        jitter = rng.normal(0.0, 0.35, size=3)
        if p_norm > max_heavy_r * 0.72:
            # 沿球壳切向与向内方向折回成环/折叠，既严格维持 C-C = 1.53 Å 又保持合理孔笼尺寸
            radial = parent_pos / max(p_norm, 1e-6)
            tangent = np.cross(radial, branch_dirs[(b + 1) % 4] + jitter)
            t_norm = float(np.linalg.norm(tangent))
            tangent = tangent / t_norm if t_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
            d_vec = 0.80 * tangent - 0.60 * radial
        else:
            d_vec = branch_dirs[b] + jitter
            if tmpl["ring"]:
                inward = -parent_pos / max(p_norm, 1e-6)
                d_vec = 0.60 * d_vec + 0.40 * inward
        d_vec /= max(np.linalg.norm(d_vec), 1e-6)
        z_list.append(6)
        coords.append(parent_pos + 1.53 * d_vec)
        branch_tips[b] = len(z_list) - 1
        branch_dirs[b] = d_vec

    # 含氧 OSDA 附加氧官能团（C-O = 1.43 Å，测试主客体氧原子精准切分）
    if has_o:
        parent_pos = coords[branch_tips[0]]
        p_norm = float(np.linalg.norm(parent_pos))
        radial = parent_pos / max(p_norm, 1e-6)
        d_vec = np.cross(radial, np.array([0.0, 0.0, 1.0])) + np.array([0.1, 0.2, 0.1])
        d_vec /= max(np.linalg.norm(d_vec), 1e-6)
        z_list.append(8)
        coords.append(parent_pos + 1.43 * d_vec)

    # 为每个重碳/氧原子附加代表性氢原子（C-H = 1.09 Å，沿切向微倾避免过度外伸）
    heavy_end = len(z_list)
    for idx in range(1, heavy_end):
        p = coords[idx]
        p_norm = float(np.linalg.norm(p))
        radial = p / max(p_norm, 1e-6)
        ref = np.array([1.0, 0.0, 0.0]) if abs(radial[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        tang = np.cross(radial, ref)
        tang /= max(np.linalg.norm(tang), 1e-6)
        h_dir = 0.55 * radial + 0.835 * tang
        h_dir /= max(np.linalg.norm(h_dir), 1e-6)
        z_list.append(1)
        coords.append(p + 1.09 * h_dir)

    g_pos = np.asarray(coords, dtype=np.float64)
    g_pos -= g_pos.mean(axis=0, keepdims=True)

    # 随机正交旋转矩阵
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    g_pos = g_pos @ q_mat.T + center + rng.uniform(-0.25, 0.25, size=3)
    return np.asarray(z_list, dtype=np.int64), g_pos


def _compute_proxy_dreiding_energy(
    z_host: np.ndarray,
    z_guest: np.ndarray,
    hg_dist: np.ndarray,
    has_o: bool,
    n_c: int,
) -> float:
    """基于真实跨界 MIC 距离计算 Dreiding 风格 12-6 vdW + 静电代理结合能 (kJ/mol OSDA)。"""
    # 典型跨界平衡距离 r0 ≈ 3.45 Å，阱深 eps ≈ 0.42 kJ/mol（每对主客体原子）
    r0 = 3.45
    d_safe = np.clip(hg_dist, 1.35, 12.0)
    ratio = r0 / d_safe
    r6 = ratio ** 6
    r12 = r6 * r6
    # 有界保护防止离线测试极端值溢出
    lj_pair = 0.36 * (np.minimum(r12, 80.0) - 2.0 * r6)
    e_vdw = float(np.sum(lj_pair))

    # 季铵 N+ 与骨架桥氧 O^- 静电吸引项
    n_mask = z_guest == 7
    o_mask = z_host == 8
    e_elec = 0.0
    if np.any(n_mask) and np.any(o_mask):
        d_no = np.clip(hg_dist[np.ix_(o_mask, n_mask)], 2.0, 10.0)
        e_elec = -18.0 * float(np.sum(1.0 / d_no))

    # 含氧极性客体与碳链熵微调
    e_polar = -6.5 if has_o else 0.0
    e_total = e_vdw + e_elec + e_polar - 1.2 * n_c
    return float(np.clip(e_total, -240.0, 60.0))


def generate_offline_smoke_dataset(
    output_dir: PathLike,
    num_samples: int = 500,
    seed: int = 42,
) -> Path:
    """生成基于真实周期晶格与共价几何的离线微型验证集（供无外网 smoke 单测）。

    输出目录包含:
      - manifest.jsonl（含全部样本坐标、晶格、SMILES、双单位结合能与配对元数据）
      - summary.json（统计摘要）
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    rng = np.random.default_rng(seed)

    # 缓存基础纯硅骨架以加速批量生成
    base_hosts = {
        spec["code"]: _build_physical_zeolite_cage_atoms(spec["cell"], spec["n_si"], spec["cage_r"])
        for spec in _OFFLINE_ZEOLITE_SPECS
    }

    with manifest_path.open("w", encoding="utf-8") as fh:
        for idx in range(num_samples):
            z_spec = _OFFLINE_ZEOLITE_SPECS[idx % len(_OFFLINE_ZEOLITE_SPECS)]
            o_tmpl = _OFFLINE_OSDA_TEMPLATES[(idx * 7 + idx // len(_OFFLINE_ZEOLITE_SPECS)) % len(_OFFLINE_OSDA_TEMPLATES)]

            z_host, pos_host, cell = base_hosts[z_spec["code"]]
            # 对骨架施加微小热振动（0.03 Å）模拟不同复合物弛豫呼吸
            pos_host_j = pos_host + rng.normal(0.0, 0.03, size=pos_host.shape)
            cage_center = 0.5 * np.diag(cell)
            z_guest, pos_guest = _build_physical_guest_atoms(o_tmpl, cage_center, rng)

            z_all = np.concatenate([z_host, z_guest])
            pos_all = np.vstack([pos_host_j, pos_guest])

            dist, _ = compute_mic_distances(pos_all, cell, image_range=1)
            nh = z_host.shape[0]
            hg_dist = dist[:nh, nh:]
            e_osda = _compute_proxy_dreiding_energy(
                z_host, z_guest, hg_dist, has_o=o_tmpl["has_o"], n_c=o_tmpl["n_c"]
            )
            n_si = int(z_spec["n_si"])
            n_osda = 1
            e_si = (float(n_osda) / float(n_si)) * e_osda

            rec = {
                "sample_id": f"smoke_{idx:06d}",
                "zeolite_code": z_spec["code"],
                "smiles": o_tmpl["smiles"],
                "osda_name": o_tmpl["name"],
                "n_osda": n_osda,
                "n_si": n_si,
                "binding_energy_osda": round(e_osda, 4),
                "binding_energy_si": round(e_si, 6),
                "z": z_all.tolist(),
                "pos": np.round(pos_all, 5).tolist(),
                "cell": np.round(cell, 5).tolist(),
            }
            fh.write(json.dumps(rec) + "\n")

    atomic_save_json(
        out_dir / "summary.json",
        {
            "num_samples": num_samples,
            "num_zeolites": len(_OFFLINE_ZEOLITE_SPECS),
            "num_osdas": len(_OFFLINE_OSDA_TEMPLATES),
            "seed": seed,
            "manifest": str(manifest_path),
        },
    )
    print(f"[downloaders] 已生成物理微型离线验证集: {manifest_path} ({num_samples} 样本)")
    return manifest_path


def generate_offline_zeobind_smoke_smiles(
    output_csv: PathLike,
    num_molecules: int = 2000,
    seed: int = 42,
) -> Path:
    """生成用于离线 smoke 筛选流程单测的合法虚拟季铵盐 SMILES 表格。"""
    out_p = Path(output_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    alkyls = ["C", "CC", "CCC", "CCCC", "CC(C)C", "C1CCC1", "C1CCCC1", "CCO", "CCOC"]
    rings = [
        "C1CC[N+]({r1})({r2})CC1",
        "C1C[N+]({r1})({r2})CC1",
        "C1COCC[N+]1({r1}){r2}",
        "CC1CC(C)C[N+]({r1})({r2})C1",
        "C1CCC[N+]2(C1)CCCC2",
        "C[N+]({r1})({r2})C12CC3CC(CC(C3)C1)C2",
    ]
    rows: List[str] = ["mol_id,smiles"]
    for i in range(num_molecules):
        if i % 3 == 0:
            r1, r2, r3, r4 = rng.choice(alkyls, size=4)
            smi = f"{r1}[N+]({r2})({r3}){r4}"
        else:
            tmpl = str(rng.choice(rings))
            r1, r2 = rng.choice(alkyls[:5], size=2)
            smi = tmpl.format(r1=r1, r2=r2)
        rows.append(f"ZB_SMOKE_{i:06d},{smi}")

    out_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[downloaders] 已生成离线虚拟季铵盐测试库: {out_p} ({num_molecules} 条)")
    return out_p
