"""一键将 Google Drive / Colab 上的 ZeoHGE 论文图表、三线表与核心指标同步到本地 outputs/ 目录。

支持三种极简用法（零第三方依赖，纯 Python 标准库）：
1. 传入 Google Drive 分享链接或文件 ID（自动下载并解压到 outputs/）：
       python scripts/download_outputs.py "https://drive.google.com/file/d/XXXX/view?usp=sharing"
2. 零参数一键导入（自动扫描 Windows 下载目录最新的 zeohge_paper_outputs*.zip 或 paper_outputs*.zip；
   若未找到则交互提示粘贴链接或拖入本地 zip）：
       python scripts/download_outputs.py
3. 直接传入本地已下载的 zip 文件路径：
       python scripts/download_outputs.py "C:/Users/xxx/Downloads/zeohge_paper_outputs.zip"
"""

from __future__ import annotations

import argparse
import html
import http.cookiejar
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"

_GDRIVE_ID_PATTERNS = (
    re.compile(r"/file/d/([a-zA-Z0-9_-]{15,})"),
    re.compile(r"/d/([a-zA-Z0-9_-]{15,})"),
    re.compile(r"[?&]id=([a-zA-Z0-9_-]{15,})"),
    re.compile(r"^([a-zA-Z0-9_-]{20,})$"),
)

_EXPECTED_TOP_DIRS = frozenset(
    {"figures_600dpi", "tables_latex", "metrics_summary", "screening_runs"}
)


def extract_gdrive_file_id(source: str) -> Optional[str]:
    """从 Google Drive 分享链接或纯 File ID 中提取文件 ID。"""
    s = source.strip().strip('"').strip("'")
    if "/folders/" in s:
        return None
    for pat in _GDRIVE_ID_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(1)
    return None


def _build_opener() -> urllib.request.OpenerDirector:
    """构造带 Cookie 管理与系统代理自动检测（兼容 Windows 系统代理 / HTTP_PROXY）的下载器。"""
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler(),
        urllib.request.HTTPCookieProcessor(cj),
    )
    opener.addheaders = [
        (
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        )
    ]
    return opener


def _fmt_size(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


def _stream_to_file(resp, dest: Path) -> Tuple[int, str, bytes]:
    """将 HTTP 响应流式写入本地文件，返回 (字节数, Content-Type, 前 512 字节)。"""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    total_str = resp.headers.get("Content-Length")
    total = int(total_str) if (total_str and total_str.isdigit()) else 0

    downloaded = 0
    head_buf = bytearray()
    chunk_size = 1024 * 256

    with dest.open("wb") as fh:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
            if len(head_buf) < 512:
                head_buf.extend(chunk[: 512 - len(head_buf)])
            downloaded += len(chunk)
            if total > 0:
                pct = min(100.0, 100.0 * downloaded / total)
                print(
                    f"\r[下载中] {_fmt_size(downloaded)} / {_fmt_size(total)} ({pct:5.1f}%)",
                    end="",
                    flush=True,
                )
            else:
                print(f"\r[下载中] {_fmt_size(downloaded)}", end="", flush=True)
    print()
    return downloaded, ctype, bytes(head_buf)


def _parse_gdrive_confirm_url(html_text: str, file_id: str) -> Optional[str]:
    """解析 Google Drive 大文件病毒扫描确认页中的真实下载表单地址与隐藏参数。"""
    form_m = re.search(r'<form[^>]+action="([^"]+)"', html_text, flags=re.IGNORECASE)
    if not form_m:
        return None
    action = html.unescape(form_m.group(1))
    params = {}
    for inp_m in re.finditer(r"<input\b([^>]+)>", html_text, flags=re.IGNORECASE):
        attrs = inp_m.group(1)
        name_m = re.search(r'name="([^"]+)"', attrs)
        val_m = re.search(r'value="([^"]*)"', attrs)
        if name_m and val_m:
            params[html.unescape(name_m.group(1))] = html.unescape(val_m.group(1))
    if "id" not in params:
        params["id"] = file_id
    if "export" not in params:
        params["export"] = "download"
    if "confirm" not in params:
        params["confirm"] = "t"
    sep = "&" if "?" in action else "?"
    return f"{action}{sep}{urllib.parse.urlencode(params)}"


def download_from_gdrive(file_id: str, dest_zip: Path) -> Path:
    """从 Google Drive 下载单个公开共享的 ZIP 文件（优先直链，必要时自动处理大文件确认页）。"""
    opener = _build_opener()
    direct_url = (
        f"https://drive.usercontent.google.com/download"
        f"?id={urllib.parse.quote(file_id)}&export=download&confirm=t"
    )
    print(f"[Google Drive] 开始下载文件 ID={file_id} ...")

    try:
        with opener.open(direct_url, timeout=120) as resp:
            nbytes, ctype, head = _stream_to_file(resp, dest_zip)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"连接 Google Drive 失败: {exc}\n"
            "提示：请确认本地网络/系统代理可访问 Google Drive，或直接在浏览器下载 zip 后运行：\n"
            "  python scripts/download_outputs.py"
        ) from exc

    if head.startswith(b"PK\x03\x04"):
        return dest_zip

    # 若返回的是 Google Drive 确认页 HTML，则解析隐藏表单参数二次请求
    if "text/html" in ctype or head.lstrip().startswith((b"<!", b"<html", b"<HTML")):
        html_text = dest_zip.read_text(encoding="utf-8", errors="ignore")
        confirm_url = _parse_gdrive_confirm_url(html_text, file_id)
        if confirm_url:
            print("[Google Drive] 检测到确认页，正在自动二次拉取直链 ...")
            with opener.open(confirm_url, timeout=120) as resp2:
                _, _, head2 = _stream_to_file(resp2, dest_zip)
            if head2.startswith(b"PK\x03\x04"):
                return dest_zip

        raise RuntimeError(
            f"下载得到的是网页而非 ZIP 压缩包（共 {nbytes} 字节）。\n"
            "常见原因：该云盘文件尚未开启「知道链接的任何人 -> 查看者」共享权限。\n"
            "请右键云盘中的 zeohge_paper_outputs.zip -> 共享 -> 改为「知道链接的任何人」后重试，\n"
            "或直接在网页点击下载到「下载」文件夹，然后无参数运行：python scripts/download_outputs.py"
        )

    if not zipfile.is_zipfile(dest_zip):
        raise RuntimeError(f"下载文件不是有效的 ZIP 压缩包: {dest_zip}")
    return dest_zip


def download_direct_url(url: str, dest_zip: Path) -> Path:
    """从普通 HTTP/HTTPS 直链下载 ZIP 文件。"""
    opener = _build_opener()
    print(f"[HTTP] 正在下载: {url}")
    with opener.open(url, timeout=120) as resp:
        _stream_to_file(resp, dest_zip)
    if not zipfile.is_zipfile(dest_zip):
        raise RuntimeError(f"下载内容不是有效的 ZIP 压缩包: {dest_zip}")
    return dest_zip


def find_latest_local_zip() -> Optional[Path]:
    """在常见本地目录（Downloads 与仓库根目录）自动查找最新打包的论文成果 ZIP。"""
    search_dirs = [
        Path.home() / "Downloads",
        REPO_ROOT,
        Path.cwd(),
    ]
    patterns = (
        "zeohge_paper_outputs*.zip",
        "paper_outputs*.zip",
        "Zeolite_OSDA_Project*.zip",
    )
    candidates: List[Path] = []
    seen = set()
    for d in search_dirs:
        if not d.exists():
            continue
        for pat in patterns:
            for fp in d.glob(pat):
                rp = fp.resolve()
                if rp.is_file() and rp not in seen:
                    seen.add(rp)
                    candidates.append(rp)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _normalize_member_relpath(raw_name: str, strip_prefix: Optional[str]) -> Optional[Path]:
    """清理 ZIP 成员路径、剥离冗余外层目录并防御路径穿越。"""
    norm = raw_name.replace("\\", "/").lstrip("/")
    if not norm or norm.endswith("/"):
        return None
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return None
    if strip_prefix and parts[0] == strip_prefix:
        parts = parts[1:]
    if parts and parts[0] == "paper_outputs" and len(parts) > 1 and parts[1] in _EXPECTED_TOP_DIRS:
        parts = parts[1:]
    if not parts:
        return None
    return Path(*parts)


def extract_zip_to_outputs(zip_path: Path, out_dir: Path) -> int:
    """安全解压 ZIP 到目标 outputs/ 目录，自动去除多余单层包裹目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root_resolved = out_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        file_infos = [info for info in zf.infolist() if not info.is_dir()]
        if not file_infos:
            raise RuntimeError(f"ZIP 压缩包为空: {zip_path}")

        # 若所有有效文件都在同一个非核心顶层目录（如 Google Drive 网页打包的 paper_outputs-2026xxxx/），自动剥离
        top_levels = set()
        for info in file_infos:
            parts = [p for p in info.filename.replace("\\", "/").lstrip("/").split("/") if p and p != "."]
            if len(parts) >= 2 and not any(p == ".." for p in parts):
                top_levels.add(parts[0])
        strip_prefix: Optional[str] = None
        if len(top_levels) == 1:
            only_top = next(iter(top_levels))
            if only_top not in _EXPECTED_TOP_DIRS:
                strip_prefix = only_top

        extracted_count = 0
        for info in file_infos:
            rel_path = _normalize_member_relpath(info.filename, strip_prefix)
            if rel_path is None:
                continue
            target = (out_dir / rel_path).resolve()
            if os.path.commonpath([str(out_root_resolved), str(target)]) != str(out_root_resolved):
                raise RuntimeError(f"检测到不安全的压缩包路径，已中止解压: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=1024 * 256)
            extracted_count += 1

    return extracted_count


def print_outputs_summary(out_dir: Path) -> None:
    """打印 outputs/ 目录的分类汇总清单。"""
    print("\n" + "=" * 68)
    print(f"同步完成！本地论文成果目录: {out_dir}")
    print("=" * 68)
    total_files = 0
    total_bytes = 0

    subdirs = sorted([p for p in out_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    root_files = sorted([p for p in out_dir.iterdir() if p.is_file()], key=lambda p: p.name)

    for sd in subdirs:
        files = [f for f in sd.rglob("*") if f.is_file()]
        sz = sum(f.stat().st_size for f in files)
        total_files += len(files)
        total_bytes += sz
        exts = sorted({f.suffix.lower() for f in files if f.suffix})
        print(f"  [DIR] {sd.name + '/':<20} {len(files):>3} 个文件 | {_fmt_size(sz):>9} | 类型: {', '.join(exts)}")

    if root_files:
        sz = sum(f.stat().st_size for f in root_files)
        total_files += len(root_files)
        total_bytes += sz
        print(f"  [ROOT] 根目录文件       {len(root_files):>3} 个文件 | {_fmt_size(sz):>9}")

    print("-" * 68)
    print(f"  总计: {total_files} 个文件，占用 {_fmt_size(total_bytes)}")
    print("=" * 68)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="一键下载/导入 ZeoHGE 云盘论文成果至本地 outputs/ 目录"
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="",
        help="Google Drive 分享链接 / 文件 ID / 本地 ZIP 路径（留空则自动查找下载目录）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"本地输出目录（默认: {DEFAULT_OUTPUT_DIR}）",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="若从网络下载，保留临时 ZIP 文件（默认解压后自动清理）",
    )
    args = parser.parse_args(argv)

    source = (args.source or "").strip().strip('"').strip("'")
    out_dir = args.out.resolve()

    if not source:
        auto_zip = find_latest_local_zip()
        if auto_zip is not None:
            print(f"[自动发现] 检测到本地压缩包: {auto_zip}")
            source = str(auto_zip)
        else:
            print("未在「下载」文件夹中找到 zeohge_paper_outputs.zip 或 paper_outputs*.zip。")
            print("请粘贴 Google Drive 分享链接（或把本地 .zip 拖入终端窗口）后按回车：")
            try:
                source = input("> ").strip().strip('"').strip("'")
            except EOFError:
                source = ""
            if not source:
                print("[取消] 未提供下载链接或压缩包路径。")
                return 1

    # 1. 本地已有 ZIP 文件
    local_candidate = Path(source).expanduser()
    if local_candidate.is_file():
        print(f"[解压] 正在将本地压缩包导入至 {out_dir} ...")
        n = extract_zip_to_outputs(local_candidate, out_dir)
        print(f"[完成] 成功导入 {n} 个文件。")
        print_outputs_summary(out_dir)
        return 0

    # 2. 检测是否误传了文件夹链接
    if "/folders/" in source:
        print(
            "[提示] 你传入的是 Google Drive 文件夹链接（单文件夹超过 50 个文件时 Google 会拦截批量直链）。\n"
            "请先在 Colab 运行打包代码生成单文件 zeohge_paper_outputs.zip，再共享该 .zip 的链接；\n"
            "或直接在网页版 Google Drive 右键 paper_outputs 文件夹点击「下载」，下载完成后直接运行：\n"
            "  python scripts/download_outputs.py"
        )
        return 2

    # 3. Google Drive 单文件链接 / File ID 或普通直链
    tmp_dir = Path(tempfile.mkdtemp(prefix="zeohge_dl_"))
    tmp_zip = tmp_dir / "zeohge_paper_outputs.zip"
    try:
        file_id = extract_gdrive_file_id(source)
        if file_id and ("drive.google.com" in source or "docs.google.com" in source or "://" not in source):
            download_from_gdrive(file_id, tmp_zip)
        elif source.startswith(("http://", "https://")):
            download_direct_url(source, tmp_zip)
        else:
            print(f"[错误] 既不是存在的本地文件，也不是可识别的链接: {source}")
            return 1

        print(f"[解压] 正在解压至 {out_dir} ...")
        n = extract_zip_to_outputs(tmp_zip, out_dir)
        print(f"[完成] 成功导入 {n} 个文件。")
        print_outputs_summary(out_dir)

        if args.keep_zip:
            kept = out_dir / "zeohge_paper_outputs.zip"
            shutil.copy2(tmp_zip, kept)
            print(f"[已保留] 压缩包副本: {kept}")
    except Exception as exc:
        print(f"\n[失败] {exc}")
        return 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
