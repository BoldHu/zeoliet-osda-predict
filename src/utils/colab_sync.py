"""Google Colab / Drive 持久化同步、本地 SSD 高速缓存与原子写盘工具。

核心职责：
1. 兼容浏览器 Colab 与 VS Code 远程 Colab 内核的 Google Drive 挂载与目录初始化。
2. GitHub 代码仓库克隆与 fast-forward 热更新同步。
3. 将云盘 LMDB 图数据库顺序拷贝至 Colab 本地高速 SSD (/content/local_ssd_cache)，
   规避 FUSE 随机小文件 I/O 瓶颈。
4. 通过临时文件 + fsync + os.replace 实现断点权重与 JSON 的原子写入，防止断连损坏云盘文件。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

DEFAULT_REPO_URL = "https://github.com/BoldHu/zeoliet-osda-predict.git"
DEFAULT_DRIVE_MOUNT = "/content/drive"
DEFAULT_DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/Zeolite_OSDA_Project"
DEFAULT_LOCAL_SSD_CACHE = "/content/local_ssd_cache"

PathLike = Union[str, Path]


def is_colab_runtime() -> bool:
    """判断当前是否运行在 Google Colab 内核中。"""
    if "google.colab" in sys.modules:
        return True
    return os.path.exists("/content") and (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
        or "COLAB_TPU_ADDR" in os.environ
    )


def get_repo_root() -> Path:
    """返回当前代码仓库根目录（基于本文件相对路径推导）。"""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: PathLike) -> Dict[str, Any]:
    """安全加载 YAML 配置文件。"""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if data is not None else {}


def _is_drive_mounted(mount_point: Path) -> bool:
    """检测 Google Drive 是否已挂载且可访问 MyDrive。"""
    mydrive = mount_point / "MyDrive"
    if mydrive.exists() and os.path.isdir(mydrive):
        return True
    try:
        return os.path.ismount(str(mount_point))
    except OSError:
        return False


def ensure_drive_layout(
    project_root: PathLike,
    paths_cfg: Optional[Dict[str, Any]] = None,
) -> Path:
    """在项目持久根目录下创建标准目录骨架，确保各实验阶段路径存在。"""
    root = Path(project_root)
    root.mkdir(parents=True, exist_ok=True)

    if paths_cfg is None:
        default_yaml = get_repo_root() / "configs" / "paths_colab.yaml"
        paths_cfg = load_yaml(default_yaml) if default_yaml.exists() else {}

    subdirs = paths_cfg.get("drive_subdirs", {})
    # 仅创建目录条目（跳过以具体文件后缀结尾的条目，创建其父目录）
    file_suffixes = {".tgz", ".gz", ".lmdb", ".json", ".parquet", ".csv", ".ckpt"}
    for key, rel in subdirs.items():
        if key in {"gulp_binary"}:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            continue
        rel_path = Path(rel)
        if any(str(rel_path).endswith(sfx) for sfx in file_suffixes):
            (root / rel_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            (root / rel_path).mkdir(parents=True, exist_ok=True)
    return root


def mount_google_drive(
    mount_point: PathLike = DEFAULT_DRIVE_MOUNT,
    project_root: PathLike = DEFAULT_DRIVE_PROJECT_ROOT,
    force_remount: bool = False,
    rclone_remote: Optional[str] = None,
    allow_local_fallback: bool = False,
    create_dirs: bool = True,
) -> Path:
    """挂载 Google Drive 并初始化项目持久化目录，兼容浏览器 Colab 与 VS Code 远程内核。

    优先级：
    1. 环境变量 ZEOHGE_PROJECT_ROOT（便于本地调试或自定义挂载目录）
    2. 已挂载的 /content/drive
    3. 标准 google.colab.drive.mount
    4. VS Code 远程内核交互式弹窗受限时，自动尝试 rclone 挂载（需配置 ZEOHGE_RCLONE_REMOTE 或传参）
    """
    env_override = os.environ.get("ZEOHGE_PROJECT_ROOT")
    if env_override:
        root = Path(env_override)
        return ensure_drive_layout(root) if create_dirs else root

    mp = Path(mount_point)
    root = Path(project_root)

    if not is_colab_runtime():
        if _is_drive_mounted(mp):
            return ensure_drive_layout(root) if create_dirs else root
        local_root = get_repo_root() / "local_project_data"
        if allow_local_fallback:
            print(f"[colab_sync] 非 Colab 环境，启用本地持久化目录: {local_root}")
            return ensure_drive_layout(local_root) if create_dirs else local_root
        return ensure_drive_layout(local_root) if create_dirs else local_root

    if not force_remount and _is_drive_mounted(mp):
        return ensure_drive_layout(root) if create_dirs else root

    mount_error: Optional[Exception] = None
    try:
        from google.colab import drive  # type: ignore

        drive.mount(str(mp), force_remount=force_remount)
        if _is_drive_mounted(mp):
            print(f"[colab_sync] Google Drive 挂载成功: {root}")
            return ensure_drive_layout(root) if create_dirs else root
    except Exception as exc:
        mount_error = exc
        print(f"[colab_sync] 原生 drive.mount 未完成（VS Code 远程内核常见现象）: {exc}")

    # 备用通道：rclone FUSE 挂载（用于不支持交互式弹窗的 VS Code 远程内核）
    remote_name = rclone_remote or os.environ.get("ZEOHGE_RCLONE_REMOTE")
    if remote_name and shutil.which("rclone"):
        mydrive_dir = mp / "MyDrive"
        mydrive_dir.mkdir(parents=True, exist_ok=True)
        print(f"[colab_sync] 尝试使用 rclone 备用通道挂载远端 '{remote_name}:' -> {mydrive_dir}")
        subprocess.run(
            [
                "rclone",
                "mount",
                f"{remote_name}:",
                str(mydrive_dir),
                "--daemon",
                "--vfs-cache-mode",
                "writes",
                "--allow-non-empty",
            ],
            check=True,
        )
        for _ in range(20):
            if _is_drive_mounted(mp):
                print(f"[colab_sync] rclone 挂载成功: {root}")
                return ensure_drive_layout(root) if create_dirs else root
            time.sleep(0.5)

    if allow_local_fallback:
        fallback = Path("/content/zeohge_drive_fallback")
        print(
            f"[colab_sync] 警告：Drive 暂未挂载，回退至临时目录 {fallback}（会话回收将丢失数据）。"
        )
        return ensure_drive_layout(fallback) if create_dirs else fallback

    raise RuntimeError(
        "Google Drive 挂载失败。若您正在使用 VS Code 连接远程 Colab 内核，可任选其一解决：\n"
        "  1) 在浏览器 Colab 中执行首次挂载授权；\n"
        "  2) 配置 rclone 并设置环境变量 ZEOHGE_RCLONE_REMOTE=<remote_name>；\n"
        "  3) 临时指定 ZEOHGE_PROJECT_ROOT=/content/zeohge_work 进行本地无云盘调试。\n"
        f"原始异常: {mount_error}"
    )


def resolve_project_paths(
    paths_yaml: Optional[PathLike] = None,
    project_root_override: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """加载 configs/paths_colab.yaml 并将所有相对路径解析为绝对 Path 对象。"""
    cfg_file = (
        Path(paths_yaml)
        if paths_yaml is not None
        else get_repo_root() / "configs" / "paths_colab.yaml"
    )
    cfg = load_yaml(cfg_file)

    if project_root_override is not None:
        project_root = Path(project_root_override)
    elif os.environ.get("ZEOHGE_PROJECT_ROOT"):
        project_root = Path(os.environ["ZEOHGE_PROJECT_ROOT"])
    else:
        project_root = Path(cfg.get("drive", {}).get("project_root", DEFAULT_DRIVE_PROJECT_ROOT))

    resolved_drive: Dict[str, Path] = {"project_root": project_root}
    for key, rel in cfg.get("drive_subdirs", {}).items():
        resolved_drive[key] = project_root / rel

    resolved_local: Dict[str, Path] = {}
    for key, abs_p in cfg.get("local_runtime", {}).items():
        resolved_local[key] = Path(abs_p)

    return {
        "project": cfg.get("project", {}),
        "github": cfg.get("github", {}),
        "drive": resolved_drive,
        "local": resolved_local,
    }


def sync_github_repo(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: PathLike = "/content/zeolite-osda-hge",
    branch: str = "main",
) -> Path:
    """克隆或拉取 GitHub 最新代码并加入 sys.path（支持 Colab Cell 2 热更新）。"""
    target = Path(repo_dir)
    if not target.exists():
        print(f"[colab_sync] 克隆代码仓库: {repo_url} -> {target}")
        subprocess.run(
            ["git", "clone", "--branch", branch, repo_url, str(target)],
            check=True,
        )
    else:
        print(f"[colab_sync] 拉取最新提交 (git pull --ff-only): {target}")
        subprocess.run(
            ["git", "-C", str(target), "pull", "--ff-only", "origin", branch],
            check=True,
        )

    repo_str = str(target.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return target


def _copy_file_buffered(src: Path, dst: Path, buffer_bytes: int) -> int:
    """使用大缓冲区顺序拷贝单文件并返回拷贝字节数。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fsrc, dst.open("wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=buffer_bytes)
        fdst.flush()
        try:
            os.fsync(fdst.fileno())
        except OSError:
            pass
    try:
        shutil.copystat(src, dst)
    except OSError:
        pass
    return src.stat().st_size


def stage_lmdb_to_local_ssd(
    drive_lmdb_path: PathLike,
    local_cache_dir: PathLike = DEFAULT_LOCAL_SSD_CACHE,
    force_copy: bool = False,
    buffer_mb: int = 16,
) -> Path:
    """将云盘中的 LMDB（单文件或目录格式）顺序拷贝至 Colab 本地高速 SSD 缓存。

    通过大块顺序读写规避 Google Drive FUSE 随机小文件 I/O 瓶颈；
    若本地缓存文件大小与修改时间与云盘一致且未开启 force_copy，则直接复用跳过拷贝。
    """
    src = Path(drive_lmdb_path)
    if not src.exists():
        raise FileNotFoundError(f"云盘 LMDB 路径不存在: {src}")

    cache_root = Path(local_cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    dst = cache_root / src.name
    buffer_bytes = max(1, buffer_mb) * 1024 * 1024

    t0 = time.perf_counter()

    if src.is_dir():
        src_data = src / "data.mdb"
        src_sqlite = src / "fallback_store.sqlite"
        if not (
            (src_data.exists() and src_data.stat().st_size > 0)
            or (src_sqlite.exists() and src_sqlite.stat().st_size > 0)
        ):
            raise FileNotFoundError(
                f"云盘 LMDB 目录为空或尚未完成同步（缺少 data.mdb）: {src}\n"
                f"请确认 01 号笔记本 Cell 6 的 data.mdb 已完整上传至 Google Drive 后再运行。"
            )
        dst_data = dst / "data.mdb"
        if (
            not force_copy
            and src_data.exists()
            and dst_data.exists()
            and src_data.stat().st_size == dst_data.stat().st_size
            and abs(src_data.stat().st_mtime - dst_data.stat().st_mtime) < 2.0
        ):
            print(f"[colab_sync] 本地 SSD LMDB 缓存已是最新，直接复用: {dst}")
            return dst

        tmp_dir = cache_root / f".{src.name}.staging.{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        total_bytes = 0
        for item in sorted(src.iterdir()):
            if item.is_file() and item.name != "lock.mdb":
                total_bytes += _copy_file_buffered(item, tmp_dir / item.name, buffer_bytes)

        if dst.exists():
            shutil.rmtree(dst)
        tmp_dir.rename(dst)
    else:
        if (
            not force_copy
            and dst.exists()
            and src.stat().st_size == dst.stat().st_size
            and abs(src.stat().st_mtime - dst.stat().st_mtime) < 2.0
        ):
            print(f"[colab_sync] 本地 SSD LMDB 缓存已是最新，直接复用: {dst}")
            return dst

        tmp_file = cache_root / f".{src.name}.staging.{os.getpid()}"
        total_bytes = _copy_file_buffered(src, tmp_file, buffer_bytes)
        os.replace(tmp_file, dst)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    mb = total_bytes / (1024 * 1024)
    print(
        f"[colab_sync] LMDB 已缓存至本地 SSD: {dst} "
        f"({mb:.1f} MB, 耗时 {elapsed:.2f} s, 速率 {mb / elapsed:.1f} MB/s)"
    )
    return dst


def _make_non_dot_tmp_path(target: Path) -> Path:
    """生成无前导点的唯一临时文件名，规避 Google Drive FUSE 隐藏文件缓存失效导致的 ENOENT。"""
    return target.parent / f"{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"


def atomic_write_bytes(target_path: PathLike, data: bytes, max_retries: int = 4) -> Path:
    """原子写入二进制文件（无前导点临时文件 + fsync + os.replace + Google Drive FUSE 重试与安全回退）。"""
    target = Path(target_path)
    last_exc: Optional[Exception] = None
    backoffs = (0.3, 0.8, 1.5, 2.5)

    for attempt in range(max(1, int(max_retries))):
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = _make_non_dot_tmp_path(target)
        try:
            with tmp_path.open("wb") as fh:
                fh.write(data)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, target)
            return target
        except (FileNotFoundError, PermissionError, OSError) as exc:
            last_exc = exc
            try:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt + 1 < max_retries:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])

    # Google Drive FUSE 在高频保存下偶发 os.replace ENOENT/ESTALE：最后安全回退为完整字节直写
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        return target
    except Exception:
        if last_exc is not None:
            raise last_exc
        raise


def atomic_write_text(target_path: PathLike, text: str, encoding: str = "utf-8") -> Path:
    """原子写入文本文件。"""
    return atomic_write_bytes(target_path, text.encode(encoding))


def atomic_save_json(target_path: PathLike, payload: Any, indent: int = 2) -> Path:
    """原子写入 JSON 文件（保留中文字符不转义）。"""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    return atomic_write_text(target_path, serialized, encoding="utf-8")


def atomic_copy_file(
    src_path: PathLike, dst_path: PathLike, buffer_mb: int = 16, max_retries: int = 4
) -> Path:
    """原子拷贝文件至目标路径（兼容 Google Drive FUSE 瞬态 rename 异常重试与安全回退）。"""
    src = Path(src_path)
    dst = Path(dst_path)
    buf_bytes = max(1, buffer_mb) * 1024 * 1024
    last_exc: Optional[Exception] = None
    backoffs = (0.3, 0.8, 1.5, 2.5)

    for attempt in range(max(1, int(max_retries))):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = _make_non_dot_tmp_path(dst)
        try:
            _copy_file_buffered(src, tmp_dst, buf_bytes)
            os.replace(tmp_dst, dst)
            if hasattr(os, "sync") and str(dst).replace("\\", "/").startswith("/content/drive/"):
                try:
                    os.sync()
                except OSError:
                    pass
            return dst
        except (FileNotFoundError, PermissionError, OSError) as exc:
            last_exc = exc
            try:
                if tmp_dst.exists():
                    tmp_dst.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt + 1 < max_retries:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])

    # FUSE 多次 rename 仍异常时，从已完整生成的本地源文件直接顺序覆盖目标路径
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        _copy_file_buffered(src, dst, buf_bytes)
        return dst
    except Exception:
        if last_exc is not None:
            raise last_exc
        raise


def atomic_save_checkpoint(state: Dict[str, Any], target_path: PathLike) -> Path:
    """先在本地临时磁盘完整序列化 PyTorch 断点，再安全同步至云盘，彻底规避 Drive FUSE 半写入与 rename 竞态。"""
    import torch  # 延迟导入以保证非训练脚本轻量调用

    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    local_tmp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"{target.name}.",
            suffix=".localtmp",
            delete=False,
        ) as fh:
            local_tmp = Path(fh.name)
            torch.save(state, fh)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        return atomic_copy_file(local_tmp, target, buffer_mb=16)
    finally:
        if local_tmp is not None:
            try:
                local_tmp.unlink(missing_ok=True)
            except OSError:
                pass


def find_resume_checkpoint(ckpt_dir: PathLike, prefer_last: bool = True) -> Optional[Path]:
    """在指定目录中查找最新可用续跑断点（默认优先 last_resume.ckpt）。"""
    directory = Path(ckpt_dir)
    if not directory.exists():
        return None
    candidates = (
        ["last_resume.ckpt", "best_mae.ckpt"]
        if prefer_last
        else ["best_mae.ckpt", "last_resume.ckpt"]
    )
    for name in candidates:
        p = directory / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None
