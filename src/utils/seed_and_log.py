"""全局随机种子固定、控制台/文件日志器与云盘实时 JSONL 指标记录器。"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

PathLike = Union[str, Path]


def seed_everything(seed: int = 42, deterministic: bool = False) -> int:
    """统一固定 Python、NumPy 与 PyTorch（CPU/CUDA）随机种子。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass

    return seed


def setup_logger(
    name: str = "zeohge",
    log_file: Optional[PathLike] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """创建简洁的控制台与可选文件日志器，避免 Notebook 重复运行时产生重复输出。"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        already_attached = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == log_path
            for h in logger.handlers
        )
        if not already_attached:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def _json_default(obj: Any) -> Any:
    """兼容 NumPy 标量/数组与 Path 对象的 JSON 序列化转换器。"""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"无法序列化为 JSON 的对象类型: {type(obj).__name__}")


class JsonlMetricsLogger:
    """逐轮实时落盘的 JSONL 指标记录器（每次写入立即 flush + fsync，防 Colab 断连丢日志）。"""

    def __init__(self, path: PathLike) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """追加写入一条指标记录并立刻刷盘。"""
        entry = dict(record)
        entry.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        line = json.dumps(entry, ensure_ascii=False, default=_json_default) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    def load_history(self) -> List[Dict[str, Any]]:
        """读取全部历史记录，自动跳过空行或意外截断的残行。"""
        if not self.path.exists():
            return []
        records: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def last_epoch(self, epoch_key: str = "epoch") -> int:
        """返回历史日志中已完成的最大 Epoch 编号；若无记录则返回 0。"""
        history = self.load_history()
        epochs = [int(r[epoch_key]) for r in history if epoch_key in r]
        return max(epochs) if epochs else 0

    def best_record(
        self,
        metric_key: str = "val_mae_osda",
        lower_is_better: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """检索历史记录中指定指标最优的一条记录。"""
        candidates = [r for r in self.load_history() if metric_key in r and r[metric_key] is not None]
        if not candidates:
            return None
        return (
            min(candidates, key=lambda r: float(r[metric_key]))
            if lower_is_better
            else max(candidates, key=lambda r: float(r[metric_key]))
        )


class WallClockTimer:
    """轻量级挂钟计时器，支持上下文管理器与手动读取。"""

    def __init__(self) -> None:
        self._start: float = time.perf_counter()
        self.elapsed: float = 0.0

    def __enter__(self) -> "WallClockTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed = time.perf_counter() - self._start

    def current(self) -> float:
        return time.perf_counter() - self._start
