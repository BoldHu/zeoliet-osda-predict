"""Stage 1 单构象骨干预训练引擎、64 样本过拟合健全性检查与云盘原子断点续跑系统。

核心特性：
1. 自动检测 GPU 硬件能力并适配 AMP（A100/L4 优先 bfloat16，T4 自动降级 float16 + GradScaler，CPU 自动 fp32）；
2. 支持梯度累积、梯度范数裁剪、Linear Warmup + CosineAnnealingLR 学习率调度与早停；
3. 内置 overfit_sanity_check(num_samples=64, steps=120) 函数供 00 号 Notebook 校验梯度链路；
4. 每个 Epoch 结束原子写入 last_resume.ckpt、best_mae.ckpt 与 metrics_history.jsonl，
   支持 resume=True 从任意中断 Epoch 无损续跑。
"""

from __future__ import annotations

import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..data.lmdb_dataset import collate_single_graphs, dict_to_graph_data
from ..utils.colab_sync import atomic_save_checkpoint, find_resume_checkpoint
from ..utils.metrics import compute_dual_unit_metrics, format_dual_metrics
from ..utils.seed_and_log import JsonlMetricsLogger, WallClockTimer, seed_everything, setup_logger
from .losses import DualUnitRankingLoss

PathLike = Union[str, Path]


def resolve_device_and_amp(
    device: Optional[Union[str, torch.device]] = None,
    amp: bool = True,
    amp_dtype: str = "auto",
) -> Tuple[torch.device, bool, torch.dtype, bool]:
    """自动检测计算设备与最优混合精度模式。

    返回: (device, amp_enabled, amp_torch_dtype, use_grad_scaler)
    """
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if dev.type != "cuda" or not amp:
        return dev, False, torch.float32, False

    # Ada Lovelace (L4) / Ampere (A100) 开启 TF32 加速 float32 矩阵与归约运算
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    # 仅在硬件原生支持 BF16 Tensor Core（Ampere sm_80 / Ada L4 sm_89 及以上）时启用 bfloat16；
    # Turing T4 (sm_75) 自动走原生 FP16 Tensor Core + GradScaler，避免 PyTorch 2.x 软件模拟 BF16 降速。
    bf16_ok = False
    fn_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(fn_bf16):
        try:
            bf16_ok = bool(fn_bf16(including_emulation=False))
        except TypeError:
            try:
                major, _ = torch.cuda.get_device_capability(dev)
                bf16_ok = bool(fn_bf16()) and int(major) >= 8
            except Exception:
                bf16_ok = bool(fn_bf16())
    dtype_str = str(amp_dtype).lower()
    if dtype_str in ("bf16", "bfloat16") and bf16_ok:
        return dev, True, torch.bfloat16, False
    if dtype_str == "auto" and bf16_ok:
        return dev, True, torch.bfloat16, False
    if dtype_str in ("fp16", "float16", "auto", "bf16", "bfloat16"):
        return dev, True, torch.float16, True
    return dev, False, torch.float32, False


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 5,
    min_lr_ratio: float = 2e-3,
) -> torch.optim.lr_scheduler.LambdaLR:
    """构造按 Epoch 步进的 Linear Warmup + CosineAnnealingLR 调度器（支持多参数组差分学习率）。"""
    total = max(1, int(total_epochs))
    warmup = max(0, min(int(warmup_epochs), total))
    min_ratio = float(max(0.0, min(1.0, min_lr_ratio)))

    def _lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        denom = max(1, total - warmup)
        progress = min(1.0, float(epoch_idx - warmup) / float(denom))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def capture_rng_state() -> Dict[str, Any]:
    """捕获 Python / NumPy / PyTorch (CPU & CUDA) 随机状态以保障断点精确复现。"""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """从断点字典恢复全部随机状态（强制将 RNG ByteTensor 留在 CPU，兼容 GPU map_location）。"""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [
                t.detach().to(device="cpu", dtype=torch.uint8) if isinstance(t, torch.Tensor) else t
                for t in state["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def _unwrap_model(model: nn.Module) -> nn.Module:
    """解包 torch.compile 包装层，确保断点权重键名始终干净可移植。"""
    return getattr(model, "_orig_mod", model)


def initialize_readout_bias(
    model: nn.Module,
    batches_or_graphs: Any,
    max_batches: int = 8,
) -> Optional[float]:
    """按训练样本经验均值初始化末层线性偏置，避免训练初期浪费步数拉动 -150 kJ/mol 全局能级偏移。"""
    raw = _unwrap_model(model)
    total_e = 0.0
    total_guest_atoms = 0.0
    total_graphs = 0
    y_osda_sum = 0.0

    for idx, item in enumerate(batches_or_graphs):
        if idx >= max_batches:
            break
        if isinstance(item, dict):
            y_o = float(item["y_osda"])
            n_o = float(item["n_osda"])
            n_g = float(np.sum(item["is_guest"]))
            total_e += y_o * n_o
            total_guest_atoms += n_g
            y_osda_sum += y_o
            total_graphs += 1
        elif hasattr(item, "y_osda"):
            y_o_t = item.y_osda.detach().float().view(-1)
            n_o_t = item.n_osda.detach().float().view(-1)
            total_e += float((y_o_t * n_o_t).sum().item())
            total_guest_atoms += float(item.is_guest.detach().float().sum().item())
            y_osda_sum += float(y_o_t.sum().item())
            total_graphs += int(y_o_t.shape[0])

    if total_graphs == 0:
        return None

    mean_osda = y_osda_sum / float(total_graphs)
    mean_per_guest_atom = total_e / max(total_guest_atoms, 1.0)

    with torch.no_grad():
        readout = getattr(raw, "readout", None)
        if readout is not None:
            if getattr(readout, "use_guest_readout", False) and hasattr(readout, "energy_mlp"):
                last_lin = readout.energy_mlp[-1]
                if isinstance(last_lin, nn.Linear) and last_lin.bias is not None:
                    last_lin.bias.fill_(mean_per_guest_atom)
                    return mean_per_guest_atom
            elif hasattr(readout, "global_mlp"):
                last_lin = readout.global_mlp[-1]
                if isinstance(last_lin, nn.Linear) and last_lin.bias is not None:
                    last_lin.bias.fill_(mean_osda)
                    return mean_osda
        head = getattr(raw, "head", None)
        if isinstance(head, nn.Sequential) and isinstance(head[-1], nn.Linear) and head[-1].bias is not None:
            head[-1].bias.fill_(mean_osda)
            return mean_osda
    return None


def _autocast_ctx(device: torch.device, enabled: bool, dtype: torch.dtype) -> Any:
    if not enabled or device.type != "cuda":
        return nullcontext()
    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "autocast"):
        return amp_mod.autocast("cuda", enabled=True, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def _make_grad_scaler(enabled: bool) -> Any:
    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
        try:
            return amp_mod.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def evaluate_single_conformer(
    model: nn.Module,
    loader: DataLoader,
    criterion: DualUnitRankingLoss,
    device: torch.device,
    amp_enabled: bool = False,
    amp_torch_dtype: torch.dtype = torch.float32,
    top_ns: Sequence[int] = (10, 50, 100),
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """在验证集或测试集上评估单构象双单位全套指标（OSDA 与 Si）。"""
    model.eval()
    total_loss = 0.0
    total_loss_osda = 0.0
    total_loss_si = 0.0
    total_loss_rank = 0.0
    total_count = 0

    yt_osda_all, yp_osda_all = [], []
    yt_si_all, yp_si_all = [], []
    n_osda_all, n_si_all = [], []
    sample_ids, zeolites, smiles_list = [], [], []

    for batch in loader:
        batch = batch.to(device, non_blocking=(device.type == "cuda"))
        bsz = int(batch.y_osda.view(-1).shape[0])

        with _autocast_ctx(device, amp_enabled, amp_torch_dtype):
            out = model(batch)
            loss_dict = criterion(
                out["y_osda"], batch.y_osda, out["y_si"], batch.y_si
            )

        total_loss += float(loss_dict["loss"].item()) * bsz
        total_loss_osda += float(loss_dict["loss_osda"].item()) * bsz
        total_loss_si += float(loss_dict["loss_si"].item()) * bsz
        total_loss_rank += float(loss_dict["loss_rank"].item()) * bsz
        total_count += bsz

        yt_osda_all.append(batch.y_osda.detach().cpu().float().numpy())
        yp_osda_all.append(out["y_osda"].detach().cpu().float().numpy())
        yt_si_all.append(batch.y_si.detach().cpu().float().numpy())
        yp_si_all.append(out["y_si"].detach().cpu().float().numpy())
        n_osda_all.append(batch.n_osda.detach().cpu().float().numpy())
        n_si_all.append(batch.n_si.detach().cpu().float().numpy())

        if return_predictions:
            sample_ids.extend(list(getattr(batch, "sample_id", [""] * bsz)))
            zeolites.extend(list(getattr(batch, "zeolite_code", ["UNK"] * bsz)))
            smiles_list.extend(list(getattr(batch, "smiles", [""] * bsz)))

    if total_count == 0:
        raise ValueError("评估 DataLoader 为空，无样本可评估。")

    yt_osda = np.concatenate(yt_osda_all)
    yp_osda = np.concatenate(yp_osda_all)
    yt_si = np.concatenate(yt_si_all)
    yp_si = np.concatenate(yp_si_all)

    metrics = compute_dual_unit_metrics(
        y_true_osda=yt_osda,
        y_pred_osda=yp_osda,
        y_true_si=yt_si,
        y_pred_si=yp_si,
        top_ns=top_ns,
        lower_is_better=True,
    )
    metrics["loss"] = total_loss / float(total_count)
    metrics["loss_osda"] = total_loss_osda / float(total_count)
    metrics["loss_si"] = total_loss_si / float(total_count)
    metrics["loss_rank"] = total_loss_rank / float(total_count)

    if return_predictions:
        metrics["predictions"] = {
            "sample_id": sample_ids,
            "zeolite_code": zeolites,
            "smiles": smiles_list,
            "y_true_osda": yt_osda,
            "y_pred_osda": yp_osda,
            "y_true_si": yt_si,
            "y_pred_si": yp_si,
            "n_osda": np.concatenate(n_osda_all),
            "n_si": np.concatenate(n_si_all),
        }
    return metrics


def overfit_sanity_check(
    model: nn.Module,
    data_source: Union[Dataset, Sequence[Any]],
    num_samples: int = 64,
    steps: int = 120,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    device: Optional[Union[str, torch.device]] = None,
    target_mae_osda: float = 0.50,
    target_r2: float = 0.995,
    huber_delta: float = 5.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """微批量过拟合健全性测试（默认 64 样本关闭 Dropout 训练 120 步）。

    专供 00_env_and_smoke_test.ipynb 与单元测试核验前向物理核和反向梯度链路畅通。
    """
    seed_everything(seed)
    dev, _, _, _ = resolve_device_and_amp(device=device, amp=False)
    model = model.to(dev)

    # 统一准备固定子集样本
    n_use = min(int(num_samples), len(data_source))  # type: ignore[arg-type]
    fixed_graphs: List[Any] = []
    for i in range(n_use):
        item = data_source[i]
        fixed_graphs.append(
            dict_to_graph_data(item, prefer_pyg=False) if isinstance(item, dict) else item
        )

    # 临时关闭所有 Dropout 层，结束时无论成功与否均原样恢复
    saved_dropouts: List[Tuple[nn.Dropout, float]] = []
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            saved_dropouts.append((m, float(m.p)))
            m.p = 0.0

    criterion = DualUnitRankingLoss(
        huber_delta=huber_delta,
        huber_delta_si=huber_delta / 10.0,
        lambda_si=1.0,
        lambda_rank=0.05,
    )

    # 记录初始化偏置前的初始基线损失
    bs = min(int(batch_size), n_use)
    full_eval_loader = DataLoader(
        fixed_graphs, batch_size=bs, shuffle=False, collate_fn=collate_single_graphs
    )
    uninit_metrics = evaluate_single_conformer(
        model, full_eval_loader, criterion, dev, top_ns=(min(10, n_use),)
    )
    uninit_loss = float(uninit_metrics["loss"])

    # 用固定子集均值初始化末层偏置以加快收敛
    initialize_readout_bias(model, fixed_graphs, max_batches=n_use)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), betas=(0.9, 0.98), weight_decay=0.0
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05
    )

    loss_curve: List[float] = []
    rng = np.random.default_rng(seed)

    try:
        model.train()
        for step in range(int(steps)):
            if bs == n_use:
                batch_graphs = fixed_graphs
            else:
                perm = rng.choice(n_use, size=bs, replace=False)
                batch_graphs = [fixed_graphs[int(j)] for j in perm]

            batch = collate_single_graphs(batch_graphs).to(dev)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            loss_dict = criterion(out["y_osda"], batch.y_osda, out["y_si"], batch.y_si)
            loss = loss_dict["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_curve.append(float(loss.item()))

        # 在全部固定样本上评估最终过拟合指标
        final_metrics = evaluate_single_conformer(
            model, full_eval_loader, criterion, dev, top_ns=(min(10, n_use),)
        )
    finally:
        for mod, orig_p in saved_dropouts:
            mod.p = orig_p

    init_loss = loss_curve[0] if loss_curve else 0.0
    final_loss = loss_curve[-1] if loss_curve else 0.0
    reduction = (init_loss - final_loss) / max(init_loss, 1e-12)
    reduction_from_uninit = (uninit_loss - final_loss) / max(uninit_loss, 1e-12)
    final_mae = float(final_metrics["mae_osda"])
    final_r2 = float(final_metrics["r2_osda"])
    passed = bool(final_mae < float(target_mae_osda) and final_r2 > float(target_r2))

    return {
        "passed": passed,
        "num_samples": n_use,
        "steps": int(steps),
        "uninit_loss": uninit_loss,
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "loss_reduction_ratio": float(reduction),
        "loss_reduction_from_uninit": float(reduction_from_uninit),
        "final_mae_osda": final_mae,
        "final_r2_osda": final_r2,
        "final_mae_si": float(final_metrics["mae_si"]),
        "final_r2_si": float(final_metrics["r2_si"]),
        "loss_curve": loss_curve,
    }


class Stage1Trainer:
    """Stage 1 单构象骨干预训练器（支持 AMP、梯度累积、原子断点保存与断连无损续跑）。"""

    def __init__(
        self,
        model: nn.Module,
        ckpt_dir: PathLike,
        cfg: Optional[Dict[str, Any]] = None,
        device: Optional[Union[str, torch.device]] = None,
        logger_name: str = "zeohge.stage1",
    ) -> None:
        self.cfg = dict(cfg or {})
        s1 = self.cfg.get("stage1", self.cfg)
        eval_cfg = self.cfg.get("evaluation", {})

        self.epochs = int(s1.get("epochs", 90))
        self.grad_accum_steps = max(1, int(s1.get("grad_accum_steps", 1)))
        self.lr = float(s1.get("lr", 5e-4))
        self.min_lr = float(s1.get("min_lr", 1e-6))
        self.weight_decay = float(s1.get("weight_decay", 1e-4))
        betas_raw = s1.get("betas", [0.9, 0.999])
        self.betas = (float(betas_raw[0]), float(betas_raw[1]))
        self.warmup_epochs = int(s1.get("warmup_epochs", 5))
        self.max_grad_norm = float(s1.get("max_grad_norm", 1.0))
        self.patience = int(s1.get("patience", 15))
        self.compile_model = bool(s1.get("compile_model", False))
        self.compile_mode = str(s1.get("compile_mode", "reduce-overhead"))
        self.top_ns = tuple(int(x) for x in eval_cfg.get("top_ns", (10, 50, 100)))

        self.device, self.amp_enabled, self.amp_dtype, self.use_scaler = resolve_device_and_amp(
            device=device,
            amp=bool(s1.get("amp", True)),
            amp_dtype=str(s1.get("amp_dtype", "auto")),
        )

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.last_ckpt_path = self.ckpt_dir / "last_resume.ckpt"
        self.best_ckpt_path = self.ckpt_dir / "best_mae.ckpt"
        self.history_logger = JsonlMetricsLogger(self.ckpt_dir / "metrics_history.jsonl")
        self.logger = setup_logger(logger_name, log_file=self.ckpt_dir / "train_stage1.log")

        self.model = model.to(self.device)
        if self.compile_model and self.device.type == "cuda" and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model, mode=self.compile_mode)  # type: ignore[assignment]
                self.logger.info("已启用 torch.compile(mode=%s)", self.compile_mode)
            except Exception as exc:
                self.logger.warning("torch.compile 不可用，回退标准 Eager 模式: %s", exc)

        self.criterion = DualUnitRankingLoss.from_config(self.cfg)
        self.optimizer = self._build_optimizer()
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=self.warmup_epochs,
            min_lr_ratio=self.min_lr / max(self.lr, 1e-12),
        )
        self.scaler = _make_grad_scaler(enabled=self.use_scaler)

        self.start_epoch = 1
        self.global_step = 0
        self.best_val_mae_osda = math.inf
        self.epochs_no_improve = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay, no_decay = [], []
        for name, param in _unwrap_model(self.model).named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=self.betas,
        )

    def _build_checkpoint_state(self, epoch: int, val_metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "stage": "stage1",
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_val_mae_osda": float(self.best_val_mae_osda),
            "epochs_no_improve": int(self.epochs_no_improve),
            "model_state_dict": _unwrap_model(self.model).state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "rng_state": capture_rng_state(),
            "val_metrics": {k: v for k, v in val_metrics.items() if k not in ("osda", "si", "predictions")},
            "config": self.cfg,
        }

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: Dict[str, Any]) -> Path:
        return atomic_save_checkpoint(self._build_checkpoint_state(epoch, val_metrics), path)

    def load_resume_checkpoint(self, ckpt_path: Optional[PathLike] = None) -> bool:
        target = Path(ckpt_path) if ckpt_path is not None else find_resume_checkpoint(self.ckpt_dir, prefer_last=True)
        if target is None or not target.exists():
            return False

        try:
            ckpt = torch.load(target, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(target, map_location=self.device)
        _unwrap_model(self.model).load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and self.use_scaler:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        restore_rng_state(ckpt.get("rng_state"))

        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_val_mae_osda = float(ckpt.get("best_val_mae_osda", math.inf))
        self.epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        self.logger.info(
            "已从断点恢复 Stage 1 训练: %s (下一轮 Epoch=%d, best_val_mae_osda=%.4f)",
            target.name,
            self.start_epoch,
            self.best_val_mae_osda,
        )
        return True

    def _train_one_epoch(self, train_loader: DataLoader, epoch_idx: int = 0) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        sum_loss = 0.0
        sum_osda = 0.0
        sum_si = 0.0
        sum_rank = 0.0
        n_samples = 0
        num_batches = len(train_loader)
        log_interval = max(100, min(500, num_batches // 5)) if num_batches >= 250 else 0
        t_ep = time.perf_counter()

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = batch.to(self.device, non_blocking=(self.device.type == "cuda"))
            bsz = int(batch.y_osda.view(-1).shape[0])

            with _autocast_ctx(self.device, self.amp_enabled, self.amp_dtype):
                out = self.model(batch)
                loss_dict = self.criterion(
                    out["y_osda"], batch.y_osda, out["y_si"], batch.y_si
                )
                scaled_loss = loss_dict["loss"] / float(self.grad_accum_steps)

            if self.use_scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = (step_idx % self.grad_accum_steps == 0) or (step_idx == num_batches)
            if should_step:
                if self.use_scaler:
                    self.scaler.unscale_(self.optimizer)
                if self.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                if self.use_scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            sum_loss += float(loss_dict["loss"].item()) * bsz
            sum_osda += float(loss_dict["loss_osda"].item()) * bsz
            sum_si += float(loss_dict["loss_si"].item()) * bsz
            sum_rank += float(loss_dict["loss_rank"].item()) * bsz
            n_samples += bsz

            if log_interval > 0 and (step_idx % log_interval == 0):
                dt = max(time.perf_counter() - t_ep, 1e-3)
                bps = step_idx / dt
                eta_min = (num_batches - step_idx) / max(bps, 1e-6) / 60.0
                self.logger.info(
                    "  [Epoch %03d 进度] %d/%d (%.1f%%) | avg_loss=%.4f | %.2f batch/s | 已用 %.1f min | 本轮剩余 ~%.1f min",
                    epoch_idx,
                    step_idx,
                    num_batches,
                    100.0 * step_idx / max(num_batches, 1),
                    sum_loss / max(float(n_samples), 1.0),
                    bps,
                    dt / 60.0,
                    eta_min,
                )

        denom = max(float(n_samples), 1.0)
        return {
            "train_loss": sum_loss / denom,
            "train_loss_osda": sum_osda / denom,
            "train_loss_si": sum_si / denom,
            "train_loss_rank": sum_rank / denom,
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume: bool = True,
        max_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """执行 Stage 1 完整训练与验证循环，每轮原子写盘并支持断点无损恢复。"""
        resumed = self.load_resume_checkpoint() if resume else False
        if not resumed and self.start_epoch == 1:
            init_bias = initialize_readout_bias(self.model, train_loader, max_batches=8)
            if init_bias is not None:
                self.logger.info("已按训练均值初始化末层读出偏置: %.4f", init_bias)

        end_epoch = int(max_epochs) if max_epochs is not None else self.epochs
        self.logger.info(
            "启动 Stage 1 训练 | device=%s, amp=%s (%s), epochs=%d..%d, grad_accum=%d",
            self.device,
            self.amp_enabled,
            self.amp_dtype,
            self.start_epoch,
            end_epoch,
            self.grad_accum_steps,
        )

        last_val_metrics: Dict[str, Any] = {}
        if resumed and self.patience > 0 and self.epochs_no_improve >= self.patience:
            self.logger.info(
                "恢复断点已达早停条件 (epochs_no_improve=%d >= patience=%d)，直接跳过剩余训练。",
                self.epochs_no_improve,
                self.patience,
            )
            end_epoch = self.start_epoch - 1

        for epoch in range(self.start_epoch, end_epoch + 1):
            with WallClockTimer() as timer:
                current_lr = float(self.optimizer.param_groups[0]["lr"])
                train_stats = self._train_one_epoch(train_loader, epoch_idx=epoch)
                self.scheduler.step()
                val_metrics = evaluate_single_conformer(
                    self.model,
                    val_loader,
                    self.criterion,
                    self.device,
                    amp_enabled=self.amp_enabled,
                    amp_torch_dtype=self.amp_dtype,
                    top_ns=self.top_ns,
                )

            val_mae = float(val_metrics["mae_osda"])
            improved = val_mae < self.best_val_mae_osda
            if improved:
                self.best_val_mae_osda = val_mae
                self.epochs_no_improve = 0
                self.save_checkpoint(self.best_ckpt_path, epoch, val_metrics)
            else:
                self.epochs_no_improve += 1

            # 每轮原子覆盖 last_resume.ckpt 并追加刷盘 metrics_history.jsonl
            self.save_checkpoint(self.last_ckpt_path, epoch, val_metrics)

            record = {
                "stage": "stage1",
                "epoch": epoch,
                "global_step": self.global_step,
                "lr": current_lr,
                **train_stats,
                "val_loss": float(val_metrics["loss"]),
                "val_mae_osda": val_mae,
                "val_rmse_osda": float(val_metrics["rmse_osda"]),
                "val_r2_osda": float(val_metrics["r2_osda"]),
                "val_spearman_osda": float(val_metrics["spearman_osda"]),
                "val_mae_si": float(val_metrics["mae_si"]),
                "val_rmse_si": float(val_metrics["rmse_si"]),
                "val_r2_si": float(val_metrics["r2_si"]),
                "val_spearman_si": float(val_metrics["spearman_si"]),
                "best_val_mae_osda": float(self.best_val_mae_osda),
                "improved": improved,
                "elapsed_sec": round(timer.elapsed, 2),
            }
            self.history_logger.log(record)
            last_val_metrics = val_metrics

            self.logger.info(
                "Epoch %03d/%03d | lr=%.2e | train_loss=%.4f | val_loss=%.4f | "
                "val_MAE=%.3f (best=%.3f) kJ/mol OSDA | val_R2=%.4f | %.1fs",
                epoch,
                end_epoch,
                current_lr,
                train_stats["train_loss"],
                val_metrics["loss"],
                val_mae,
                self.best_val_mae_osda,
                val_metrics["r2_osda"],
                timer.elapsed,
            )

            if self.patience > 0 and self.epochs_no_improve >= self.patience:
                self.logger.info("验证集连续 %d 轮未提升，触发早停。", self.patience)
                break

        if last_val_metrics:
            self.logger.info("\n%s", format_dual_metrics(last_val_metrics, prefix="Stage1-Final"))

        return {
            "best_val_mae_osda": float(self.best_val_mae_osda),
            "best_ckpt_path": str(self.best_ckpt_path),
            "last_ckpt_path": str(self.last_ckpt_path),
            "history_path": str(self.history_logger.path),
            "last_val_metrics": last_val_metrics,
        }
