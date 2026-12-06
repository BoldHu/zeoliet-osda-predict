"""双单位（kJ·mol⁻¹ OSDA 与 kJ·mol⁻¹ Si）回归与虚拟筛选排序评价指标。

涵盖核心定量指标：
- MAE（平均绝对误差）
- RMSE（均方根误差）
- R²（决定系数）
- Spearman ρ（秩相关系数）与 Pearson r
- Top-N 命中率（Hit Rate / Recall@N）与富集因子（Enrichment Factor, EF@N）
- Bootstrap 置信区间估计
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr


def _to_1d_float(values: Any, name: str = "values") -> np.ndarray:
    """将列表、NumPy 数组或 PyTorch Tensor 统一转换为一维 float64 数组。"""
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        arr = values.detach().cpu().numpy()
    else:
        arr = np.asarray(values)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空。")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 包含 NaN 或 Inf。")
    return arr


def _validate_pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    yt = _to_1d_float(y_true, "y_true")
    yp = _to_1d_float(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true 与 y_pred 长度不一致: {yt.shape[0]} vs {yp.shape[0]}")
    return yt, yp


def mae(y_true: Any, y_pred: Any) -> float:
    """计算平均绝对误差（MAE）。"""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(yp - yt)))


def rmse(y_true: Any, y_pred: Any) -> float:
    """计算均方根误差（RMSE）。"""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def r2_score(y_true: Any, y_pred: Any) -> float:
    """计算决定系数 R²。若真值方差为零，完美预测返回 1.0，否则返回 0.0。"""
    yt, yp = _validate_pair(y_true, y_pred)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-15:
        return 1.0 if ss_res <= 1e-15 else 0.0
    return float(1.0 - ss_res / ss_tot)


def spearman_rho(y_true: Any, y_pred: Any) -> float:
    """计算 Spearman 秩相关系数 ρ（对常值退化情形安全返回 0.0）。"""
    yt, yp = _validate_pair(y_true, y_pred)
    if yt.size < 2 or np.std(yt) <= 1e-15 or np.std(yp) <= 1e-15:
        return 0.0
    res = spearmanr(yt, yp)
    rho = float(res.statistic if hasattr(res, "statistic") else res[0])
    return 0.0 if np.isnan(rho) else rho


def pearson_r(y_true: Any, y_pred: Any) -> float:
    """计算 Pearson 线性相关系数 r。"""
    yt, yp = _validate_pair(y_true, y_pred)
    if yt.size < 2 or np.std(yt) <= 1e-15 or np.std(yp) <= 1e-15:
        return 0.0
    res = pearsonr(yt, yp)
    r_val = float(res.statistic if hasattr(res, "statistic") else res[0])
    return 0.0 if np.isnan(r_val) else r_val


def top_n_enrichment(
    y_true: Any,
    y_pred: Any,
    top_n: int = 50,
    active_top_k: Optional[int] = None,
    active_fraction: Optional[float] = None,
    lower_is_better: bool = True,
) -> Dict[str, float]:
    """计算虚拟筛选 Top-N 命中率与富集因子（Enrichment Factor, EF@N）。

    说明：
        分子筛-OSDA 结合能越负表示热力学稳定化作用越强，因此默认 lower_is_better=True。
        若未指定 active_top_k / active_fraction，则真值活性集合大小 M = min(top_n, N_total)，
        此时：
            hit_rate = |PredTop_N ∩ TrueTop_M| / M
            enrichment_factor = (hits / N_eff) / (M / N_total)
        随机排序期望 EF = 1.0，理想排序（M = N_eff）达到理论上限 N_total / N_eff。
    """
    yt, yp = _validate_pair(y_true, y_pred)
    n_total = int(yt.size)
    if top_n <= 0:
        raise ValueError(f"top_n 必须为正整数，当前为 {top_n}")

    n_eff = min(int(top_n), n_total)
    if active_top_k is not None:
        m_active = min(max(1, int(active_top_k)), n_total)
    elif active_fraction is not None:
        m_active = min(max(1, int(round(active_fraction * n_total))), n_total)
    else:
        m_active = n_eff

    order_true = np.argsort(yt) if lower_is_better else np.argsort(-yt)
    order_pred = np.argsort(yp) if lower_is_better else np.argsort(-yp)

    true_active_set = set(order_true[:m_active].tolist())
    pred_top_set = set(order_pred[:n_eff].tolist())

    hits = len(true_active_set & pred_top_set)
    hit_rate = hits / float(m_active)
    precision_at_n = hits / float(n_eff)
    base_rate = m_active / float(n_total)
    ef = precision_at_n / base_rate
    max_ef = min(1.0, m_active / float(n_eff)) / base_rate
    norm_ef = ef / max_ef if max_ef > 0.0 else 0.0

    return {
        "top_n": float(n_eff),
        "active_k": float(m_active),
        "hits": float(hits),
        "hit_rate": float(hit_rate),
        "precision": float(precision_at_n),
        "enrichment_factor": float(ef),
        "max_enrichment_factor": float(max_ef),
        "normalized_ef": float(norm_ef),
    }


def convert_osda_to_si(
    energy_osda: Any,
    n_osda: Any,
    n_si: Any,
) -> np.ndarray:
    """按热力学广延性公式将结合能从 kJ·mol⁻¹ OSDA 换算为 kJ·mol⁻¹ Si。

    E^(Si) = (n_OSDA / N_Si) * E^(OSDA)
    """
    e_osda = _to_1d_float(energy_osda, "energy_osda")
    n_g = _to_1d_float(n_osda, "n_osda")
    n_s = _to_1d_float(n_si, "n_si")
    if not (e_osda.shape == n_g.shape == n_s.shape):
        raise ValueError(
            f"energy_osda ({e_osda.shape[0]}), n_osda ({n_g.shape[0]}), n_si ({n_s.shape[0]}) 长度不一致。"
        )
    if np.any(n_s <= 0.0) or np.any(n_g <= 0.0):
        raise ValueError("n_osda 与 n_si 必须严格大于 0。")
    return (n_g / n_s) * e_osda


def compute_single_unit_metrics(
    y_true: Any,
    y_pred: Any,
    top_ns: Sequence[int] = (10, 50, 100),
    lower_is_better: bool = True,
) -> Dict[str, float]:
    """计算单单位回归与 Top-N 富集率全套指标。"""
    yt, yp = _validate_pair(y_true, y_pred)
    metrics: Dict[str, float] = {
        "n_samples": float(yt.size),
        "mae": mae(yt, yp),
        "rmse": rmse(yt, yp),
        "r2": r2_score(yt, yp),
        "spearman_rho": spearman_rho(yt, yp),
        "pearson_r": pearson_r(yt, yp),
        "bias": float(np.mean(yp - yt)),
    }
    for n in top_ns:
        top_stats = top_n_enrichment(yt, yp, top_n=int(n), lower_is_better=lower_is_better)
        metrics[f"top{int(n)}_hit_rate"] = top_stats["hit_rate"]
        metrics[f"top{int(n)}_ef"] = top_stats["enrichment_factor"]
        metrics[f"top{int(n)}_precision"] = top_stats["precision"]
        metrics[f"top{int(n)}_norm_ef"] = top_stats["normalized_ef"]
    return metrics


def compute_dual_unit_metrics(
    y_true_osda: Any,
    y_pred_osda: Any,
    n_osda: Optional[Any] = None,
    n_si: Optional[Any] = None,
    y_true_si: Optional[Any] = None,
    y_pred_si: Optional[Any] = None,
    top_ns: Sequence[int] = (10, 50, 100),
    lower_is_better: bool = True,
) -> Dict[str, Any]:
    """同时计算 OSDA 与 Si 双单位的 MAE、RMSE、R²、Spearman ρ 与 Top-N 富集率。

    参数支持两种调用方式：
        1) 传入 y_true_osda, y_pred_osda 以及单胞装载数 n_osda 与骨架硅数 n_si（自动严格换算 Si 单位）；
        2) 直接同时传入 y_true_si 与 y_pred_si。
    返回字典同时提供扁平键（如 mae_osda, mae_si, top50_ef_osda）及嵌套子字典 ("osda", "si")。
    """
    yt_osda, yp_osda = _validate_pair(y_true_osda, y_pred_osda)

    if y_true_si is not None and y_pred_si is not None:
        yt_si, yp_si = _validate_pair(y_true_si, y_pred_si)
        if yt_si.shape != yt_osda.shape:
            raise ValueError("Si 单位数组长度必须与 OSDA 单位一致。")
    elif n_osda is not None and n_si is not None:
        yt_si = convert_osda_to_si(yt_osda, n_osda, n_si)
        yp_si = convert_osda_to_si(yp_osda, n_osda, n_si)
    else:
        raise ValueError(
            "计算双单位指标必须提供 (n_osda, n_si) 或显式传入 (y_true_si, y_pred_si)。"
        )

    osda_metrics = compute_single_unit_metrics(
        yt_osda, yp_osda, top_ns=top_ns, lower_is_better=lower_is_better
    )
    si_metrics = compute_single_unit_metrics(
        yt_si, yp_si, top_ns=top_ns, lower_is_better=lower_is_better
    )

    result: Dict[str, Any] = {
        "n_samples": int(yt_osda.size),
        "mae_osda": osda_metrics["mae"],
        "rmse_osda": osda_metrics["rmse"],
        "r2_osda": osda_metrics["r2"],
        "spearman_osda": osda_metrics["spearman_rho"],
        "pearson_osda": osda_metrics["pearson_r"],
        "bias_osda": osda_metrics["bias"],
        "mae_si": si_metrics["mae"],
        "rmse_si": si_metrics["rmse"],
        "r2_si": si_metrics["r2"],
        "spearman_si": si_metrics["spearman_rho"],
        "pearson_si": si_metrics["pearson_r"],
        "bias_si": si_metrics["bias"],
        "osda": osda_metrics,
        "si": si_metrics,
    }
    for n in top_ns:
        k = int(n)
        result[f"top{k}_hit_rate_osda"] = osda_metrics[f"top{k}_hit_rate"]
        result[f"top{k}_ef_osda"] = osda_metrics[f"top{k}_ef"]
        result[f"top{k}_hit_rate_si"] = si_metrics[f"top{k}_hit_rate"]
        result[f"top{k}_ef_si"] = si_metrics[f"top{k}_ef"]
    return result


def bootstrap_metric_ci(
    y_true: Any,
    y_pred: Any,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = mae,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """对任意标量评价函数执行非参数 Bootstrap 重采样，返回点估计与置信区间。"""
    yt, yp = _validate_pair(y_true, y_pred)
    point = float(metric_fn(yt, yp))
    rng = np.random.default_rng(seed)
    n = yt.size
    samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[b] = float(metric_fn(yt[idx], yp[idx]))
    alpha = 1.0 - ci
    return {
        "point": point,
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples, ddof=1)),
        "ci_low": float(np.quantile(samples, alpha / 2.0)),
        "ci_high": float(np.quantile(samples, 1.0 - alpha / 2.0)),
    }


def format_dual_metrics(metrics: Dict[str, Any], prefix: str = "") -> str:
    """将双单位评估结果格式化为简洁可读的中文学术摘要行。"""
    tag = f"[{prefix}] " if prefix else ""
    line_osda = (
        f"{tag}OSDA 单位 (kJ·mol⁻¹ OSDA): "
        f"MAE={metrics['mae_osda']:.3f}, RMSE={metrics['rmse_osda']:.3f}, "
        f"R²={metrics['r2_osda']:.4f}, ρ={metrics['spearman_osda']:.4f}"
    )
    line_si = (
        f"{tag}Si 单位 (kJ·mol⁻¹ Si):     "
        f"MAE={metrics['mae_si']:.4f}, RMSE={metrics['rmse_si']:.4f}, "
        f"R²={metrics['r2_si']:.4f}, ρ={metrics['spearman_si']:.4f}"
    )
    if "top50_hit_rate_osda" in metrics:
        line_osda += (
            f", Top50 命中率={metrics['top50_hit_rate_osda']:.3f}"
            f" (EF={metrics['top50_ef_osda']:.2f})"
        )
    if "top50_hit_rate_si" in metrics:
        line_si += (
            f", Top50 命中率={metrics['top50_hit_rate_si']:.3f}"
            f" (EF={metrics['top50_ef_si']:.2f})"
        )
    return f"{line_osda}\n{line_si}"
