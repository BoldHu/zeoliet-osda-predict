"""《中国科学：技术科学》正文图 1 ～ 图 7 出版级绘图引擎。

所有绘图函数严格遵循：
- 中文宋体（SimSun / Noto Serif CJK SC）+ 西文/数学公式 Times/STIX 混排，零缺字告警；
- 双栏通栏 17.2 cm / 单栏 8.5 cm 精确物理尺寸与 600 DPI PNG/TIFF + 矢量 PDF/SVG 多格式导出；
- 规范物理量与单位标注，零非学术网络用语，严禁出现任何基线改写命名。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from ..utils.metrics import mae, r2_score, rmse, spearman_rho
from .font_config import (
    CM_TO_INCH,
    DOUBLE_COL_INCH,
    PALETTE,
    PALETTE_CYCLE,
    save_publication_figure,
    setup_journal_style,
)

PathLike = Union[str, Path]


def _add_panel_tag(ax: plt.Axes, tag: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["dark_text"],
    )


def _apply_stix_log_formatter(ax: plt.Axes, axis: str = "y") -> None:
    """以纯 STIX 数学体格式化对数刻度，避免 LogFormatterMathtext 调用 \\mathdefault 触发中文字体缺 U+2212 告警。"""
    def _fmt(val: float, _pos: int) -> str:
        if val <= 0:
            return ""
        exp_f = math.log10(val)
        exp_i = int(round(exp_f))
        if abs(exp_f - exp_i) < 1e-6:
            return rf"$10^{{{exp_i}}}$"
        return ""

    target_axis = ax.yaxis if axis == "y" else ax.xaxis
    target_axis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
    target_axis.set_major_formatter(mticker.FuncFormatter(_fmt))
    target_axis.set_minor_formatter(mticker.NullFormatter())


def _project_2d_manifold(embeddings: np.ndarray, seed: int = 42) -> np.ndarray:
    """优先使用 UMAP 降维至二维；若精简环境未安装 umap-learn，平滑回退至 PCA 二维投影。"""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.shape[1] == 2:
        return arr
    try:
        import umap  # type: ignore

        n_nbrs = max(5, min(15, arr.shape[0] - 1))
        reducer = umap.UMAP(n_neighbors=n_nbrs, min_dist=0.15, random_state=seed)
        return np.asarray(reducer.fit_transform(arr), dtype=np.float64)
    except Exception:
        from sklearn.decomposition import PCA

        return np.asarray(PCA(n_components=2, random_state=seed).fit_transform(arr), dtype=np.float64)


# ==============================================================================
# 图 1：ZeoHGE 整体架构与百万级虚拟筛选工作流示意图（双栏通栏）
# ==============================================================================

def plot_fig1_architecture_workflow(
    output_dir: PathLike,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
) -> Dict[str, str]:
    """绘制图 1：ZeoHGE 整体架构与百万级虚拟季铵盐筛选工作流矢量示意图。"""
    setup_journal_style()
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 9.9 * CM_TO_INCH))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 58.0)
    ax.axis("off")

    text_black = PALETTE["dark_text"]

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        facecolor: str,
        header_facecolor: str,
        edgecolor: str,
        header_h: float = 5.4,
        title_fs: float = 7.7,
        body_fs: float = 7.0,
    ) -> None:
        outer_fill = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
            facecolor=facecolor, edgecolor="none", zorder=2,
        )
        ax.add_patch(outer_fill)
        header_rect = patches.Rectangle(
            (x, y + h - header_h), w, header_h,
            facecolor=header_facecolor, edgecolor="none", zorder=2.5,
        )
        header_rect.set_clip_path(outer_fill)
        ax.add_patch(header_rect)
        ax.plot(
            [x, x + w], [y + h - header_h, y + h - header_h],
            color=edgecolor, linewidth=0.75, zorder=3,
        )
        outer_edge = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
            facecolor="none", edgecolor=edgecolor, linewidth=1.15, zorder=3.5,
        )
        ax.add_patch(outer_edge)
        ax.text(
            x + w / 2.0, y + h - header_h / 2.0, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=text_black, zorder=4,
        )
        ax.text(
            x + w / 2.0, y + (h - header_h) / 2.0, body,
            ha="center", va="center", fontsize=body_fs, linespacing=1.48,
            color=text_black, zorder=4,
        )

    def _arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
        arr = patches.FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=1.15, color=color, mutation_scale=1.0, zorder=5,
        )
        ax.add_patch(arr)

    # 上排：(a) -> (b) -> (c) ZeoHGE 模型核心架构
    _box(
        1.5, 30.8, 29.5, 25.6,
        "(a) 最小镜像周期性异质图",
        "单胞周期边界 (无超胞扩建)\n"
        r"$d_{ij}=\min_{\mathbf{n}\in\{-1,0,1\}^3}\|\mathbf{x}_j-\mathbf{x}_i+\mathbf{n}\mathbf{L}\|_2$"
        "\n\n5 类相态角色 + 电性先验\n"
        r"$\mathrm{Host}$-$\mathrm{Si/O},\ \mathrm{Guest}$-$\mathrm{N^+/Heavy/H}$"
        "\nRDKit Gasteiger 电荷与杂化态",
        facecolor="#F4F8FC",
        header_facecolor="#D6E5F3",
        edgecolor=PALETTE["deep_blue"],
    )

    _box(
        34.8, 30.8, 30.2, 25.6,
        "(b) 四通道主客体解耦编码器",
        "5 阶包络球贝塞尔基 ($M=32$)\n"
        r"$+\ \mathrm{vdW}\ (\tanh(d_0/d)^6,\ \tanh(d_0/d)^{12})$"
        "\n\n四通道解耦注意力 + SwiGLU\n"
        r"$\mathrm{HH/GG}\ (5.0\,\mathring{\mathrm{A}}),\ \mathrm{HG/GH}\ (8.0\,\mathring{\mathrm{A}})$"
        "\n客体原子级广延读出 " + r"$\varepsilon_g \rightarrow E_k$",
        facecolor="#F7F6FC",
        header_facecolor="#E3E1F4",
        edgecolor=PALETTE["violet"],
    )

    _box(
        68.8, 30.8, 29.7, 25.6,
        "(c) 碰撞惩罚玻尔兹曼多构象池化",
        "",
        facecolor="#F1FAF7",
        header_facecolor="#D1EFE5",
        edgecolor=PALETTE["emerald"],
        title_fs=7.5,
        body_fs=6.85,
    )
    ax.text(
        68.8 + 29.7 / 2.0, 46.8,
        "同一 (分子筛, OSDA) $K$ 构象集合\n"
        r"空间碰撞惩罚项 $s_k \leq 0$"
        "\n可学习逆温度 " + r"$\beta=\beta_{\min}+\mathrm{Softplus}(\tilde{\beta})$",
        ha="center", va="center", fontsize=6.85, linespacing=1.45,
        color=text_black, zorder=4,
    )
    ax.text(
        68.8 + 29.7 / 2.0, 38.6,
        r"$w_k=\mathrm{Softmax}(-\beta E_k + s_k)$",
        ha="center", va="center", fontsize=6.85, color=text_black, zorder=4,
    )
    ax.text(
        68.8 + 29.7 / 2.0, 34.0,
        r"$\hat{E}_{\mathrm{eff}}=\sum_{k=1}^K w_k E_k$",
        ha="center", va="center", fontsize=6.85, color=text_black, zorder=4,
    )

    _arrow(31.4, 43.6, 34.4, 43.6, PALETTE["deep_blue"])
    _arrow(65.4, 43.6, 68.4, 43.6, PALETTE["violet"])

    # 下排：(d) 百万级虚拟季铵盐分子库三阶漏斗筛选与 GULP 6.2 力场验证流程
    outer_d_fill = patches.FancyBboxPatch(
        (1.5, 1.6), 97.0, 23.6, boxstyle="round,pad=0.0,rounding_size=1.4",
        facecolor="#FFFBF6", edgecolor="none", zorder=2,
    )
    ax.add_patch(outer_d_fill)
    header_d_h = 4.5
    header_d_rect = patches.Rectangle(
        (1.5, 1.6 + 23.6 - header_d_h), 97.0, header_d_h,
        facecolor="#FCE8D5", edgecolor="none", zorder=2.5,
    )
    header_d_rect.set_clip_path(outer_d_fill)
    ax.add_patch(header_d_rect)
    ax.plot(
        [1.5, 98.5], [1.6 + 23.6 - header_d_h, 1.6 + 23.6 - header_d_h],
        color=PALETTE["coral_red"], linewidth=0.75, zorder=3,
    )
    outer_d_edge = patches.FancyBboxPatch(
        (1.5, 1.6), 97.0, 23.6, boxstyle="round,pad=0.0,rounding_size=1.4",
        facecolor="none", edgecolor=PALETTE["coral_red"], linewidth=1.15, zorder=3.5,
    )
    ax.add_patch(outer_d_edge)
    ax.text(
        3.5, 1.6 + 23.6 - header_d_h / 2.0,
        "(d) 百万级虚拟季铵盐分子库三阶漏斗筛选与 GULP 6.2 力场验证流程",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=text_black, zorder=4,
    )

    stages = [
        (
            3.4, 3.4, 21.2, 15.2,
            "理化与孔腔尺寸初筛",
            "虚拟季铵盐库 (213.4 万)\nSA $\\leq 3.8$，占据率 $0.45\\sim 0.82$\n初筛留存 3,197 个候选",
        ),
        (
            27.4, 3.4, 21.2, 15.2,
            "多构象分子对接",
            "AEI 与 CHA 双目标晶相\nVOID 周期孔道对接\n每配对生成 $K=8$ 未优化构象",
        ),
        (
            51.4, 3.4, 21.2, 15.2,
            "ZeoHGE 双相选择性精排",
            "多构象并行 GPU 评估\n相选择性 $\\Delta \\hat{E}_{\\mathrm{sel}}$ 帕累托前沿\n新颖度 $S_{\\max}<0.55$ 选 Top 60",
        ),
        (
            75.4, 3.4, 21.2, 15.2,
            "GULP 6.2 结构优化验证",
            "Dreiding 力场结构优化\n$240\\,\\mathrm{s}$ 超时守护与增量落盘\n优选 Top 6 候选分子",
        ),
    ]
    for sx, sy, sw, sh, stitle, sbody in stages:
        _box(
            sx, sy, sw, sh, stitle, sbody,
            facecolor="#FFFFFF",
            header_facecolor="#F7E9DB",
            edgecolor="#D8B498",
            header_h=3.9,
            title_fs=7.2,
            body_fs=6.55,
        )

    _arrow(24.9, 10.8, 27.1, 10.8, PALETTE["coral_red"])
    _arrow(48.9, 10.8, 51.1, 10.8, PALETTE["coral_red"])
    _arrow(72.9, 10.8, 75.1, 10.8, PALETTE["coral_red"])
    # 从模型 (c) 底部清晰连入 (d) 中 ZeoHGE 双相选择性精排（完全避开 (d) 标题文字）
    _arrow(83.6, 30.6, 66.8, 18.8, PALETTE["emerald"])

    return save_publication_figure(fig, output_dir, "fig1_architecture_workflow", formats=formats, dpi=dpi)


# ==============================================================================
# 图 2：OSDB 基准集与分布外（OOD）泛化性能对比图（双栏 2×2 组合图）
# ==============================================================================

def plot_fig2_benchmark_ood(
    random_y_true: Sequence[float],
    random_y_pred: Sequence[float],
    scaffold_df: pd.DataFrame,
    zeolite_errors: Dict[str, Sequence[float]],
    external_spearman_df: pd.DataFrame,
    output_dir: PathLike,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
    bar_ylabel: Optional[str] = None,
    spearman_xlabel: Optional[str] = None,
) -> Dict[str, str]:
    """绘制图 2：(a) 未见拓扑核密度回归；(b) MAE/RMSE 分组柱状图；(c) 绝对误差小提琴图；(d) Spearman ρ。"""
    setup_journal_style()
    text_black = PALETTE["dark_text"]
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 14.5 * CM_TO_INCH))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.42)

    # --- (a) 未见分子筛拓扑核密度散点 + 边际直方图 ---
    inner_a = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[0, 0],
        width_ratios=[4.5, 1.0], height_ratios=[1.0, 4.5], wspace=0.04, hspace=0.04,
    )
    ax_a = fig.add_subplot(inner_a[1, 0])
    ax_top = fig.add_subplot(inner_a[0, 0], sharex=ax_a)
    ax_right = fig.add_subplot(inner_a[1, 1], sharey=ax_a)

    yt = np.asarray(random_y_true, dtype=np.float64)
    yp = np.asarray(random_y_pred, dtype=np.float64)
    if yt.size >= 10:
        try:
            kde_vals = gaussian_kde(np.vstack([yt, yp]))(np.vstack([yt, yp]))
            order = np.argsort(kde_vals)
            yt_s, yp_s, z_s = yt[order], yp[order], kde_vals[order]
        except Exception:
            yt_s, yp_s, z_s = yt, yp, np.ones_like(yt)
    else:
        yt_s, yp_s, z_s = yt, yp, np.ones_like(yt)

    lo = float(min(np.min(yt), np.min(yp))) - 8.0
    hi = float(max(np.max(yt), np.max(yp))) + 8.0
    ax_a.scatter(yt_s, yp_s, c=z_s, cmap="Blues", s=8, alpha=0.82, edgecolors="none", rasterized=True)
    ax_a.plot([lo, hi], [lo, hi], "--", color=PALETTE["coral_red"], linewidth=1.1, label=r"$y=x$")
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_xlabel(r"力场结构优化结合能 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_a.set_ylabel(r"模型预测结合能 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_a.grid(True, alpha=0.45)

    m_val, r_val, r2_val, rho_val = mae(yt, yp), rmse(yt, yp), r2_score(yt, yp), spearman_rho(yt, yp)
    ax_a.text(
        0.04, 0.96,
        f"MAE = {m_val:.2f}\nRMSE = {r_val:.2f}\n" + r"$R^2$" + f" = {r2_val:.4f}\n" + r"$\rho$" + f" = {rho_val:.4f}",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=7.0, color=text_black,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["light_gray"], alpha=0.92),
    )

    ax_top.hist(yt, bins=24, color=PALETTE["steel"], alpha=0.65, edgecolor="none")
    ax_top.axis("off")
    ax_right.hist(yp, bins=24, orientation="horizontal", color=PALETTE["deep_blue"], alpha=0.65, edgecolor="none")
    ax_right.axis("off")
    _add_panel_tag(ax_top, "(a)", x=-0.22, y=1.34)

    # --- (b) 未见分子筛拓扑各模型 MAE / RMSE 分组柱状图 ---
    ax_b = fig.add_subplot(outer[0, 1])
    models_b = scaffold_df["model"].astype(str).tolist()
    x_b = np.arange(len(models_b))
    w_b = 0.34
    mae_b = scaffold_df["mae_osda"].to_numpy(dtype=np.float64)
    rmse_b = scaffold_df["rmse_osda"].to_numpy(dtype=np.float64)

    bar_colors_mae = [PALETTE["coral_red"] if "HGE" in m else PALETTE["deep_blue"] for m in models_b]
    bar_colors_rmse = ["#F2A365" if "HGE" in m else "#8FAADC" for m in models_b]

    bars1 = ax_b.bar(x_b - w_b / 2, mae_b, width=w_b, color=bar_colors_mae, label="MAE")
    ax_b.bar(x_b + w_b / 2, rmse_b, width=w_b, color=bar_colors_rmse, label="RMSE")
    for bar, val in zip(bars1, mae_b):
        ax_b.text(
            bar.get_x() + bar.get_width() - 0.02, val + 0.35, f"{val:.2f}",
            ha="right", va="bottom", fontsize=5.6, color=text_black,
        )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(models_b, rotation=32, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax_b.set_xlim(-0.68, len(models_b) - 0.32)
    ax_b.set_ylabel(bar_ylabel or r"未见拓扑测试误差 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_b.set_ylim(0, float(np.max(rmse_b)) * 1.18)
    ax_b.grid(True, axis="y", alpha=0.45)
    ax_b.legend(loc="upper right", frameon=True)
    _add_panel_tag(ax_b, "(b)", x=-0.18, y=1.06)

    # --- (c) 未见分子筛拓扑绝对误差分布小提琴 + 箱线图 ---
    ax_c = fig.add_subplot(outer[1, 0])
    z_names = list(zeolite_errors.keys())
    z_arrays = [np.abs(np.asarray(zeolite_errors[k], dtype=np.float64)) for k in z_names]
    pos_c = np.arange(1, len(z_names) + 1)

    parts = ax_c.violinplot(z_arrays, positions=pos_c, widths=0.65, showmeans=False, showextrema=False)
    for idx_v, (body, name) in enumerate(zip(parts["bodies"], z_names)):
        col = PALETTE["coral_red"] if "HGE" in name else PALETTE_CYCLE[idx_v % len(PALETTE_CYCLE)]
        body.set_facecolor(col)
        body.set_edgecolor(text_black)
        body.set_alpha(0.55)
        body.set_linewidth(0.7)

    # 叠加中位数与四分位距条
    for idx_v, arr in enumerate(z_arrays):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_c.plot([pos_c[idx_v], pos_c[idx_v]], [q25, q75], color=text_black, linewidth=2.2)
        ax_c.scatter([pos_c[idx_v]], [med], color="white", edgecolor=text_black, s=18, zorder=4)

    ax_c.set_xticks(pos_c)
    ax_c.set_xticklabels(z_names, rotation=32, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax_c.set_ylabel(r"未见拓扑绝对误差 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_c.grid(True, axis="y", alpha=0.45)
    _add_panel_tag(ax_c, "(c)", x=-0.18, y=1.06)

    # --- (d) 未见拓扑排序相关系数 Spearman ρ 横向条形对比图 ---
    ax_d = fig.add_subplot(outer[1, 1])
    ext_sorted = external_spearman_df.sort_values("spearman_rho", ascending=True).reset_index(drop=True)
    y_d = np.arange(len(ext_sorted))
    rho_vals = ext_sorted["spearman_rho"].to_numpy(dtype=np.float64)
    ext_names = ext_sorted["model"].astype(str).tolist()
    d_colors = [PALETTE["coral_red"] if "HGE" in m else PALETTE["deep_blue"] for m in ext_names]

    bars_d = ax_d.barh(y_d, rho_vals, height=0.62, color=d_colors, alpha=0.9)
    for bar, v in zip(bars_d, rho_vals):
        ax_d.text(
            v + 0.014, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}",
            va="center", ha="left", fontsize=7.0, color=text_black,
        )
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(ext_names, fontsize=7.2)
    ax_d.set_xlim(0.0, max(1.16, float(np.max(rho_vals)) + 0.16))
    ax_d.set_xlabel(spearman_xlabel or r"未见拓扑排序相关系数 Spearman $\rho$", color=text_black)
    ax_d.grid(True, axis="x", alpha=0.45)
    _add_panel_tag(ax_d, "(d)", x=-0.22, y=1.06)

    return save_publication_figure(fig, output_dir, "fig2_benchmark_ood", formats=formats, dpi=dpi)


# ==============================================================================
# 图 3：关键模块消融实验与特征表征流形分析（双栏 1×3 组合图）
# ==============================================================================

def plot_fig3_ablation_and_manifold(
    ablation_df: pd.DataFrame,
    cell_embeddings: np.ndarray,
    guest_embeddings: np.ndarray,
    energies: Sequence[float],
    output_dir: PathLike,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
    label_primary: str = "结构优化单构象",
    label_secondary: str = "未优化多构象集",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Dict[str, str]:
    """绘制图 3：(a) 模块消融误差曲线；(b) 全晶胞平均池化 UMAP；(c) 客体界面读出 UMAP。"""
    setup_journal_style()
    text_black = PALETTE["dark_text"]
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 7.6 * CM_TO_INCH))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.48, 1.0, 1.0], wspace=0.38)

    # (a) 消融阶梯误差曲线
    ax_a = fig.add_subplot(gs[0, 0])
    labels = ablation_df["variant"].astype(str).tolist()
    x = np.arange(len(labels))
    mae_rand = ablation_df["random_mae"].to_numpy(dtype=np.float64)
    mae_ood = ablation_df["ood_mae"].to_numpy(dtype=np.float64)

    ax_a.plot(x, mae_rand, "-o", color=PALETTE["deep_blue"], linewidth=1.4, markersize=4.6, label=label_primary, zorder=3)
    ax_a.plot(x, mae_ood, "-s", color=PALETTE["coral_red"], linewidth=1.4, markersize=4.6, label=label_secondary, zorder=4)

    # 标注相对基础模型的误差变化率（显式 +/- 符号，杜绝双负号并规避折线与圆点遮挡）
    base_ood = max(float(mae_ood[0]), 1e-6)
    for i in range(1, len(labels)):
        delta = (float(mae_ood[i]) - base_ood) / base_ood * 100.0
        lbl_txt = f"{delta:+.1f}%"
        is_last = i == len(labels) - 1
        # 当蓝线明显高于橙线（如 +多构象均值 交汇处）或处于局部谷底时，向下偏移标注在橙色方块下方
        blue_above_orange = (mae_rand[i] - mae_ood[i]) > 2.0
        is_local_valley = (0 < i < len(labels) - 1) and (mae_ood[i] < mae_ood[i - 1]) and (mae_ood[i] < mae_ood[i + 1])
        is_down_slope = (0 < i < len(labels) - 1) and (mae_ood[i] < mae_ood[i - 1]) and (mae_ood[i] > mae_ood[i + 1])
        if blue_above_orange:
            xytext, va = (0, -8), "top"
        elif is_local_valley:
            xytext, va = (0, -9), "top"
        elif is_down_slope:
            xytext, va = (13, 5), "bottom"
        elif is_last:
            xytext, va = (2, 11), "bottom"
        else:
            xytext, va = (0, 6), "bottom"

        ax_a.annotate(
            lbl_txt,
            xy=(x[i], mae_ood[i]),
            xytext=xytext,
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=6.4,
            color=text_black,
            fontweight="bold" if is_last else "normal",
            zorder=5,
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, rotation=28, ha="right", rotation_mode="anchor", fontsize=6.9)
    ax_a.set_xlim(-0.35, len(labels) - 0.25)
    ax_a.set_ylabel(r"测试集 MAE / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_a.set_ylim(-5.0, max(94.0, float(np.max(mae_ood)) * 1.38))
    ax_a.set_yticks([0, 20, 40, 60, 80])
    ax_a.grid(True, alpha=0.45)
    ax_a.legend(loc="upper right", fontsize=6.8, framealpha=0.95)
    _add_panel_tag(ax_a, "(a)", x=-0.18, y=1.05)

    # (b) & (c) 二维 UMAP 特征流形着色对比（支持直接传入二维坐标或高维特征）
    e_arr = np.asarray(energies, dtype=np.float64)
    proj_cell = _project_2d_manifold(cell_embeddings, seed=42)
    proj_guest = _project_2d_manifold(guest_embeddings, seed=42)
    c_vmin = float(np.percentile(e_arr, 2)) if vmin is None else float(vmin)
    c_vmax = float(np.percentile(e_arr, 98)) if vmax is None else float(vmax)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(proj_cell[:, 0], proj_cell[:, 1], c=e_arr, cmap="viridis_r", vmin=c_vmin, vmax=c_vmax, s=11, alpha=0.82, edgecolors="none")
    ax_b.set_title("全晶胞平均池化特征", fontsize=7.9, pad=6, color=text_black)
    ax_b.set_xlabel("池化特征 UMAP 维度 1", fontsize=7.6, color=text_black)
    ax_b.set_ylabel("池化特征 UMAP 维度 2", fontsize=7.6, color=text_black)
    ax_b.grid(True, alpha=0.3)
    _add_panel_tag(ax_b, "(b)", x=-0.22, y=1.05)

    ax_c = fig.add_subplot(gs[0, 2])
    sc = ax_c.scatter(proj_guest[:, 0], proj_guest[:, 1], c=e_arr, cmap="viridis_r", vmin=c_vmin, vmax=c_vmax, s=11, alpha=0.82, edgecolors="none")
    ax_c.set_title("客体界面读出池化特征", fontsize=7.9, pad=6, color=text_black)
    ax_c.set_xlabel("池化特征 UMAP 维度 1", fontsize=7.6, color=text_black)
    ax_c.set_ylabel("")
    ax_c.grid(True, alpha=0.3)
    _add_panel_tag(ax_c, "(c)", x=-0.18, y=1.05)

    cbar = fig.colorbar(sc, ax=[ax_b, ax_c], fraction=0.036, pad=0.04)
    cbar.set_label(r"结合能 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", fontsize=7.5, color=text_black)
    cbar.ax.tick_params(labelsize=7.0, colors=text_black)
    cbar.outline.set_edgecolor(text_black)

    return save_publication_figure(fig, output_dir, "fig3_ablation_and_manifold", formats=formats, dpi=dpi)


# ==============================================================================
# 图 4：多构象系综聚合抗噪性能与构象采样数 K 敏感性分析（双栏 1×3）
# ==============================================================================

def plot_fig4_ensemble_and_k_sensitivity(
    pose_example: Dict[str, Any],
    k_curve_df: pd.DataFrame,
    beta_history: Sequence[Tuple[int, float]],
    clash_df: pd.DataFrame,
    output_dir: PathLike,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
) -> Dict[str, str]:
    """绘制图 4：(a) 单体系多构象能量与玻尔兹曼权重；(b) MAE 随 K 变化阴影曲线；(c) 空间碰撞惩罚与 β 轨迹。"""
    setup_journal_style()
    text_black = PALETTE["dark_text"]
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 7.0 * CM_TO_INCH))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.02, 1.04, 1.06], wspace=0.58)

    # --- (a) 单配对未优化候选构象离散分布与玻尔兹曼权重 ---
    ax_a = fig.add_subplot(gs[0, 0])
    e_poses = np.asarray(pose_example["pose_energies"], dtype=np.float64)
    w_poses = np.asarray(pose_example["pose_weights"], dtype=np.float64)
    e_true = float(pose_example["true_gulp_energy"])
    clash_flags = np.asarray(pose_example.get("is_clash", [False] * len(e_poses)), dtype=bool)
    x_p = np.arange(1, len(e_poses) + 1)

    valid_mask = ~clash_flags
    if np.any(valid_mask):
        ax_a.bar(x_p[valid_mask], e_poses[valid_mask], width=0.56, color=PALETTE["steel"], alpha=0.86, label="合理候选构象")
    if np.any(clash_flags):
        ax_a.bar(x_p[clash_flags], e_poses[clash_flags], width=0.56, color=PALETTE["coral_red"], alpha=0.86, label="空间碰撞构象")
    ax_a.axhline(e_true, color=PALETTE["emerald"], linestyle="--", linewidth=1.2, label="力场基准真值")
    ax_a.set_xticks(x_p)
    ax_a.set_xlabel("未优化候选构象编号", color=text_black)
    ax_a.set_ylabel(r"结合能 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black, labelpad=2.5)
    e_min_all = min(float(np.min(e_poses)), e_true)
    e_max_all = max(float(np.max(e_poses)), 0.0)
    ax_a.set_ylim(e_min_all - 10.0, e_max_all + 52.0)
    ax_a.grid(True, axis="y", alpha=0.4)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color(text_black)
    ax_a2.plot(x_p, w_poses, "-o", color=PALETTE["deep_blue"], linewidth=1.3, markersize=4.0, label=r"玻尔兹曼权重 $w_k$")
    ax_a2.set_ylabel(r"玻尔兹曼权重 $w_k$", color=text_black, labelpad=3.0)
    ax_a2.set_ylim(-0.04, max(1.52, float(np.max(w_poses)) * 1.55))
    ax_a2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a2.tick_params(axis="y", colors=text_black)

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    leg_a = ax_a.legend(
        h1 + h2, l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.99),
        fontsize=5.8,
        framealpha=0.96,
        borderpad=0.35,
        handlelength=1.6,
        labelspacing=0.28,
    )
    leg_a.set_zorder(10)
    _add_panel_tag(ax_a, "(a)", x=-0.26, y=1.05)

    # --- (b) MAE 随构象采样数 K 变化曲线（含 ±1σ 阴影带） ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_map = {
        "Single-Random": (PALETTE["slate"], "--", "^"),
        "Min-Pool": (PALETTE["coral_red"], "-.", "v"),
        "Mean-Pool": (PALETTE["amber"], ":", "s"),
        "DeepSets-Attn": (PALETTE["violet"], "-", "D"),
        "Boltzmann-LSE": (PALETTE["steel"], "-", "o"),
        "Boltzmann-Gate": (PALETTE["deep_blue"], "-", "o"),
        "ZeoHGE (Full)": (PALETTE["deep_blue"], "-", "o"),
    }
    for method_name, grp in k_curve_df.groupby("method", sort=False):
        m_disp = str(method_name).replace("Boltzmann-Gate (Ours)", "ZeoHGE (Full)")
        grp_s = grp.sort_values("k")
        ks = grp_s["k"].to_numpy(dtype=np.float64)
        mu = grp_s["mae_mean"].to_numpy(dtype=np.float64)
        sd = grp_s["mae_std"].to_numpy(dtype=np.float64)
        col, ls, mk = style_map.get(m_disp, (PALETTE["steel"], "-", "o"))
        lw = 1.6 if ("ZeoHGE" in m_disp or "Gate" in m_disp) else 1.05
        ax_b.plot(ks, mu, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=3.8, label=m_disp)
        ax_b.fill_between(ks, mu - sd, mu + sd, color=col, alpha=0.14)

    ax_b.set_xticks(sorted(k_curve_df["k"].unique().tolist()))
    ax_b.set_xlabel(r"构象采样数 $K$", color=text_black)
    ax_b.set_ylabel(r"未优化构象集 MAE / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black, labelpad=2.5)
    ax_b.set_ylim(1.8, float(k_curve_df["mae_mean"].max()) * 1.18)
    ax_b.grid(True, alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=5.9, framealpha=0.95, borderpad=0.35, labelspacing=0.28)
    _add_panel_tag(ax_b, "(b)", x=-0.26, y=1.05)

    # --- (c) 空间碰撞惩罚项对冲突构象抑制散点图 + β 收敛轨迹插图 ---
    ax_c = fig.add_subplot(gs[0, 2])
    d_min = clash_df["d_min_hg"].to_numpy(dtype=np.float64)
    s_k = clash_df["clash_score"].to_numpy(dtype=np.float64)
    clash_thresh = 1.85
    is_cl = d_min < clash_thresh
    ax_c.scatter(
        d_min[~is_cl], s_k[~is_cl],
        color=PALETTE["emerald"], s=14, alpha=0.72,
        label=r"合理构象 ($d_{\min}\geq 1.85\,\mathring{\mathrm{A}}$)", zorder=2,
    )
    ax_c.scatter(
        d_min[is_cl], s_k[is_cl],
        color=PALETTE["coral_red"], s=16, alpha=0.85, marker="x",
        label=r"空间碰撞 ($d_{\min}<1.85\,\mathring{\mathrm{A}}$)", zorder=2,
    )
    ax_c.axvline(clash_thresh, color=PALETTE["coral_red"], linestyle="--", linewidth=0.95, zorder=2.5)
    ax_c.set_xlim(0.42, 2.96)
    ax_c.set_ylim(-50.0, 2.5)
    ax_c.set_xlabel(r"主客体最短距离 $d_{\min}$ / $\mathring{\mathrm{A}}$", color=text_black)
    ax_c.set_ylabel(r"空间碰撞惩罚项 $s_k$", color=text_black, labelpad=2.5)
    ax_c.grid(True, alpha=0.4)
    leg_c = ax_c.legend(loc="lower right", fontsize=5.7, framealpha=0.96, borderpad=0.32, handletextpad=0.4)
    leg_c.set_zorder(8)

    # 内嵌小图置于完全无散点遮挡的右下空白区，外围衬不透明纯白底框
    if len(beta_history) >= 2:
        inset_bg = patches.FancyBboxPatch(
            (0.49, 0.20), 0.49, 0.39,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            transform=ax_c.transAxes,
            facecolor="white",
            edgecolor=PALETTE["light_gray"],
            linewidth=0.65,
            alpha=1.0,
            zorder=5,
        )
        ax_c.add_patch(inset_bg)
        ax_in = ax_c.inset_axes([0.64, 0.31, 0.33, 0.26], zorder=6)
        ep_arr = [p[0] for p in beta_history]
        b_arr = [p[1] for p in beta_history]
        ax_in.plot(ep_arr, b_arr, "-", color=PALETTE["deep_blue"], linewidth=1.15)
        ax_in.set_xlabel("Epoch", fontsize=5.6, labelpad=1.0, color=text_black)
        ax_in.set_ylabel(r"$\beta$", fontsize=6.0, labelpad=1.0, color=text_black)
        ax_in.set_xticks([2, 4, 6, 8])
        ax_in.tick_params(labelsize=5.2, length=2.0, colors=text_black, pad=1.5)
        ax_in.grid(True, alpha=0.35)
        ax_in.set_facecolor("white")
        for sp in ax_in.spines.values():
            sp.set_color(text_black)
            sp.set_linewidth(0.6)

    _add_panel_tag(ax_c, "(c)", x=-0.26, y=1.05)

    return save_publication_figure(fig, output_dir, "fig4_ensemble_and_k_sensitivity", formats=formats, dpi=dpi)


# ==============================================================================
# 图 5（原图 6）：百万级虚拟季铵盐分子库漏斗筛选全景与化学空间映射（双栏 2×2）
# ==============================================================================

def plot_fig5_screening_funnel_and_pareto(
    funnel_df: pd.DataFrame,
    chem_space_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    output_dir: PathLike,
    industrial_refs: Optional[List[Dict[str, Any]]] = None,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
) -> Dict[str, str]:
    """绘制图 5：(a) 漏斗数量衰减与耗时；(b) V_mol-SA 化学空间；(c) AEI vs CHA 双相竞争散点；(d) 新颖度分布。"""
    setup_journal_style()
    text_black = PALETTE["dark_text"]
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 14.2 * CM_TO_INCH))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.54, hspace=0.40)

    # --- (a) 三阶漏斗筛选数量衰减与计算耗时对数对比 ---
    ax_a = fig.add_subplot(gs[0, 0])
    stage_rename = {
        "Stage1 初筛": "理化与孔腔初筛",
        "Stage2 精排": "多构象模型精排",
        "Stage3 GULP": "力场结构优化",
    }
    st_names = [stage_rename.get(str(s), str(s)) for s in funnel_df["stage"].tolist()]
    counts = funnel_df["count"].to_numpy(dtype=np.float64)
    hours = funnel_df["elapsed_hours"].to_numpy(dtype=np.float64)
    x_a = np.arange(len(st_names))

    bars_a = ax_a.bar(x_a, counts, width=0.52, color=PALETTE["deep_blue"], alpha=0.88, label="留存分子数")
    ax_a.set_yscale("log")
    _apply_stix_log_formatter(ax_a, axis="y")
    ax_a.set_ylim(1.0, float(np.max(counts)) * 6.5)
    for bar, cnt in zip(bars_a, counts):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0, cnt * 1.32, f"{int(cnt):,}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=text_black,
        )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(st_names, rotation=22, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax_a.set_ylabel("留存候选分子数 (对数尺度)", color=text_black)
    ax_a.grid(True, axis="y", alpha=0.4)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color(text_black)
    ax_a2.plot(x_a, hours, "-s", color=PALETTE["coral_red"], linewidth=1.3, markersize=4.5, label="阶段耗时 (h)")
    ax_a2.set_ylabel("阶段计算耗时 / h", color=text_black, labelpad=3.0)
    ax_a2.tick_params(axis="y", colors=text_black)
    _add_panel_tag(ax_a, "(a)", x=-0.22, y=1.06)

    # --- (b) V_mol - SA Score 二维化学空间联合分布 ---
    ax_b = fig.add_subplot(gs[0, 1])
    for src_key, col, mk, sz, alp, lbl in (
        ("ZeoBind_2M", PALETTE["light_gray"], "o", 8, 0.55, "虚拟季铵盐库抽样"),
        ("OSDB", PALETTE["steel"], "^", 16, 0.72, "已知 OSDB 模板剂"),
        ("Top60", PALETTE["coral_red"], "o", 24, 0.92, "筛选优选候选"),
    ):
        sub = chem_space_df[chem_space_df["source"] == src_key]
        if not sub.empty:
            ax_b.scatter(
                sub["vdw_volume_ang3"], sub["sa_score"],
                c=col, marker=mk, s=sz, alpha=alp, edgecolors="none" if src_key == "ZeoBind_2M" else "white",
                linewidths=0.4, label=lbl,
            )
    ax_b.axhline(3.8, color=PALETTE["deep_blue"], linestyle="--", linewidth=0.9)
    ax_b.axvspan(142.0, 266.0, color=PALETTE["emerald"], alpha=0.08, label="CHA/AEI 适宜孔容窗")
    ax_b.set_ylim(1.80, 4.30)
    ax_b.set_xlabel(r"分子范德华体积 $V_{\mathrm{mol}}$ / $\mathring{\mathrm{A}}^3$", color=text_black)
    ax_b.set_ylabel("合成可及性评分 (SA 评分)", color=text_black)
    ax_b.grid(True, alpha=0.4)
    ax_b.legend(loc="upper right", fontsize=6.2, framealpha=0.95)
    _add_panel_tag(ax_b, "(b)", x=-0.20, y=1.06)

    # --- (c) AEI vs CHA 双相竞争结合能散点图（仅绘清晰候选点与对角线，纯黑区域标注零遮挡） ---
    ax_c = fig.add_subplot(gs[1, 0])
    e_cha = pareto_df["e_eff_cha_osda"].to_numpy(dtype=np.float64)
    e_aei = pareto_df["e_eff_aei_osda"].to_numpy(dtype=np.float64)

    ax_c.scatter(
        e_cha, e_aei,
        c=PALETTE["steel"], s=18, alpha=0.82,
        edgecolors="white", linewidths=0.35, label="新颖候选分子", zorder=3,
    )

    lo_c = float(min(np.min(e_cha), np.min(e_aei))) - 14.0
    hi_c = float(max(np.max(e_cha), np.max(e_aei))) + 14.0
    ax_c.plot([lo_c, hi_c], [lo_c, hi_c], ":", color=PALETTE["slate"], linewidth=1.1, label=r"$\Delta\hat{E}_{\mathrm{sel}}=0$", zorder=2)
    ax_c.set_xlim(lo_c, hi_c)
    ax_c.set_ylim(lo_c, hi_c)

    if industrial_refs:
        for ref in industrial_refs:
            ax_c.scatter(
                [ref["e_cha"]], [ref["e_aei"]],
                marker="*", s=95, color=PALETTE["amber"], edgecolor=text_black, linewidth=0.6, zorder=5,
            )
            ax_c.annotate(
                str(ref["name"]), xy=(ref["e_cha"], ref["e_aei"]), xytext=(4, 4),
                textcoords="offset points", fontsize=6.6, fontweight="bold", color=text_black,
            )

    # 上三角 (Ê_CHA < Ê_AEI) 为 CHA 高选择性区，下三角 (Ê_AEI < Ê_CHA) 为 AEI 高选择性区，均置于无散点空白角
    ax_c.text(0.05, 0.64, "CHA 高选择性区", transform=ax_c.transAxes, fontsize=7.0, color=text_black, fontweight="bold")
    ax_c.text(0.56, 0.08, "AEI 高选择性区", transform=ax_c.transAxes, fontsize=7.0, color=text_black, fontweight="bold")
    ax_c.set_xlabel(r"CHA 结合自由能 $\hat{E}_{\mathrm{eff}}^{\mathrm{CHA}}$ / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_c.set_ylabel(r"AEI 结合自由能 $\hat{E}_{\mathrm{eff}}^{\mathrm{AEI}}$ / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_c.grid(True, alpha=0.4)
    ax_c.legend(loc="upper left", fontsize=6.4, framealpha=0.95)
    _add_panel_tag(ax_c, "(c)", x=-0.22, y=1.06)

    # --- (d) 最大 Tanimoto 相似度 S_max 新颖度分布直方图 ---
    ax_d = fig.add_subplot(gs[1, 1])
    smax = pareto_df["tanimoto_smax"].to_numpy(dtype=np.float64)
    counts_h, _, _ = ax_d.hist(smax, bins=20, color=PALETTE["emerald"], alpha=0.75, edgecolor="white", linewidth=0.5)
    ax_d.axvline(0.55, color=PALETTE["coral_red"], linestyle="--", linewidth=1.2, label=r"新颖度阈值 $S_{\max}=0.55$")
    ax_d.set_ylim(0.0, float(np.max(counts_h)) * 1.24)
    ax_d.set_xlabel(r"相对 OSDB 最大 ECFP4 相似度 $S_{\max}$", color=text_black)
    ax_d.set_ylabel("候选分子频数", color=text_black)
    ax_d.grid(True, axis="y", alpha=0.4)
    ax_d.legend(loc="upper right", fontsize=6.6, framealpha=0.95)
    _add_panel_tag(ax_d, "(d)", x=-0.20, y=1.06)

    return save_publication_figure(fig, output_dir, "fig5_screening_funnel_and_pareto", formats=formats, dpi=dpi)


# ==============================================================================
# 图 6（原图 7）：Top 候选新型模板剂的 GULP 6.2 力场验证与优选分子展示（双栏组合图）
# ==============================================================================

def _draw_2d_mol_or_card(ax: plt.Axes, smiles: str, mol_image_path: Optional[PathLike] = None) -> None:
    """优先用 RDKit 绘制清晰二维化学结构式；若本地缺 RDKit 则使用预渲染图片，兜底渲染骨架卡片。"""
    ax.axis("off")
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw

        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            img = Draw.MolToImage(mol, size=(340, 210))
            ax.imshow(img)
            return
    except Exception:
        pass

    if mol_image_path is not None and Path(mol_image_path).exists():
        from PIL import Image

        img = Image.open(mol_image_path)
        ax.imshow(img)
        return

    box = patches.FancyBboxPatch(
        (0.04, 0.14), 0.92, 0.72, boxstyle="round,pad=0.04,rounding_size=0.08",
        transform=ax.transAxes, facecolor="#F5F8FC", edgecolor=PALETTE["steel"], linewidth=0.9,
    )
    ax.add_patch(box)
    wrapped = smiles if len(smiles) <= 24 else (smiles[:22] + "\n" + smiles[22:44])
    ax.text(
        0.5, 0.50, wrapped, transform=ax.transAxes,
        ha="center", va="center", fontsize=6.8, family="monospace", color=PALETTE["dark_text"],
    )


def plot_fig6_gulp_verification_and_top6(
    gulp_df: pd.DataFrame,
    star_candidates: Sequence[Dict[str, Any]],
    speedup_df: pd.DataFrame,
    output_dir: PathLike,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
    sanity_range: Tuple[float, float] = (-350.0, 50.0),
    highlight_stars: bool = True,
) -> Dict[str, str]:
    """绘制图 6：(a) ZeoHGE vs GULP 6.2 力场验证一致性回归；(b) 单复合物评估耗时对比；(c) Top 6 优选分子卡片。"""
    setup_journal_style()
    text_black = PALETTE["dark_text"]
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 15.0 * CM_TO_INCH))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.18], hspace=0.35)

    # 上排：(a) 与 (b)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.25, 1.0], wspace=0.34)
    ax_a = fig.add_subplot(top_gs[0, 0])

    ok_raw = gulp_df[gulp_df["status"] == "ok"].copy() if "status" in gulp_df.columns else gulp_df.copy()
    e_lo, e_hi = float(sanity_range[0]), float(sanity_range[1])
    yt_all = pd.to_numeric(ok_raw["e_bind_gulp_osda"], errors="coerce")
    yp_all = pd.to_numeric(ok_raw["hge_pred_osda"], errors="coerce")
    valid_mask = np.isfinite(yt_all) & np.isfinite(yp_all) & (yt_all >= e_lo) & (yt_all <= e_hi)

    # 防御性剔除对接双分子融合导致的异常装载数行（如 CHA 期望 3 分子被合并为 2）
    if {"n_osda", "zeolite_code"}.issubset(ok_raw.columns):
        expected_load = {"AEI": 4, "CHA": 3}
        n_vals = pd.to_numeric(ok_raw["n_osda"], errors="coerce")
        for zc, exp_n in expected_load.items():
            z_mask = ok_raw["zeolite_code"].astype(str).str.upper() == zc
            if int(z_mask.sum()) >= 3 and int((z_mask & (n_vals.round() == exp_n)).sum()) >= max(2, int(0.5 * z_mask.sum())):
                valid_mask &= (~z_mask) | (n_vals.round() == exp_n)

    ok = ok_raw[valid_mask].copy() if int(valid_mask.sum()) >= 2 else ok_raw[np.isfinite(yt_all) & np.isfinite(yp_all)].copy()
    yt = pd.to_numeric(ok["e_bind_gulp_osda"], errors="coerce").to_numpy(dtype=np.float64)
    yp = pd.to_numeric(ok["hge_pred_osda"], errors="coerce").to_numpy(dtype=np.float64)
    phases = ok["zeolite_code"].astype(str).tolist() if "zeolite_code" in ok.columns else ["AEI"] * len(ok)

    for ph, col, mk in (("AEI", PALETTE["emerald"], "o"), ("CHA", PALETTE["deep_blue"], "s")):
        idx = [i for i, p in enumerate(phases) if p.upper() == ph]
        if idx:
            ax_a.scatter(yt[idx], yp[idx], c=col, marker=mk, s=24, alpha=0.82, edgecolors="white", linewidths=0.4, label=ph)

    star_pts_x, star_pts_y = [], []
    if highlight_stars and star_candidates:
        for st in list(star_candidates)[:6]:
            sx = st.get("e_bind_gulp_osda")
            sy = st.get("hge_pred_osda")
            if sx is not None and sy is not None:
                try:
                    sxf, syf = float(sx), float(sy)
                    if math.isfinite(sxf) and math.isfinite(syf) and (e_lo <= sxf <= e_hi):
                        star_pts_x.append(sxf)
                        star_pts_y.append(syf)
                except (TypeError, ValueError):
                    pass
    if star_pts_x:
        ax_a.scatter(
            star_pts_x, star_pts_y,
            c=PALETTE["amber"], marker="*", s=82, zorder=5,
            edgecolors=text_black, linewidths=0.45, label="Top 6 优选分子",
        )

    all_x = np.concatenate([yt, np.asarray(star_pts_x, dtype=np.float64)]) if star_pts_x else yt
    all_y = np.concatenate([yp, np.asarray(star_pts_y, dtype=np.float64)]) if star_pts_y else yp
    lo = float(min(np.min(all_x), np.min(all_y))) - 10.0
    hi = float(max(np.max(all_x), np.max(all_y))) + 10.0
    ax_a.plot([lo, hi], [lo, hi], "--", color=PALETTE["coral_red"], linewidth=1.1, label=r"$y=x$")

    if yt.size >= 3:
        slope, intercept = np.polyfit(yt, yp, 1)
        xs = np.linspace(lo, hi, 50)
        ax_a.plot(xs, slope * xs + intercept, "-", color=text_black, linewidth=0.9, alpha=0.75)
        ax_a.text(
            0.04, 0.95,
            f"$N$ = {yt.size}\nMAE = {mae(yt, yp):.2f}\nRMSE = {rmse(yt, yp):.2f}\n" + r"$\rho$" + f" = {spearman_rho(yt, yp):.3f}",
            transform=ax_a.transAxes, va="top", ha="left", fontsize=6.8, color=text_black,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["light_gray"], alpha=0.92),
        )

    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_xlabel(r"GULP 6.2 结构优化结合能 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_a.set_ylabel(r"ZeoHGE 预测结合能 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_a.grid(True, alpha=0.45)
    ax_a.legend(loc="lower right", fontsize=6.5, framealpha=0.95)
    _add_panel_tag(ax_a, "(a)", x=-0.18, y=1.06)

    # --- (b) 单复合物评估耗时对数对比（无绿底加速比徽章） ---
    ax_b = fig.add_subplot(top_gs[0, 1])
    method_rename = {
        "GULP 6.2 力场弛豫": "GULP 6.2 结构优化",
        "ZeoHGE (Ours)": "ZeoHGE",
    }
    m_names = [method_rename.get(str(m), str(m)) for m in speedup_df["method"].tolist()]
    t_sec = speedup_df["time_sec_per_complex"].to_numpy(dtype=np.float64)
    x_b = np.arange(len(m_names))
    b_cols = [PALETTE["coral_red"] if "GULP" in m else PALETTE["deep_blue"] for m in m_names]

    bars_b = ax_b.bar(x_b, t_sec, width=0.48, color=b_cols, alpha=0.88)
    ax_b.set_yscale("log")
    _apply_stix_log_formatter(ax_b, axis="y")
    ax_b.set_ylim(float(np.min(t_sec)) * 0.2, float(np.max(t_sec)) * 6.0)
    for bar, tv in zip(bars_b, t_sec):
        lbl = f"{tv:.1f} s" if tv >= 1.0 else f"{tv * 1000.0:.1f} ms"
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0, tv * 1.40, lbl,
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=text_black,
        )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(m_names, rotation=0, ha="center", fontsize=7.4)
    ax_b.set_ylabel("单复合物评估耗时 / s (对数尺度)", color=text_black)
    ax_b.grid(True, axis="y", alpha=0.45)
    _add_panel_tag(ax_b, "(b)", x=-0.20, y=1.06)

    # 下排：(c) 优选 6 个新型季铵盐二维结构与综合指标卡（2×3 网格）
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], wspace=0.14, hspace=0.38)
    stars = list(star_candidates)[:6]
    for idx_s in range(6):
        ax_s = fig.add_subplot(bot_gs[idx_s // 3, idx_s % 3])
        if idx_s == 0:
            _add_panel_tag(ax_s, "(c)", x=-0.20, y=1.18)
        if idx_s >= len(stars):
            ax_s.axis("off")
            continue
        item = stars[idx_s]
        _draw_2d_mol_or_card(ax_s, str(item.get("smiles", "")), mol_image_path=item.get("mol_image_path"))
        mid = str(item.get("mol_id", f"Cand-{idx_s + 1}"))
        ph = str(item.get("zeolite_code", "AEI"))
        eg = float(item.get("e_bind_gulp_osda", 0.0))
        dsel = float(item.get("delta_e_sel", 0.0))
        sa = float(item.get("sa_score", 0.0))
        smax = float(item.get("tanimoto_smax", 0.0))
        ax_s.set_title(
            f"{mid} ({ph})\n"
            + r"$E_{\mathrm{GULP}}$" + f"={eg:.1f}, " + r"$\Delta E$" + f"={dsel:+.1f} | SA={sa:.2f}, " + r"$S_{\max}$" + f"={smax:.2f}",
            fontsize=6.4,
            pad=3,
            color=text_black,
        )

    return save_publication_figure(fig, output_dir, "fig6_gulp_verification_and_top6", formats=formats, dpi=dpi)


# ==============================================================================
# 图 7（原图 5）：原子级结合能分解与主客体孔道空间互补可解释性分析（双栏 1×3）
# ==============================================================================

def plot_fig7_interpretability(
    guest_atoms_df: pd.DataFrame,
    group_contrib_df: pd.DataFrame,
    host_attn_df: pd.DataFrame,
    output_dir: PathLike,
    complex_label: str = r"$\mathrm{AEI + OSDA}$",
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
    bond_segments: Optional[np.ndarray] = None,
    vlim_guest: Optional[float] = None,
    vmin_host: Optional[float] = None,
    vmax_host: Optional[float] = None,
) -> Dict[str, str]:
    """绘制图 7：(a) 客体原子级能量贡献球棍着色；(b) 单 OSDA 官能团贡献拆解；(c) 骨架桥氧跨界注意力分布。"""
    setup_journal_style()
    text_black = PALETTE["dark_text"]
    fig = plt.figure(figsize=(DOUBLE_COL_INCH, 7.2 * CM_TO_INCH))

    # 显式布局坐标，确保 (a) 色条与 (b) 纵轴基团名、(b) 与 (c) 纵轴之间拥有宽敞留白、零重叠
    ax_a = fig.add_axes([0.055, 0.16, 0.210, 0.72])
    cax_a = fig.add_axes([0.273, 0.16, 0.013, 0.72])
    ax_b = fig.add_axes([0.455, 0.16, 0.218, 0.72])
    ax_c = fig.add_axes([0.748, 0.16, 0.192, 0.72])
    cax_c = fig.add_axes([0.948, 0.16, 0.013, 0.72])

    # --- (a) 客体原子能量贡献 ε_g 三维投影球棍着色图 ---
    gx = guest_atoms_df["x"].to_numpy(dtype=np.float64)
    gy = guest_atoms_df["y"].to_numpy(dtype=np.float64)
    gz = guest_atoms_df["z"].to_numpy(dtype=np.float64) if "z" in guest_atoms_df.columns else np.zeros_like(gx)
    eps = guest_atoms_df["eps_g"].to_numpy(dtype=np.float64)
    syms = guest_atoms_df["symbol"].astype(str).tolist()
    coords = np.column_stack([gx, gy, gz])

    if bond_segments is not None and len(bond_segments) > 0:
        for seg in np.asarray(bond_segments, dtype=np.float64):
            ax_a.plot([seg[0], seg[2]], [seg[1], seg[3]], color="#7B8794", linewidth=0.95, zorder=1)
    else:
        n_at = len(syms)
        for i in range(n_at):
            for j in range(i + 1, n_at):
                d_ij = float(np.linalg.norm(coords[i] - coords[j]))
                lim = 1.30 if ("H" in (syms[i], syms[j])) else 1.75
                if 0.5 < d_ij <= lim:
                    ax_a.plot([gx[i], gx[j]], [gy[i], gy[j]], color="#7B8794", linewidth=0.95, zorder=1)

    vlim = float(vlim_guest) if vlim_guest is not None else max(float(np.max(np.abs(eps))), 1.0)
    sizes = [105 if s == "N" else (62 if s != "H" else 26) for s in syms]
    sc_a = ax_a.scatter(
        gx, gy, c=eps, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
        s=sizes, edgecolors=text_black, linewidths=0.55, zorder=3,
    )

    # 优先标注所有 N 原子，对密集投影重叠的 C 原子做 2D 空间去拥挤过滤，并辅以白色描边保证纯黑文字清晰可读
    placed_xy: List[Tuple[float, float]] = []
    halo = [patheffects.withStroke(linewidth=1.5, foreground="white")]
    for i, sym in enumerate(syms):
        if sym == "N":
            ax_a.text(
                gx[i], gy[i], "N", ha="center", va="center",
                fontsize=6.0, fontweight="bold", color=text_black, path_effects=halo, zorder=5,
            )
            placed_xy.append((float(gx[i]), float(gy[i])))
    for i, sym in enumerate(syms):
        if sym == "C":
            xi, yi = float(gx[i]), float(gy[i])
            if all((xi - px) ** 2 + (yi - py) ** 2 >= 0.85 ** 2 for px, py in placed_xy):
                ax_a.text(
                    xi, yi, "C", ha="center", va="center",
                    fontsize=4.6, fontweight="bold", color=text_black, path_effects=halo, zorder=4,
                )
                placed_xy.append((xi, yi))

    ax_a.set_aspect("equal", adjustable="datalim")
    ax_a.set_xlabel(r"$x$ / $\mathring{\mathrm{A}}$", color=text_black)
    ax_a.set_ylabel(r"$y$ / $\mathring{\mathrm{A}}$", color=text_black)
    ax_a.set_title(f"{complex_label} 客体原子贡献", fontsize=7.9, pad=6, color=text_black)
    cbar_a = fig.colorbar(sc_a, cax=cax_a)
    cbar_a.set_label(r"$\varepsilon_g$ / ($\mathrm{kJ\cdot mol^{-1}}$)", fontsize=7.2, color=text_black, labelpad=2.5)
    cbar_a.ax.tick_params(labelsize=6.6, colors=text_black)
    cbar_a.outline.set_edgecolor(text_black)
    _add_panel_tag(ax_a, "(a)", x=-0.24, y=1.05)

    # --- (b) 官能团单分子定量能量贡献拆解条形图（附单原子均值） ---
    g_names = [
        str(n).replace("(N+)", r"($\mathrm{N^+}$)").replace("(N⁺)", r"($\mathrm{N^+}$)")
        for n in group_contrib_df["group"].tolist()
    ]
    g_vals = group_contrib_df["energy_contrib"].to_numpy(dtype=np.float64)
    has_mean = "per_atom_mean" in group_contrib_df.columns
    g_means = group_contrib_df["per_atom_mean"].to_numpy(dtype=np.float64) if has_mean else None
    y_b = np.arange(len(g_names))
    b_cols = [PALETTE["deep_blue"] if v < 0 else PALETTE["coral_red"] for v in g_vals]

    ax_b.barh(y_b, g_vals, height=0.54, color=b_cols, alpha=0.88)
    ax_b.axvline(0.0, color=text_black, linewidth=0.85)
    min_v = float(np.min(g_vals))
    max_v = float(np.max(g_vals))
    # 留足左侧文字空间，确保 "-128.0 (均值 -5.8)" 完整落于图框内且远离左轴线
    x_left = min(min_v * 2.65, -335.0) if has_mean else min_v * 1.32
    x_right = max(8.0, max_v * 1.25)
    ax_b.set_xlim(x_left, x_right)
    if has_mean and x_left <= -300.0:
        ax_b.set_xticks([-300, -200, -100, 0])
    pad_dx = (x_right - x_left) * 0.025
    for idx_g, v in enumerate(g_vals):
        ha = "right" if v < 0 else "left"
        dx = -pad_dx if v < 0 else pad_dx
        if has_mean and g_means is not None and math.isfinite(float(g_means[idx_g])):
            ann = f"{v:.1f} (均值 {g_means[idx_g]:.1f})"
        else:
            ann = f"{v:+.1f}"
        ax_b.text(v + dx, y_b[idx_g], ann, va="center", ha=ha, fontsize=6.0, color=text_black)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(g_names, fontsize=7.0)
    ax_b.set_xlabel(r"基团贡献 / ($\mathrm{kJ\cdot mol^{-1}\ OSDA}$)", color=text_black)
    ax_b.set_title("单分子基团贡献拆解", fontsize=7.9, pad=6, color=text_black)
    ax_b.grid(True, axis="x", alpha=0.4)
    _add_panel_tag(ax_b, "(b)", x=-0.34, y=1.05)

    # --- (c) GH 跨界注意力投射至分子筛骨架桥氧空间热力分布 ---
    hx = host_attn_df["x"].to_numpy(dtype=np.float64)
    hy = host_attn_df["y"].to_numpy(dtype=np.float64)
    hw = host_attn_df["gh_attention"].to_numpy(dtype=np.float64)
    c_vmin_h = float(vmin_host) if vmin_host is not None else float(np.min(hw))
    c_vmax_h = float(vmax_host) if vmax_host is not None else float(np.max(hw))
    sc_c = ax_c.scatter(
        hx, hy, c=hw, cmap="YlOrRd", vmin=c_vmin_h, vmax=c_vmax_h,
        s=22 + 125 * (hw / max(c_vmax_h, 1e-6)),
        edgecolors=text_black, linewidths=0.45, alpha=0.90,
    )
    ax_c.set_aspect("equal", adjustable="datalim")
    ax_c.set_xlabel(r"孔道横截面 $x$ / $\mathring{\mathrm{A}}$", color=text_black)
    ax_c.set_ylabel(r"孔道横截面 $y$ / $\mathring{\mathrm{A}}$", color=text_black)
    ax_c.set_title("骨架桥氧跨界注意力分布", fontsize=7.9, pad=6, color=text_black)
    cbar_c = fig.colorbar(sc_c, cax=cax_c)
    cbar_c.set_label(r"累计 $\bar{\alpha}_{gu}$", fontsize=7.2, color=text_black, labelpad=2.5)
    cbar_c.ax.tick_params(labelsize=6.6, colors=text_black)
    cbar_c.outline.set_edgecolor(text_black)
    _add_panel_tag(ax_c, "(c)", x=-0.24, y=1.05)

    return save_publication_figure(fig, output_dir, "fig7_interpretability", formats=formats, dpi=dpi)


# 兼容旧函数名别名，防止历史脚本导入中断
plot_fig6_screening_funnel_and_pareto = plot_fig5_screening_funnel_and_pareto
plot_fig7_gulp_verification_and_stars = plot_fig6_gulp_verification_and_top6
plot_fig5_interpretability = plot_fig7_interpretability
