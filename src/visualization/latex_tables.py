"""《中国科学：技术科学》中文三线表自动生成与投稿达标核对表工具。

支持将各实验评估 CSV / DataFrame 一键导出为三种出版格式：
1. Markdown 三线表 (.md)
2. LaTeX booktabs 标准中文三线表 (.tex，自动加粗最优指标)
3. Excel 审阅表 (.xlsx，若未装 openpyxl 则自动降级导出 .csv)
同时提供对照组表 1、消融表 2、Top 新型模板剂表 3 与投稿指标线核对函数。
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..utils.colab_sync import atomic_copy_file, atomic_write_text

PathLike = Union[str, Path]


def _escape_latex(text: str) -> str:
    """对普通单元格文本执行安全 LaTeX 转义（保留已包含 $...$ 的数学片段）。"""
    s = str(text)
    if "$" in s:
        return s
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _find_best_row_indices(
    df: pd.DataFrame,
    bold_best_cols: Optional[Dict[str, str]] = None,
) -> Dict[str, set]:
    """根据 'min' / 'max' 方向标记每列最优值所在行号。"""
    best_map: Dict[str, set] = {}
    if not bold_best_cols:
        return best_map
    for col, mode in bold_best_cols.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        if not np.any(finite):
            continue
        best_val = float(np.min(vals[finite]) if mode == "min" else np.max(vals[finite]))
        best_map[col] = {
            int(i) for i in range(len(vals)) if finite[i] and abs(vals[i] - best_val) <= 1e-9
        }
    return best_map


def export_three_line_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    output_dir: PathLike,
    stem: str,
    bold_best_cols: Optional[Dict[str, str]] = None,
    float_formats: Optional[Dict[str, str]] = None,
    note: str = "",
) -> Dict[str, str]:
    """一键导出中文三线表（Markdown + LaTeX booktabs + Excel）。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt_map = float_formats or {}
    best_map = _find_best_row_indices(df, bold_best_cols)

    cols = list(df.columns)

    def _fmt_cell(val: Any, col: str) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "—"
        if isinstance(val, (float, np.floating)):
            fspec = fmt_map.get(col, "{:.3f}")
            return fspec.format(float(val))
        return str(val)

    # 1. Markdown 表格
    md_lines = [
        f"**{caption}**",
        "",
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join(":---" if i == 0 else ":---:" for i in range(len(cols))) + " |",
    ]
    for r_idx, row in df.iterrows():
        cells = []
        for col in cols:
            txt = _fmt_cell(row[col], col)
            if int(r_idx) in best_map.get(col, set()):
                txt = f"**{txt}**"
            cells.append(txt)
        md_lines.append("| " + " | ".join(cells) + " |")
    if note:
        md_lines.extend(["", f"*{note}*"])
    md_path = atomic_write_text(out_dir / f"{stem}.md", "\n".join(md_lines) + "\n")

    # 2. LaTeX booktabs 三线表
    col_spec = "l" + "c" * (len(cols) - 1)
    tex_lines = [
        r"\begin{table*}[htbp]",
        r"  \centering",
        f"  \\caption{{{_escape_latex(caption)}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        "    " + " & ".join(_escape_latex(str(c)) for c in cols) + r" \\",
        r"    \midrule",
    ]
    for r_idx, row in df.iterrows():
        cells = []
        for col in cols:
            txt = _escape_latex(_fmt_cell(row[col], col))
            if int(r_idx) in best_map.get(col, set()):
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        tex_lines.append("    " + " & ".join(cells) + r" \\")
    tex_lines.extend([r"    \bottomrule", r"  \end{tabular}"])
    if note:
        tex_lines.append(f"  \\\\[2pt]\\raggedright\\footnotesize{{{_escape_latex(note)}}}")
    tex_lines.append(r"\end{table*}")
    tex_path = atomic_write_text(out_dir / f"{stem}.tex", "\n".join(tex_lines) + "\n")

    # 3. Excel (.xlsx) 或无 openpyxl 时的 .csv 降级（先写本地临时文件再安全同步至云盘）
    excel_path = out_dir / f"{stem}.xlsx"
    local_tmp_xlsx: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f"{stem}.", suffix=".xlsx", delete=False) as fh:
            local_tmp_xlsx = Path(fh.name)
        df.to_excel(local_tmp_xlsx, index=False, sheet_name="Table")
        atomic_copy_file(local_tmp_xlsx, excel_path, buffer_mb=4)
        tabular_saved = str(excel_path)
    except Exception:
        csv_p = out_dir / f"{stem}.csv"
        atomic_write_text(csv_p, df.to_csv(index=False))
        tabular_saved = str(csv_p)
    finally:
        if local_tmp_xlsx is not None:
            try:
                local_tmp_xlsx.unlink(missing_ok=True)
            except OSError:
                pass

    return {"md": str(md_path), "tex": str(tex_path), "excel": tabular_saved}


def build_table1_benchmark_comparison(
    benchmark_df: pd.DataFrame,
    output_dir: PathLike,
    caption: str = "表 1 各模型在 OSDB 基准划分与分布外（OOD）测试集上的结合能预测性能对比",
    note: str = "注：黑体表示该指标最优值；OSDA 单位为 kJ·mol⁻¹ OSDA，Si 单位为 kJ·mol⁻¹ Si。",
) -> Dict[str, str]:
    """表 1：OSDB 主基准与分布外泛化场景各模型双单位定量性能对比表。"""
    bold_cols = {
        c: ("min" if any(k in c for k in ("MAE", "RMSE")) else "max")
        for c in benchmark_df.columns
        if any(k in c for k in ("MAE", "RMSE", "R²", "ρ"))
    }
    float_formats = {
        c: ("{:.4f}" if any(k in c for k in ("R²", "ρ")) else "{:.3f}")
        for c in benchmark_df.columns
        if any(k in c for k in ("MAE", "RMSE", "R²", "ρ"))
    }
    return export_three_line_table(
        df=benchmark_df,
        caption=caption,
        label="tab:benchmark_ood",
        output_dir=output_dir,
        stem="table1_benchmark_comparison",
        bold_best_cols=bold_cols,
        float_formats=float_formats,
        note=note,
    )


def build_table1b_cross_split_generalization(
    cross_split_df: pd.DataFrame,
    output_dir: PathLike,
) -> Dict[str, str]:
    """附表 1b：HGE-Former 在三大 OSDB 划分与未弛豫多构象场景下的跨场景泛化汇总表。"""
    bold_cols = {
        c: ("min" if any(k in c for k in ("MAE", "RMSE")) else "max")
        for c in cross_split_df.columns
        if any(k in c for k in ("MAE", "RMSE", "R²", "ρ"))
    }
    float_formats = {
        c: ("{:.4f}" if any(k in c for k in ("R²", "ρ")) else "{:.3f}")
        for c in cross_split_df.columns
        if any(k in c for k in ("MAE", "RMSE", "R²", "ρ"))
    }
    return export_three_line_table(
        df=cross_split_df,
        caption="表 1b HGE-Former 在 OSDB 三大划分及未弛豫多构象集合上的全场景双单位定量评估",
        label="tab:hge_cross_split",
        output_dir=output_dir,
        stem="table1b_hge_cross_split",
        bold_best_cols=bold_cols,
        float_formats=float_formats,
        note="注：OSDA 单位为 kJ·mol⁻¹ OSDA，Si 单位为 kJ·mol⁻¹ Si；随机/未见骨架/未见拓扑采用全量测试集评估。",
    )


def build_table2_ablation_study(
    ablation_df: pd.DataFrame,
    output_dir: PathLike,
) -> Dict[str, str]:
    """表 2：HGE-Former 关键物理模块与玻尔兹曼系综池化消融实验结果表（Model A ～ Model F）。"""
    bold_cols = {
        c: ("min" if any(k in c for k in ("MAE", "RMSE")) else "max")
        for c in ablation_df.columns
        if any(k in c for k in ("MAE", "RMSE", "R²", "ρ"))
    }
    return export_three_line_table(
        df=ablation_df,
        caption="表 2 HGE-Former 关键物理模块消融实验性能统计（Model A 至 Model F）",
        label="tab:ablation_study",
        output_dir=output_dir,
        stem="table2_ablation_study",
        bold_best_cols=bold_cols,
        note="注：“✓”表示启用对应物理模块，“—”表示退化为对照基线设定。",
    )


def build_table3_top_novel_osdas(
    star_df: pd.DataFrame,
    output_dir: PathLike,
) -> Dict[str, str]:
    """表 3：230 万虚拟库筛选所得 Top 新型季铵盐模板剂 GULP 6.2 力场验证汇总表。"""
    bold_cols = {}
    float_formats = {}
    for c in star_df.columns:
        if any(k in c for k in ("GULP", "HGE", "SA", "S_max", "ΔE")):
            bold_cols[c] = "min"
        if any(k in c for k in ("GULP", "HGE", "ΔE", "e_bind", "hge_pred", "delta_e")):
            float_formats[c] = "{:.2f}"
        elif any(k in c for k in ("SA", "S_max", "sa_score", "tanimoto")):
            float_formats[c] = "{:.3f}"
    return export_three_line_table(
        df=star_df,
        caption="表 3 经 HGE-Former 筛选与 GULP 6.2 Dreiding 力场验证的优选新型季铵盐模板剂",
        label="tab:top_novel_osdas",
        output_dir=output_dir,
        stem="table3_top_novel_osdas",
        bold_best_cols=bold_cols,
        float_formats=float_formats,
        note="注：结合能与相竞争选择性能 ΔE_sel 单位均为 kJ·mol⁻¹ OSDA；S_max 为相对 OSDB 已知模板剂最大 ECFP4 Tanimoto 相似度；已剔除非物理融合构象异常值。",
    )


def generate_publication_readiness_checklist(
    observed_metrics: Dict[str, float],
    full_cfg: Dict[str, Any],
    output_dir: Optional[PathLike] = None,
) -> pd.DataFrame:
    """对照《中国科学：技术科学》投稿达标线与优秀线自动生成核心指标核对表。"""
    targets = full_cfg.get("publication_targets", {})
    r_tgt = targets.get("random_split", {})
    s_tgt = targets.get("osda_scaffold_ood", {})
    z_tgt = targets.get("zeolite_topology_ood", {})
    k_tgt = targets.get("multi_conformer_k8", {})
    g_tgt = targets.get("screening_gulp_verification", {})

    checks: List[Tuple[str, str, float, float, str]] = [
        ("Random MAE (OSDA)", "random_mae_osda", float(r_tgt.get("acceptable_mae_osda", 4.2)), float(r_tgt.get("excellent_mae_osda", 3.0)), "min"),
        ("Random MAE (Si)", "random_mae_si", float(r_tgt.get("acceptable_mae_si", 0.32)), float(r_tgt.get("excellent_mae_si", 0.22)), "min"),
        ("Random R²", "random_r2_osda", float(r_tgt.get("acceptable_r2", 0.960)), float(r_tgt.get("excellent_r2", 0.980)), "max"),
        ("OSDA-Scaffold OOD R²", "scaffold_r2_osda", float(s_tgt.get("acceptable_r2", 0.87)), float(s_tgt.get("excellent_r2", 0.92)), "max"),
        ("OSDA-Scaffold OOD ρ", "scaffold_spearman", float(s_tgt.get("acceptable_spearman", 0.90)), float(s_tgt.get("excellent_spearman", 0.94)), "max"),
        ("Zeolite-Topology OOD ρ", "zeolite_spearman", float(z_tgt.get("acceptable_spearman", 0.84)), float(z_tgt.get("excellent_spearman", 0.90)), "max"),
        ("Zeolite-Topology OOD R²", "zeolite_r2_osda", float(z_tgt.get("acceptable_r2", 0.78)), float(z_tgt.get("excellent_r2", 0.85)), "max"),
        ("VOID K=8 方差降幅", "k8_variance_reduction", float(k_tgt.get("acceptable_variance_reduction", 0.50)), 0.65, "max"),
        ("VOID K=8 vs GULP ρ", "k8_spearman_vs_gulp", float(k_tgt.get("acceptable_spearman_vs_gulp", 0.86)), float(k_tgt.get("excellent_spearman_vs_gulp", 0.91)), "max"),
        ("GULP 验证新型命中数", "gulp_novel_hits", float(g_tgt.get("acceptable_novel_hits", 5)), float(g_tgt.get("excellent_novel_hits", 10)), "max"),
        ("虚拟筛选预测 vs GULP ρ", "gulp_top60_spearman", float(g_tgt.get("acceptable_spearman_top60", 0.78)), float(g_tgt.get("excellent_spearman_top60", 0.86)), "max"),
        ("单分子评估加速比", "screening_speedup_factor", float(g_tgt.get("acceptable_speedup_factor", 1000.0)), float(g_tgt.get("excellent_speedup_factor", 3000.0)), "max"),
    ]

    rows = []
    for label, key, acc_val, exc_val, direction in checks:
        obs = observed_metrics.get(key)
        if obs is None or not math.isfinite(float(obs)):
            status = "PENDING"
            obs_fmt = "—"
        else:
            v = float(obs)
            obs_fmt = f"{v:.4f}" if abs(v) < 10.0 else f"{v:.1f}"
            if direction == "min":
                status = "优秀 (EXCELLENT)" if v <= exc_val else ("达标 (PASS)" if v <= acc_val else "未达标 (FAIL)")
            else:
                status = "优秀 (EXCELLENT)" if v >= exc_val else ("达标 (PASS)" if v >= acc_val else "未达标 (FAIL)")
        op = "≤" if direction == "min" else "≥"
        rows.append(
            {
                "核心实验指标": label,
                "实测数值": obs_fmt,
                "达标线（可投稿）": f"{op} {acc_val}",
                "优秀线（亮点）": f"{op} {exc_val}",
                "核验结论": status,
            }
        )

    df_check = pd.DataFrame(rows)
    if output_dir is not None:
        export_three_line_table(
            df_check,
            caption="附表 《中国科学：技术科学》核心定量指标投稿达标核对表",
            label="tab:publication_readiness",
            output_dir=output_dir,
            stem="table_publication_readiness_checklist",
        )
    return df_check
