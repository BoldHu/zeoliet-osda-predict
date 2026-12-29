"""《中国科学：技术科学》出版级字体配置、正文图 1～7 绘图引擎与中文三线表导出模块。"""

from .font_config import (
    CM_TO_INCH,
    DOUBLE_COL_INCH,
    PALETTE,
    PALETTE_CYCLE,
    SINGLE_COL_INCH,
    save_publication_figure,
    setup_journal_style,
)
from .latex_tables import (
    build_table1_benchmark_comparison,
    build_table1b_cross_split_generalization,
    build_table2_ablation_study,
    build_table3_top_novel_osdas,
    export_three_line_table,
    generate_publication_readiness_checklist,
)
from .paper_plots import (
    plot_fig1_architecture_workflow,
    plot_fig2_benchmark_ood,
    plot_fig3_ablation_and_manifold,
    plot_fig4_ensemble_and_k_sensitivity,
    plot_fig5_interpretability,
    plot_fig5_screening_funnel_and_pareto,
    plot_fig6_gulp_verification_and_top6,
    plot_fig6_screening_funnel_and_pareto,
    plot_fig7_gulp_verification_and_stars,
    plot_fig7_interpretability,
)

__all__ = [
    "CM_TO_INCH",
    "SINGLE_COL_INCH",
    "DOUBLE_COL_INCH",
    "PALETTE",
    "PALETTE_CYCLE",
    "setup_journal_style",
    "save_publication_figure",
    "export_three_line_table",
    "build_table1_benchmark_comparison",
    "build_table1b_cross_split_generalization",
    "build_table2_ablation_study",
    "build_table3_top_novel_osdas",
    "generate_publication_readiness_checklist",
    "plot_fig1_architecture_workflow",
    "plot_fig2_benchmark_ood",
    "plot_fig3_ablation_and_manifold",
    "plot_fig4_ensemble_and_k_sensitivity",
    "plot_fig5_screening_funnel_and_pareto",
    "plot_fig6_gulp_verification_and_top6",
    "plot_fig7_interpretability",
    "plot_fig5_interpretability",
    "plot_fig6_screening_funnel_and_pareto",
    "plot_fig7_gulp_verification_and_stars",
]
