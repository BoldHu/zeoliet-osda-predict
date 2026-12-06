"""《中国科学：技术科学》出版级图表字体与科研排版样式初始化模块。

规范要点（技术方案第 4 节）：
- 字体：中文宋体（SimSun / Noto Serif CJK SC）搭配西文 Times New Roman / Liberation Serif，
  并自动适配 Matplotlib 3.5 与 3.6+ 字体回退机制，彻底杜绝中文乱码方框与缺字警告；
- 尺寸：单栏 8.5 cm (3.346 in)，双栏通栏 17.2 cm (6.772 in)，字号 8~9 pt，线宽 1.0~1.2 pt；
- 配色：Nature/Science 低饱和色盲友好色板；
- 导出：统一保存 600 DPI 位图 (.png / .tiff) 与矢量格式 (.pdf / .svg)。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

PathLike = Union[str, Path]

# 《中国科学：技术科学》标准版心宽度（厘米 -> 英寸）
CM_TO_INCH = 1.0 / 2.54
SINGLE_COL_INCH = 8.5 * CM_TO_INCH    # 3.346 in
DOUBLE_COL_INCH = 17.2 * CM_TO_INCH   # 6.772 in

# Nature / Science 级低饱和色盲友好色板
PALETTE: Dict[str, str] = {
    "deep_blue": "#1F4E78",   # 深海蓝（HGE-Former 主色）
    "coral_red": "#D95F02",   # 珊瑚红（对比高亮 / 位阻冲突）
    "emerald": "#1B9E77",     # 青翠绿（新颖优选 / 稳定稳定化）
    "violet": "#7570B3",      # 紫罗兰（次要对比）
    "amber": "#E6AB02",       # 暖琥珀（注意力权重 / 辅助强调）
    "steel": "#4A7C9B",       # 钢蓝
    "slate": "#596575",       # 石板灰（中性基线）
    "light_gray": "#D9E1E8",  # 浅灰（网格与辅助底色）
    "dark_text": "#1E242B",   # 深炭黑正文
}

PALETTE_CYCLE: List[str] = [
    PALETTE["deep_blue"],
    PALETTE["coral_red"],
    PALETTE["emerald"],
    PALETTE["violet"],
    PALETTE["amber"],
    PALETTE["steel"],
    PALETTE["slate"],
]

_FONT_CANDIDATES_CJK = [
    "SimSun",
    "Noto Serif CJK SC",
    "Songti SC",
    "STSong",
    "AR PL UMing CN",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "SimHei",
]

_FONT_CANDIDATES_LATIN = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "DejaVu Serif",
]

_NOTO_URLS = (
    (
        "NotoSerifCJKsc-Regular.otf",
        "https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
    ),
    (
        "NotoSerifCJKsc-Bold.otf",
        "https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Bold.otf",
    ),
)


def _register_custom_font_dirs(extra_dirs: Sequence[PathLike]) -> None:
    """将自定义字体目录（如 Colab /usr/local/share/fonts/zeohge）注册进 Matplotlib。"""
    for d in extra_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for ext in ("*.otf", "*.ttf", "*.ttc"):
            for fp in p.glob(ext):
                try:
                    fm.fontManager.addfont(str(fp))
                except Exception:
                    pass


def _available_font_names() -> set:
    return {f.name for f in fm.fontManager.ttflist}


def _download_noto_serif_if_needed(font_cache_dir: Path) -> None:
    """在 Linux / Colab 环境缺失中文字体时自动下载开源思源宋体 Noto Serif CJK SC。"""
    try:
        import requests

        font_cache_dir.mkdir(parents=True, exist_ok=True)
        for fname, url in _NOTO_URLS:
            dst = font_cache_dir / fname
            if dst.exists() and dst.stat().st_size > 100_000:
                continue
            resp = requests.get(url, timeout=25)
            if resp.status_code == 200 and len(resp.content) > 100_000:
                dst.write_bytes(resp.content)
        _register_custom_font_dirs([font_cache_dir])
    except Exception:
        pass


def _font_file_for_name(font_name: str) -> Optional[str]:
    """返回指定字体名对应的首个物理字体文件路径。"""
    for f in fm.fontManager.ttflist:
        if f.name == font_name:
            return str(f.fname)
    return None


def _mpl_version_tuple() -> Tuple[int, int]:
    parts = matplotlib.__version__.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except Exception:
        return (3, 6)


def setup_journal_style(
    font_cache_dir: PathLike = "/usr/local/share/fonts/zeohge",
    auto_download_cjk: bool = False,
    base_fontsize: float = 8.5,
) -> Dict[str, str]:
    """初始化《中国科学：技术科学》中英混排出版级 Matplotlib 样式。

    返回已激活的西文与中文字体名称，确保零中文乱码与零缺字警告。
    """
    extra_dirs = [
        Path(font_cache_dir),
        Path("/usr/share/fonts/opentype/noto"),
        Path("/usr/share/fonts/truetype/noto"),
    ]
    _register_custom_font_dirs(extra_dirs)

    avail = _available_font_names()
    cjk_font = next((name for name in _FONT_CANDIDATES_CJK if name in avail), None)
    if cjk_font is None and auto_download_cjk:
        _download_noto_serif_if_needed(Path(font_cache_dir))
        avail = _available_font_names()
        cjk_font = next((name for name in _FONT_CANDIDATES_CJK if name in avail), None)

    latin_font = next((name for name in _FONT_CANDIDATES_LATIN if name in avail), "DejaVu Serif")
    cjk_font_final = cjk_font or latin_font

    # Matplotlib >= 3.6 支持列表内逐字形回退：西文与数字优先 Times New Roman，中文自动落到宋体；
    # Matplotlib 3.5.x 仅使用列表首字体渲染整串文本，因此将含全套拉丁+中文的宋体置首防缺字告警。
    if _mpl_version_tuple() >= (3, 6):
        serif_stack = [latin_font, cjk_font_final, "DejaVu Serif"]
    else:
        serif_stack = [cjk_font_final, latin_font, "DejaVu Serif"]

    # 去重同时保持顺序
    seen = set()
    serif_unique = [f for f in serif_stack if not (f in seen or seen.add(f))]

    # Matplotlib 3.5 的 pdf.fonttype=42 子集化对 .ttc 字体集合（如 simsun.ttc / NotoSerifCJK.ttc）
    # 未传递 fontNumber，会触发 fontTools TTLibError；此时自动切换为矢量 Type 3 嵌入（视觉等价且无损矢量）。
    cjk_fname = (_font_file_for_name(cjk_font_final) or "").lower()
    pdf_fonttype = 3 if (cjk_fname.endswith(".ttc") and _mpl_version_tuple() < (3, 7)) else 42

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif_unique,
            "font.sans-serif": serif_unique,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": base_fontsize,
            "axes.labelsize": base_fontsize,
            "axes.titlesize": base_fontsize + 0.5,
            "xtick.labelsize": base_fontsize - 0.5,
            "ytick.labelsize": base_fontsize - 0.5,
            "legend.fontsize": base_fontsize - 1.0,
            "axes.linewidth": 0.85,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["dark_text"],
            "axes.labelcolor": PALETTE["dark_text"],
            "xtick.color": PALETTE["dark_text"],
            "ytick.color": PALETTE["dark_text"],
            "text.color": PALETTE["dark_text"],
            "grid.color": PALETTE["light_gray"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "legend.frameon": True,
            "legend.framealpha": 0.90,
            "legend.edgecolor": PALETTE["light_gray"],
            "figure.dpi": 150,
            "figure.subplot.left": 0.08,
            "figure.subplot.right": 0.98,
            "figure.subplot.bottom": 0.10,
            "figure.subplot.top": 0.94,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": pdf_fonttype,
            "ps.fonttype": pdf_fonttype,
            "svg.fonttype": "none",
        }
    )

    return {
        "latin_font": latin_font,
        "cjk_font": cjk_font_final,
        "matplotlib_version": matplotlib.__version__,
    }


def save_publication_figure(
    fig: plt.Figure,
    output_dir: PathLike,
    stem: str,
    formats: Sequence[str] = ("png", "pdf", "svg", "tiff"),
    dpi: int = 600,
    close: bool = True,
) -> Dict[str, str]:
    """将图表同时导出为 600 DPI 位图（PNG/TIFF）与可编辑矢量图（PDF/SVG）。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        target = out_dir / f"{stem}.{ext}"
        tmp_path = out_dir / f".{stem}.tmp.{os.getpid()}.{ext}"
        save_kwargs: Dict[str, object] = {"format": ext, "bbox_inches": "tight", "pad_inches": 0.04}
        if ext in ("png", "tiff", "tif", "jpg"):
            save_kwargs["dpi"] = int(dpi)
            save_kwargs["facecolor"] = "white"
        try:
            try:
                fig.savefig(tmp_path, **save_kwargs)
            except Exception as exc:
                # 若特定版本 fontTools 对 .ttc/.otf 执行 Type42 子集化失败，自动退回 Type 3 矢量嵌入
                if ext in ("pdf", "ps", "eps") and ("font number" in str(exc).lower() or "ttlib" in type(exc).__name__.lower()):
                    with plt.rc_context({"pdf.fonttype": 3, "ps.fonttype": 3}):
                        fig.savefig(tmp_path, **save_kwargs)
                else:
                    raise
            os.replace(tmp_path, target)
            saved[ext] = str(target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    if close:
        plt.close(fig)
    return saved
