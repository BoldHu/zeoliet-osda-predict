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
    "dark_text": "#000000",   # 纯黑正文（期刊定稿铁律）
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

_FONT_CANDIDATES_CJK_PREFERRED_SERIF = [
    "Noto Serif CJK SC",
    "STZhongsong",
    "STSong",
    "SimSun",
    "Songti SC",
    "AR PL UMing CN",
]

_FONT_CANDIDATES_CJK = [
    *_FONT_CANDIDATES_CJK_PREFERRED_SERIF,
    "Noto Serif CJK JP",
    "Noto Serif CJK TC",
    "Noto Serif CJK KR",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "SimHei",
    "Noto Sans CJK JP",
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
        (
            "https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
            "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
        ),
    ),
    (
        "NotoSerifCJKsc-Bold.otf",
        (
            "https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Bold.otf",
            "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Bold.otf",
        ),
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
    """在 Linux / Colab 环境缺失独立简体思源宋体时自动下载 Noto Serif CJK SC (Regular/Bold OTF)。"""
    try:
        import requests

        font_cache_dir.mkdir(parents=True, exist_ok=True)
        for fname, urls in _NOTO_URLS:
            dst = font_cache_dir / fname
            if dst.exists() and dst.stat().st_size > 1_000_000:
                continue
            for url in urls:
                try:
                    resp = requests.get(url, timeout=30)
                    if resp.status_code == 200 and len(resp.content) > 1_000_000:
                        dst.write_bytes(resp.content)
                        break
                except Exception:
                    continue
        _register_custom_font_dirs([font_cache_dir])
    except Exception:
        pass


def _font_file_for_name(font_name: str) -> Optional[str]:
    """返回指定字体名对应的物理字体文件路径（优先选择 Regular/Normal 非粗体字面）。"""
    fallback: Optional[str] = None
    for f in fm.fontManager.ttflist:
        if f.name != font_name:
            continue
        fpath = str(f.fname)
        low_path = fpath.lower()
        weight = getattr(f, "weight", 400)
        is_normal = (weight in (400, "normal", "regular")) and ("bold" not in low_path) and ("black" not in low_path)
        if is_normal:
            return fpath
        if fallback is None:
            fallback = fpath
    return fallback


def _mpl_version_tuple() -> Tuple[int, int]:
    parts = matplotlib.__version__.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except Exception:
        return (3, 6)


def _font_has_cjk_glyphs(font_name: str) -> bool:
    """用 FreeType 实测指定字体是否真实包含简体中文常用字形，避免注册了空壳或纯西文字体。"""
    fpath = _font_file_for_name(font_name)
    if not fpath or not Path(fpath).exists():
        return False
    try:
        from matplotlib.ft2font import FT2Font

        ft = FT2Font(fpath)
        cmap = ft.get_charmap()
        # 检查代表性简体中文字符（最、图、结、合、能、筛）
        return all(ord(ch) in cmap for ch in ("最", "图", "结", "合", "能", "筛"))
    except Exception:
        return False


def _pick_verified_cjk_font(avail: set) -> Optional[str]:
    for name in _FONT_CANDIDATES_CJK:
        if name in avail and _font_has_cjk_glyphs(name):
            return name
    # 兜底扫描：先优先匹配衬线/宋体/明体，再回退无衬线/黑体，杜绝按字母序误选 Sans
    serif_first = [
        name for name in sorted(avail)
        if any(tok in name.lower() for tok in ("serif", "song", "simsun", "uming", "ming"))
    ]
    sans_fallback = [
        name for name in sorted(avail)
        if name not in serif_first
        and any(tok in name.lower() for tok in ("cjk", "hei", "yahei", "pingfang"))
    ]
    for name in serif_first + sans_fallback:
        if _font_has_cjk_glyphs(name):
            return name
    return None


def _has_preferred_simplified_serif(avail: set) -> bool:
    """检查是否已注册独立简体中文宋体（SimSun / Noto Serif CJK SC / Songti SC / STSong）。"""
    return any(
        name in avail and _font_has_cjk_glyphs(name)
        for name in _FONT_CANDIDATES_CJK_PREFERRED_SERIF
    )


def setup_journal_style(
    font_cache_dir: PathLike = "/usr/local/share/fonts/zeohge",
    auto_download_cjk: bool = False,
    base_fontsize: float = 8.5,
) -> Dict[str, str]:
    """初始化《中国科学：技术科学》中英混排出版级 Matplotlib 样式。

    返回已激活的西文与中文字体名称，确保 PNG/TIFF/PDF/SVG 与 mathtext 均零中文乱码与零缺字警告。
    """
    extra_dirs = [
        Path(font_cache_dir),
        Path.home() / ".cache" / "zeohge_fonts",
        Path("/usr/local/share/fonts/zeohge"),
        Path("/usr/share/fonts/opentype/noto"),
        Path("/usr/share/fonts/truetype/noto"),
    ]
    _register_custom_font_dirs(extra_dirs)

    avail = _available_font_names()
    # Colab/Ubuntu 预装的 fonts-noto-cjk 多为 .ttc 集合文件，Matplotlib 仅注册其 0 号 JP 字面；
    # 当 auto_download_cjk=True 且未注册独立简体宋体时，主动下载 NotoSerifCJKsc-Regular/Bold.otf。
    if auto_download_cjk and not _has_preferred_simplified_serif(avail):
        _download_noto_serif_if_needed(Path(font_cache_dir))
        avail = _available_font_names()

    cjk_font = _pick_verified_cjk_font(avail)

    latin_font = next((name for name in _FONT_CANDIDATES_LATIN if name in avail), "DejaVu Serif")
    cjk_font_final = cjk_font or latin_font

    # 将同时具备完整中文宋体 + 西文衬线字形的 CJK 字体置首，彻底解决 Matplotlib PDF 后端
    # 对 font.serif 列表不做跨字体回退导致的 "Glyph missing from Liberation Serif" 及方块乱码问题。
    serif_stack = [cjk_font_final, latin_font, "DejaVu Serif"]
    seen = set()
    serif_unique = [f for f in serif_stack if not (f in seen or seen.add(f))]

    # Matplotlib PDF Type 42 子集化对 .ttc 集合字体在多版本下可能丢失子字面索引，统一采用无损矢量 Type 3
    cjk_fname = (_font_file_for_name(cjk_font_final) or "").lower()
    pdf_fonttype = 3 if cjk_fname.endswith(".ttc") else 42

    # 关键：当字符串同时包含中文与 $...$ 数学公式时，Matplotlib 3.8+ mathtext 会用 mathtext.rm
    # 渲染非数学中文片段；若 mathtext.fontset="stix"，STIXGeneral 无中文字形会导致方块乱码！
    # 使用 custom 数学字体集：普通文本走 CJK 宋体、斜体/手写体变量走 Times/Liberation、符号回退 STIX；
    # 同时显式覆写 mathtext.cal 与 font.cursive，消除 Linux/Colab 下 "Font family ['cursive'] not found" 告警。
    mathtext_params: Dict[str, object] = {
        "mathtext.fontset": "custom",
        "mathtext.rm": cjk_font_final,
        "mathtext.sf": cjk_font_final,
        "mathtext.it": f"{latin_font}:italic",
        "mathtext.cal": f"{latin_font}:italic",
        "mathtext.tt": "DejaVu Sans Mono",
        "mathtext.bf": f"{cjk_font_final}:bold",
        "mathtext.default": "regular",
    }
    if "mathtext.fallback" in plt.rcParams:
        mathtext_params["mathtext.fallback"] = "stix"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif_unique,
            "font.sans-serif": serif_unique,
            "font.cursive": [latin_font, "DejaVu Serif"],
            **mathtext_params,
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
            "axes.titlecolor": PALETTE["dark_text"],
            "xtick.color": PALETTE["dark_text"],
            "ytick.color": PALETTE["dark_text"],
            "text.color": PALETTE["dark_text"],
            "legend.labelcolor": PALETTE["dark_text"],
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
        "cjk_font_file": cjk_fname,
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
    """先写入本地临时文件再安全同步至目标目录（兼容 Google Drive FUSE），导出 600 DPI 位图与矢量图。"""
    import tempfile
    from ..utils.colab_sync import atomic_copy_file

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        target = out_dir / f"{stem}.{ext}"
        save_kwargs: Dict[str, object] = {"format": ext, "bbox_inches": "tight", "pad_inches": 0.04}
        if ext in ("png", "tiff", "tif", "jpg"):
            save_kwargs["dpi"] = int(dpi)
            save_kwargs["facecolor"] = "white"

        local_tmp: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(prefix=f"{stem}.", suffix=f".{ext}", delete=False) as fh:
                local_tmp = Path(fh.name)
            try:
                fig.savefig(local_tmp, **save_kwargs)
            except Exception as exc:
                # 若特定版本 fontTools 对 .ttc/.otf 执行 Type42 子集化失败，自动退回 Type 3 矢量嵌入
                if ext in ("pdf", "ps", "eps") and (
                    "font number" in str(exc).lower()
                    or "ttlib" in type(exc).__name__.lower()
                    or "cff" in str(exc).lower()
                ):
                    with plt.rc_context({"pdf.fonttype": 3, "ps.fonttype": 3}):
                        fig.savefig(local_tmp, **save_kwargs)
                else:
                    raise
            atomic_copy_file(local_tmp, target, buffer_mb=8)
            saved[ext] = str(target)
        finally:
            if local_tmp is not None:
                try:
                    local_tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    if close:
        plt.close(fig)
    return saved
