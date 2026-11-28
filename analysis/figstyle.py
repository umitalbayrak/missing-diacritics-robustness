"""Ortak şekil biçemi: IEEE çift sütun 7.16 in, tek sütun 3.5 in; gömülü TrueType yazı tipi."""
import pickle
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for f in glob.glob("/usr/share/fonts/truetype/liberation/LiberationS*.ttf"):
    fm.fontManager.addfont(f)
SANS, SERIF = "Liberation Sans", "Liberation Serif"      # Arial ve Times New Roman ile ölçü uyumlu, gömülü TrueType
INK, INK2, INK3, GRID = "#191919", "#5c5c5c", "#8a8a8a", "#e0e0e0"
FS_T, FS_L, FS_S = 8.5, 8.0, 7.0      # panel başlığı, eksen etiketi, en küçük yazı (IEEE: yaklaşık 8-10 punto)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"       # doğrulanmış kategorik ilk üç renk
W2, W1 = 7.16, 3.5
mpl.rcParams.update({
    "font.family": [SANS, "DejaVu Sans"], "font.size": 8.0, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK3, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 8.0, "axes.titlesize": 8.5,
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "legend.frameon": False, "legend.fontsize": 7.5,
    "savefig.dpi": 600, "figure.dpi": 150, "axes.unicode_minus": True, "mathtext.default": "regular",
})
ENC = {  # ince ayarlı kodlayıcılar
    "xlm-roberta-base": dict(label="XLM-R", color=BLUE, marker="o", ms=4.6),
    "bert-base-multilingual-cased": dict(label="mBERT", color=ORANGE, marker="s", ms=4.2),
    "mdeberta-v3-base": dict(label="mDeBERTa", color=AQUA, marker="^", ms=5.0),
}
LLM = {  # eğitimsiz büyük dil modelleri: renk yerine nötr mürekkep + elmas (doluluk ayırır)
    "Qwen3-4B": dict(label="Qwen3-4B, zero-shot", color=INK2, marker="D", ms=3.9, mfc="white"),
    "Qwen3-8B": dict(label="Qwen3-8B, zero-shot", color=INK, marker="D", ms=3.9, mfc=INK),
}
LANG = {"vi": "Vietnamese", "cs": "Czech", "hu": "Hungarian", "sk": "Slovak", "tr": "Turkish", "pl": "Polish",
        "sv": "Swedish", "fr": "French", "es": "Spanish", "de": "German", "yo": "Yoruba"}
ORDER = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]      # paralel verideki aksan yoğunluğuna göre
def data():
    return pickle.load(open("analysis/output/figdata.pkl", "rb"))
def mk(ax, x, y, st, lo=None, hi=None, horizontal=True, z=3, **kw):
    """Beyaz halkalı işaret + ince güven aralığı çizgisi."""
    if lo is not None:
        if horizontal: ax.plot([lo, hi], [y, y], color=st["color"], lw=0.9, alpha=0.55, solid_capstyle="butt", zorder=z - 1)
        else: ax.plot([x, x], [lo, hi], color=st["color"], lw=0.9, alpha=0.55, solid_capstyle="butt", zorder=z - 1)
    mfc = st.get("mfc", st["color"])
    ax.plot([x], [y], marker=st["marker"], ms=st["ms"] + 1.5, mfc="white", mec="white", mew=0, ls="none", zorder=z)   # yüzey halkası
    ax.plot([x], [y], marker=st["marker"], ms=st["ms"], mfc=mfc, mec=st["color"], mew=0.9 if mfc == "white" else 0.0, ls="none", zorder=z + 1, **kw)
def handle(st):
    from matplotlib.lines import Line2D
    mfc = st.get("mfc", st["color"])
    return Line2D([], [], marker=st["marker"], ms=st["ms"], mfc=mfc, mec=st["color"], mew=0.9 if mfc == "white" else 0, ls="none", label=st["label"])
def sub(fig, axes, tag, y):
    """Alt şekil etiketi: panelin altında ortalı, 8 punto Times uyumlu yazı (IEEE Access kuralı)."""
    axes = axes if isinstance(axes, (list, tuple)) else [axes]
    x0 = min(a.get_position().x0 for a in axes); x1 = max(a.get_position().x1 for a in axes)
    fig.text((x0 + x1) / 2, y, f"({tag})", ha="center", va="bottom", fontsize=8, family=SERIF, color=INK)
def rows(ax, n):
    """Gri şerit yerine satırlar arasında ince ayırıcı çizgi."""
    for i in range(1, n): ax.axhline(i - 0.5, color=GRID, lw=0.5, zorder=0)
def save(fig, name):
    import os; os.makedirs('analysis/output/figures', exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"analysis/output/figures/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
