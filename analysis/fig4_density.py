from figstyle import *
import numpy as np
from scipy import stats as ss
import os, pandas as pd
XC = pd.read_csv(os.path.join(os.environ.get("OUT_DIR", "analysis/output"), "r2_correlations.csv")).set_index("analysis")
D = data(); rem, sib, st, sst = D["rem"], D["sib"], D["stats"].set_index("lang"), D["sibstats"].set_index("lang")
eu = ORDER[1:]
def tab_a(m): g = rem[rem.model == m].set_index("lang"); return -g.loc[eu, "stripped"]
def tab_b(m): g = sib[sib.model == m].set_index("lang"); return g.loc[eu, "drop"]
PAN = [("a", "User-generated text, sentiment", "each language from a different corpus and domain", tab_a, st.loc[eu, "test_pct_words_with_diacritics"], (-1.2, 6.3), [0, 1, 2, 3, 4], "Vietnamese off scale: 77% of words, 22–35 points lost"),
       ("b", "Parallel sentences (SIB-200), topic", "identical content in every language", tab_b, sst.loc[eu, "test_pct_words_with_diacritics"], (-3.2, 17.6), [0, 5, 10, 15], "Vietnamese off scale: 83% of words, 30–63 points lost")]
fig, axes = plt.subplots(1, 2, figsize=(W2, 3.75), gridspec_kw=dict(wspace=0.2, left=0.074, right=0.99, top=0.83, bottom=0.195))
NUDGE = {"a": {"sk": (2.1, 0), "hu": (-1.7, 0), "pl": (1.9, 0), "sv": (-1.8, 0), "es": (1.3, 0), "de": (-1.3, 0)}, "b": {"cs": (1.7, 0), "hu": (-1.1, 0), "es": (1.4, 0), "de": (-1.4, 0)}}
for ax, (tag, title, subt, f, dens, yl, yt, note) in zip(axes, PAN):
    vals = {m: f(m) for m in ENC}
    xs = np.linspace(3, 54, 2)
    for m, s in ENC.items():                       # eğilim çizgileri (en küçük kareler)
        b, a = np.polyfit(dens.values, vals[m].values, 1)
        ax.plot(xs, a + b * xs, color=s["color"], lw=1.0, alpha=0.5, zorder=1, solid_capstyle="round")
    for l in eu:
        ys = [vals[m][l] for m in ENC]
        ax.plot([dens[l]] * 2, [min(ys), max(ys)], color=INK3, lw=0.6, zorder=2)
        for m, s in ENC.items(): mk(ax, dens[l], vals[m][l], s, z=3)
        dx, dy = NUDGE[tag].get(l, (0, 0))
        ax.text(dens[l] + dx, max(ys) + (yl[1] - yl[0]) * 0.035 + dy, l, ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK3, lw=0.7, zorder=0); ax.grid(axis="y", zorder=0)
    ax.set_xlim(2, 55); ax.set_ylim(*yl); ax.set_yticks(yt); ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_xlabel("Words carrying diacritics (%)")
    ax.text(0.0, 1.135, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_T, fontweight="bold")
    ax.text(0.0, 1.04, subt, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_S, color=INK2)
    # Spearman tablosu (Vietnamca hariç dokuz dil)
    ax.text(0.03, 0.97, "Spearman ρ, nine languages (exact p)", transform=ax.transAxes, ha="left", va="top", fontsize=FS_S, color=INK2)
    for k, (m, s) in enumerate(ENC.items()):
        r = ss.spearmanr(dens.values, vals[m].values); yy = 0.885 - 0.066 * k
        pe = XC.loc[f"{'sentiment' if tag == 'a' else 'parallel'} density | {s['label']}", "p_exact"]   # exact permutation p (all 9! orderings)
        assert abs(XC.loc[f"{'sentiment' if tag == 'a' else 'parallel'} density | {s['label']}", "rho"] - r.statistic) < 1e-9
        ax.plot([0.045], [yy], marker=s["marker"], ms=s["ms"] - 0.6, mfc=s["color"], mec="none", transform=ax.transAxes, clip_on=False, zorder=5)
        ax.text(0.075, yy, f"{s['label']}", transform=ax.transAxes, ha="left", va="center", fontsize=FS_S)
        ax.text(0.265, yy, f"{r.statistic:+.2f}".replace("-", "−") + f"   p = {pe:.3f}", transform=ax.transAxes, ha="left", va="center", fontsize=FS_S, color=INK2)
    ax.text(0.995, 0.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_S, color=INK3, style="italic")
    sub(fig, [ax], tag, 0.012)
axes[0].set_ylabel("Accuracy lost with all diacritics\nremoved (points)")
save(fig, "albay5")
