from figstyle import *
import numpy as np
from matplotlib.lines import Line2D
D = data(); rem = D["rem"]
REM = [("restore", "Lexicon restoration", "no training; in-domain unigram lexicon"),
       ("mixed", "Mixed training", "half of the training texts stripped"),
       ("folded", "Consistent stripping", "training and test texts both stripped")]
OFF = np.array([-0.26, 0.0, 0.26]); eu = ORDER[1:]
fig = plt.figure(figsize=(W2, 5.0))
gs = fig.add_gridspec(2, 3, height_ratios=[0.66, 9 * 0.29], hspace=0.20, wspace=0.07, left=0.112, right=0.99, top=0.838, bottom=0.135)
def row(ax, y, lang, key, lab=False):
    for k, (m, s) in enumerate(ENC.items()):
        r = rem[(rem.model == m) & (rem.lang == lang)].iloc[0]; yy = y + OFF[k]
        ax.plot([r.stripped, r[key]], [yy, yy], color=s["color"], lw=2.0, alpha=0.30, solid_capstyle="butt", zorder=2)     # kazanılan yol
        ax.plot([r.stripped], [yy], marker="|", ms=6.5, mew=1.3, color=s["color"], ls="none", zorder=3)                      # çaresiz durum
        mk(ax, r[key], yy, s, r[key + "_lo"], r[key + "_hi"], z=4)
        if lab: ax.text(r.stripped - 0.9, yy, f"{r.stripped:.1f}".replace("-", "−"), ha="right", va="center", fontsize=FS_S, color=INK2)
for j, (key, title, subt) in enumerate(REM):
    top, bot = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
    row(top, 0, "vi", key, lab=True)
    top.set_xlim(-45, 3); top.set_ylim(0.5, -0.5); top.set_xticks([-30, -20, -10, 0]); top.set_xticklabels(["−30", "−20", "−10", "0"])
    top.axvline(0, color=INK3, lw=0.7, zorder=1); top.grid(axis="x", zorder=0); top.spines["left"].set_visible(False)
    top.set_yticks([0]); top.set_yticklabels(["Vietnamese"] if j == 0 else [""], fontsize=FS_L, color=INK); top.tick_params(axis="y", length=0, pad=4)
    top.text(0.0, 1.50, title, transform=top.transAxes, ha="left", va="bottom", fontsize=FS_T, fontweight="bold")
    top.text(0.0, 1.17, subt, transform=top.transAxes, ha="left", va="bottom", fontsize=FS_S, color=INK2)
    if j == 0: top.text(-0.028, 0.37, "separate scale", transform=top.get_yaxis_transform(), ha="right", va="center", fontsize=FS_S, color=INK3, style="italic")
    rows(bot, len(eu))
    for i, l in enumerate(eu): row(bot, i, l, key)
    bot.axvline(0, color=INK3, lw=0.7, zorder=1); bot.grid(axis="x", zorder=0); bot.spines["left"].set_visible(False)
    bot.set_xlim(-5.3, 2.4); bot.set_ylim(len(eu) - 0.5, -0.5); bot.set_xticks([-4, -2, 0, 2]); bot.set_xticklabels(["−4", "−2", "0", "2"])
    bot.set_yticks(range(len(eu))); bot.set_yticklabels([LANG[l] for l in eu] if j == 0 else [""] * len(eu), fontsize=FS_L, color=INK)
    bot.tick_params(axis="y", length=0, pad=4)
    bot.set_xlabel("Accuracy relative to intact text (points)", labelpad=3)
    sub(fig, [bot], "abc"[j], 0.012)
h = [handle(s) for s in ENC.values()] + [
    Line2D([], [], marker="|", ms=6.5, mew=1.3, color=INK2, ls="none", label="no remedy (all diacritics removed)"),
    Line2D([], [], color=INK2, lw=2.0, alpha=0.35, label="accuracy regained")]
fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.55, 1.0), columnspacing=1.5, handletextpad=0.4)
save(fig, "albay4")
