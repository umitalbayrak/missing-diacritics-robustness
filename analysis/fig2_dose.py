from figstyle import *
import numpy as np
D = data(); cv = D["curves"]
fig = plt.figure(figsize=(W2, 3.95))
outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.75], wspace=0.17, left=0.078, right=0.99, top=0.865, bottom=0.17)
axv = fig.add_subplot(outer[0, 0])
inner = outer[0, 1].subgridspec(3, 3, wspace=0.10, hspace=0.42)
XL = "Diacritic-bearing words stripped (%)"
def draw(ax, lang, labels=False):
    for m, s in ENC.items():
        g = cv[(cv.model == m) & (cv.lang == lang)].sort_values("rate")
        ax.fill_between(g.rate, g.lo, g.hi, color=s["color"], alpha=0.14, lw=0, zorder=1)
        ax.plot(g.rate, g.delta, color=s["color"], lw=1.3, solid_capstyle="round", zorder=2)
        ax.plot(g.rate, g.delta, marker=s["marker"], ms=s["ms"] - 1.2 + (1.2 if labels else 0), mfc=s["color"], mec="white", mew=0.7, ls="none", zorder=3)
        if labels:
            ax.text(104, g.delta.iloc[-1], f"{g.delta.iloc[-1]:.1f}".replace("-", "−"), va="center", ha="left", fontsize=FS_S, color=INK2)
    ax.axhline(0, color=INK3, lw=0.7, zorder=0); ax.grid(axis="y", zorder=0)
    ax.set_xlim(-6, 106); ax.set_xticks([0, 25, 50, 75, 100])
draw(axv, "vi", labels=True)
axv.set_ylim(-39, 3); axv.set_yticks([0, -10, -20, -30]); axv.set_yticklabels(["0", "−10", "−20", "−30"])
axv.set_xlim(-6, 124); axv.spines["bottom"].set_bounds(-6, 106)
axv.set_title("Vietnamese", loc="left", fontsize=FS_T, fontweight="bold", pad=6)
axv.text(1.0, 1.02, "separate scale", transform=axv.transAxes, ha="right", va="bottom", fontsize=FS_S, color=INK3, style="italic")
axv.set_ylabel("Change in accuracy relative to intact text (points)", labelpad=4)
axv.set_xlabel(XL)
small = []
for k, lang in enumerate(ORDER[1:]):
    ax = fig.add_subplot(inner[k // 3, k % 3]); draw(ax, lang); small.append(ax)
    ax.set_ylim(-5.6, 1.9); ax.set_yticks([0, -2, -4]); ax.set_yticklabels(["0", "−2", "−4"])
    ax.set_title(LANG[lang], loc="left", fontsize=FS_L, fontweight="bold", pad=3)
    if k % 3: ax.tick_params(labelleft=False, left=False); ax.spines["left"].set_visible(False)
    if k // 3 < 2: ax.tick_params(labelbottom=False)
    else: ax.set_xticklabels(['0', '', '50', '', '100'])
    if k == 7: ax.set_xlabel(XL)
fig.legend(handles=[handle(s) for s in ENC.values()], loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), columnspacing=1.8, handletextpad=0.3)
sub(fig, [axv], "a", 0.012); sub(fig, small, "b", 0.012)
save(fig, "albay3")
