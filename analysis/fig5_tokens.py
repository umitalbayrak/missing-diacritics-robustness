from figstyle import *
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
D = data(); tok, tx, rem, sib = D["tok"], D["tokex"], D["rem"], D["sib"]
tx = tx[tx.lang == "vi"]
WORDS = [("dạy", "teach"), ("học", "study"), ("thầy", "teacher"), ("hiểu", "understand"), ("không", "not")]
TK = {"xlm-roberta-base": "xlm-roberta-base", "bert-base-multilingual-cased": "bert-base-multilingual-cased", "mdeberta-v3-base": "microsoft/mdeberta-v3-base"}
FP = FontProperties(family=SANS, size=7.5); FPU = FontProperties(family="DejaVu Sans", size=6.6)
def pieces(s):
    out = []
    for p in str(s).split():
        p = p[2:] if p.startswith("##") else p
        if p == "▁": out.append("▁")
        else: out.append(p.lstrip("▁"))
    return out
def width(t):
    return TextPath((0, 0), t, prop=FPU if t == "▁" else FP).get_extents().width
def boxes(ax, x, y, ps, fc, ec):
    for p in ps:
        w = max(width(p), 3.0) + 5.4
        ax.add_patch(FancyBboxPatch((x + 1.2, y - 5.6), w - 2.4, 11.2, boxstyle="round,pad=0,rounding_size=2.2", fc=fc, ec=ec, lw=0.6, zorder=2))
        ax.text(x + w / 2, y - 0.4, p, ha="center", va="center", fontproperties=FPU if p == "▁" else FP, color=INK2 if p == "▁" else INK, zorder=3)
        x += w + 1.6
    return x
fig = plt.figure(figsize=(W2, 4.1))
gs = fig.add_gridspec(2, 2, width_ratios=[1.62, 1], height_ratios=[1, 1.12], wspace=0.13, hspace=0.98, left=0.005, right=0.985, top=0.875, bottom=0.145)
# ---------------- (a) parçalanma örnekleri
ax = fig.add_subplot(gs[:, 0]); bb = ax.get_position(); Wp, Hp = bb.width * fig.get_figwidth() * 72, bb.height * fig.get_figheight() * 72
ax.set_xlim(0, Wp); ax.set_ylim(0, Hp); ax.axis("off")
ax.text(4, Hp + 21, "How each tokenizer splits five frequent Vietnamese words", ha="left", va="bottom", fontsize=FS_T, fontweight="bold")
ax.text(4, Hp + 8, "one box = one token; upper row: intact word; lower row: diacritics removed", ha="left", va="bottom", fontsize=FS_S, color=INK2)
X0 = 82; CW = (Wp - X0) / 3; RH = (Hp - 17) / 5
for j, (m, s) in enumerate(ENC.items()):
    ax.plot([X0 + j * CW + 5], [Hp - 7], marker=s["marker"], ms=s["ms"], mfc=s["color"], mec="none", clip_on=False)
    ax.text(X0 + j * CW + 12, Hp - 7.4, s["label"], ha="left", va="center", fontsize=FS_L, fontweight="bold")
ax.plot([2, Wp - 2], [Hp - 17, Hp - 17], color=GRID, lw=0.8)
import unicodedata
def strip(w): return "".join(c for c in unicodedata.normalize("NFD", w.replace("đ", "d")) if unicodedata.category(c) != "Mn")
for i, (w, gloss) in enumerate(WORDS):
    yc = Hp - 17 - RH * (i + 0.5); y1, y2 = yc + 7.2, yc - 7.2
    if i: ax.plot([2, Wp - 2], [yc + RH / 2, yc + RH / 2], color=GRID, lw=0.5, zorder=0)
    ax.text(6, y1, w, ha="left", va="center", fontsize=8.5, fontweight="bold")
    ax.text(6 + width(w) * 8.5 / 7.5 * 1.08 + 4, y1 - 0.2, f"‘{gloss}’", ha="left", va="center", fontsize=FS_S, color=INK2, style="italic")
    ax.text(6, y2, strip(w), ha="left", va="center", fontsize=8.5, color=INK2)
    for j, (m, s) in enumerate(ENC.items()):
        r = tx[(tx.tokenizer == TK[m]) & (tx.word == w)].iloc[0]
        e1 = boxes(ax, X0 + j * CW, y1, pieces(r.pieces_clean), mpl.colors.to_rgba(s["color"], 0.20), mpl.colors.to_rgba(s["color"], 0.75))
        e2 = boxes(ax, X0 + j * CW, y2, pieces(r.pieces_stripped), "white", INK3)
        assert max(e1, e2) <= X0 + (j + 1) * CW - 2, (w, m, max(e1, e2) - X0 - (j + 1) * CW)
# ---------------- (b) sözcük başına belirteç
axb = fig.add_subplot(gs[0, 1]); t = tok[tok.lang == "vi"].set_index("tokenizer")
for k, (m, s) in enumerate(ENC.items()):
    a, b = t.loc[TK[m], "tokens_per_word_clean"], t.loc[TK[m], "tokens_per_word_stripped"]
    axb.annotate("", xy=(b, k), xytext=(a, k), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", color=s["color"], lw=1.6, shrinkA=3.2, shrinkB=0.5), zorder=2)
    axb.plot([a], [k], marker=s["marker"], ms=s["ms"], mfc=s["color"], mec="white", mew=0.7, zorder=3)
    axb.text(max(a, b) + 0.05, k, f"{a:.2f} → {b:.2f}", ha="left", va="center", fontsize=FS_S, color=INK2)
axb.set_ylim(2.55, -0.55); axb.set_yticks(range(3)); axb.set_yticklabels([s["label"] for s in ENC.values()], color=INK, fontsize=7.5)
axb.tick_params(axis="y", length=0); axb.spines["left"].set_visible(False); axb.set_xlim(0.95, 2.55); axb.set_xticks([1.0, 1.5, 2.0]); axb.grid(axis="x", zorder=0)
axb.set_xlabel("Tokens per word, intact → stripped", labelpad=2)
pb = axb.get_position(); fig.text(pb.x0 - 0.33 * pb.width, bb.y1 + 21 / 72 / fig.get_figheight(), "Tokens per word, Vietnamese test set", ha="left", va="bottom", fontsize=FS_T, fontweight="bold")
# ---------------- (c) doğruluk kaybı
axc = fig.add_subplot(gs[1, 1])
for k, (m, s) in enumerate(ENC.items()):
    va = -rem[(rem.model == m) & (rem.lang == "vi")].stripped.iloc[0]; vb = sib[(sib.model == m) & (sib.lang == "vi")]["drop"].iloc[0]
    for v, dy, alpha, lab in ((va, -0.17, 1.0, "sentiment"), (vb, 0.17, 0.45, "topic")):
        axc.barh(k + dy, v, height=0.26, color=s["color"], alpha=alpha, lw=0, zorder=2)
        axc.text(v + 1.2, k + dy, f"{v:.1f}", ha="left", va="center", fontsize=FS_S, color=INK2)
        if k == 0: axc.text(v + 10.5, k + dy, lab, ha="left", va="center", fontsize=FS_S, color=INK3, style="italic")
axc.set_ylim(2.55, -0.55); axc.set_yticks(range(3)); axc.set_yticklabels([s["label"] for s in ENC.values()], color=INK, fontsize=7.5)
axc.tick_params(axis="y", length=0); axc.set_xlim(0, 88); axc.set_xticks([0, 20, 40, 60]); axc.grid(axis="x", zorder=0)
axc.set_xlabel("Accuracy lost, all diacritics removed (points)", labelpad=2)
axc.text(-0.33, 1.08, "Accuracy lost on Vietnamese", transform=axc.transAxes, ha="left", va="bottom", fontsize=FS_T, fontweight="bold")
sub(fig, [ax], "a", 0.012); sub(fig, [axc], "c", 0.012); sub(fig, [axb], "b", axb.get_position().y0 - 0.50 / fig.get_figheight())
save(fig, "albay6")
print(t[["tokens_per_word_clean", "tokens_per_word_stripped"]].round(2))
