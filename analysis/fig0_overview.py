from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
H = 2.95
fig = plt.figure(figsize=(W2, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
Wp, Hp = W2 * 72, H * 72; ax.set_xlim(0, Wp); ax.set_ylim(0, Hp)
def tw(t, size, weight="normal", style="normal"):
    return TextPath((0, 0), t, prop=FontProperties(family=SANS, size=size, weight=weight, style=style)).get_extents().width
RIGHT, Y = [0], [0]
def card(x, w, num, title):
    RIGHT[0] = x + w; Y[0] = Hp - 44
    ax.add_patch(FancyBboxPatch((x, 5), w, Hp - 10, boxstyle="round,pad=0,rounding_size=5", fc="white", ec=INK3, lw=0.7, zorder=1))
    ax.text(x + 9, Hp - 19, str(num), ha="left", va="center", fontsize=9, fontweight="bold", color=INK3)
    ax.text(x + 19.5, Hp - 19, title, ha="left", va="center", fontsize=9, fontweight="bold")
    ax.plot([x + 9, x + w - 9], [Hp - 30, Hp - 30], color=GRID, lw=0.8, zorder=2)
def fits(x, t, size, weight="normal", style="normal"):
    over = x + tw(t, size, weight, style) - (RIGHT[0] - 7)
    assert over <= 0, (t, round(over, 1))
def head(x, t):
    fits(x, t, 8, "bold"); ax.text(x, Y[0], t, ha="left", va="center", fontsize=8, fontweight="bold"); Y[0] -= 11.6
def body(x, t, c=INK2, size=7.0, step=10.6, **kw):
    fits(x, t, size, style=kw.get("style", "normal")); ax.text(x, Y[0], t, ha="left", va="center", fontsize=size, color=c, **kw); Y[0] -= step
def gap(d=7.5): Y[0] -= d
def chip(x, y, t, fc="white", ec=INK3, size=7.0, tc=INK):
    w = tw(t, size) + 7
    assert x + w <= RIGHT[0] - 6, (t, round(x + w - RIGHT[0] + 6, 1))
    ax.add_patch(FancyBboxPatch((x, y - 5.6), w, 11.2, boxstyle="round,pad=0,rounding_size=2.4", fc=fc, ec=ec, lw=0.55, zorder=3))
    ax.text(x + w / 2, y - 0.3, t, ha="center", va="center", fontsize=size, color=tc, zorder=4); return x + w + 2.6
def chips(x, items, **kw):
    cx = x
    for t in items: cx = chip(cx, Y[0], t, **kw)
    Y[0] -= 14.2
def arrow(x0, x1):
    ax.add_patch(FancyArrowPatch((x0, Hp / 2), (x1, Hp / 2), arrowstyle="-|>,head_width=2.4,head_length=4", color=INK3, lw=0.9, zorder=5, shrinkA=0, shrinkB=0))
def foot(x, t):
    fits(x, t, 7.0, style="italic"); ax.text(x, 17.5, t, ha="left", va="center", fontsize=7.0, color=INK3, style="italic")
G = 11; Ws = [111, 157, 102, 0]; Ws[3] = Wp - 8 - sum(Ws[:3]) - 3 * G; X = [4]
for w in Ws[:-1]: X.append(X[-1] + w + G)
for i in range(3): arrow(X[i] + Ws[i] + 1.5, X[i + 1] - 1.5)
# ---- 1 Data
x = X[0]; card(x, Ws[0], 1, "Data"); p = x + 9
head(p, "User-generated text"); body(p, "sentiment, 2 classes"); body(p, "6,000 / 1,000 / 2,000 texts")
gap(); head(p, "Parallel sentences"); body(p, "SIB-200 topic, 7 classes"); body(p, "same content in all languages")
gap(); head(p, "Ten languages"); Y[0] -= 1.5
chips(p, ORDER[:5]); chips(p, ORDER[5:])
foot(p, "+ Yoruba (supplementary)")
# ---- 2 Diacritic removal
x = X[1]; card(x, Ws[1], 2, "Diacritic removal"); p = x + 9
body(p, "share of diacritic-bearing words stripped")
EX = [("0%", ["Ürün", "çok", "güzel,", "kargo", "hızlı", "geldi."], set()),
      ("50%", ["Urun", "çok", "guzel,", "kargo", "hızlı", "geldi."], {0, 2}),
      ("100%", ["Urun", "cok", "guzel,", "kargo", "hizli", "geldi."], {0, 1, 2, 4})]
Y[0] -= 4
for r, (lab, words, ch) in enumerate(EX):
    y = Y[0]
    ax.text(x + 31, y, lab, ha="right", va="center", fontsize=7.0, color=INK3)
    cx = x + 37
    for k, wd in enumerate(words):
        w = tw(wd, 7.6)
        if k in ch: ax.add_patch(FancyBboxPatch((cx - 1.6, y - 5.6), w + 3.2, 11.2, boxstyle="round,pad=0,rounding_size=2", fc=mpl.colors.to_rgba(ORANGE, 0.24), ec="none", zorder=2))
        ax.text(cx, y - 0.3, wd, ha="left", va="center", fontsize=7.6, color=INK, zorder=3); cx += w + 3.4
    assert cx <= RIGHT[0] - 4, round(cx - RIGHT[0] + 4, 1)
    Y[0] -= 16.5
Y[0] += 2
body(p, "‘The product is very nice; delivery was fast.’", size=7.0, c=INK3, style="italic")
gap(6); head(p, "Nested levels"); body(p, "a word stripped at one level stays"); body(p, "stripped at every higher level")
gap(6); head(p, "Applied to"); body(p, "test text at 25, 50, 75 and 100%"); body(p, "training text in two of three regimes")
# ---- 3 Models
x = X[2]; card(x, Ws[2], 3, "Models"); p = x + 9
head(p, "Fine-tuned encoders")
for s in ENC.values():
    ax.plot([p + 3.5], [Y[0] + 0.3], marker=s["marker"], ms=s["ms"] - 0.4, mfc=s["color"], mec="none", zorder=3); body(p + 11, s["label"], c=INK, size=7.5, step=11)
Y[0] -= 1.5; body(p, "three training regimes:")
Y[0] -= 2; chips(p, ("intact", "mixed", "stripped"))
Y[0] += 1; body(p, "3 random seeds each")
body(p, "also AfroXLMR (Yoruba),", size=6.9, c=INK3); body(p, "PhoBERT, ViSoBERT (vi)", size=6.9, c=INK3)
gap(); head(p, "Zero-shot LLMs")
for s in LLM.values():
    ax.plot([p + 3.5], [Y[0] + 0.3], marker=s["marker"], ms=s["ms"] - 0.3, mfc=s.get("mfc"), mec=s["color"], mew=0.8, zorder=3); body(p + 11, s["label"].split(",")[0], c=INK, size=7.5, step=11)
foot(p, "label-token scoring")
# ---- 4 Evaluation
x = X[3]; card(x, Ws[3], 4, "Evaluation"); p = x + 9
head(p, "Test conditions"); Y[0] -= 1.5
chips(p, ("intact", "stripped"))
chips(p, ("lexicon-restored",), fc=mpl.colors.to_rgba(BLUE, 0.10), ec=mpl.colors.to_rgba(BLUE, 0.6))
body(p, "four lexicon sources;", size=6.9, c=INK3); body(p, "strip-first or pass-through", size=6.9, c=INK3)
gap(3); head(p, "Measure"); body(p, "accuracy on texts with"); body(p, "at least one diacritic;"); body(p, "95% bootstrap intervals")
gap(); head(p, "Explanations tested")
body(p, "density, tokenization,"); body(p, "collisions, exposure")
foot(p, "522 fine-tuning runs")
save(fig, "albay1")
