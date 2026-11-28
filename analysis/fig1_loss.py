from figstyle import *
import numpy as np
D = data(); rem, sib, llm, st, sst = D["rem"], D["sib"], D["llm"], D["stats"].set_index("lang"), D["sibstats"].set_index("lang")
def enc_a(m, l):
    r = rem[(rem.model == m) & (rem.lang == l)].iloc[0]; return -r.stripped, -r.stripped_hi, -r.stripped_lo
def enc_b(m, l):
    r = sib[(sib.model == m) & (sib.lang == l)].iloc[0]; return r["drop"], r.lo, r.hi
def llm_get(task):
    def f(m, l):
        r = llm[(llm.task == task) & (llm.model == m) & (llm.lang == l)].iloc[0]; return r["drop"], r.lo, r.hi
    return f
PAN = [("a", "User-generated text, sentiment", enc_a, llm_get("sentiment"), st["test_pct_words_with_diacritics"]),
       ("b", "Parallel sentences (SIB-200), topic", enc_b, llm_get("topic"), sst["test_pct_words_with_diacritics"])]
series = [(m, s, "enc") for m, s in ENC.items()] + [(m, s, "llm") for m, s in LLM.items()]
OFF = np.linspace(-0.30, 0.30, 5)
eu = ORDER[1:]
fig = plt.figure(figsize=(W2, 4.95))
gs = fig.add_gridspec(2, 2, height_ratios=[0.86, 9 * 0.29], hspace=0.20, wspace=0.40, left=0.128, right=0.985, top=0.868, bottom=0.135)
for j, (tag, title, fe, fl, dens) in enumerate(PAN):
    top, bot = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
    # --- Vietnamca şeridi (kendi ölçeği)
    for k, (m, s, kind) in enumerate(series):
        v, lo, hi = (fe if kind == "enc" else fl)(m, "vi")
        mk(top, v, OFF[k] * 1.25, s, lo, hi)
        top.text(hi + 1.3, OFF[k] * 1.25, f"{v:.1f}", va="center", ha="left", fontsize=FS_S, color=INK2)
    top.set_xlim(0, 76); top.set_ylim(0.5, -0.5); top.set_yticks([0]); top.set_yticklabels(["Vietnamese"], fontsize=FS_L, color=INK)
    top.set_xticks([0, 20, 40, 60]); top.tick_params(axis="y", length=0, pad=22); top.grid(axis="x", zorder=0)
    top.spines["left"].set_visible(False)
    top.text(-0.012, 0.5, f"{dens['vi']:.0f}", transform=top.transAxes, ha="right", va="center", fontsize=FS_S, color=INK3)
    top.text(-0.235, 1.13, title, transform=top.transAxes, ha="left", va="bottom", fontsize=FS_T, fontweight="bold")
    top.text(1.0, 0.05, "separate scale", transform=top.transAxes, ha="right", va="bottom", fontsize=FS_S, color=INK3, style="italic")
    # --- dokuz Avrupa dili (ortak ölçek)
    rows(bot, len(eu))
    for i, l in enumerate(eu):
        for k, (m, s, kind) in enumerate(series):
            v, lo, hi = (fe if kind == "enc" else fl)(m, l)
            mk(bot, v, i + OFF[k], s, lo, hi)
        bot.text(-0.012, i, f"{dens[l]:.0f}", transform=bot.get_yaxis_transform(), ha="right", va="center", fontsize=FS_S, color=INK3)
    bot.axvline(0, color=INK3, lw=0.7, zorder=1)
    bot.set_xlim(-6.5, 19.5); bot.set_ylim(len(eu) - 0.5, -0.5)
    bot.set_yticks(range(len(eu))); bot.set_yticklabels([LANG[l] for l in eu], fontsize=FS_L, color=INK)
    bot.tick_params(axis="y", length=0, pad=22); bot.set_xticks([-5, 0, 5, 10, 15]); bot.grid(axis="x", zorder=0)
    bot.spines["left"].set_visible(False)
    bot.set_xlabel("Accuracy lost with all diacritics removed (points)", labelpad=3)
    sub(fig, [bot], tag, 0.012)
fig.legend(handles=[handle(s) for _, s, _ in series], loc="upper center", ncol=5, bbox_to_anchor=(0.555, 1.0), columnspacing=1.5, handletextpad=0.3)
save(fig, "albay2")
