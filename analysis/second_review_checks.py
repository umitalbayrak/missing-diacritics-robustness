# Re-analyses requested in the second round of pre-submission review, computed from stored predictions (no new training).
# Run from the repository root:  python analysis/second_review_checks.py > analysis/output/second_review_checks.txt
import glob, itertools, os, warnings
import numpy as np, pandas as pd
from scipy import stats as ss
import statsmodels.api as sm
warnings.filterwarnings("ignore")
P = os.environ.get("RES_MAIN", "results/main"); P3 = os.environ.get("RES_EK3", "results/second_run"); PS = os.environ.get("RES_SUP", "results/supplementary")
OUT = os.environ.get("OUT_DIR", "analysis/output"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261130); B = 20000; BH = 5000
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; EU = LANGS[1:]; SEEDS = [13, 42, 7]
pd.set_option("display.width", 280); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 60)
def old(l, m, reg): return [np.load(f"{P}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]
def new(l, m): return [np.load(f"{P3}/preds/ek3__{l}__{m}__{s}.npz") for s in SEEDS]
def corr(zs, key): return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
def ci(d, b=B):
    """Paired bootstrap over texts of a per-text difference d (averaged over seeds): mean, 95% interval, two-sided p (floor 1/b)."""
    n = len(d); bs = np.concatenate([d[rng.integers(0, n, (2000, n))].mean(1) for _ in range(b // 2000)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return d.mean() * 100, round(np.percentile(bs, 2.5) * 100, 10) + 0.0, round(np.percentile(bs, 97.5) * 100, 10) + 0.0, max(p, 1 / b)   # rounding removes floating-point residue such as -1e-17 at an endpoint that is exactly zero
def ci_h(D, b=BH):
    """Seeds and texts resampled jointly; D is seed x text."""
    S, n = D.shape; out = np.empty(b)
    for i in range(0, b, 250):
        k = min(250, b - i); si = rng.integers(0, S, (k, S)); ti = rng.integers(0, n, (k, n))
        out[i:i + k] = D[si[:, :, None], ti[:, None, :]].mean((1, 2))
    return round(np.percentile(out, 2.5) * 100, 10) + 0.0, round(np.percentile(out, 97.5) * 100, 10) + 0.0
def perm_p(d, b=B):
    """Paired sign-flip permutation test of mean(d) = 0 (exchangeability of the two conditions within a text)."""
    n = len(d); obs = abs(d.mean()); cnt = 0
    for _ in range(b // 2000):
        s = rng.choice([-1.0, 1.0], (2000, n)); cnt += (np.abs((s * d).mean(1)) >= obs - 1e-15).sum()
    return (cnt + 1) / (b + 1)
def holm(p, alpha=0.05):
    p = np.asarray(p); o = np.argsort(p); m = len(p); rej = np.zeros(m, bool); adj = np.empty(m); run = 0.0; ok = True
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run; ok = ok and p[i] <= alpha / (m - k); rej[i] = ok
    return rej, adj
PERM = {}
def exact_spearman(x, y):
    """Spearman rho with an exact two-sided permutation p-value (all n! orderings; n <= 10)."""
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
    if n not in PERM: PERM[n] = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    rx, ry = ss.rankdata(x), ss.rankdata(y); rx, ry = rx - rx.mean(), ry - ry.mean(); den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    r = (rx * ry).sum() / den; cnt = 0
    for i in range(0, len(PERM[n]), 400000):
        cnt += int((np.abs((ry[PERM[n][i:i + 400000]] * rx).sum(1) / den) >= abs(r) - 1e-12).sum())
    return r, ss.spearmanr(x, y).pvalue, cnt / len(PERM[n])
def fmt(t, k=2): return f"{t[0]:.{k}f} [{t[1]:.{k}f}, {t[2]:.{k}f}]"

# ======================================================================================================================
print("== 1. Remedies across the two training runs: final accuracy on fully stripped text (affected texts, %) ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo, zm, zf, zn = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"), new(l, m); a = zo[0]["affected"]
        O0, O100, OR, M0, M100, F = (corr(zo, "r0"), corr(zo, "r100"), corr(zo, "restore"), corr(zm, "r0"), corr(zm, "r100"), corr(zf, "fold"))
        N0, N100, NR, NT, NT1 = (corr(zn, k) for k in ("r0", "r100", "restore", "restore_train", "restore_train1"))
        ident = all((x[k] == y_[k]).all() for x, y_ in zip(zo, zn) for k in ("r0", "r25", "r50", "r75", "r100", "restore"))
        A = lambda X: X[:, a].mean(0)
        d = dict(lang=l, model=SHORT[m], identical=ident, n_aff=int(a.sum()))
        for k, X in (("intact1", O0), ("strip1", O100), ("lex1", OR), ("mix1", M100), ("fold1", F), ("mix_intact1", M0), ("intact2", N0), ("strip2", N100), ("lex2", NR), ("train2", NT), ("train1_2", NT1)):
            d[k] = X[:, a].mean() * 100
        for nm, v in (("loss1", A(O0 - O100)), ("loss2", A(N0 - N100)),
                      ("acc_train_mix", A(NT - M100)), ("acc_train_fold", A(NT - F)), ("acc_lex1_mix", A(OR - M100)), ("acc_lex1_fold", A(OR - F)),
                      ("dg_train_mix", A((NT - N100) - (M100 - O100))), ("dg_train_fold", A((NT - N100) - (F - O100))),
                      ("g_train2", A(NT - N100)), ("g_lex2", A(NR - N100)), ("d_train_lex2", A(NT - NR))):
            c = ci(v); d[nm], d[nm + "_lo"], d[nm + "_hi"] = c[:3]
        rows.append(d)
X1 = pd.DataFrame(rows); X1["sig"] = X1.loss1_lo > 0; X1.to_csv(f"{OUT}/r2_cross_run.csv", index=False)
S22 = X1[X1.sig]
print(X1[["lang", "model", "identical", "intact1", "strip1", "lex1", "mix1", "fold1", "intact2", "strip2", "lex2", "train2"]].round(2).to_string(index=False))
for sub, nm in ((S22, "all 22"), (S22[S22.identical], "identical predictions"), (S22[~S22.identical], "differing predictions")):
    print(f"  {nm} (n={len(sub)}): training-only lexicon (run 2) minus mixed training (run 1), final accuracy: >0 in {(sub.acc_train_mix > 0).sum()}, "
          f"measurably higher {(sub.acc_train_mix_lo > 0).sum()}, measurably lower {(sub.acc_train_mix_hi < 0).sum()}, median {sub.acc_train_mix.median():.2f} | "
          f"minus consistent stripping: >0 {(sub.acc_train_fold > 0).sum()}, higher {(sub.acc_train_fold_lo > 0).sum()}, lower {(sub.acc_train_fold_hi < 0).sum()}, median {sub.acc_train_fold.median():.2f}")
    print(f"      (regained-points comparison: vs mixed >0 {(sub.dg_train_mix > 0).sum()}, measurable {(sub.dg_train_mix_lo > 0).sum()}; vs stripping >0 {(sub.dg_train_fold > 0).sum()}, measurable {(sub.dg_train_fold_lo > 0).sum()})")
print("  identical cells among the 22:", S22[S22.identical][["lang", "model"]].values.tolist())
print("  differing cells among the 22:", S22[~S22.identical][["lang", "model"]].values.tolist())
print("  cells where the final-accuracy ordering differs from the regained-points ordering:",
      S22[(np.sign(S22.acc_train_mix) != np.sign(S22.dg_train_mix)) | (np.sign(S22.acc_train_fold) != np.sign(S22.dg_train_fold))][["lang", "model", "acc_train_mix", "dg_train_mix", "acc_train_fold", "dg_train_fold"]].round(2).values.tolist())
sh = lambda g, l: 100 * g / l
S22 = S22.assign(s_lex1=sh(S22.lex1 - S22.strip1, S22.loss1), s_mix1=sh(S22.mix1 - S22.strip1, S22.loss1), s_fold1=sh(S22.fold1 - S22.strip1, S22.loss1),
                 s_lex2=sh(S22.lex2 - S22.strip2, S22.loss2), s_train2=sh(S22.train2 - S22.strip2, S22.loss2))
print("  median share regained (22): run 1 pooled %.1f, mixed %.1f, stripping %.1f | run 2 pooled %.1f, training-only %.1f" % tuple(S22[c].median() for c in ("s_lex1", "s_mix1", "s_fold1", "s_lex2", "s_train2")))
print("  median points regained (22): run 1 pooled %.2f, mixed %.2f, stripping %.2f | run 2 pooled %.2f, training-only %.2f" % (
    (S22.lex1 - S22.strip1).median(), (S22.mix1 - S22.strip1).median(), (S22.fold1 - S22.strip1).median(), (S22.lex2 - S22.strip2).median(), (S22.train2 - S22.strip2).median()))

# ======================================================================================================================
print("\n== 2. Loss tests: bootstrap p (20,000 resamples, floor 1/20,000), Holm-adjusted p, sign-flip permutation p ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo = old(l, m, "clean"); a = zo[0]["affected"]; D = (corr(zo, "r0") - corr(zo, "r100"))[:, a]
        c = ci(D.mean(0)); hl = ci_h(D); rows.append(dict(lang=l, model=SHORT[m], loss=c[0], lo=c[1], hi=c[2], p_boot=c[3], p_perm=perm_p(D.mean(0)), h_lo=hl[0], h_hi=hl[1]))
X2 = pd.DataFrame(rows); X2["holm_boot"], X2["p_holm_boot"] = holm(X2.p_boot); X2["holm_perm"], X2["p_holm_perm"] = holm(X2.p_perm)
X2.to_csv(f"{OUT}/r2_loss_tests.csv", index=False)
print(X2.round(5).to_string(index=False))
print("  measurable (texts):", int((X2.lo > 0).sum()), "| seeds+texts:", int((X2.h_lo > 0).sum()), "| Holm bootstrap:", int(X2.holm_boot.sum()), "| Holm permutation:", int(X2.holm_perm.sum()),
      "| differ:", X2[X2.holm_boot != X2.holm_perm][["lang", "model"]].values.tolist())
print("  smallest p that is not floored:", X2[X2.p_boot > 1 / B].p_boot.min())

# ======================================================================================================================
print("\n== 3. Rank correlations across languages: exact permutation p-values, leave-one-out, Vietnamese included, Spanish excluded ==")
st = pd.read_csv(f"{P}/stats_lang.csv").set_index("lang"); s3 = pd.read_csv(f"{P3}/ek3_stats_lang.csv").set_index("lang"); sst = pd.read_csv(f"{PS}/sib_stats.csv").set_index("lang")
L = X2.pivot(index="lang", columns="model", values="loss")
sib = []
for f in glob.glob(f"{PS}/sib_preds/*.npz"):
    _, lang, model, seed = os.path.basename(f)[:-4].split("__")
    if lang != "yo": sib.append((lang, model, int(seed), f))
SIB = {}
for (lang, model), g in pd.DataFrame(sib, columns=["lang", "model", "seed", "f"]).groupby(["lang", "model"]):
    zs = [np.load(f) for f in g.sort_values("seed").f]; a = zs[0]["affected"].astype(bool)
    D = (corr(zs, "r0") - corr(zs, "r100"))[:, a]; c = ci(D.mean(0)); hl = ci_h(D)
    SIB[(lang, SHORT.get(model, model))] = dict(loss=c[0], lo=c[1], hi=c[2], p=c[3], p_perm=perm_p(D.mean(0)), h_lo=hl[0], h_hi=hl[1], n_aff=int(a.sum()),
                                                gain=ci((corr(zs, "restore") - corr(zs, "r100"))[:, a].mean(0)))
XS = pd.DataFrame([dict(lang=k[0], model=k[1], **{kk: vv for kk, vv in v.items() if kk != "gain"}, gain=v["gain"][0], gain_lo=v["gain"][1], gain_hi=v["gain"][2]) for k, v in SIB.items()])
XS["holm"], XS["p_holm"] = holm(XS.p); XS["holm_perm"], XS["p_holm_perm"] = holm(XS.p_perm); XS.to_csv(f"{OUT}/r2_parallel_tests.csv", index=False)
print("  parallel data: measurable", int((XS.lo > 0).sum()), "| seeds+texts", int((XS.h_lo > 0).sum()), "| Holm", int(XS.holm.sum()), "| Holm permutation", int(XS.holm_perm.sum()))
print(XS.sort_values(["lang", "model"]).round(4).to_string(index=False))
LS = XS.pivot(index="lang", columns="model", values="loss")
dens, sdens = st.test_pct_words_with_diacritics, sst.test_pct_words_with_diacritics
cors = []
def add(name, x, y, langs):
    r, pa, pe = exact_spearman(x.loc[langs], y.loc[langs])
    loo = [exact_spearman(x.loc[[q for q in langs if q != d]], y.loc[[q for q in langs if q != d]])[0] for d in langs]
    cors.append(dict(analysis=name, n=len(langs), rho=r, p_asymptotic=pa, p_exact=pe, loo_min=min(loo), loo_max=max(loo)))
for mo in ("XLM-R", "mBERT", "mDeBERTa"):
    add(f"sentiment density | {mo}", dens, L[mo], EU); add(f"parallel density | {mo}", sdens, LS[mo], EU)
    add(f"sentiment density, with Vietnamese | {mo}", dens, L[mo], LANGS); add(f"parallel density, with Vietnamese | {mo}", sdens, LS[mo], LANGS)
    add(f"sentiment density, without Spanish | {mo}", dens, L[mo], [q for q in EU if q != "es"]); add(f"parallel density, without Spanish | {mo}", sdens, LS[mo], [q for q in EU if q != "es"])
    add(f"sentiment char share changed | {mo}", s3.pct_chars_changed_full, L[mo], EU)
    for c in ("pct_tokens_collision_diacritized", "pct_tokens_collision", "cond_entropy_bits"):
        add(f"sentiment {c} | {mo}", st[c], L[mo], EU)
for a_, b_ in (("XLM-R", "mBERT"), ("XLM-R", "mDeBERTa"), ("mBERT", "mDeBERTa")):
    add(f"between models | {a_} vs {b_}", L[a_], L[b_], EU)
XC = pd.DataFrame(cors); XC.to_csv(f"{OUT}/r2_correlations.csv", index=False); print(XC.round(4).to_string(index=False))
# difference between parallel and sentiment rank correlations: bootstrap over the nine languages
dd = []
for mo in ("XLM-R", "mBERT", "mDeBERTa"):
    bs = []
    for _ in range(5000):
        ix = rng.choice(EU, len(EU), replace=True)
        if len(set(ix)) < 4: continue
        bs.append(ss.spearmanr(sdens.loc[ix], LS.loc[ix, mo]).statistic - ss.spearmanr(dens.loc[ix], L.loc[ix, mo]).statistic)
    bs = np.array(bs); bs = bs[~np.isnan(bs)]; dd.append(f"{mo}: {np.percentile(bs, 2.5):.2f}..{np.percentile(bs, 97.5):.2f}")
print("  parallel minus sentiment rho, bootstrap over languages (95%):", " | ".join(dd))

# ======================================================================================================================
print("\n== 4. Language-level measures (supplementary table) ==")
tk = pd.read_csv(f"{P}/stats_tokens.csv"); tk["m"] = tk.tokenizer.str.split("/").str[-1].map(SHORT)
lv = pd.DataFrame(dict(density=st.test_pct_words_with_diacritics, chars_changed=s3.pct_chars_changed_full, narrow=st.pct_tokens_collision_diacritized,
                       broad=st.pct_tokens_collision, entropy=st.cond_entropy_bits, realized25=s3.realized_rate_r25, realized50=s3.realized_rate_r50, realized75=s3.realized_rate_r75)).loc[LANGS]
for mo in ("XLM-R", "mBERT", "mDeBERTa"):
    t = tk[tk.m == mo].set_index("lang"); lv[f"tpw_intact_{mo}"] = t.tokens_per_word_clean; lv[f"tpw_strip_{mo}"] = t.tokens_per_word_stripped; lv[f"infl_{mo}"] = t.inflation
lv.to_csv(f"{OUT}/r2_language_measures.csv"); print(lv.round(3).to_string())

# ======================================================================================================================
print("\n== 5. Vietnamese mark layers (second run): four conditions, layer contrast, interaction ==")
v = []
for m in MODELS:
    zn = new("vi", m); C = {k: corr(zn, k).mean(0) for k in ("r0", "r100", "tone_only", "quality_only")}
    full, tone, seg = ci(C["r0"] - C["r100"]), ci(C["r0"] - C["tone_only"]), ci(C["r0"] - C["quality_only"])
    lay = ci(C["quality_only"] - C["tone_only"]); inter = ci((C["r0"] - C["tone_only"]) + (C["r0"] - C["quality_only"]) - (C["r0"] - C["r100"]))
    pos = {k: 100 * np.mean([z[k].mean() for z in zn]) for k in ("r0", "tone_only", "quality_only", "r100")}
    v.append(dict(model=SHORT[m], intact=C["r0"].mean() * 100, full=full[0], full_lo=full[1], full_hi=full[2], tone=tone[0], tone_lo=tone[1], tone_hi=tone[2],
                  seg=seg[0], seg_lo=seg[1], seg_hi=seg[2], tone_minus_seg=lay[0], tms_lo=lay[1], tms_hi=lay[2], inter=inter[0], inter_lo=inter[1], inter_hi=inter[2],
                  pos_intact=pos["r0"], pos_tone=pos["tone_only"], pos_seg=pos["quality_only"], pos_full=pos["r100"]))
XV = pd.DataFrame(v); XV.to_csv(f"{OUT}/r2_vi_layers.csv", index=False); print(XV.round(2).to_string(index=False))
print("  word shares (alphabetic tokens of the test set): tone %.1f, segmental %.1f" % (s3.loc["vi", "pct_words_tone"], s3.loc["vi", "pct_words_quality"]))

# ======================================================================================================================
print("\n== 6. Pass-through versus strip-first restoration (second run), direct paired differences, three decimals ==")
e3 = []
for l in LANGS:
    for m in MODELS:
        zn = new(l, m); a = zn[0]["affected"]; N = {k: corr(zn, k)[:, a].mean(0) for k in ("r0", "r50", "restore", "pass_r0", "pass_r50")}
        e3.append(dict(lang=l, model=SHORT[m], **{f"{k}{s}": v_ for k, t in (("int_strip", ci(N["restore"] - N["r0"])), ("int_pass", ci(N["pass_r0"] - N["r0"])),
                                                                             ("h_strip", ci(N["restore"] - N["r50"])), ("h_pass", ci(N["pass_r50"] - N["r50"])),
                                                                             ("h_pass_minus_strip", ci(N["pass_r50"] - N["restore"])), ("int_pass_minus_strip", ci(N["pass_r0"] - N["restore"])))
                                                 for s, v_ in zip(("", "_lo", "_hi"), t[:3])}))
XP = pd.DataFrame(e3); XP.to_csv(f"{OUT}/r2_pass_through.csv", index=False); print(XP.round(3).to_string(index=False))
print("  pass-through on intact text: point estimates %.3f..%.3f; lower interval ends down to %.3f; measurable decreases:" % (XP.int_pass.min(), XP.int_pass.max(), XP.int_pass_lo.min()),
      XP[XP.int_pass_hi < 0][["lang", "model", "int_pass", "int_pass_lo", "int_pass_hi"]].round(3).values.tolist())

# ======================================================================================================================
print("\n== 7. Controls: Polish tweets, Yoruba, cross-domain Polish lexicon (both directions) ==")
ctl = []
for l, m, src in (("pl_tw", "xlm-roberta-base", P), ("yo", "afro-xlmr-base", P)):
    zc = [np.load(f"{src}/preds/{l}__{m}__clean__{s}.npz") for s in SEEDS]; a = zc[0]["affected"]; C0, C100, CR = corr(zc, "r0"), corr(zc, "r100"), corr(zc, "restore")
    row = dict(corpus=l, model=m, n_aff=int(a.sum()), n=len(a), intact=C0[:, a].mean() * 100)
    for nm, v in (("loss", (C0 - C100)[:, a].mean(0)), ("lex", (CR - C100)[:, a].mean(0))):
        c = ci(v); row.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2]})
    for reg, key in (("mixed", "r100"), ("folded", "fold")):
        zz = [np.load(f"{src}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]; c = ci((corr(zz, key) - C100)[:, a].mean(0)); row.update({reg: c[0], reg + "_lo": c[1], reg + "_hi": c[2]})
    ctl.append(row)
XK = pd.DataFrame(ctl); XK.to_csv(f"{OUT}/r2_controls.csv", index=False); print(XK.round(2).to_string(index=False))
xd = []
for l, ms in (("pl", MODELS), ("pl_tw", ["xlm-roberta-base"])):
    for m in ms:
        zn = new(l, m); a = zn[0]["affected"]; C = {k: corr(zn, k)[:, a].mean(0) for k in ("r0", "r100", "restore", "restore_xdom")}
        loss, own, oth, dif = ci(C["r0"] - C["r100"]), ci(C["restore"] - C["r100"]), ci(C["restore_xdom"] - C["r100"]), ci(C["restore_xdom"] - C["restore"])
        xd.append(dict(test=l, model=SHORT[m], loss=loss[0], loss_lo=loss[1], loss_hi=loss[2], own=own[0], own_lo=own[1], own_hi=own[2], other=oth[0], other_lo=oth[1], other_hi=oth[2], diff=dif[0], diff_lo=dif[1], diff_hi=dif[2]))
XD = pd.DataFrame(xd); XD.to_csv(f"{OUT}/r2_cross_domain.csv", index=False); print(XD.round(2).to_string(index=False))
print("  word accuracy: reviews own %.1f, with tweet lexicon %.1f | tweets own %.1f, with review lexicon %.1f | lexicon sizes: reviews %d, tweets %d" % (
    s3.loc["pl", "word_acc_affected_full"], s3.loc["pl", "word_acc_affected_xdom"], s3.loc["pl_tw", "word_acc_affected_full"], s3.loc["pl_tw", "word_acc_affected_xdom"], s3.loc["pl", "lexicon_full"], s3.loc["pl_tw", "lexicon_full"]))

# ======================================================================================================================
print("\n== 8. Test texts without any diacritic: restoration pipeline minus no pipeline (first run, intact-regime models) ==")
u = []
for l in LANGS:
    Cs = []
    for m in MODELS:
        zo = old(l, m, "clean"); na = ~zo[0]["affected"]
        if na.sum() == 0: continue
        d_ = (corr(zo, "restore") - corr(zo, "r0"))[:, na].mean(0); Cs.append(d_); c = ci(d_); u.append(dict(lang=l, model=SHORT[m], n=int(na.sum()), diff=c[0], lo=c[1], hi=c[2]))
    if Cs:
        c = ci(np.mean(Cs, 0)); u.append(dict(lang=l, model="mean of three", n=int(na.sum()), diff=c[0], lo=c[1], hi=c[2]))
XU = pd.DataFrame(u); XU.to_csv(f"{OUT}/r2_diacritic_free.csv", index=False); print(XU.round(2).to_string(index=False))
print("  measurable (mean of three):", XU[(XU.model == "mean of three") & ((XU.lo > 0) | (XU.hi < 0))][["lang", "n", "diff", "lo", "hi"]].round(2).values.tolist())

# ======================================================================================================================
print("\n== 9. Partial removal (first run): loss by rate with text and seed+text intervals; mixed training at every rate ==")
pr = []
for l in LANGS:
    for m in MODELS:
        zo, zm = old(l, m, "clean"), old(l, m, "mixed"); a = zo[0]["affected"]; C0 = corr(zo, "r0")[:, a]; LEX = corr(zo, "restore")[:, a]
        for r in (25, 50, 75, 100):
            Cr, Mr = corr(zo, f"r{r}")[:, a], corr(zm, f"r{r}")[:, a]
            lo_ = ci((C0 - Cr).mean(0)); h = ci_h(C0 - Cr); mg = ci((Mr - Cr).mean(0)); mi = ci((Mr - C0).mean(0)); lm = ci((LEX - Mr).mean(0))
            pr.append(dict(lang=l, model=SHORT[m], rate=r, loss=lo_[0], lo=lo_[1], hi=lo_[2], h_lo=h[0], h_hi=h[1], mix_gain=mg[0], mix_gain_lo=mg[1], mix_gain_hi=mg[2],
                           mix_rel_intact=mi[0], mix_rel_lo=mi[1], mix_rel_hi=mi[2], lex_minus_mix=lm[0], lmm_lo=lm[1], lmm_hi=lm[2]))
XR = pd.DataFrame(pr); XR.to_csv(f"{OUT}/r2_partial_removal.csv", index=False)
print(XR[XR.rate < 100].round(2).to_string(index=False))
H = XR[(XR.rate == 50)].merge(X2[["lang", "model", "lo"]].rename(columns={"lo": "full_lo"}), on=["lang", "model"]); H = H[H.full_lo > 0]
print("  at 50%% (22 cells): loss measurable %d, seeds+texts %d | mixed training gain over intact model measurable %d (median %.2f) | strip-first lexicon minus mixed: >0 %d, measurable higher %d, lower %d" % (
    (H.lo > 0).sum(), (H.h_lo > 0).sum(), (H.mix_gain_lo > 0).sum(), H.mix_gain.median(), (H.lex_minus_mix > 0).sum(), (H.lmm_lo > 0).sum(), (H.lmm_hi < 0).sum()))
print("  Vietnamese at 50%:", H[H.lang == "vi"][["model", "loss", "mix_gain", "mix_rel_intact", "lex_minus_mix", "lmm_lo", "lmm_hi"]].round(2).values.tolist())
for r in (25, 75):
    R = XR[XR.rate == r].merge(X2[["lang", "model", "lo"]].rename(columns={"lo": "full_lo"}), on=["lang", "model"]); R = R[R.full_lo > 0]
    print(f"  at {r}%: loss measurable {(R.lo > 0).sum()}/22, seeds+texts {(R.h_lo > 0).sum()}; European range {R[R.lang != 'vi'].loss.min():.2f}..{R[R.lang != 'vi'].loss.max():.2f}")

# ======================================================================================================================
print("\n== 10. Vietnamese class shift (first run) and PhoBERT segmentation ==")
for m in MODELS:
    zo = old("vi", m, "clean"); y = zo[0]["y"]
    pos0, pos1 = np.mean([z["r0"].mean() for z in zo]) * 100, np.mean([z["r100"].mean() for z in zo]) * 100
    rec = lambda k, c: np.mean([((z[k] == c) & (y == c)).sum() / (y == c).sum() for z in zo]) * 100
    print(f"  {SHORT[m]}: positive predictions intact {pos0:.1f}%, stripped {pos1:.1f}% | recall negative {rec('r0', 0):.1f}→{rec('r100', 0):.1f}, positive {rec('r0', 1):.1f}→{rec('r100', 1):.1f}")
sg = pd.read_csv(f"{P3}/ek3_segmentation_vi.csv"); print("  segmenter: joins intact %d, stripped %d; identical segmentation %.1f%% of test texts" % (sg.n_joined_intact.sum(), sg.n_joined_stripped.sum(), 100 * sg.same_segmentation.mean()))

# ======================================================================================================================
print("\n== 11. Harmful-change regression: specification checks ==")
PRED = ["frac_aff", "frac_coll", "frac_unseen_strip", "frac_unseen_orig", "infl", "log_words"]
def frame(m, langs):
    fr = []
    for l in langs:
        f = pd.read_csv(f"{P}/test_features_{l}.csv"); g2 = pd.read_csv(f"{P3}/features/features_{l}.csv")
        assert (f.idx.values == g2.idx.values).all() and (f.n_affected.values == g2.n_affected.values).all()
        f["frac_aff"] = f.n_affected / f.n_words; f["frac_coll"] = f.n_collision / f.n_words; f["frac_unseen_strip"] = (f.n_affected - f.n_stripped_seen_in_train) / f.n_words
        f["frac_unseen_orig"] = (f.n_affected - f.n_original_seen_in_train) / f.n_words; f["infl"] = f[f"len_stripped__{m}"] / f[f"len_clean__{m}"]; f["log_words"] = np.log(f.n_words.clip(lower=1))
        f["mean_logfreq"] = g2.sum_log_freq_orig / g2.n_affected.clip(lower=1); f["char_burden"] = g2.n_marks / g2.n_chars.clip(lower=1)
        f["fits"] = (f[f"len_clean__{m}"] <= 128) & (f[f"len_stripped__{m}"] <= 128); f["lang"] = l
        for si, z in enumerate(old(l, m, "clean")):
            g = f.copy(); g["seed"] = si; g["c0"] = (z["r0"] == z["y"]).astype(int); g["c100"] = (z["r100"] == z["y"]).astype(int); g["tid"] = l + "_" + g.idx.astype(str); fr.append(g)
    F = pd.concat(fr, ignore_index=True); return F[(F.n_affected > 0) & (F.n_words > 0)]
def fit(H, preds, y, fe_lang=True, extra=()):
    Xs = H[preds].astype(float); Xs = (Xs - Xs.mean()) / Xs.std()
    parts = [Xs]
    if fe_lang and H.lang.nunique() > 1: parts.append(pd.get_dummies(H.lang, drop_first=True).astype(float))
    for e in extra: parts.append(pd.get_dummies(H[e].astype(str), prefix=e, drop_first=True).astype(float))
    X = sm.add_constant(pd.concat(parts, axis=1))
    try: r = sm.Logit(y, X).fit(disp=0, maxiter=500, cov_type="cluster", cov_kwds=dict(groups=pd.factorize(H.tid)[0]))
    except Exception: return None
    return r
specs = {"original": (PRED, ()), "log-frequency instead of unseen-intact": ([p for p in PRED if p != "frac_unseen_orig"] + ["mean_logfreq"], ()),
         "log-frequency added": (PRED + ["mean_logfreq"], ()), "without diacritic share": ([p for p in PRED if p != "frac_aff"], ()),
         "unseen stripped + length + inflation only": (["frac_unseen_strip", "infl", "log_words"], ()), "plus class and seed": (PRED, ("label", "seed")),
         "plus character burden": (PRED + ["char_burden"], ())}
rows = []
for m in MODELS:
    for nm, langs in (("European", EU), ("Vietnamese", ["vi"])):
        F = frame(m, langs); Hh = F[F.c0 == 1].copy(); yh = 1 - Hh.c100; Hb = F[F.c0 == 0].copy(); yb = Hb.c100
        runs = [(k, Hh, yh, v[0], v[1]) for k, v in specs.items()] + [("beneficial changes (original)", Hb, yb, PRED, ())]
        if nm == "European":
            Hs = Hh[Hh.lang != "es"]; runs.append(("without Spanish", Hs, 1 - Hs.c100, PRED, ()))
        Ht = Hh[Hh.fits]; runs.append(("untruncated texts", Ht, 1 - Ht.c100, PRED, ()))
        for k, H_, y_, pr_, ex in runs:
            pr_ = [p for p in pr_ if H_[p].std() > 1e-9]; r = fit(H_, pr_, y_, extra=ex)
            if r is None: continue
            for p in ("frac_unseen_strip", "frac_coll", "infl", "frac_aff", "mean_logfreq", "char_burden", "frac_unseen_orig"):
                if p in r.params.index:
                    lo, hi = r.conf_int().loc[p]; rows.append(dict(model=SHORT[m], subset=nm, spec=k, pred=p, OR=np.exp(r.params[p]), lo=np.exp(lo), hi=np.exp(hi), p=r.pvalues[p], n=len(H_), prsq=r.prsquared))
        if nm == "European":                                      # language-specific association of unseen stripped forms
            for l in EU:
                H_ = Hh[Hh.lang == l]; r = fit(H_, ["frac_unseen_strip", "log_words"], 1 - H_.c100, fe_lang=False)
                if r is not None:
                    lo, hi = r.conf_int().loc["frac_unseen_strip"]; rows.append(dict(model=SHORT[m], subset=l, spec="per language", pred="frac_unseen_strip", OR=np.exp(r.params["frac_unseen_strip"]), lo=np.exp(lo), hi=np.exp(hi), p=r.pvalues["frac_unseen_strip"], n=len(H_), prsq=r.prsquared))
XG = pd.DataFrame(rows); XG.to_csv(f"{OUT}/r2_regression_specs.csv", index=False)
XG["cell"] = XG.apply(lambda r: f"{r.OR:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1)
print(XG[XG.pred == "frac_unseen_strip"].pivot_table(index=["subset", "spec"], columns="model", values="cell", aggfunc="first").to_string())
print(XG[XG.pred.isin(["frac_coll", "infl", "mean_logfreq", "char_burden"]) & (XG.spec != "per language")].pivot_table(index=["subset", "pred", "spec"], columns="model", values="cell", aggfunc="first").to_string())

# ======================================================================================================================
print("\n== 12. Share of the loss regained: subsets and interval for the median (first run) ==")
sel = X2.set_index(["lang", "model"])
D1 = {}
for l in LANGS:
    for m in MODELS:
        zo, zm, zf = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"); a = zo[0]["affected"]
        D1[(l, SHORT[m])] = {k: v[:, a].mean(0) for k, v in (("C0", corr(zo, "r0")), ("C100", corr(zo, "r100")), ("LEX", corr(zo, "restore")), ("MIX", corr(zm, "r100")), ("FOLD", corr(zf, "fold")))}
def shares(keys, idx=None):
    out = {"LEX": [], "MIX": [], "FOLD": []}
    for k in keys:
        d = D1[k]; ii = slice(None) if idx is None else idx[k[0]]
        loss = (d["C0"][ii] - d["C100"][ii]).mean()
        for r in out: out[r].append(100 * (d[r][ii] - d["C100"][ii]).mean() / loss)
    return {r: np.median(v) for r, v in out.items()}
k22 = [k for k in D1 if sel.loc[k, "lo"] > 0]; k19 = [k for k in D1 if sel.loc[k, "holm_boot"]]; k1 = [k for k in k22 if sel.loc[k, "loss"] > 1]
for nm, ks in (("22 measurable", k22), ("19 after Holm", k19), (f"{len(k1)} with loss > 1 point", k1), ("19 European measurable", [k for k in k22 if k[0] != "vi"])):
    print(f"  {nm}: median share regained", {r: round(v, 1) for r, v in shares(ks).items()})
bs = {"LEX": [], "MIX": [], "FOLD": []}
for _ in range(2000):
    idx = {l: rng.integers(0, len(D1[(l, "XLM-R")]["C0"]), len(D1[(l, "XLM-R")]["C0"])) for l in LANGS}
    s_ = shares(k22, idx)
    for r in bs: bs[r].append(s_[r])
print("  95% interval for the median share (texts resampled within language, 22 cells):", {r: (round(np.percentile(v, 2.5), 1), round(np.percentile(v, 97.5), 1)) for r, v in bs.items()})
pd.DataFrame([dict(remedy=r, median=shares(k22)[r], lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), median_holm19=shares(k19)[r]) for r, v in bs.items()]).to_csv(f"{OUT}/r3_median_share.csv", index=False)

# ======================================================================================================================
print("\n== 13. Near-duplicate threshold sensitivity (0.7, 0.8, 0.9), first run ==")
nd = []
for l in LANGS:
    g2 = pd.read_csv(f"{P3}/features/features_{l}.csv")
    for m in MODELS:
        zo = old(l, m, "clean"); a = zo[0]["affected"]; D = (corr(zo, "r0") - corr(zo, "r100")).mean(0); G = (corr(zo, "restore") - corr(zo, "r100")).mean(0)
        row = dict(lang=l, model=SHORT[m], loss=D[a].mean() * 100, gain=G[a].mean() * 100)
        for t in (0.7, 0.8, 0.9):
            k1_ = a & (g2.maxsim_train.values < t); k2_ = k1_ & (g2.maxsim_pool.values < t); c = ci(D[k1_], 5000)
            row.update({f"drop_train_{t}": int(a.sum() - k1_.sum()), f"loss_{t}": c[0], f"lo_{t}": c[1], f"drop_pool_{t}": int(a.sum() - k2_.sum()), f"gain_{t}": G[k2_].mean() * 100})
        nd.append(row)
XN = pd.DataFrame(nd); XN.to_csv(f"{OUT}/r2_near_duplicates.csv", index=False)
for t in (0.7, 0.8, 0.9):
    print(f"  threshold {t}: measurable losses {(XN[f'lo_{t}'] > 0).sum()}/30 (same as all texts: {((XN[f'lo_{t}'] > 0) == (X2.lo.values > 0)).all()}), max |loss change| {(XN.loss - XN[f'loss_{t}']).abs().max():.2f}, max |gain change| {(XN.gain - XN[f'gain_{t}']).abs().max():.2f}")
print(XN[XN.lang.isin(["vi", "sk"])][["lang", "model", "loss", "loss_0.7", "loss_0.9", "gain", "gain_0.7", "gain_0.9", "drop_pool_0.7", "drop_pool_0.9"]].round(2).to_string(index=False))

# ======================================================================================================================
print("\n== 14. Selected epochs (validation macro-F1), first run, by regime and model ==")
res = pd.read_csv(f"{P}/results.csv"); res = res[(res.cond.isin(["r0", "fold"])) & (res.lang.isin(LANGS))].drop_duplicates("run_id")
def best_ep(log):
    sc = [float(x.split("doğr.F1=")[1].split()[0]) for x in str(log).split("|") if "doğr.F1=" in x]; return int(np.argmax(sc)) + 1 if sc else np.nan
res["epoch"] = res.log.map(best_ep); res["m"] = res.model.str.split("/").str[-1].map(SHORT)
print(res.groupby(["regime", "m"]).epoch.value_counts().unstack(fill_value=0).to_string())

# ======================================================================================================================
print("\n== 15. Text lengths above 1,500 characters (zero-shot LLM input limit), sentiment test sets ==")
for l in LANGS:
    f = pd.read_csv(f"{P}/test_features_{l}.csv"); a = f.n_affected > 0
    print(f"  {l}: all {100 * (f.n_chars > 1500).mean():.2f}% | affected {100 * (f.n_chars[a] > 1500).mean():.2f}% | max {f.n_chars.max()}")

# ======================================================================================================================
print("\n== 16. Restoration gain on texts that the lexicon restores exactly versus with at least one error (first run, pooled lexicon) ==")
for l in LANGS:
    g2 = pd.read_csv(f"{P3}/features/features_{l}.csv"); ok = g2.n_wrong_full.values == 0
    for m in MODELS:
        zo = old(l, m, "clean"); a = zo[0]["affected"]; G = (corr(zo, "restore") - corr(zo, "r100")).mean(0); Dl = (corr(zo, "r0") - corr(zo, "r100")).mean(0)
        if sel.loc[(l, SHORT[m]), "lo"] > 0:
            e, w = a & ok, a & ~ok
            print(f"  {l} {SHORT[m]:8s} exact {e.sum():4d}: loss {Dl[e].mean() * 100:5.2f} gain {G[e].mean() * 100:5.2f} | with error {w.sum():4d}: loss {Dl[w].mean() * 100:5.2f} gain {G[w].mean() * 100:5.2f}")

# ======================================================================================================================
print("\n== 17. Lexicon variants in Hungarian (second run): forms occurring once admitted ==")
for m in MODELS:
    zn = new("hu", m); a = zn[0]["affected"]; C = {k: corr(zn, k)[:, a].mean(0) for k in ("r100", "restore", "restore_train", "restore_train1")}
    print(f"  {SHORT[m]}: pooled {ci(C['restore'] - C['r100'])[0]:.2f}, training-only {ci(C['restore_train'] - C['r100'])[0]:.2f}, training-only with single forms {ci(C['restore_train1'] - C['r100'])[0]:.2f} | single forms minus twice: {fmt(ci(C['restore_train1'] - C['restore_train']))}")
print("  lexicon sizes hu: pooled %d, training-only %d, with single forms %d" % (s3.loc["hu", "lexicon_full"], s3.loc["hu", "lexicon_train"], s3.loc["hu", "lexicon_train1"]))

# ======================================================================================================================
# Third round of pre-submission review. Sections 18-23 are appended so that every output above is unchanged.
# ======================================================================================================================
print("\n== 18. Parallel data: affected sentences, all 204 sentences, and the sentences affected in every language ==")
SB = {}
for (lang, model), g in pd.DataFrame(sib, columns=["lang", "model", "seed", "f"]).groupby(["lang", "model"]):
    SB[(lang, SHORT.get(model, model))] = [np.load(f) for f in g.sort_values("seed").f]
ys = {l: SB[(l, "XLM-R")][0]["y"] for l in LANGS}
assert all((ys[l] == ys["vi"]).all() for l in LANGS), "SIB-200 test sentences are not in the same order in every language"
common = np.logical_and.reduce([SB[(l, "XLM-R")][0]["affected"].astype(bool) for l in LANGS])
print(f"  sentences: 204 | affected in every language: {int(common.sum())} | affected per language:", {l: int(SB[(l, 'XLM-R')][0]['affected'].sum()) for l in LANGS})
rows = []
for (l, mo), zs in sorted(SB.items()):
    a = zs[0]["affected"].astype(bool); D = corr(zs, "r0") - corr(zs, "r100")
    for nm, k in (("affected", a), ("all", np.ones_like(a)), ("common", common)):
        c = ci(D[:, k].mean(0)); rows.append(dict(lang=l, model=mo, subset=nm, n=int(k.sum()), loss=c[0], lo=c[1], hi=c[2], p=c[3]))
X18 = pd.DataFrame(rows); X18.to_csv(f"{OUT}/r3_sib_subsets.csv", index=False)
print(X18.pivot_table(index=["lang", "model"], columns="subset", values="loss").round(2).to_string())
print("  measurable losses:", {nm: int(((X18.subset == nm) & (X18.lo > 0)).sum()) for nm in ("affected", "all", "common")})
c18 = []
for nm in ("affected", "all", "common"):
    Lsub = X18[X18.subset == nm].pivot(index="lang", columns="model", values="loss")
    for mo in ("XLM-R", "mBERT", "mDeBERTa"):
        r, pa, pe = exact_spearman(sdens.loc[EU], Lsub.loc[EU, mo]); c18.append(dict(subset=nm, model=mo, n=9, rho=r, p_exact=pe))
X18c = pd.DataFrame(c18); X18c.to_csv(f"{OUT}/r3_sib_correlations.csv", index=False); print(X18c.round(4).to_string(index=False))

# ======================================================================================================================
print("\n== 19. Direct comparisons of the remedies (first run, 22 combinations with a measurable loss): bootstrap p and Holm over 44 tests ==")
rows = []
for k in k22:
    d = D1[k]
    for nm, v in (("lexicon - mixed", d["LEX"] - d["MIX"]), ("lexicon - stripped", d["LEX"] - d["FOLD"])):
        c = ci(v); rows.append(dict(lang=k[0], model=k[1], contrast=nm, diff=c[0], lo=c[1], hi=c[2], p=c[3]))
X19 = pd.DataFrame(rows); X19["holm"], X19["p_holm"] = holm(X19.p); X19.to_csv(f"{OUT}/r3_remedy_tests.csv", index=False)
w = X19.pivot_table(index=["lang", "model"], columns="contrast", values=["lo", "holm"], aggfunc="first")
print(X19.round(4).to_string(index=False))
print("  measurable (unadjusted): over mixed %d, over stripped %d, over both %d | after Holm (44 tests): over mixed %d, over stripped %d, over both %d" % (
    (w[("lo", "lexicon - mixed")] > 0).sum(), (w[("lo", "lexicon - stripped")] > 0).sum(), ((w[("lo", "lexicon - mixed")] > 0) & (w[("lo", "lexicon - stripped")] > 0)).sum(),
    w[("holm", "lexicon - mixed")].sum(), w[("holm", "lexicon - stripped")].sum(), (w[("holm", "lexicon - mixed")] & w[("holm", "lexicon - stripped")]).sum()))

# ======================================================================================================================
print("\n== 20. Restoration gain by whether the pooled lexicon restores a text without error (first run, 22 combinations) ==")
rows = []
for l in LANGS:
    g2 = pd.read_csv(f"{P3}/features/features_{l}.csv"); ok = g2.n_wrong_full.values == 0; nw = g2.n_words.values
    for m in MODELS:
        if not sel.loc[(l, SHORT[m]), "lo"] > 0: continue
        zo = old(l, m, "clean"); a = zo[0]["affected"]; C0, C100, CR = (corr(zo, k).mean(0) for k in ("r0", "r100", "restore"))
        for nm, k in (("exact", a & ok), ("with error", a & ~ok)):
            if k.sum() < 10: continue
            lo_, ga, sh = ci((C0 - C100)[k]), ci((CR - C100)[k]), ci((C0 - CR)[k])
            rows.append(dict(lang=l, model=SHORT[m], group=nm, n=int(k.sum()), mean_words=float(nw[k].mean()), loss=lo_[0], loss_lo=lo_[1], loss_hi=lo_[2],
                             gain=ga[0], gain_lo=ga[1], gain_hi=ga[2], shortfall=sh[0], shortfall_lo=sh[1], shortfall_hi=sh[2]))
X20 = pd.DataFrame(rows); X20.to_csv(f"{OUT}/r3_restoration_errors.csv", index=False); print(X20.round(2).to_string(index=False))

# ======================================================================================================================
print("\n== 21. Vietnamese class shift, first run (positive predictions and recall by class, %) ==")
rows = []
for m in MODELS:
    zo = old("vi", m, "clean"); y = zo[0]["y"]
    rec = lambda k, c: np.mean([((z[k] == c) & (y == c)).sum() / (y == c).sum() for z in zo]) * 100
    rows.append(dict(model=SHORT[m], pos_intact=np.mean([z["r0"].mean() for z in zo]) * 100, pos_stripped=np.mean([z["r100"].mean() for z in zo]) * 100,
                     rec_neg_intact=rec("r0", 0), rec_neg_stripped=rec("r100", 0), rec_pos_intact=rec("r0", 1), rec_pos_stripped=rec("r100", 1)))
X21 = pd.DataFrame(rows); X21.to_csv(f"{OUT}/r3_vi_class_shift.csv", index=False); print(X21.round(1).to_string(index=False))

# ======================================================================================================================
print("\n== 22. Harmful-change regression: per-language models with diacritic density, leave-one-seed-out, predicted probabilities ==")
rows = []
for m in MODELS:
    F = frame(m, EU); Hh = F[F.c0 == 1].copy()
    for l in EU:                                                  # per language, with the share of diacritic-bearing words added
        H_ = Hh[Hh.lang == l]; r = fit(H_, ["frac_unseen_strip", "frac_aff", "log_words"], 1 - H_.c100, fe_lang=False)
        if r is not None:
            lo, hi = r.conf_int().loc["frac_unseen_strip"]; rows.append(dict(model=SHORT[m], analysis="per language, density added", subset=l, OR=np.exp(r.params["frac_unseen_strip"]), lo=np.exp(lo), hi=np.exp(hi), n=len(H_)))
    for s_out in range(3):                                        # leave one seed out (European model of Table 10)
        H_ = Hh[Hh.seed != s_out]; pr_ = [p for p in PRED if H_[p].std() > 1e-9]; r = fit(H_, pr_, 1 - H_.c100)
        lo, hi = r.conf_int().loc["frac_unseen_strip"]; rows.append(dict(model=SHORT[m], analysis="leave one seed out", subset=f"without seed {SEEDS[s_out]}", OR=np.exp(r.params["frac_unseen_strip"]), lo=np.exp(lo), hi=np.exp(hi), n=len(H_)))
    pr_ = [p for p in PRED if Hh[p].std() > 1e-9]; r = fit(Hh, pr_, 1 - Hh.c100)   # predicted probability of a harmful change at -1, 0, +1 SD
    Xs = Hh[pr_].astype(float); mu, sd = Xs.mean(), Xs.std(); Z = (Xs - mu) / sd
    Xd = sm.add_constant(pd.concat([Z, pd.get_dummies(Hh.lang, drop_first=True).astype(float)], axis=1)); Xd = Xd[r.params.index]
    for dz in (-1.0, 0.0, 1.0):
        X_ = Xd.copy(); X_["frac_unseen_strip"] = Xd["frac_unseen_strip"] + dz
        rows.append(dict(model=SHORT[m], analysis="predicted probability (%)", subset=f"unseen stripped {dz:+.0f} SD", OR=100 * float(r.predict(X_).mean()), lo=np.nan, hi=np.nan, n=len(Hh)))
X22 = pd.DataFrame(rows); X22.to_csv(f"{OUT}/r3_regression_extra.csv", index=False); print(X22.round(3).to_string(index=False))

# ======================================================================================================================
print("\n== 23. Token inflation in the nine European languages (tokens per word, stripped / intact) ==")
inf = lv.loc[EU, [f"infl_{mo}" for mo in ("XLM-R", "mBERT", "mDeBERTa")]]
print(inf.round(3).to_string(), "\n  range %.3f..%.3f" % (inf.values.min(), inf.values.max()))

# ======================================================================================================================
print("\n== 24. Loss in each seed (first run, affected texts, %) ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo = old(l, m, "clean"); a = zo[0]["affected"]; per = (corr(zo, "r0") - corr(zo, "r100"))[:, a].mean(1) * 100
        rows.append(dict(lang=l, model=SHORT[m], **{f"loss_seed{s}": v for s, v in zip(SEEDS, per)}, min_seed=per.min(), max_seed=per.max()))
X24 = pd.DataFrame(rows); X24.to_csv(f"{OUT}/r3_seed_losses.csv", index=False)
ok22 = X24.merge(X2[["lang", "model", "lo"]], on=["lang", "model"]); ok22 = ok22[ok22.lo > 0]
print(X24.round(2).to_string(index=False)); print("  22 measurable: positive in every seed:", int((ok22.min_seed > 0).sum()), "of", len(ok22))
