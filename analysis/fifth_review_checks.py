# Re-analyses requested in the fifth round of pre-submission review, from stored predictions (no new training).
# Every interval comes from bootlib.py. Run from the repository root after fourth_review_checks.py:
#   python analysis/fifth_review_checks.py > analysis/output/fifth_review_checks.txt
import os, pickle
import numpy as np, pandas as pd
from bootlib import paired
P = "results/main"; PS = "results/supplementary"; PV = "results/vietnamese_models/mono_preds"; OUT = "analysis/output"
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; SEEDS = [13, 42, 7]
def corr(zs, k): return np.stack([(z[k] == z["y"]).astype(float) for z in zs])

print("== A. SIB-200, Vietnamese: PhoBERT minus mDeBERTa (loss and accuracy regained), paired over sentences ==")
rows = []
zp = [np.load(f"{PV}/mono__sib__phobert-base-v2__{s}.npz") for s in SEEDS]; zm = [np.load(f"{PS}/sib_preds/sib__vi__mdeberta-v3-base__{s}.npz") for s in SEEDS]
assert all((a["y"] == b["y"]).all() for a, b in zip(zp, zm)); a = zp[0]["affected"].astype(bool) & zm[0]["affected"].astype(bool)
Lp = (corr(zp, "r0") - corr(zp, "r100")).mean(0); Lm = (corr(zm, "r0") - corr(zm, "r100")).mean(0)
Gp = (corr(zp, "restore") - corr(zp, "r100")).mean(0); Gm = (corr(zm, "restore") - corr(zm, "r100")).mean(0)
for nm, d in (("loss PhoBERT - mDeBERTa", (Lp - Lm)[a]), ("regained PhoBERT - mDeBERTa", (Gp - Gm)[a]), ("loss PhoBERT", Lp[a]), ("loss mDeBERTa", Lm[a])):
    c = paired(d); rows.append(dict(contrast=nm, n=int(a.sum()), diff=c[0], lo=c[1], hi=c[2], p=c[3])); print(" ", nm, np.round(c, 4), int(a.sum()))
pd.DataFrame(rows).to_csv(f"{OUT}/r5_phobert_mdeberta_sib.csv", index=False)

print("\n== B. Positive class among the affected test texts (share, %) ==")
rows = []
for l in LANGS:
    z = np.load(f"{P}/preds/{l}__{MODELS[0]}__clean__{SEEDS[0]}.npz"); a = z["affected"].astype(bool)
    rows.append(dict(lang=l, n_affected=int(a.sum()), pos_share=100 * z["y"][a].mean()))
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/r5_positive_share.csv", index=False); print(B.round(2).to_string(index=False)); print("  range %.1f..%.1f" % (B.pos_share.min(), B.pos_share.max()))

print("\n== C. Yoruba topic results (SIB-200): AfroXLMR and the two language models ==")
D = pickle.load(open(f"{OUT}/figdata.pkl", "rb")); s, L = D["sib"], D["llm"]
print(s[s.lang == "yo"].to_string()); print(L[L.lang == "yo"].to_string())
s[s.lang == "yo"].to_csv(f"{OUT}/r5_yoruba_sib.csv", index=False); L[L.lang == "yo"].to_csv(f"{OUT}/r5_yoruba_llm.csv", index=False)

print("\n== D. Shares regained, second run (Table S7) and parallel data (Table 7) ==")
T = pd.read_csv(f"{OUT}/ek3_hucreler.csv"); LT = pd.read_csv(f"{OUT}/r2_loss_tests.csv")[["lang", "model", "lo"]]
T = T.merge(LT, on=["lang", "model"]); S = T[T.lo > 0].copy()
for c in ("g_full", "g_train", "g_train1"):
    if c in S: S["share_" + c] = 100 * S[c] / S.loss_new
print("  columns:", [c for c in S.columns if c.startswith("share_")])
for c in [c for c in S.columns if c.startswith("share_")]:
    eu = S[S.lang != "vi"]
    print(f"  {c}: median all 22 {S[c].median():.1f} | European {eu[c].median():.1f} | range {S[c].min():.1f}..{S[c].max():.1f}")
for c in ("g_full", "g_train"):
    if c in S: print(f"  median points {c}: {S[c].median():.2f}")
X = pd.read_csv(f"{OUT}/r2_parallel_tests.csv"); e = X[(X.lo > 0) & (X.lang != "vi")]
print("  SIB-200 European share median %.1f range %.1f..%.1f (unrounded)" % ((100 * e.gain / e.loss).median(), (100 * e.gain / e.loss).min(), (100 * e.gain / e.loss).max()))

# ======================================================================================================================
# Second report of the fifth reading (methods and statistics). Sections E-M, all from stored predictions.
import statsmodels.api as sm, warnings
from bootlib import joint, joint_p, holm, resample_means, _summ
warnings.filterwarnings("ignore")
P3 = "results/second_run"; P6 = "results/mixed_training_long"; EU = LANGS[1:]
def old(l, m, reg): return [np.load(f"{P}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]
def new(l, m): return [np.load(f"{P3}/preds/ek3__{l}__{m}__{s}.npz") for s in SEEDS]
LT = pd.read_csv(f"{OUT}/r2_loss_tests.csv").set_index(["lang", "model"]); MEAS = lambda l, mo: bool(LT.loc[(l, mo), "lo"] > 0)
def pB(d, b):
    lo, hi, p = _summ(resample_means(np.asarray(d, float), b)); return p

print("\n== E. Remedy comparisons: Holm with seeds and texts resampled jointly (p from the same 20,000 joint resamples) ==")
XA = pd.read_csv(f"{OUT}/r4_remedy_tests60.csv"); rows = []; DV = {}
for l in LANGS:
    for m in MODELS:
        zo, zm, zf = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"); a = zo[0]["affected"]
        LEX, MIX, FOLD = corr(zo, "restore")[:, a], corr(zm, "r100")[:, a], corr(zf, "fold")[:, a]
        for nm, D in (("lexicon - mixed", LEX - MIX), ("lexicon - stripped", LEX - FOLD)):
            lo, hi, p = joint_p(D); DV[(l, SHORT[m], nm)] = D.mean(0)
            rows.append(dict(lang=l, model=SHORT[m], contrast=nm, measurable_loss=MEAS(l, SHORT[m]), h_lo=lo, h_hi=hi, h_p=p))
E = pd.DataFrame(rows); E["h_holm60"], E["h_p_holm60"] = holm(E.h_p)
S_ = E[E.measurable_loss].copy(); S_["h_holm44"], S_["h_p_holm44"] = holm(S_.h_p); E = E.merge(S_[["lang", "model", "contrast", "h_holm44"]], how="left", on=["lang", "model", "contrast"])
chk = E.merge(XA[["lang", "model", "contrast", "h_lo", "h_hi"]], on=["lang", "model", "contrast"], suffixes=("", "_r4")); assert np.allclose(chk.h_lo, chk.h_lo_r4) and np.allclose(chk.h_hi, chk.h_hi_r4)
E.to_csv(f"{OUT}/r5_remedy_joint_holm.csv", index=False)
def both(df, col):
    w = df.pivot_table(index=["lang", "model"], columns="contrast", values=col, aggfunc="first").fillna(False).astype(bool)
    return int(w["lexicon - mixed"].sum()), int(w["lexicon - stripped"].sum()), int((w["lexicon - mixed"] & w["lexicon - stripped"]).sum())
print("  seeds+texts, Holm over 60 (mixed / stripping / both):", both(E, "h_holm60"), "| Holm over 44:", both(E[E.measurable_loss], "h_holm44"),
      "| unadjusted:", both(E.assign(u=E.h_lo > 0), "u"))
print(E[E.h_holm60 | E.h_holm44.fillna(False).astype(bool)][["lang", "model", "contrast", "h_p", "h_holm60", "h_holm44"]].to_string(index=False))

print("\n== F. Holm decisions near their threshold, recomputed with 200,000 resamples ==")
def recheck(df, pcol, keys, dfun, label):
    p = df[pcol].values.copy(); o = np.argsort(p, kind="stable"); m_ = len(p); thr = np.empty(m_)
    for k, i in enumerate(o): thr[i] = 0.05 / (m_ - k)
    near = np.where((p > thr / 3) & (p < thr * 3))[0]; p2 = p.copy(); out = []
    for i in near:
        p2[i] = pB(dfun(df.iloc[i]), 200000); out.append(dict(family=label, **{k: df.iloc[i][k] for k in keys}, p20k=p[i], p200k=p2[i], threshold=thr[i]))
    r1, _ = holm(p); r2, _ = holm(p2); print(f"  {label}: {len(near)} near the threshold; rejections {int(r1.sum())} with 20,000 -> {int(r2.sum())} with 200,000 for these")
    return out, r1, r2
def lossd(r):
    m = [k for k, v in SHORT.items() if v == r.model][0]; zo = old(r.lang, m, "clean"); a = zo[0]["affected"]; return (corr(zo, "r0") - corr(zo, "r100"))[:, a].mean(0)
LT2 = LT.reset_index(); o1, _, _ = recheck(LT2, "p_boot", ["lang", "model"], lossd, "30 losses")
o2, _, _ = recheck(XA, "p", ["lang", "model", "contrast"], lambda r: DV[(r.lang, r.model, r.contrast)], "60 remedy contrasts")
X44 = XA[XA.measurable_loss].reset_index(drop=True); o3, _, _ = recheck(X44, "p", ["lang", "model", "contrast"], lambda r: DV[(r.lang, r.model, r.contrast)], "44 remedy contrasts")
F_ = pd.DataFrame(o1 + o2 + o3); F_.to_csv(f"{OUT}/r5_borderline_200k.csv", index=False); print(F_.round(5).to_string(index=False))

print("\n== G. Six minus three epochs of mixed training on stripped text: texts, and seeds with texts ==")
rows = []
for l in ("vi", "hu"):
    for m in MODELS:
        z6 = [np.load(f"{P6}/preds/ek5__{l}__{m}__mixed6__{s}.npz") for s in SEEDS]; zm = old(l, m, "mixed"); a = zm[0]["affected"]
        for k in ("r100", "r0"):
            D = corr(z6, k)[:, a] - corr(zm, k)[:, a]; c = paired(D.mean(0)); h = joint(D)
            rows.append(dict(lang=l, model=SHORT[m], input=k, diff=c[0], lo=c[1], hi=c[2], h_lo=h[0], h_hi=h[1]))
G = pd.DataFrame(rows); G.to_csv(f"{OUT}/r5_mixed6_minus3.csv", index=False); print(G.round(2).to_string(index=False))

print("\n== H. Absolute accuracy regained on completely stripped text (points), all 30 combinations and subsets ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo, zm, zf, zn = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"), new(l, m); a = zo[0]["affected"]
        b1 = corr(zo, "r100")[:, a]; b2 = corr(zn, "r100")[:, a]
        rows.append(dict(lang=l, model=SHORT[m], measurable=MEAS(l, SHORT[m]), loss=100 * (corr(zo, "r0")[:, a] - b1).mean(), loss2=100 * (corr(zn, "r0")[:, a] - b2).mean(),
                         lexicon=100 * (corr(zo, "restore")[:, a] - b1).mean(), mixed=100 * (corr(zm, "r100")[:, a] - b1).mean(), stripping=100 * (corr(zf, "fold")[:, a] - b1).mean(),
                         lex_train=100 * (corr(zn, "restore_train")[:, a] - b2).mean(), lex_full2=100 * (corr(zn, "restore")[:, a] - b2).mean()))
H = pd.DataFrame(rows); H.to_csv(f"{OUT}/r5_absolute_gains.csv", index=False)
REM = ["lexicon", "mixed", "stripping", "lex_train", "lex_full2"]; summ = []
def add(name, df):
    d = dict(subset=name, n=len(df)); d.update({f"median_{r}": df[r].median() for r in REM})
    lw = df.groupby("lang")[REM].mean(); d.update({f"langw_{r}": lw[r].mean() for r in REM})
    for r, base in (("lexicon", "loss"), ("mixed", "loss"), ("stripping", "loss"), ("lex_train", "loss2"), ("lex_full2", "loss2")): d[f"share_{r}"] = (100 * df[r] / df[base]).median()
    summ.append(d)
add("all 30", H); add("all 30 without Vietnamese", H[H.lang != "vi"]); add("22 measurable", H[H.measurable]); add("22 measurable, European", H[H.measurable & (H.lang != "vi")])
add("loss >= 1 point", H[H.loss >= 1]); add("loss >= 1 point, European", H[(H.loss >= 1) & (H.lang != "vi")]); add("loss >= 2 points", H[H.loss >= 2]); add("loss >= 2 points, European", H[(H.loss >= 2) & (H.lang != "vi")])
HS = pd.DataFrame(summ); HS.to_csv(f"{OUT}/r5_absolute_summary.csv", index=False); print(HS.round(2).T.to_string())

print("\n== I. Expected accuracy over mixtures of intact, half-stripped and fully stripped input (all 2,000 test texts) ==")
MIXES = [(1, 0, 0), (0.9, 0.05, 0.05), (0.7, 0.15, 0.15), (0.5, 0.25, 0.25), (0.2, 0.4, 0.4), (0, 0, 1)]
rows, cmp_ = [], []
for l in LANGS:
    for m in MODELS:
        zo, zm, zf, zn = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"), new(l, m)
        meth = {"none (run 2)": [corr(zn, k) for k in ("r0", "r50", "r100")],
                "strip-first lexicon (run 2)": [corr(zn, "restore")] * 3,
                "pass-through lexicon (run 2)": [corr(zn, k) for k in ("pass_r0", "pass_r50", "restore")],
                "pass-through training-only lexicon (run 2)": [corr(zn, k) for k in ("pass_train_r0", "pass_train_r50", "restore_train")],
                "mixed training (run 1)": [corr(zm, k) for k in ("r0", "r50", "r100")],
                "consistent stripping (run 1)": [corr(zf, "fold")] * 3}
        for w in MIXES:
            acc = {k: sum(wi * C for wi, C in zip(w, v)) for k, v in meth.items()}
            for k, C in acc.items(): rows.append(dict(lang=l, model=SHORT[m], mix="/".join(f"{x:g}" for x in w), method=k, acc=100 * C.mean()))
            for k in ("none (run 2)", "pass-through training-only lexicon (run 2)"):
                d = (acc["pass-through lexicon (run 2)"] - acc[k]).mean(0) if k == "none (run 2)" else (acc[k] - acc["none (run 2)"]).mean(0)
                c = paired(d); cmp_.append(dict(lang=l, model=SHORT[m], mix="/".join(f"{x:g}" for x in w), contrast=("pass-through pooled" if k == "none (run 2)" else "pass-through training-only") + " - none", diff=c[0], lo=c[1], hi=c[2]))
I = pd.DataFrame(rows); I.to_csv(f"{OUT}/r5_mixtures.csv", index=False); IC = pd.DataFrame(cmp_); IC.to_csv(f"{OUT}/r5_mixtures_contrasts.csv", index=False)
best = I.loc[I.groupby(["lang", "model", "mix"]).acc.idxmax()]; print("  method with the highest accuracy (count of 30 combinations) per mixture:"); print(best.groupby(["mix", "method"]).size().unstack(fill_value=0).to_string())
print("  pass-through minus none: measurably above / below zero per mixture:"); print(IC.groupby(["contrast", "mix"]).apply(lambda g: f"{int((g.lo > 0).sum())} / {int((g.hi < 0).sum())}; range {g['diff'].min():.2f}..{g['diff'].max():.2f}").to_string())

print("\n== J. Shape of the loss curve: r * loss(1) - loss(r), affected texts, first run (positive = faster than proportional) ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo = old(l, m, "clean"); a = zo[0]["affected"]; C0 = corr(zo, "r0")[:, a]; L1 = C0 - corr(zo, "r100")[:, a]
        for r, k in ((0.25, "r25"), (0.5, "r50"), (0.75, "r75")):
            D = r * L1 - (C0 - corr(zo, k)[:, a]); c = paired(D.mean(0)); rows.append(dict(lang=l, model=SHORT[m], rate=r, measurable=MEAS(l, SHORT[m]), contrast=c[0], lo=c[1], hi=c[2]))
J = pd.DataFrame(rows); J.to_csv(f"{OUT}/r5_curvature.csv", index=False)
print(J[J.lang == "vi"].round(2).to_string(index=False)); e = J[(J.lang != "vi") & J.measurable]
print("  European measurable combinations: contrast above zero / below zero / undetected:", int((e.lo > 0).sum()), int((e.hi < 0).sum()), int(((e.lo <= 0) & (e.hi >= 0)).sum()), "of", len(e))

print("\n== K. Remedy comparisons on affected texts that fit in 128 tokens intact and stripped ==")
rows = []
for l in LANGS:
    f = pd.read_csv(f"{P}/test_features_{l}.csv")
    for m in MODELS:
        if not MEAS(l, SHORT[m]): continue
        zo, zm, zf = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"); a = zo[0]["affected"].astype(bool)
        fit_ = ((f[f"len_clean__{m}"] <= 128) & (f[f"len_stripped__{m}"] <= 128)).values; k = a & fit_
        d = dict(lang=l, model=SHORT[m], n=int(k.sum()), share_kept=100 * k.sum() / a.sum())
        for nm, D in (("lex_mix", corr(zo, "restore") - corr(zm, "r100")), ("lex_fold", corr(zo, "restore") - corr(zf, "fold"))):
            c = paired(D[:, k].mean(0)); cf = paired(D[:, a].mean(0)); d.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2], nm + "_full": cf[0], nm + "_full_lo": cf[1]})
        rows.append(d)
K = pd.DataFrame(rows); K.to_csv(f"{OUT}/r5_truncation_remedies.csv", index=False)
print(K.round(2).to_string(index=False))
for nm in ("lex_mix", "lex_fold"): print(f"  {nm}: measurable on fitting texts {int((K[nm + '_lo'] > 0).sum())} vs all affected {int((K[nm + '_full_lo'] > 0).sum())}; largest change {(K[nm] - K[nm + '_full']).abs().max():.2f}")
print("  both measurable: fitting", int(((K.lex_mix_lo > 0) & (K.lex_fold_lo > 0)).sum()), "| all affected", int(((K.lex_mix_full_lo > 0) & (K.lex_fold_full_lo > 0)).sum()))

print("\n== L. Harmful-change regression: predicted probabilities on the joint support of the predictors ==")
PRED = ["frac_aff", "frac_coll", "frac_unseen_strip", "frac_unseen_orig", "infl", "log_words"]
def frame(m, langs):
    fr = []
    for l in langs:
        f = pd.read_csv(f"{P}/test_features_{l}.csv")
        f["frac_aff"] = f.n_affected / f.n_words; f["frac_coll"] = f.n_collision / f.n_words; f["frac_unseen_strip"] = (f.n_affected - f.n_stripped_seen_in_train) / f.n_words
        f["frac_unseen_orig"] = (f.n_affected - f.n_original_seen_in_train) / f.n_words; f["infl"] = f[f"len_stripped__{m}"] / f[f"len_clean__{m}"]; f["log_words"] = np.log(f.n_words.clip(lower=1)); f["lang"] = l
        for si, z in enumerate(old(l, m, "clean")):
            g = f.copy(); g["seed"] = si; g["c0"] = (z["r0"] == z["y"]).astype(int); g["c100"] = (z["r100"] == z["y"]).astype(int); g["tid"] = l + "_" + g.idx.astype(str); fr.append(g)
    F = pd.concat(fr, ignore_index=True); return F[(F.n_affected > 0) & (F.n_words > 0)]
rows = []
for m in MODELS:
    Hh = frame(m, EU); Hh = Hh[Hh.c0 == 1].copy(); pr_ = [p for p in PRED if Hh[p].std() > 1e-9]
    Xs = Hh[pr_].astype(float); mu, sd = Xs.mean(), Xs.std(); Z = (Xs - mu) / sd
    Xd = sm.add_constant(pd.concat([Z, pd.get_dummies(Hh.lang, drop_first=True).astype(float)], axis=1))
    r = sm.Logit(1 - Hh.c100, Xd).fit(disp=0, maxiter=500, cov_type="cluster", cov_kwds=dict(groups=pd.factorize(Hh.tid)[0]))
    def pr(x):
        X_ = Xd.copy(); X_["frac_unseen_strip"] = (x - mu["frac_unseen_strip"]) / sd["frac_unseen_strip"]; return 100 * float(r.predict(X_).mean())
    u, cap = Hh.frac_unseen_strip.values, Hh.frac_aff.values; s1 = sd["frac_unseen_strip"]
    d = dict(model=SHORT[m], sd=s1, base=pr(u), plus1sd_unconstrained=pr(u + s1), share_infeasible=100 * np.mean(u + s1 > cap + 1e-12),
             plus1sd_capped=pr(np.minimum(u + s1, cap)), plus005_capped=pr(np.minimum(u + 0.05, cap)), minus1sd_floored=pr(np.maximum(u - s1, 0)))
    q1, q3 = np.percentile(u, [25, 75]); d.update(p25_all=pr(np.minimum(np.full_like(u, q1), cap)), p75_all=pr(np.minimum(np.full_like(u, q3), cap)), q1=q1, q3=q3)
    rows.append(d)
Lr = pd.DataFrame(rows); Lr.to_csv(f"{OUT}/r5_regression_feasible.csv", index=False); print(Lr.round(3).to_string(index=False))

print("\n== M. Table S27: texts with no word restored wrongly whose restored input still differs from the intact input ==")
rows = []
for l in LANGS:
    g2 = pd.read_csv(f"{P3}/features/features_{l}.csv"); ok = (g2.n_wrong_full.values == 0) & (g2.n_damage_full.values == 0)
    for m in MODELS:
        zo, zn = old(l, m, "clean"), new(l, m); a = zo[0]["affected"].astype(bool); k = a & ok
        d1 = sum(int((z["restore"][k] != z["r0"][k]).sum()) for z in zo); d2 = sum(int((z["restore"][k] != z["r0"][k]).sum()) for z in zn)
        dp = np.max(np.stack([np.abs(z["p_restore"][k] - z["p_r0"][k]) for z in zn]), 0)
        rows.append(dict(lang=l, model=SHORT[m], n_noerror=int(k.sum()), discordant_run1=d1, discordant_run2=d2, texts_dp_gt_0_01=int((dp > 0.01).sum()), texts_dp_gt_1e4=int((dp > 1e-4).sum()), max_dp=float(dp.max())))
M_ = pd.DataFrame(rows); M_.to_csv(f"{OUT}/r5_s27_noerror.csv", index=False); print(M_[(M_.discordant_run1 > 0) | (M_.discordant_run2 > 0) | (M_.texts_dp_gt_0_01 > 0)].to_string(index=False))
print("  totals: no-error text-model-seed predictions that differ, run 1:", int(M_.discordant_run1.sum()), "| run 2:", int(M_.discordant_run2.sum()), "| of", int(3 * M_.n_noerror.sum()))
