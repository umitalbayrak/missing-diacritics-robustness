# Re-analyses requested in the fourth round of pre-submission review, computed from stored predictions (no new training).
# Every interval and p-value comes from bootlib.py, so a quantity that is also printed by another script has the same
# interval here. Run from the repository root after second_review_checks.py and mixed_training_long.py:
#   python analysis/fourth_review_checks.py > analysis/output/fourth_review_checks.txt
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.metrics import f1_score
from bootlib import paired, joint, holm
warnings.filterwarnings("ignore")
P = os.environ.get("RES_MAIN", "results/main"); P3 = os.environ.get("RES_EK3", "results/second_run"); PS = os.environ.get("RES_SUP", "results/supplementary")
P6 = os.environ.get("RES_EK5", "results/mixed_training_long"); PV = "results/vietnamese_models/mono_preds"
OUT = os.environ.get("OUT_DIR", "analysis/output"); os.makedirs(OUT, exist_ok=True)
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; EU = LANGS[1:]; SEEDS = [13, 42, 7]
pd.set_option("display.width", 280); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 60)
def old(l, m, reg): return [np.load(f"{P}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]
def new(l, m): return [np.load(f"{P3}/preds/ek3__{l}__{m}__{s}.npz") for s in SEEDS]
def corr(zs, key): return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
LT = pd.read_csv(f"{OUT}/r2_loss_tests.csv").set_index(["lang", "model"])

# ======================================================================================================================
print("== A. Direct remedy comparisons on all 30 combinations (60 contrasts), Holm over 60, next to the 44 conditional tests ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo, zm, zf = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"); a = zo[0]["affected"]
        LEX, MIX, FOLD = corr(zo, "restore")[:, a], corr(zm, "r100")[:, a], corr(zf, "fold")[:, a]
        for nm, D in (("lexicon - mixed", LEX - MIX), ("lexicon - stripped", LEX - FOLD)):
            c = paired(D.mean(0)); h = joint(D)
            rows.append(dict(lang=l, model=SHORT[m], contrast=nm, measurable_loss=bool(LT.loc[(l, SHORT[m]), "lo"] > 0), diff=c[0], lo=c[1], hi=c[2], p=c[3], h_lo=h[0], h_hi=h[1]))
XA = pd.DataFrame(rows); XA["holm60"], XA["p_holm60"] = holm(XA.p)
S = XA[XA.measurable_loss].copy(); S["holm44"], S["p_holm44"] = holm(S.p); XA = XA.merge(S[["lang", "model", "contrast", "holm44", "p_holm44"]], how="left", on=["lang", "model", "contrast"])
XA.to_csv(f"{OUT}/r4_remedy_tests60.csv", index=False)
def cnt(df, col):
    w = df.pivot_table(index=["lang", "model"], columns="contrast", values=col, aggfunc="first").astype(bool)
    return int(w["lexicon - mixed"].sum()), int(w["lexicon - stripped"].sum()), int((w["lexicon - mixed"] & w["lexicon - stripped"]).sum())
XA["meas"] = XA.lo > 0; XA["meas_h"] = XA.h_lo > 0
print(XA.round(4).to_string(index=False))
for nm, df in (("all 30", XA), ("22 with a measurable loss", XA[XA.measurable_loss])):
    print(f"  {nm}: lexicon measurably ahead (unadjusted) of mixed / stripping / both: {cnt(df, 'meas')} | seeds+texts: {cnt(df, 'meas_h')} | Holm over 60: {cnt(df, 'holm60')}"
          + (f" | Holm over 44: {cnt(df, 'holm44')}" if nm.startswith("22") else ""))
print("  any contrast with the lexicon measurably behind:", XA[XA.hi < 0][["lang", "model", "contrast", "diff"]].values.tolist())

# ======================================================================================================================
print("\n== B. Cross-run comparisons: prediction-identical configurations, drift between the runs, seeds resampled (Table S15) ==")
X1 = pd.read_csv(f"{OUT}/r2_cross_run.csv"); S22 = X1[X1.sig]
rows = []
for _, r in X1.iterrows():
    l, mo = r.lang, r.model; m = [k for k, v in SHORT.items() if v == mo][0]
    zo, zm, zf, zn = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded"), new(l, m); a = zo[0]["affected"]
    O0, OR, M100, F = (corr(z, k)[:, a] for z, k in ((zo, "r0"), (zo, "restore"), (zm, "r100"), (zf, "fold")))
    N0, NR, NT = (corr(zn, k)[:, a] for k in ("r0", "restore", "restore_train"))
    d = dict(lang=l, model=mo, identical=r.identical, measurable_loss=r.sig)
    for nm, D in (("intact2_minus_intact1", N0 - O0), ("lex2_minus_lex1", NR - OR), ("train_minus_mix", NT - M100), ("train_minus_fold", NT - F)):
        c = paired(D.mean(0)); h = joint(D); per = D.mean(1) * 100
        d.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2], nm + "_hlo": h[0], nm + "_hhi": h[1], nm + "_seedmin": per.min(), nm + "_seedmax": per.max()})
    rows.append(d)
XB = pd.DataFrame(rows); XB.to_csv(f"{OUT}/r4_cross_run.csv", index=False)
B22 = XB[XB.measurable_loss]
for nm, sub in (("22", B22), ("12 prediction-identical", B22[B22.identical]), ("10 with differing predictions", B22[~B22.identical])):
    tm, tf = sub.train_minus_mix_lo > 0, sub.train_minus_fold_lo > 0; hm, hf = sub.train_minus_mix_hlo > 0, sub.train_minus_fold_hlo > 0
    print(f"  {nm}: training-only lexicon measurably ahead of mixed {tm.sum()}, of stripping {tf.sum()}, of both {(tm & tf).sum()} | seeds+texts: {hm.sum()}, {hf.sum()}, {(hm & hf).sum()} | ahead in every seed: {(sub.train_minus_mix_seedmin > 0).sum()}, {(sub.train_minus_fold_seedmin > 0).sum()}")
print("  drift between the runs on the 10 differing configurations (run 2 minus run 1):")
print(B22[~B22.identical][["lang", "model", "intact2_minus_intact1", "intact2_minus_intact1_lo", "intact2_minus_intact1_hi", "lex2_minus_lex1", "lex2_minus_lex1_lo", "lex2_minus_lex1_hi"]].round(2).to_string(index=False))
print("  largest |drift| over all 30: intact %.2f, pooled lexicon %.2f" % (XB.intact2_minus_intact1.abs().max(), XB.lex2_minus_lex1.abs().max()))
print("  measurable drift (interval excludes zero): intact", XB[(XB.intact2_minus_intact1_lo > 0) | (XB.intact2_minus_intact1_hi < 0)][["lang", "model"]].values.tolist(),
      "| pooled lexicon", XB[(XB.lex2_minus_lex1_lo > 0) | (XB.lex2_minus_lex1_hi < 0)][["lang", "model"]].values.tolist())

# ======================================================================================================================
print("\n== C. Six-epoch mixed training: seeds resampled, each seed, and partial removal at rate 0.5 (Table S28) ==")
rows = []
for l in ("vi", "hu"):
    for m in MODELS:
        z6 = [np.load(f"{P6}/preds/ek5__{l}__{m}__mixed6__{s}.npz") for s in SEEDS]; zo, zm = old(l, m, "clean"), old(l, m, "mixed"); zn = new(l, m); a = zo[0]["affected"]
        assert all((z["y"] == zo[0]["y"]).all() for z in z6)
        M6 = {k: corr(z6, k)[:, a] for k in ("r0", "r50", "r100")}; O = {k: corr(zo, k)[:, a] for k in ("r0", "r50", "r100", "restore")}
        M3_50 = corr(zm, "r50")[:, a]; N = {k: corr(zn, k)[:, a] for k in ("restore_train", "pass_r50")}
        d = dict(lang=l, model=SHORT[m])
        for nm, D in (("lex_minus_mix6", O["restore"] - M6["r100"]), ("train_minus_mix6", N["restore_train"] - M6["r100"]),
                      ("loss50", O["r0"] - O["r50"]), ("mix6_gain50", M6["r50"] - O["r50"]), ("mix3_gain50", M3_50 - O["r50"]), ("pass_gain50", N["pass_r50"] - O["r50"])):
            c = paired(D.mean(0)); h = joint(D); per = D.mean(1) * 100
            d.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2], nm + "_hlo": h[0], nm + "_hhi": h[1], nm + "_seedmin": per.min(), nm + "_seedmax": per.max()})
        rows.append(d)
XC = pd.DataFrame(rows); XC.to_csv(f"{OUT}/r4_mixed6_extra.csv", index=False); print(XC.round(2).T.to_string())

# ======================================================================================================================
print("\n== D. Accuracy regained by restoration on parallel data, LLMs and Vietnamese encoders (Tables 7-9), 95% intervals ==")
rows = []
XS = pd.read_csv(f"{OUT}/r2_parallel_tests.csv")
for _, r in XS.iterrows(): rows.append(dict(table="7", task="SIB-200", lang=r.lang, model=r.model, regained=r.gain, lo=r.gain_lo, hi=r.gain_hi))
import glob
for f in sorted(glob.glob(f"{PS}/llm_preds/*.npz")):
    task, lang, model = os.path.basename(f)[:-4].split("__"); z = np.load(f); a = z["affected"].astype(bool); y = z["y"][a]
    c = paired((z["restore"][a] == y).astype(float) - (z["r100"][a] == y).astype(float)); rows.append(dict(table="8", task=task, lang=lang, model=model, regained=c[0], lo=c[1], hi=c[2]))
for task in ("sent", "sib"):
    for m in ("phobert-base-v2", "visobert"):
        zs = [np.load(f"{PV}/mono__{task}__{m}__{s}.npz") for s in SEEDS]; a = zs[0]["affected"].astype(bool)
        c = paired((corr(zs, "restore") - corr(zs, "r100"))[:, a].mean(0)); rows.append(dict(table="9", task=task, lang="vi", model=m, regained=c[0], lo=c[1], hi=c[2]))
XD = pd.DataFrame(rows); XD.to_csv(f"{OUT}/r4_regained.csv", index=False); print(XD.round(2).to_string(index=False))

# ======================================================================================================================
print("\n== E. All 2,000 test texts: loss with interval; affected texts: macro-F1 (Table S2) ==")
rows = []
for l in LANGS:
    for m in MODELS:
        zo = old(l, m, "clean"); a = zo[0]["affected"].astype(bool); D = corr(zo, "r0") - corr(zo, "r100"); c = paired(D.mean(0))
        f1 = lambda k, msk: 100 * np.mean([f1_score(z["y"][msk], z[k][msk], average="macro") for z in zo])
        rows.append(dict(lang=l, model=SHORT[m], all_loss=c[0], all_lo=c[1], all_hi=c[2], all_p=c[3], f1_aff_intact=f1("r0", a), f1_aff_stripped=f1("r100", a), f1_aff_loss=f1("r0", a) - f1("r100", a)))
XE = pd.DataFrame(rows); XE.to_csv(f"{OUT}/r4_alltext.csv", index=False); print(XE.round(2).to_string(index=False))
XE = XE.merge(LT.reset_index()[["lang", "model", "lo"]], on=["lang", "model"])
print("  measurable on all texts:", int((XE.all_lo > 0).sum()), "| same combinations as on affected texts:", bool(((XE.all_lo > 0) == (XE.lo > 0)).all()))
print("  European affected-text macro-F1 loss: range %.2f..%.2f" % (XE[XE.lang != "vi"].f1_aff_loss.min(), XE[XE.lang != "vi"].f1_aff_loss.max()))

# ======================================================================================================================
print("\n== F. Restoration errors and the shortfall of restoration, adjusted for length and per-text loss (Table S27) ==")
rows, fr = [], []
for l in LANGS:
    g2 = pd.read_csv(f"{P3}/features/features_{l}.csv"); wrong = g2.n_wrong_full.values > 0; dam = g2.n_damage_full.values > 0; nw = g2.n_words.values
    for m in MODELS:
        if not LT.loc[(l, SHORT[m]), "lo"] > 0: continue
        zo = old(l, m, "clean"); a = zo[0]["affected"].astype(bool); C0, C100, CR = (corr(zo, k).mean(0) for k in ("r0", "r100", "restore"))
        for nm, k in (("no error on any word", a & ~wrong & ~dam), ("error only on words without diacritics", a & ~wrong & dam), ("error on a diacritic-bearing word", a & wrong)):
            if k.sum() < 10: continue
            sh = paired((C0 - CR)[k]); rows.append(dict(lang=l, model=SHORT[m], group=nm, n=int(k.sum()), mean_words=float(nw[k].mean()), loss=(C0 - C100)[k].mean() * 100, shortfall=sh[0], lo=sh[1], hi=sh[2]))
        fr.append(pd.DataFrame(dict(combo=f"{l}_{SHORT[m]}", lang=l, tid=np.arange(len(a))[a], wrong=wrong[a].astype(float), damage=dam[a].astype(float), log_words=np.log(nw[a]),
                                    loss=(C0 - C100)[a], shortfall=(C0 - CR)[a])))
XF = pd.DataFrame(rows); XF.to_csv(f"{OUT}/r4_restoration_errors.csv", index=False); print(XF.round(2).to_string(index=False))
H = pd.concat(fr, ignore_index=True); H["tid"] = H.lang + "_" + H.tid.astype(str)
adj = []
for nm, cols in (("unadjusted", ["wrong", "damage"]), ("length", ["wrong", "damage", "log_words"]), ("length and per-text loss", ["wrong", "damage", "log_words", "loss"])):
    X = sm.add_constant(pd.concat([H[cols], pd.get_dummies(H.combo, drop_first=True).astype(float)], axis=1))
    r = sm.OLS(H.shortfall * 100, X).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(H.tid)[0]))
    for v in ("wrong", "damage"):
        lo, hi = r.conf_int().loc[v]; adj.append(dict(model=nm, term=v, coef=r.params[v], lo=lo, hi=hi, p=r.pvalues[v], n=len(H)))
XF2 = pd.DataFrame(adj); XF2.to_csv(f"{OUT}/r4_restoration_errors_adjusted.csv", index=False)
print("  linear model of the per-text shortfall (points), combination fixed effects, clustered by text:"); print(XF2.round(3).to_string(index=False))

# ======================================================================================================================
print("\n== G. Harmful-change regression (Table 10, European model): leave one language out ==")
import importlib.util
FT = {}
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
def fit(H, preds, y):
    Xs = H[preds].astype(float); Xs = (Xs - Xs.mean()) / Xs.std(); parts = [Xs]
    if H.lang.nunique() > 1: parts.append(pd.get_dummies(H.lang, drop_first=True).astype(float))
    return sm.Logit(y, sm.add_constant(pd.concat(parts, axis=1))).fit(disp=0, maxiter=500, cov_type="cluster", cov_kwds=dict(groups=pd.factorize(H.tid)[0]))
rows = []
for m in MODELS:
    Hh = frame(m, EU); Hh = Hh[Hh.c0 == 1]
    for nm, drop in [("all nine", [])] + [(f"without {l}", [l]) for l in EU] + [("without hu and tr", ["hu", "tr"])]:
        H_ = Hh[~Hh.lang.isin(drop)]; r = fit(H_, PRED, 1 - H_.c100)
        for v in ("frac_unseen_strip", "frac_coll", "infl"):
            lo, hi = r.conf_int().loc[v]; rows.append(dict(model=SHORT[m], subset=nm, pred=v, OR=np.exp(r.params[v]), lo=np.exp(lo), hi=np.exp(hi), p=r.pvalues[v], n=len(H_)))
XG = pd.DataFrame(rows); XG.to_csv(f"{OUT}/r4_regression_lolo.csv", index=False)
XG["cell"] = XG.apply(lambda r: f"{r.OR:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1)
print(XG.pivot_table(index=["pred", "subset"], columns="model", values="cell", aggfunc="first").to_string())
u = XG[(XG.pred == "frac_unseen_strip") & (XG.subset.str.startswith("without")) & (XG.subset != "without hu and tr")]
print("  unseen stripped forms, leave one language out: OR range", u.groupby("model").OR.agg(["min", "max"]).round(2).to_dict("index"), "| lower bound above 1 in", int((u.lo > 1).sum()), "of", len(u))

# ======================================================================================================================
print("\n== H. Truncation: share of texts longer than the model input (128 tokens) on all test texts, intact and stripped; LLM input limit ==")
rows = []
for l in LANGS:
    f = pd.read_csv(f"{P}/test_features_{l}.csv"); a = f.n_affected > 0
    for m in MODELS:
        rows.append(dict(lang=l, model=SHORT[m], intact_all=100 * (f[f"len_clean__{m}"] > 128).mean(), stripped_all=100 * (f[f"len_stripped__{m}"] > 128).mean(),
                         intact_aff=100 * (f[f"len_clean__{m}"][a] > 128).mean(), stripped_aff=100 * (f[f"len_stripped__{m}"][a] > 128).mean()))
XH = pd.DataFrame(rows); XH.to_csv(f"{OUT}/r4_truncation.csv", index=False); print(XH.round(2).to_string(index=False))
print(pd.read_csv("results/turkish_rerun/ek4_llm_truncation.csv").to_string(index=False))

# ======================================================================================================================
print("\n== I. Data cleaning flow (from results/main/data_meta.csv) ==")
dm = pd.read_csv(f"{P}/data_meta.csv")
dm["short_removed"] = dm.n_raw - dm.n_min_words; dm["conflict_removed"] = dm.n_min_words - dm.n_duplicates_removed - dm.n_clean
print(dm[["lang", "n_raw", "short_removed", "n_duplicates_removed", "n_conflict_keys", "conflict_removed", "n_clean", "n_train", "n_val", "n_test", "n_lex"]].to_string(index=False))
dm.to_csv(f"{OUT}/r4_cleaning.csv", index=False)
