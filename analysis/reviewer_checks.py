# Re-analyses requested in pre-submission review, computed from the stored predictions of the first run (no new training).
# Run from the repository root:  python analysis/reviewer_checks.py > analysis/output/reviewer_checks.txt
import numpy as np, pandas as pd, os, sys, warnings
from scipy import stats as ss
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore")
P = os.environ.get("RES_MAIN", "results/main"); PS = os.environ.get("RES_SUP", "results/supplementary"); OUT = os.environ.get("OUT_DIR", "analysis/output")
rng = np.random.default_rng(20261128); B = 20000          # sınırdaki hücreler kararlı olsun diye ana tablolardakinden (5.000) büyük
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; EU = LANGS[1:]; SEEDS = [13, 42, 7]
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
def load(l, m, reg): return [np.load(f"{P}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]
def corr(zs, key): return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
def ci(d):
    n = len(d); bs = np.concatenate([d[rng.integers(0, n, (2000, n))].mean(1) for _ in range(B // 2000)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return d.mean() * 100, round(np.percentile(bs, 2.5) * 100, 10) + 0.0, round(np.percentile(bs, 97.5) * 100, 10) + 0.0, max(p, 1 / B)   # rounding removes floating-point residue such as -1e-17 at an endpoint that is exactly zero
def ci_h(D):
    S, n = D.shape; out = np.empty(B)
    for b in range(B): out[b] = D[rng.integers(0, S, S)][:, rng.integers(0, n, n)].mean()
    return round(np.percentile(out, 2.5) * 100, 10) + 0.0, round(np.percentile(out, 97.5) * 100, 10) + 0.0
def mf1(zs, key, mask=None):
    return 100 * np.mean([f1_score(z["y"] if mask is None else z["y"][mask], z[key] if mask is None else z[key][mask], average="macro") for z in zs])
FT = {l: pd.read_csv(f"{P}/test_features_{l}.csv") for l in LANGS}

# ---------------- 1. Çareler: çiftler arası farklar, kesişim, tohum+madde aralığı, tam test ölçütleri ----------------
rows = []; full = []
for l in LANGS:
    for m in MODELS:
        zc, zm, zf = load(l, m, "clean"), load(l, m, "mixed"), load(l, m, "folded"); a = zc[0]["affected"]; y = zc[0]["y"]
        C0, C100, CR = corr(zc, "r0"), corr(zc, "r100"), corr(zc, "restore"); M0, M100, F = corr(zm, "r0"), corr(zm, "r100"), corr(zf, "fold")
        loss = ci((C0 - C100)[:, a].mean(0)); d = dict(lang=l, model=SHORT[m], n_aff=int(a.sum()), pos_share_aff=100 * y[a].mean(), loss=loss[0], loss_lo=loss[1], loss_hi=loss[2], p=loss[3])
        for nm, X in (("lex", CR), ("mix", M100), ("fold", F)):
            g = ci((X - C100)[:, a].mean(0)); h = ci_h((X - C100)[:, a]); d.update({f"gain_{nm}": g[0], f"gain_{nm}_lo": g[1], f"gain_{nm}_hi": g[2], f"gain_{nm}_hlo": h[0], f"gain_{nm}_hhi": h[1], f"rem_{nm}": (X - C0)[:, a].mean() * 100})
        for nm, (X, Y) in (("lex_mix", (CR, M100)), ("lex_fold", (CR, F)), ("mix_fold", (M100, F))):
            g = ci((X - Y)[:, a].mean(0)); h = ci_h((X - Y)[:, a]); d.update({f"d_{nm}": g[0], f"d_{nm}_lo": g[1], f"d_{nm}_hi": g[2], f"d_{nm}_hlo": h[0], f"d_{nm}_hhi": h[1]})
        ic = ci((M0 - C0)[:, a].mean(0)); ica = ci((M0 - C0).mean(0)); rc = ci((CR - C0)[:, a].mean(0)); fc = ci((F - C0)[:, a].mean(0))
        d.update(mix_intact=ic[0], mix_intact_lo=ic[1], mix_intact_hi=ic[2], mix_intact_all=ica[0], mix_intact_all_lo=ica[1], mix_intact_all_hi=ica[2], lex_intact=rc[0], lex_intact_lo=rc[1], lex_intact_hi=rc[2], fold_intact=fc[0], fold_intact_lo=fc[1], fold_intact_hi=fc[2])
        rows.append(d)
        full.append(dict(lang=l, model=SHORT[m], acc_intact=C0.mean() * 100, acc_strip=C100.mean() * 100, acc_lex=CR.mean() * 100, acc_mix=M100.mean() * 100, acc_fold=F.mean() * 100, acc_mix_intact=M0.mean() * 100,
                         f1_intact=mf1(zc, "r0"), f1_strip=mf1(zc, "r100"), f1_lex=mf1(zc, "restore"), f1_mix=mf1(zm, "r100"), f1_fold=mf1(zf, "fold"), f1_mix_intact=mf1(zm, "r0"),
                         aff_intact=C0[:, a].mean() * 100, aff_mix_intact=M0[:, a].mean() * 100, aff_fold=F[:, a].mean() * 100, sd_intact=C0[:, a].mean(1).std(ddof=1) * 100, sd_strip=C100[:, a].mean(1).std(ddof=1) * 100, sd_loss=(C0 - C100)[:, a].mean(1).std(ddof=1) * 100))
T = pd.DataFrame(rows); FU = pd.DataFrame(full); T["sig"] = T.loss_lo > 0
o = np.argsort(T.p.values); holm = np.zeros(len(T), bool); ok = True
for k, i in enumerate(o): ok = ok and (T.p.values[i] <= 0.05 / (len(T) - k)); holm[i] = ok
T["holm"] = holm
for nm in ("lex", "mix", "fold"): T[f"share_{nm}"] = 100 * T[f"gain_{nm}"] / T.loss
S = T[T.sig].copy(); SE = S[S.lang != "vi"]
print("== 1a. Ölçülebilir 22 hücre: mutlak kazanç (puan), geri kazanılan pay (%), yuvarlanmamış ==")
print(S[["lang", "model", "n_aff", "loss", "gain_lex", "gain_mix", "gain_fold", "share_lex", "share_mix", "share_fold"]].round(2).to_string(index=False))
for nm in ("lex", "mix", "fold"):
    print(f"  {nm}: pay ortanca {S[f'share_{nm}'].median():.1f} en küçük {S[f'share_{nm}'].min():.1f} en büyük {S[f'share_{nm}'].max():.1f} | mutlak kazanç ortanca {S[f'gain_{nm}'].median():.2f} (Avrupa {SE[f'gain_{nm}'].median():.2f}; aralık {SE[f'gain_{nm}'].min():.2f}..{SE[f'gain_{nm}'].max():.2f})"
          f" | kazanç aralığı sıfırın üstünde: madde {int((S[f'gain_{nm}_lo'] > 0).sum())}/22, tohum+madde {int((S[f'gain_{nm}_hlo'] > 0).sum())}/22")
print("\n== 1b. Çiftler arası farklar (22 hücre) ==")
print(S[["lang", "model", "d_lex_mix", "d_lex_mix_lo", "d_lex_mix_hi", "d_lex_fold", "d_lex_fold_lo", "d_lex_fold_hi", "d_mix_fold", "d_mix_fold_lo", "d_mix_fold_hi"]].round(2).to_string(index=False))
bm, bf = S.d_lex_mix_lo > 0, S.d_lex_fold_lo > 0
print("geri yükleme nokta kestirimiyle en yüksek:", int(((S.d_lex_mix > 0) & (S.d_lex_fold > 0)).sum()), "/22 | karmadan ölçülebilir yüksek:", int(bm.sum()), "| tutarlı silmeden:", int(bf.sum()), "| ikisinden de:", int((bm & bf).sum()), "| hiçbirinden:", int((~bm & ~bf).sum()))
print("tohum+madde aralığıyla: karmadan", int((S.d_lex_mix_hlo > 0).sum()), "| tutarlı silmeden", int((S.d_lex_fold_hlo > 0).sum()), "| ikisinden de", int(((S.d_lex_mix_hlo > 0) & (S.d_lex_fold_hlo > 0)).sum()))
print("ikisinden de ölçülebilir yüksek olan hücreler:", [f"{a}/{b}" for a, b in S[bm & bf][["lang", "model"]].values])
print("en küçük fark (geri yükleme − tutarlı silme):", S.sort_values("d_lex_fold")[["lang", "model", "d_lex_fold", "d_lex_fold_lo", "d_lex_fold_hi"]].head(4).round(3).values.tolist())
print("karma ile tutarlı silme ayrışan hücre:", int(((S.d_mix_fold_lo > 0) | (S.d_mix_fold_hi < 0)).sum()), "| tutarlı silme daha yüksek (nokta):", int((S.d_mix_fold < 0).sum()))
print("\n== 1c. Özgün (aksanlı) metinde bedel: karma eğitim − özgün eğitim; geri yükleme uygulanmış − uygulanmamış; tutarlı silme − özgün ==")
print(T[["lang", "model", "mix_intact", "mix_intact_lo", "mix_intact_hi", "mix_intact_all", "mix_intact_all_lo", "mix_intact_all_hi", "lex_intact", "lex_intact_lo", "lex_intact_hi", "fold_intact", "fold_intact_lo", "fold_intact_hi"]].round(2).to_string(index=False))
g = T.groupby("model"); print("karma eğitimin özgün metindeki ortalama etkisi (aksanlı metinler):", g.mix_intact.mean().round(2).to_dict(), "| bütün metinler:", g.mix_intact_all.mean().round(2).to_dict())
print("  ölçülebilir düşüş (aksanlı metinler):", T[T.mix_intact_hi < 0][["lang", "model", "mix_intact"]].round(2).values.tolist(), "| ölçülebilir artış:", T[T.mix_intact_lo > 0][["lang", "model", "mix_intact"]].round(2).values.tolist())
print("  geri yüklemenin özgün metinde ölçülebilir düşürdüğü hücreler:", T[T.lex_intact_hi < 0][["lang", "model", "lex_intact", "lex_intact_lo", "lex_intact_hi"]].round(2).values.tolist())
print("  tutarlı silmenin özgün metne göre ölçülebilir düşük olduğu hücre sayısı:", int((T.fold_intact_hi < 0).sum()), "/30 | Avrupa'da:", int((T[T.lang != "vi"].fold_intact_hi < 0).sum()), "/27")
print("\n== 1d. Bütün test metinleri (2.000): doğruluk ve makro-F1 ==")
print(FU[["lang", "model", "acc_intact", "acc_strip", "acc_lex", "acc_mix", "acc_fold", "acc_mix_intact", "f1_intact", "f1_strip", "f1_lex", "f1_mix", "f1_fold"]].round(1).to_string(index=False))
print("doğruluk − makro-F1 en büyük mutlak fark (Avrupa, bütün koşullar):", round(max((FU[FU.lang != "vi"][f"acc_{k}"] - FU[FU.lang != "vi"][f"f1_{k}"]).abs().max() for k in ("intact", "strip", "lex", "mix", "fold")), 2))
print("\n== 1e. Aksanlı alt kümede sınıf dengesi (olumlu sınıf payı, %) ==")
print(T.drop_duplicates("lang")[["lang", "n_aff", "pos_share_aff"]].round(1).to_string(index=False))
print("\n== 1f. Tohum yayılımı (aksanlı metinler; standart sapma, puan) ==")
print(FU.pivot(index="lang", columns="model", values="sd_loss").loc[LANGS].round(2).to_string())
T.to_csv(f"{OUT}/ek_careler.csv", index=False); FU.to_csv(f"{OUT}/ek_tam_test.csv", index=False)

# ---------------- 2. 128 belirteç sınırı: kırpılmayan alt küme ----------------
print("\n== 2. Kırpılmayan aksanlı metinlerde kayıp (özgün ve aksansız biçimi 128 belirteci aşmayanlar) ==")
tr = []
for l in LANGS:
    f = FT[l]
    for m in MODELS:
        zc = load(l, m, "clean"); a = zc[0]["affected"]; lc, ls = f[f"len_clean__{m}"].values, f[f"len_stripped__{m}"].values
        fit = a & (lc <= 128) & (ls <= 128); cut = a & ~fit; D = corr(zc, "r0") - corr(zc, "r100")
        e = ci(D[:, fit].mean(0)); c = ci(D[:, cut].mean(0)) if cut.sum() >= 50 else (np.nan,) * 4; al = D[:, a].mean() * 100
        tr.append(dict(lang=l, model=SHORT[m], n_aff=int(a.sum()), pct_cut=100 * cut.sum() / a.sum(), loss_all=al, loss_fit=e[0], fit_lo=e[1], fit_hi=e[2], n_cut=int(cut.sum()), loss_cut=c[0], cut_lo=c[1], cut_hi=c[2]))
TR = pd.DataFrame(tr); print(TR.round(2).to_string(index=False))
TR["sig_fit"] = TR.fit_lo > 0; print("kırpılmayan alt kümede ölçülebilir kayıp:", int(TR.sig_fit.sum()), "/30 | tam kümeyle sonucu değişen hücre:", [(a, b) for a, b, s1, s2 in zip(TR.lang, TR.model, TR.sig_fit, T.sig) if s1 != s2])
print("en büyük mutlak fark (kırpılmayan − tümü):", round((TR.loss_fit - TR.loss_all).abs().max(), 2), "| kırpılma payı %5'i aşan diller:", sorted(set(TR[TR.pct_cut > 5].lang)))
TR.to_csv(f"{OUT}/ek_kirpma.csv", index=False)

# ---------------- 3. Zararlı geçiş bağlanımı ----------------
print("\n== 3. Zararlı geçiş (özgün metinde doğru → aksansız metinde yanlış), tohum başına gözlem, metne göre kümelenmiş standart hata ==")
PRED = ["frac_aff", "frac_coll", "frac_unseen_strip", "frac_unseen_orig", "infl", "log_words"]; reg = []
def fit_logit(y, X, groups):
    try:
        r = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=500, cov_type="cluster", cov_kwds=dict(groups=groups)); return r
    except Exception as e:
        return None
for m in MODELS:
    fr = []
    for l in LANGS:
        f = FT[l].copy(); zc = load(l, m, "clean")
        f["frac_aff"] = f.n_affected / f.n_words; f["frac_coll"] = f.n_collision / f.n_words; f["frac_unseen_strip"] = (f.n_affected - f.n_stripped_seen_in_train) / f.n_words
        f["frac_unseen_orig"] = (f.n_affected - f.n_original_seen_in_train) / f.n_words; f["infl"] = f[f"len_stripped__{m}"] / f[f"len_clean__{m}"]; f["log_words"] = np.log(f.n_words.clip(lower=1)); f["lang"] = l
        for si, z in enumerate(zc):
            g = f.copy(); g["seed"] = si; g["c0"] = (z["r0"] == z["y"]).astype(int); g["c100"] = (z["r100"] == z["y"]).astype(int); g["tid"] = l + "_" + g.idx.astype(str); fr.append(g)
    F = pd.concat(fr, ignore_index=True); F = F[(F.n_affected > 0) & (F.n_words > 0)]
    for nm, sub in (("Avrupa", F.lang != "vi"), ("Vietnamca", F.lang == "vi")):
        G = F[sub]; H = G[G.c0 == 1].copy(); H["y"] = 1 - H.c100; Bn = G[G.c0 == 0]
        Xs = H[PRED].copy(); keep = [c for c in PRED if Xs[c].std() > 1e-9]; Xs = (Xs[keep] - Xs[keep].mean()) / Xs[keep].std()
        V = {c: vif(sm.add_constant(Xs).values, i + 1) for i, c in enumerate(keep)}
        Xd = pd.concat([Xs, pd.get_dummies(H.lang, drop_first=True).astype(float)], axis=1) if nm == "Avrupa" else Xs
        codes = pd.factorize(H.tid)[0]; r = fit_logit(H.y.values, Xd, codes)
        Xr = Xd.drop(columns=["frac_unseen_orig"]) if "frac_unseen_orig" in Xd else Xd; r0 = fit_logit(H.y.values, Xr, codes)
        base = dict(model=SHORT[m], subset=nm, n_obs=len(H), n_texts=H.tid.nunique(), harm_rate=100 * H.y.mean(), benefit_rate=100 * Bn.c100.mean() if len(Bn) else np.nan, n_wrong_intact=len(Bn), share_unseen_orig_nonzero=100 * (H.frac_unseen_orig > 0).mean(), pseudo_r2=r.prsquared if r is not None else np.nan)
        cc = Xs.corr().abs().values.copy(); np.fill_diagonal(cc, 0); base["max_abs_corr"] = cc.max()
        for c in PRED:
            if r is not None and c in r.params.index:
                lo, hi = r.conf_int().loc[c]; reg.append(dict(base, pred=c, OR=np.exp(r.params[c]), lo=np.exp(lo), hi=np.exp(hi), p=r.pvalues[c], vif=V[c], OR_without_orig=np.exp(r0.params[c]) if (r0 is not None and c in r0.params.index) else np.nan))
            else:
                reg.append(dict(base, pred=c, OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan, vif=np.nan, OR_without_orig=np.nan))
RG = pd.DataFrame(reg); RG.to_csv(f"{OUT}/ek_baglanim.csv", index=False)
print(RG.drop_duplicates(["model", "subset"])[["model", "subset", "n_obs", "n_texts", "harm_rate", "n_wrong_intact", "benefit_rate", "share_unseen_orig_nonzero", "pseudo_r2", "max_abs_corr"]].round(3).to_string(index=False))
RG["cell"] = RG.apply(lambda r: "—" if np.isnan(r.OR) else f"{r.OR:.2f} [{r.lo:.2f}, {r.hi:.2f}]" + ("***" if r.p < .001 else "**" if r.p < .01 else "*" if r.p < .05 else ""), axis=1)
print(RG.pivot(index="pred", columns=["subset", "model"], values="cell").loc[PRED].to_string())
print("VIF en büyük:", RG.groupby("subset").vif.max().round(2).to_dict())
print("aksansız biçimi görülmemiş payının OR'si, özgün biçim denetimi olmadan:", RG[RG.pred == "frac_unseen_strip"][["subset", "model", "OR_without_orig", "OR"]].round(2).values.tolist())

# ---------------- 4. Dil düzeyi sıra bağıntıları: bir dili dışarıda bırakma ----------------
print("\n== 4. Dokuz Avrupa dilinde sıra bağıntıları ve bir dili dışarıda bırakma ==")
st = pd.read_csv(f"{P}/stats_lang.csv").set_index("lang"); L = T.pivot(index="lang", columns="model", values="loss")
for col in ("pct_tokens_collision_diacritized", "pct_tokens_collision", "cond_entropy_bits", "unigram_restore_error", "pct_tokens_affected"):
    if col not in st: continue
    out = []
    for mo in ("XLM-R", "mBERT", "mDeBERTa"):
        r = ss.spearmanr(st.loc[EU, col], L.loc[EU, mo]); lo = [ss.spearmanr(st.loc[[x for x in EU if x != d], col], L.loc[[x for x in EU if x != d], mo]).statistic for d in EU]
        out.append(f"{mo} rho={r.statistic:.2f} p={r.pvalue:.3f} (bir dil dışarıda: {min(lo):.2f}..{max(lo):.2f})")
    print(f"  {col}: " + " | ".join(out))
print(st.loc[LANGS, [c for c in ("pct_tokens_collision_diacritized", "pct_tokens_collision", "cond_entropy_bits", "unigram_restore_error", "lexicon_size") if c in st]].round(2).to_string())

# ---------------- 5. Kısmi silme: ardışık adımlar ----------------
print("\n== 5. Kısmi silme eğrisi: ardışık adımların payı ve doğrusallıktan sapma ==")
for l in LANGS:
    for m in MODELS:
        zc = load(l, m, "clean"); a = zc[0]["affected"]; C = {k: corr(zc, k)[:, a].mean(0) for k in ("r0", "r25", "r50", "r75", "r100")}
        tot = (C["r0"] - C["r100"]).mean() * 100
        if l != "vi" and not bool(T[(T.lang == l) & (T.model == SHORT[m])].sig.iloc[0]): continue
        steps = [(C[a_] - C[b_]).mean() * 100 for a_, b_ in (("r0", "r25"), ("r25", "r50"), ("r50", "r75"), ("r75", "r100"))]
        dev = ci((C["r0"] + C["r100"]) / 2 - C["r50"])        # > 0: yarı oranda doğruluk doğrusal beklentinin altında
        if l == "vi" or abs(dev[0]) > 0 and (dev[1] > 0 or dev[2] < 0): print(f"  {l} {SHORT[m]:8s} toplam {tot:5.2f} | adımlar {np.round(steps, 2).tolist()} | %50'de doğrusal beklentiden sapma {dev[0]:.2f} [{dev[1]:.2f}, {dev[2]:.2f}]")

# ---------------- 6. Denetim koşuları ve paralel veri ----------------
print("\n== 6. Lehçe tweetler ve Yoruba (denetim koşuları) ==")
for l, mods in (("pl_tw", ["xlm-roberta-base"]), ("yo", ["afro-xlmr-base", "Davlan/afro-xlmr-base", "xlm-roberta-base"])):
    for m in mods:
        try: zc = [np.load(f"{P}/preds/{l}__{m.split('/')[-1]}__clean__{s}.npz") for s in SEEDS]
        except Exception: continue
        a = zc[0]["affected"]; C0, C100, CR = corr(zc, "r0"), corr(zc, "r100"), corr(zc, "restore"); e = ci((C0 - C100)[:, a].mean(0)); g = ci((CR - C100)[:, a].mean(0)); out = f"  {l} {m}: n_aksanlı={int(a.sum())}/{len(a)} özgün {C0[:, a].mean() * 100:.2f} kayıp {e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}] geri yükleme kazancı {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}]"
        for regn, key in (("mixed", "r100"), ("folded", "fold")):
            try:
                zz = [np.load(f"{P}/preds/{l}__{m.split('/')[-1]}__{regn}__{s}.npz") for s in SEEDS]; gg = ci((corr(zz, key) - C100)[:, a].mean(0)); out += f" | {regn} kazancı {gg[0]:.2f} [{gg[1]:.2f}, {gg[2]:.2f}]"
            except Exception: pass
        print(out)
print("\n== 7. Paralel veri: aynı tümceler mi? (etiket dizileri diller arasında özdeş mi) ==")
import glob
ys = {}
for f in sorted(glob.glob(f"{PS}/sib_preds/sib__*__xlm-roberta-base__13.npz")):
    z = np.load(f); ys[os.path.basename(f).split("__")[1]] = z["y"]
ref = next(iter(ys.values())); print("  dil sayısı:", len(ys), "| test boyu:", {k: len(v) for k, v in ys.items()}, "| etiket dizisi hepsinde özdeş:", all(len(v) == len(ref) and (v == ref).all() for v in ys.values()))
