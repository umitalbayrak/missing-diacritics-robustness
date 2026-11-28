# Ek sağlamlık çözümlemeleri: yalnızca kayıtlı tahminlerden, yeni koşu yok.  Çalıştırma: python3 -I guclendirme.py
import numpy as np, pandas as pd, glob, os
from scipy import stats as ss
P = "results/main"; rng = np.random.default_rng(20261128); B = 5000
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; EU = LANGS[1:]; SEEDS = [13, 42, 7]
def load(l, m, reg):
    return [np.load(f"{P}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]
def corr(zs, key):                       # tohum x metin doğruluk matrisi
    return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
def ci(d):                               # d: metin başına fark (tohum ortalaması)
    n = len(d); idx = rng.integers(0, n, (B, n)); bs = d[idx].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, max(p, 1 / B)
def ci_h(D):                             # D: tohum x metin fark matrisi; tohumlar da yeniden örneklenir
    S, n = D.shape; out = np.empty(B)
    for b in range(B):
        out[b] = D[rng.integers(0, S, S)][:, rng.integers(0, n, n)].mean()
    return np.percentile(out, 2.5) * 100, np.percentile(out, 97.5) * 100
rows = []
for l in LANGS:
    for m in MODELS:
        zc, zm, zf = load(l, m, "clean"), load(l, m, "mixed"), load(l, m, "folded"); a = zc[0]["affected"]; y = zc[0]["y"]
        C0, C100, CR = corr(zc, "r0"), corr(zc, "r100"), corr(zc, "restore"); M100, F100 = corr(zm, "r100"), corr(zf, "fold")
        loss, lo, hi, p = ci((C0 - C100)[:, a].mean(0)); hlo, hhi = ci_h((C0 - C100)[:, a])
        per_seed = (C0 - C100)[:, a].mean(1) * 100
        lall, lalo, lahi, _ = ci((C0 - C100).mean(0))
        rm = ci((CR - M100)[:, a].mean(0)); rf = ci((CR - F100)[:, a].mean(0)); mf = ci((M100 - F100)[:, a].mean(0))
        na = ~a; un = ci((CR - C0)[:, na].mean(0)) if na.sum() >= 50 else (np.nan,) * 4
        rows.append(dict(lang=l, model=SHORT[m], n_aff=int(a.sum()), loss=loss, lo=lo, hi=hi, p=p, hlo=hlo, hhi=hhi, sd_seed=per_seed.std(ddof=1), min_seed=per_seed.min(), max_seed=per_seed.max(),
                         loss_all=lall, all_lo=lalo, all_hi=lahi, r_minus_m=rm[0], rm_lo=rm[1], rm_hi=rm[2], r_minus_f=rf[0], rf_lo=rf[1], rf_hi=rf[2], m_minus_f=mf[0], mf_lo=mf[1], mf_hi=mf[2],
                         n_un=int(na.sum()), un=un[0], un_lo=un[1], un_hi=un[2]))
T = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 99)
T["sig"] = (T.lo > 0) | (T.hi < 0); T["sig_h"] = (T.hlo > 0) | (T.hhi < 0)
# Holm ve Benjamini-Hochberg (30 karşılaştırma)
o = np.argsort(T.p.values); mth = len(T); holm = np.zeros(mth, bool); ok = True
for k, i in enumerate(o):
    ok = ok and (T.p.values[i] <= 0.05 / (mth - k)); holm[i] = ok
bh = np.zeros(mth, bool); thr = [T.p.values[i] <= 0.05 * (k + 1) / mth for k, i in enumerate(o)]; kmax = max([k for k, t in enumerate(thr) if t], default=-1); bh[o[:kmax + 1]] = True
T["holm"], T["bh"] = holm, bh
print("== A. Kayıp, madde düzeyi aralık, tohum+madde aralığı, tohum yayılımı ==")
print(T[["lang", "model", "loss", "lo", "hi", "hlo", "hhi", "sd_seed", "min_seed", "max_seed", "p", "sig", "sig_h", "holm", "bh"]].round(2).to_string(index=False))
print("ölçülebilir (madde):", int(T.sig.sum()), "| tohum+madde:", int(T.sig_h.sum()), "| Holm:", int(T.holm.sum()), "| BH:", int(T.bh.sum()))
print("madde düzeyinde ölçülebilir olup Holm'da düşenler:", T[T.sig & ~T.holm][["lang", "model", "loss", "p"]].round(3).values.tolist())
print("madde düzeyinde ölçülebilir olup tohum+madde aralığında düşenler:", T[T.sig & ~T.sig_h][["lang", "model", "loss", "hlo", "hhi"]].round(2).values.tolist())
S = T[T.sig]; print("ölçülebilir 22 hücrede: üç tohumda da kayıp > 0 olan hücre:", int((S.min_seed > 0).sum()), "| tohum ss ortanca/en büyük:", round(S.sd_seed.median(), 2), round(S.sd_seed.max(), 2))
E = T[T.lang != "vi"]; print("Avrupa: tohum ss ortanca/en büyük:", round(E.sd_seed.median(), 2), round(E.sd_seed.max(), 2), "| Vietnamca tohum ss:", T[T.lang == "vi"].sd_seed.round(2).tolist())
print("\n== B. Bütün test metinlerinde kayıp (2.000 metin) ==")
print(T.pivot(index="lang", columns="model", values="loss_all").loc[LANGS, ["XLM-R", "mBERT", "mDeBERTa"]].round(1).to_string())
print("Avrupa aralığı:", round(E.loss_all.min(), 1), round(E.loss_all.max(), 1), "| ölçülebilir (tüm metin):", int(((T.all_lo > 0) | (T.all_hi < 0)).sum()))
print("\n== C. Çareler arası eşli karşılaştırma (ölçülebilir 22 hücre; puan) ==")
print(S[["lang", "model", "r_minus_m", "rm_lo", "rm_hi", "r_minus_f", "rf_lo", "rf_hi", "m_minus_f", "mf_lo", "mf_hi"]].round(1).to_string(index=False))
print("geri yükleme > karma (aralık sıfırın üstünde):", int((S.rm_lo > 0).sum()), "/", len(S), "| geri yükleme > tutarlı silme:", int((S.rf_lo > 0).sum()), "| karma != tutarlı silme:", int(((S.mf_lo > 0) | (S.mf_hi < 0)).sum()))
print("geri yükleme < karma olan hücre (nokta kestirimi):", S[S.r_minus_m < 0][["lang", "model", "r_minus_m"]].round(2).values.tolist())
SE = S[S.lang != "vi"]; print("Avrupa (19): geri yükleme > karma:", int((SE.rm_lo > 0).sum()), "| > tutarlı silme:", int((SE.rf_lo > 0).sum()), "| ortanca fark r-m, r-f:", round(SE.r_minus_m.median(), 1), round(SE.r_minus_f.median(), 1))
print("\n== D. Hiç aksan içermeyen test metinlerinde onarımın etkisi (özgün eğitimli model; geri yüklenmiş − olduğu gibi) ==")
U = T[T.n_un >= 50]; print(U[["lang", "model", "n_un", "un", "un_lo", "un_hi"]].round(1).to_string(index=False))
print("aralığı sıfırı dışlayan:", U[(U.un_lo > 0) | (U.un_hi < 0)][["lang", "model", "un"]].round(1).values.tolist(), "| ortalama:", round(U.un.mean(), 2), "| en küçük/en büyük:", round(U.un.min(), 1), round(U.un.max(), 1))
for l in LANGS:
    f = pd.read_csv(f"{P}/test_features_{l}.csv"); u = f[f.n_affected == 0]
    if len(u): print(f"  {l}: aksansız metin {len(u)}; sözlüğün en az bir sözcüğünü değiştirdiği: {100 * (u.n_restore_wrong > 0).mean():.1f}%; değişen sözcük payı: {100 * u.n_restore_wrong.sum() / u.n_words.sum():.1f}%")
print("\n== E. Makro-F1 ile doğruluk (aksanlı metinler; özgün eğitim) ==")
R = pd.read_csv(f"{P}/results.csv"); R = R[(R.regime == "clean") & R.lang.isin(LANGS) & R.model.isin(MODELS)]
g = R.groupby(["lang", "model", "cond"])[["acc_affected", "macro_f1_affected"]].mean().unstack("cond")
da = (g[("acc_affected", "r0")] - g[("acc_affected", "r100")]) * 100; df = (g[("macro_f1_affected", "r0")] - g[("macro_f1_affected", "r100")]) * 100
print("kayıp farkı (makro-F1 − doğruluk): ortalama", round((df - da).mean(), 2), "en büyük mutlak", round((df - da).abs().max(), 2), "| Pearson", round(np.corrcoef(da, df)[0, 1], 4), "| Avrupa için en büyük mutlak fark:", round((df - da)[[i for i in da.index if i[0] != "vi"]].abs().max(), 2))
print("Vietnamca makro-F1 kaybı:", df[[i for i in df.index if i[0] == "vi"]].round(1).to_dict())
print("\n== F. Maliyet ==")
st = pd.read_csv(f"{P}/stats_lang.csv").set_index("lang"); print("sözlük girdisi:", st.loc[LANGS, "lexicon_size"].to_dict())
R2 = pd.read_csv(f"{P}/results.csv"); R2 = R2[R2.lang.isin(LANGS) & R2.model.isin(MODELS)].drop_duplicates("run_id")
print((R2.groupby(["model", "regime"]).train_seconds.mean() / 60).round(1).unstack().to_string())
print("\n== G. Aynı kaynaktan (Twitter) beş dil ==")
print(T[T.lang.isin(["hu", "sk", "sv", "de", "es"])].pivot(index="lang", columns="model", values="loss").round(1).to_string())
import os; os.makedirs("analysis/output", exist_ok=True)
T.to_csv("analysis/output/robustness_checks.csv", index=False)

# ---------------- ek bölümler (model adı düzeltmesiyle) ----------------
print("\n== E2. Makro-F1 ile doğruluk (üç model) ==")
R = pd.read_csv(f"{P}/results.csv"); R["model"] = R.model.str.replace("microsoft/", "", regex=False)
Rc = R[(R.regime == "clean") & R.lang.isin(LANGS) & R.model.isin(MODELS)]
g = Rc.groupby(["lang", "model", "cond"])[["acc_affected", "macro_f1_affected"]].mean().unstack("cond")
da = (g[("acc_affected", "r0")] - g[("acc_affected", "r100")]) * 100; df = (g[("macro_f1_affected", "r0")] - g[("macro_f1_affected", "r100")]) * 100
eu_i = [i for i in da.index if i[0] != "vi"]; vi_i = [i for i in da.index if i[0] == "vi"]
print("hücre:", len(da), "| Avrupa: en büyük mutlak fark", round((df - da)[eu_i].abs().max(), 2), "ortalama fark", round((df - da)[eu_i].mean(), 2), "| Pearson (30 hücre)", round(np.corrcoef(da, df)[0, 1], 4), "| Pearson Avrupa", round(np.corrcoef(da[eu_i], df[eu_i])[0, 1], 4))
print("Vietnamca doğruluk kaybı:", da[vi_i].round(1).to_dict()); print("Vietnamca makro-F1 kaybı:", df[vi_i].round(1).to_dict())
for m in MODELS:
    zs = load("vi", m, "clean"); print("  vi", SHORT[m], "olumlu tahmin payı özgün / aksansız:", round(np.mean([z["r0"].mean() for z in zs]) * 100, 1), round(np.mean([z["r100"].mean() for z in zs]) * 100, 1), "| olumlu sınıfta doğruluk aksansız:", round(np.mean([(z["r100"][z["y"] == 1] == 1).mean() for z in zs]) * 100, 1), "olumsuz sınıfta:", round(np.mean([(z["r100"][z["y"] == 0] == 0).mean() for z in zs]) * 100, 1))
print("\n== F2. Eğitim süresi (dakika/koşu) ==")
R2 = R[R.lang.isin(LANGS) & R.model.isin(MODELS)].drop_duplicates("run_id"); print((R2.groupby(["model", "regime"]).train_seconds.mean() / 60).round(1).unstack().to_string())
print("\n== D2. Aksansız metinlerde onarım: üç model birleşik (dil başına) ==")
for l in EU:
    Ds = []
    for m in MODELS:
        zc = load(l, m, "clean"); na = ~zc[0]["affected"]; Ds.append((corr(zc, "restore") - corr(zc, "r0"))[:, na].mean(0))
        ch = np.mean([(z["restore"] != z["r0"])[na].mean() for z in zc])
    d = np.mean(Ds, 0); v = ci(d); print(f"  {l}: n={len(d)}  fark {v[0]:+.2f} [{v[1]:.2f}, {v[2]:.2f}]  p={v[3]:.3f}")
print("\n== H. Paralel veri (SIB-200): çoklu karşılaştırma ve tohum+madde aralığı ==")
PS = "results/supplementary/sib_preds"; rs = []
for l in LANGS:
    for m in MODELS:
        zs = [np.load(f"{PS}/sib__{l}__{m}__{s}.npz") for s in SEEDS]; a = zs[0]["affected"].astype(bool)
        D = (corr(zs, "r0") - corr(zs, "r100"))[:, a]; v = ci(D.mean(0)); h = ci_h(D); ps = D.mean(1) * 100
        rs.append(dict(lang=l, model=SHORT[m], n=int(a.sum()), loss=v[0], lo=v[1], hi=v[2], p=v[3], hlo=h[0], hhi=h[1], sd=ps.std(ddof=1), minseed=ps.min()))
Q = pd.DataFrame(rs); Q["sig"] = (Q.lo > 0) | (Q.hi < 0); Q["sig_h"] = (Q.hlo > 0) | (Q.hhi < 0)
o = np.argsort(Q.p.values); holm = np.zeros(len(Q), bool); ok = True
for k, i in enumerate(o):
    ok = ok and (Q.p.values[i] <= 0.05 / (len(Q) - k)); holm[i] = ok
Q["holm"] = holm; print(Q.round(2).to_string(index=False))
print("ölçülebilir (madde):", int(Q.sig.sum()), "| tohum+madde:", int(Q.sig_h.sum()), "| Holm:", int(Q.holm.sum()), "| Holm'da kalanlar:", Q[Q.holm][["lang", "model"]].values.tolist())
