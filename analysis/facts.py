import pickle, glob, os, collections, warnings
import numpy as np, pandas as pd
from scipy import stats as ss
import statsmodels.api as sm
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
D = pickle.load(open("analysis/output/figdata.pkl", "rb")); rem, sib, llm, cv = D["rem"], D["sib"], D["llm"], D["curves"]
st, sst, tok = D["stats"].set_index("lang"), D["sibstats"].set_index("lang"), D["tok"]
EU = ["cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; MAIN = ["vi"] + EU
ENC = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]
m = rem[rem.lang.isin(MAIN)].copy(); m["loss"] = -m.stripped; m["sig"] = m.stripped_hi < 0
print("== anlamlı kayıp hücreleri:", int(m.sig.sum()), "/", len(m)); print(m[~m.sig][["model", "lang", "loss"]].round(1).to_string(index=False))
e = m[m.lang.isin(EU)]; print("Avrupa kayıp aralığı:", e.loss.min().round(1), e.loss.max().round(1), "| anlamlı olanlarda:", e[e.sig].loss.min().round(1), e[e.sig].loss.max().round(1))
print("vi:", m[m.lang == "vi"][["model", "clean", "loss", "stripped_lo", "stripped_hi"]].round(1).to_string(index=False))
s = m[m.sig].copy()
for k in ("restore", "mixed", "folded"): s["rec_" + k] = (s[k] - s.stripped) / (-s.stripped) * 100
print("== geri kazanım %, anlamlı hücreler (medyan / min / max):"); print(s[["rec_restore", "rec_mixed", "rec_folded"]].describe().loc[["50%", "min", "max"]].round(0))
se = s[s.lang != "vi"]; print("Avrupa anlamlı hücre:", len(se)); print(se.groupby("model")[["rec_restore", "rec_mixed", "rec_folded"]].median().round(0))
print(se[["rec_restore", "rec_mixed", "rec_folded"]].median().round(0).to_dict())
print("vi geri kazanım:"); print(s[s.lang == "vi"][["model", "rec_restore", "rec_mixed", "rec_folded"]].round(0).to_string(index=False))
best = s[["restore", "mixed", "folded"]].idxmax(axis=1).value_counts(); print("en iyi çare (anlamlı hücreler):", best.to_dict(), "| tüm 30:", m[["restore", "mixed", "folded"]].idxmax(axis=1).value_counts().to_dict())
print("restore sonrası kalan fark sıfırdan ayrılıyor mu (restore_hi<0):", int((m.restore_hi < 0).sum()), m[m.restore_hi < 0][["model", "lang", "restore", "restore_lo", "restore_hi"]].round(1).to_string(index=False))
print("karma eğitim özgün metinde:", m.groupby("model").mixed_clean.agg(["mean", "min", "max"]).round(2).to_string()); print("anlamlı düşüş:", m[m.mixed_clean_hi < 0][["model", "lang", "mixed_clean"]].round(1).to_string(index=False))
print("== doz-yanıt vi:"); print(cv[cv.lang == "vi"].pivot(index="model", columns="rate", values="delta").round(1))
lin = []
for (mo, l), g in cv[cv.lang.isin(MAIN)].groupby(["model", "lang"]):
    g = g.sort_values("rate"); full = g.delta.iloc[-1]
    lin.append(dict(model=mo, lang=l, half_share=g.delta.iloc[2] / full if abs(full) > 1 else np.nan))
lin = pd.DataFrame(lin); print("%50'de toplam kaybın payı (kayıp>1 puan):", lin.half_share.describe().round(2).to_dict())
print("== ek koşular:"); print(rem[rem.lang.isin(["pl", "pl_tw", "yo"])][["model", "lang", "n", "clean", "stripped", "stripped_lo", "stripped_hi", "restore", "mixed", "folded"]].round(1).to_string(index=False))
print("== yoğunluk bağıntıları ve modeller arası tutarlılık")
L = m.pivot(index="lang", columns="model", values="loss").loc[MAIN]; S = sib[sib.lang.isin(MAIN)].pivot(index="lang", columns="model", values="drop").loc[MAIN]
for a in range(3):
    for b in range(a + 1, 3):
        r1 = ss.spearmanr(L[ENC[a]], L[ENC[b]]); r2 = ss.spearmanr(L.loc[EU, ENC[a]], L.loc[EU, ENC[b]]); r3 = ss.spearmanr(S.loc[EU, ENC[a]], S.loc[EU, ENC[b]])
        print(ENC[a][:6], ENC[b][:6], f"duygu 10 dil {r1.statistic:.2f} | 9 dil {r2.statistic:.2f} p={r2.pvalue:.3f} | paralel 9 dil {r3.statistic:.2f} p={r3.pvalue:.3f}")
for mo in ENC:
    r = ss.spearmanr(L.loc[EU, mo], S.loc[EU, mo]); print(mo[:8], f"duygu-paralel kayıp sıra bağ. (9 dil) {r.statistic:.2f} p={r.pvalue:.3f}")
    for col in ("pct_tokens_collision_diacritized", "cond_entropy_bits", "unigram_restore_error"):
        r = ss.spearmanr(st.loc[EU, col], L.loc[EU, mo]); print("   ", col, f"{r.statistic:.2f} p={r.pvalue:.2f}")
print(st.loc[MAIN + ["yo"], ["pct_tokens_collision_diacritized", "cond_entropy_bits", "unigram_restore_error", "restore_word_acc_affected", "restore_damage_unaffected"]].round(2))
print("== belirteç"); t = tok[tok.lang.isin(MAIN)]; print(t.pivot(index="lang", columns="tokenizer", values="inflation").loc[MAIN].round(2)); print(t[t.lang == "vi"][["tokenizer", "tokens_per_word_clean", "tokens_per_word_stripped", "pct_truncated_clean"]].round(2))
print(t.pivot(index="lang", columns="tokenizer", values="pct_truncated_clean").loc[MAIN].round(1))
print("== paralel"); print(sst.loc[MAIN + ["yo"], ["test_pct_texts_with_diacritics", "test_pct_words_with_diacritics", "test_mean_words", "restore_word_acc_affected", "restore_damage_unaffected"]].round(1))
x = sib[sib.lang.isin(MAIN)].copy(); x["sig"] = x.lo > 0; print("anlamlı:", int(x.sig.sum()), "/ 30"); xs = x[x.sig & (x.lang != "vi")]; print("Avrupa anlamlı hücrelerde alan dışı geri kazanım % medyan:", round((xs.restore_gain / xs["drop"] * 100).median()), "aralık", round((xs.restore_gain / xs["drop"] * 100).min()), round((xs.restore_gain / xs["drop"] * 100).max()), len(xs))
print(x[x.lang == "vi"].assign(rec=lambda d: d.restore_gain / d["drop"] * 100)[["model", "clean", "drop", "restore_gain", "rec"]].round(1).to_string(index=False)); print(sib[sib.lang == "yo"].round(1).to_string(index=False))
print("== LLM"); print(llm.sort_values(["task", "model", "lang"]).round(1).to_string(index=False))
lr = pd.read_csv("results/supplementary/llm_results.csv"); print("etiket olasılığı min:", lr.label_mass.min().round(3), "| quant:", lr.quant.unique(), "| şablon:", repr(lr.template.iloc[0])[:300])
# ---- örnek düzeyi
P = collections.defaultdict(dict)
for f in glob.glob("results/main/preds/*.npz"):
    lang, model, reg, seed = os.path.basename(f)[:-4].split("__")
    if reg == "clean" and lang in MAIN: P[(model, lang)][int(seed)] = np.load(f)
print("== örnek düzeyi lojistik bağlanım")
for mo in ENC:
    rows = []
    for l in MAIN:
        ft = pd.read_csv(f"results/main/test_features_{l}.csv"); runs = P[(mo, l)]
        ft["flip"] = np.mean([(r["r0"] != r["r100"]) for r in runs.values()], axis=0); ft["lang"] = l
        ft["infl"] = ft[f"len_stripped__{mo}"] / ft[f"len_clean__{mo}"]; rows.append(ft)
    F = pd.concat(rows, ignore_index=True); F = F[(F.n_affected > 0) & (F.n_words > 0)].copy()
    F["frac_aff"] = F.n_affected / F.n_words; F["frac_coll"] = F.n_collision / F.n_words; F["frac_unseen"] = (F.n_affected - F.n_stripped_seen_in_train) / F.n_words
    F["y"] = (F.flip > 0).astype(int); X = F[["frac_aff", "frac_coll", "frac_unseen", "infl"]].copy(); X["log_words"] = np.log(F.n_words)
    for nm, sub in (("Avrupa", (F.lang != "vi").values), ("vi", (F.lang == "vi").values)):
        Xs = X[sub]; Xs = (Xs - Xs.mean()) / Xs.std()
        if nm == "Avrupa": Xs = pd.concat([Xs, pd.get_dummies(F.lang[sub], drop_first=True).astype(float)], axis=1)
        r = sm.Logit(F.y[sub].values, sm.add_constant(Xs)).fit(disp=0, maxiter=300)
        print(f"{mo[:8]:8s} {nm:6s} n={sub.sum()} değişen={F.y[sub].mean():.3f} | " + " ".join(f"{c}: OR={np.exp(r.params[c]):.2f} p={r.pvalues[c]:.3f}" for c in ["frac_aff", "frac_coll", "frac_unseen", "infl", "log_words"]))
rr = pd.read_csv("results/main/results.csv"); run = rr[rr.lang != "ro"].drop_duplicates("run_id"); print("== süre (saat):", (run.groupby("model").train_seconds.sum() / 3600).round(1).to_dict(), "| koşu başına sn:", run.groupby("model").train_seconds.mean().round(0).to_dict(), len(run))
sr = pd.read_csv("results/supplementary/sib_results.csv").drop_duplicates("run_id"); print("SIB koşu:", len(sr), "saat:", round(sr.train_seconds.sum() / 3600, 1), "| val_acc ort:", sr.groupby("model").val_acc.mean().round(3).to_dict(), "| best_epoch ort:", sr.best_epoch.mean().round(1))
meta = pd.read_csv("results/main/data_meta.csv"); print(meta[["lang", "n_raw", "n_min_words", "n_conflict_keys", "n_duplicates_removed", "n_clean", "n_lex"]].to_string(index=False))
sd = pd.read_csv("results/main/final_table.csv"); print("tohum SS (kayıp) medyan/max:", sd.sd_seed.median().round(2), sd.sd_seed.max().round(2))
