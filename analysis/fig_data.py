"""Şekiller için bütün sayıları tek yerde hesaplar -> figdata.pkl"""
import collections, glob, os, pickle
import numpy as np, pandas as pd
MAIN, EK = "results/main", "results/supplementary"
rng = np.random.default_rng(7)
def boot(d, B=20000):
    """Paired bootstrap over texts (20,000 resamples, as in every other script); endpoints rounded to 1e-10 so that an
    endpoint that is exactly zero is not printed with a floating-point residue."""
    n = len(d); m = np.concatenate([d[rng.integers(0, n, (2000, n))].mean(1) for _ in range(B // 2000)]) * 100
    return float(d.mean() * 100), round(float(np.percentile(m, 2.5)), 10) + 0.0, round(float(np.percentile(m, 97.5)), 10) + 0.0
P = collections.defaultdict(dict)
for f in glob.glob(f"{MAIN}/preds/*.npz"):
    lang, model, reg, seed = os.path.basename(f)[:-4].split("__")
    if lang != "ro": P[(model, lang)][(reg, int(seed))] = np.load(f)
curves, rem = [], []
for (model, lang), runs in sorted(P.items()):
    seeds = sorted(s for (r, s) in runs if r == "clean")
    z0 = runs[("clean", seeds[0])]; a = z0["affected"].astype(bool); y = z0["y"][a]
    c = lambda reg, cond: np.mean([(runs[(reg, s)][cond][a] == y).astype(float) for s in seeds], axis=0)
    c0 = c("clean", "r0")
    for rate in (0, 25, 50, 75, 100):
        m, lo, hi = boot(c("clean", f"r{rate}") - c0)
        curves.append(dict(model=model, lang=lang, rate=rate, delta=m, lo=lo, hi=hi, acc=c("clean", f"r{rate}").mean() * 100))
    c1 = c("clean", "r100")
    row = dict(model=model, lang=lang, n=int(a.sum()), clean=c0.mean() * 100)
    for k, v in dict(stripped=c1, restore=c("clean", "restore"), mixed=c("mixed", "r100"), folded=c("folded", "fold"),
                     mixed_clean=c("mixed", "r0")).items():
        m, lo, hi = boot(v - c0); row.update({k: m, k + "_lo": lo, k + "_hi": hi})
    rem.append(row)
S = collections.defaultdict(dict)
for f in glob.glob(f"{EK}/sib_preds/*.npz"):
    _, lang, model, seed = os.path.basename(f)[:-4].split("__"); S[(model, lang)][int(seed)] = np.load(f)
sibrows = []
for (model, lang), runs in sorted(S.items()):                 # ana deneyle aynı ölçü: aksan taşıyan test metinleri
    z0 = next(iter(runs.values())); a = z0["affected"].astype(bool); y = z0["y"][a]
    c = lambda cond: np.mean([(runs[s][cond][a] == y).astype(float) for s in runs], axis=0)
    d = boot(c("r0") - c("r100")); row = dict(model=model, lang=lang, n=int(a.sum()), clean=c("r0").mean() * 100, drop=d[0], lo=d[1], hi=d[2])
    if "restore" in z0.files:
        g = boot(c("restore") - c("r100")); row.update(restore_gain=g[0], rg_lo=g[1], rg_hi=g[2])
    sibrows.append(row)
# Loss intervals of Tables 4 and 7 and Fig. 2 are taken from the loss tests of second_review_checks.py, so that each loss,
# its interval, its p-value and the outcome of Holm's procedure come from the same 20,000 bootstrap resamples.
SH = {"xlm-roberta-base": "XLM-R", "bert-base-multilingual-cased": "mBERT", "mdeberta-v3-base": "mDeBERTa"}
OUTD = os.environ.get("OUT_DIR", "analysis/output")
LT = pd.read_csv(f"{OUTD}/r2_loss_tests.csv").set_index(["lang", "model"]); PT = pd.read_csv(f"{OUTD}/r2_parallel_tests.csv").set_index(["lang", "model"])
rem = pd.DataFrame(rem); sib = pd.DataFrame(sibrows)
for i, r_ in rem.iterrows():
    if (r_.lang, SH.get(r_.model, r_.model)) not in LT.index: continue          # controls (Polish tweets, Yoruba)
    t = LT.loc[(r_.lang, SH[r_.model])]; assert abs(-t.loss - r_.stripped) < 1e-9
    rem.loc[i, ["stripped", "stripped_lo", "stripped_hi"]] = [-t.loss, -t.hi, -t.lo]
for i, r_ in sib.iterrows():
    if (r_.lang, SH.get(r_.model, r_.model)) in PT.index:
        t = PT.loc[(r_.lang, SH.get(r_.model, r_.model))]; assert abs(t.loss - r_["drop"]) < 1e-9
        sib.loc[i, ["drop", "lo", "hi"]] = [t.loss, t.lo, t.hi]
# Zero-shot LLMs: intervals recomputed from the stored predictions with the same bootstrap (20,000 resamples of texts).
llm = []
for f in sorted(glob.glob(f"{EK}/llm_preds/*.npz")):
    task, lang, model = os.path.basename(f)[:-4].split("__"); z = np.load(f); a = z["affected"].astype(bool); y = z["y"][a]
    c = {k: (z[k][a] == y).astype(float) for k in ("r0", "r100", "restore")}
    d, g = boot(c["r0"] - c["r100"]), boot(c["restore"] - c["r100"])
    llm.append(dict(task=task, model=model, lang=lang, n=int(a.sum()), clean=c["r0"].mean() * 100, drop=d[0], lo=d[1], hi=d[2], restore_gain=g[0], rg_lo=g[1], rg_hi=g[2]))
llm = pd.DataFrame(llm)
old_llm = pd.read_csv("results/supplementary/llm_table.csv").set_index(["task", "model", "lang"])
for _, r_ in llm.iterrows():                                      # point estimates must match the stored table
    o = old_llm.loc[(r_.task, r_.model, r_.lang)]; assert abs(o.clean - r_.clean) < 1e-6 and abs(o["drop"] - r_["drop"]) < 1e-6 and abs(o.restore_gain - r_.restore_gain) < 1e-6
D = dict(curves=pd.DataFrame(curves), rem=rem,
         sib=sib, llm=llm,
         stats=pd.read_csv(f"{MAIN}/stats_lang.csv"), sibstats=pd.read_csv(f"{EK}/sib_stats.csv"),
         tok=pd.read_csv(f"{MAIN}/stats_tokens.csv"), tokex=pd.read_csv(f"{MAIN}/token_examples.csv"))
import os; os.makedirs("analysis/output", exist_ok=True)
pickle.dump(D, open("analysis/output/figdata.pkl", "wb"))
print(D["sib"].round(1).to_string())
print(D["tok"].columns.tolist()); print(D["stats"].columns.tolist())
