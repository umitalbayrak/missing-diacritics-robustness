"""Şekiller için bütün sayıları tek yerde hesaplar -> figdata.pkl"""
import collections, glob, os, pickle
import numpy as np, pandas as pd
MAIN, EK = "results/main", "results/supplementary"
rng = np.random.default_rng(7)
def boot(d, B=5000):
    n = len(d); m = d[rng.integers(0, n, (B, n))].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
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
D = dict(curves=pd.DataFrame(curves), rem=pd.DataFrame(rem),
         sib=pd.DataFrame(sibrows), llm=pd.read_csv("results/supplementary/llm_table.csv"),
         stats=pd.read_csv(f"{MAIN}/stats_lang.csv"), sibstats=pd.read_csv(f"{EK}/sib_stats.csv"),
         tok=pd.read_csv(f"{MAIN}/stats_tokens.csv"), tokex=pd.read_csv(f"{MAIN}/token_examples.csv"))
import os; os.makedirs("analysis/output", exist_ok=True)
pickle.dump(D, open("analysis/output/figdata.pkl", "wb"))
print(D["sib"].round(1).to_string())
print(D["tok"].columns.tolist()); print(D["stats"].columns.tolist())
