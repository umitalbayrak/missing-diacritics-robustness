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
