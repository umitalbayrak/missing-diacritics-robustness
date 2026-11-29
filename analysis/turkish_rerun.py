# Turkish rerun with the corrected restoration of the dotted capital İ (notebook 05) and the text audits of that notebook.
# Run from the repository root:  python analysis/turkish_rerun.py > analysis/output/turkish_rerun.txt
import glob, os
import numpy as np, pandas as pd
P5 = os.environ.get("RES_EK4", "results/turkish_rerun"); P = os.environ.get("RES_MAIN", "results/main"); P3 = os.environ.get("RES_EK3", "results/second_run")
OUT = os.environ.get("OUT_DIR", "analysis/output"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261201); B = 20000
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"])); SEEDS = [13, 42, 7]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def corr(zs, key): return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
def ci(d):
    n = len(d); bs = np.concatenate([d[rng.integers(0, n, (2000, n))].mean(1) for _ in range(B // 2000)])
    return d.mean() * 100, round(np.percentile(bs, 2.5) * 100, 10) + 0.0, round(np.percentile(bs, 97.5) * 100, 10) + 0.0
def fmt(t): return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"

print("== 1. Turkish sentiment: original and corrected restoration on the same models (affected test texts) ==")
rows = []
for m in MODELS:
    zs = [np.load(f"{P5}/preds/ek4__sent__tr__{m}__{s}.npz") for s in SEEDS]; a = zs[0]["affected"]
    zo = [np.load(f"{P}/preds/tr__{m}__clean__{s}.npz") for s in SEEDS]
    same_as_run1 = all((x[k] == y[k]).all() for x, y in zip(zs, zo) for k in ("r0", "r100", "restore"))
    zn = [np.load(f"{P3}/preds/ek3__tr__{m}__{s}.npz") for s in SEEDS]
    same_as_run2 = all((x[k] == y[k]).all() for x, y in zip(zs, zn) for k in ("r0", "r100", "restore"))
    A = lambda k: corr(zs, k)[:, a].mean(0)
    d = dict(model=SHORT[m], same_as_run1=same_as_run1, same_as_run2=same_as_run2, intact=A("r0").mean() * 100)
    for nm, v in (("loss", A("r0") - A("r100")), ("gain_old", A("restore") - A("r100")), ("gain_fix", A("restore_fix") - A("r100")), ("fix_minus_old", A("restore_fix") - A("restore")),
                  ("train_fix_minus_old", A("restore_train_fix") - A("restore_train")), ("train1_fix_minus_old", A("restore_train1_fix") - A("restore_train1")),
                  ("pass_r0_fix_minus_old", A("pass_r0_fix") - A("pass_r0")), ("pass_r50_fix_minus_old", A("pass_r50_fix") - A("pass_r50")),
                  ("int_old", A("restore") - A("r0")), ("int_fix", A("restore_fix") - A("r0"))):
        c = ci(v); d.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2]})
    d["n_texts_pred_changed"] = int(sum((z["restore_fix"] != z["restore"]).sum() for z in zs))
    rows.append(d)
TS = pd.DataFrame(rows); TS.to_csv(f"{OUT}/tr_rerun_sentiment.csv", index=False)
print(TS.round(3).to_string(index=False))
for _, r in TS.iterrows():
    print(f"  {r.model}: loss {r.loss:.2f}; gain original {fmt((r.gain_old, r.gain_old_lo, r.gain_old_hi))}, corrected {fmt((r.gain_fix, r.gain_fix_lo, r.gain_fix_hi))}; corrected minus original {fmt((r.fix_minus_old, r.fix_minus_old_lo, r.fix_minus_old_hi))}; share regained {100 * r.gain_old / r.loss:.0f}% -> {100 * r.gain_fix / r.loss:.0f}% | predictions identical to run 1: {r.same_as_run1}, to run 2: {r.same_as_run2}")

print("\n== 2. Turkish topic data (SIB-200): original and corrected cross-task lexicon ==")
rows = []
for m in MODELS:
    fs = sorted(glob.glob(f"{P5}/preds/ek4__sib__tr__{m}__*.npz"))
    if not fs: continue
    zs = [np.load(f) for f in fs]; a = zs[0]["affected"].astype(bool)
    A = lambda k: corr(zs, k)[:, a].mean(0)
    d = dict(model=SHORT[m], n_seeds=len(zs))
    for nm, v in (("loss", A("r0") - A("r100")), ("gain_old", A("restore") - A("r100")), ("gain_fix", A("restore_fix") - A("r100")), ("fix_minus_old", A("restore_fix") - A("restore"))):
        c = ci(v); d.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2]})
    rows.append(d)
TT = pd.DataFrame(rows); TT.to_csv(f"{OUT}/tr_rerun_topic.csv", index=False); print(TT.round(2).to_string(index=False))

print("\n== 3. Text audits ==")
for f in ("ek4_turkish_casing.csv", "ek4_cross_corpus_overlap.csv", "ek4_within_test_duplicates.csv", "ek4_llm_truncation.csv"):
    p = f"{P5}/{f}"
    if os.path.exists(p): print(f"-- {f}\n", pd.read_csv(p).round(3).to_string(index=False))
r = pd.read_csv(f"{P5}/ek4_results.csv"); print("\nGPU and versions:", r.gpu.iloc[0] if "gpu" in r else "", "| runs:", r.run_id.nunique())
if os.path.exists(f"{P5}/ek4_sib_results.csv"): print("topic runs:", pd.read_csv(f"{P5}/ek4_sib_results.csv").run_id.nunique())
