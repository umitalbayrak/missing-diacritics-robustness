# Mixed training with six instead of three epochs (notebook 06): Vietnamese and Hungarian, three models, three seeds.
# Compares the selected epoch of the six-epoch schedule with the three-epoch mixed training of the first run, with lexicon
# restoration of the first run (pooled lexicon) and with the training-only lexicon of the second run, by final accuracy on
# the affected test texts (paired bootstrap over texts, correctness averaged over seeds, 20,000 resamples).
# Run from the repository root:  python analysis/mixed_training_long.py > analysis/output/mixed_training_long.txt
import os
import numpy as np, pandas as pd
P6 = os.environ.get("RES_EK5", "results/mixed_training_long"); P = os.environ.get("RES_MAIN", "results/main"); P3 = os.environ.get("RES_EK3", "results/second_run")
OUT = os.environ.get("OUT_DIR", "analysis/output"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261202); B = 20000
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "hu"]; SEEDS = [13, 42, 7]; EPOCHS = range(1, 7)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def corr(zs, key): return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
def ci(d):
    n = len(d); bs = np.concatenate([d[rng.integers(0, n, (2000, n))].mean(1) for _ in range(B // 2000)])
    return d.mean() * 100, round(np.percentile(bs, 2.5) * 100, 10) + 0.0, round(np.percentile(bs, 97.5) * 100, 10) + 0.0

rows, erows = [], []
for l in LANGS:
    for m in MODELS:
        z6 = [np.load(f"{P6}/preds/ek5__{l}__{m.split('/')[-1]}__mixed6__{s}.npz") for s in SEEDS]
        zc = [np.load(f"{P}/preds/{l}__{m}__clean__{s}.npz") for s in SEEDS]; zm = [np.load(f"{P}/preds/{l}__{m}__mixed__{s}.npz") for s in SEEDS]
        zf = [np.load(f"{P}/preds/{l}__{m}__folded__{s}.npz") for s in SEEDS]; zn = [np.load(f"{P3}/preds/ek3__{l}__{m}__{s}.npz") for s in SEEDS]
        a = zc[0]["affected"].astype(bool)
        assert all((z["y"] == zc[0]["y"]).all() and (z["affected"].astype(bool) == a).all() for z in z6 + zn), "test sets do not match"
        A = lambda X: X[:, a].mean(0)
        C0, C100, CR, CR50 = A(corr(zc, "r0")), A(corr(zc, "r100")), A(corr(zc, "restore")), A(corr(zc, "r50"))
        M3, M3_0, M3_50 = A(corr(zm, "r100")), A(corr(zm, "r0")), A(corr(zm, "r50"))
        M6, M6_0, M6_50 = A(corr(z6, "r100")), A(corr(z6, "r0")), A(corr(z6, "r50")); F = A(corr(zf, "fold")); NT = A(corr(zn, "restore_train"))
        loss = (C0 - C100).mean() * 100
        d = dict(lang=l, model=SHORT[m], selected=" ".join(str(int(z["selected_epoch"])) for z in z6), n_aff=int(a.sum()), loss1=loss,
                 intact1=C0.mean() * 100, strip1=C100.mean() * 100, lex1=CR.mean() * 100, mix3=M3.mean() * 100, mix6=M6.mean() * 100, fold1=F.mean() * 100, train2=NT.mean() * 100,
                 share_mix3=100 * (M3 - C100).mean() / (C0 - C100).mean(), share_mix6=100 * (M6 - C100).mean() / (C0 - C100).mean(), share_lex1=100 * (CR - C100).mean() / (C0 - C100).mean())
        for nm, v in (("mix6_minus_mix3", M6 - M3), ("lex1_minus_mix6", CR - M6), ("train2_minus_mix6", NT - M6), ("mix6_minus_fold1", M6 - F),
                      ("mix6_intact_cost", M6_0 - C0), ("mix3_intact_cost", M3_0 - C0), ("mix6_50_minus_mix3_50", M6_50 - M3_50), ("lex1_minus_mix6_at50", CR - M6_50)):
            c = ci(v); d.update({nm: c[0], nm + "_lo": c[1], nm + "_hi": c[2]})
        rows.append(d)
        for e in EPOCHS:
            Ek = {k: A(corr(z6, f"e{e}_{k}")) for k in ("r0", "r50", "r100")}
            erows.append(dict(lang=l, model=SHORT[m], epoch=e, intact=Ek["r0"].mean() * 100, half=Ek["r50"].mean() * 100, stripped=Ek["r100"].mean() * 100,
                              share=100 * (Ek["r100"] - C100).mean() / (C0 - C100).mean(), lex1_minus=(CR - Ek["r100"]).mean() * 100))
X = pd.DataFrame(rows); X.to_csv(f"{OUT}/r3_mixed6.csv", index=False); XE = pd.DataFrame(erows); XE.to_csv(f"{OUT}/r3_mixed6_epochs.csv", index=False)
print("== Mixed training with six epochs (selected epoch) against the first run, affected test texts ==")
print(X[["lang", "model", "selected", "loss1", "strip1", "mix3", "mix6", "lex1", "train2", "share_mix3", "share_mix6", "share_lex1"]].round(2).to_string(index=False))
for nm in ("mix6_minus_mix3", "lex1_minus_mix6", "train2_minus_mix6", "mix6_minus_fold1", "mix6_intact_cost", "mix3_intact_cost", "mix6_50_minus_mix3_50", "lex1_minus_mix6_at50"):
    print(f"  {nm}: " + " | ".join(f"{r.lang} {r.model} {r[nm]:.2f} [{r[nm + '_lo']:.2f}, {r[nm + '_hi']:.2f}]" for _, r in X.iterrows()))
print("\n== Accuracy on stripped text after each epoch (%, mean of seeds) and share of the first-run loss regained ==")
print(XE.pivot_table(index=["lang", "model"], columns="epoch", values="stripped").round(2).to_string())
print(XE.pivot_table(index=["lang", "model"], columns="epoch", values="share").round(1).to_string())
r = pd.read_csv(f"{P6}/ek5_results.csv"); print("\nGPU:", r.gpu.iloc[0], "| runs:", r.run_id.nunique(), "| selected epochs:", r[r.selected].drop_duplicates("run_id").epoch.value_counts().sort_index().to_dict())
