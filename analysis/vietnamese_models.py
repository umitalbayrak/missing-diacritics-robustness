# Vietnamese-specific encoders (PhoBERT, ViSoBERT): losses, intervals and restoration gains (Table VII).
# Run from the repository root:  python analysis/vietnamese_models.py
import numpy as np, pandas as pd
rng = np.random.default_rng(20261128); B = 20000; SEEDS = [13, 42, 7]
V, M = "results/vietnamese_models/mono_preds", "results/main/preds"
def ci(d):
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1); return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100
def corr(zs, k): return np.stack([(z[k] == z["y"]).astype(float) for z in zs])
rows = []
for task in ("sent", "sib"):
    for m in ("phobert-base-v2", "visobert"):
        zs = [np.load(f"{V}/mono__{task}__{m}__{s}.npz") for s in SEEDS]; a = zs[0]["affected"].astype(bool)
        c0, c100, cr = (corr(zs, k)[:, a] for k in ("r0", "r100", "restore"))
        L, G = ci((c0 - c100).mean(0)), ci((cr - c100).mean(0))
        rows.append(dict(task=task, model=m, n=int(a.sum()), intact=c0.mean() * 100, loss=L[0], lo=L[1], hi=L[2], regained=G[0]))
print(pd.DataFrame(rows).round(1).to_string(index=False))
def lossvec(path_fmt):
    zs = [np.load(path_fmt.format(s)) for s in SEEDS]; return (corr(zs, "r0") - corr(zs, "r100")).mean(0)
pairs = [("phobert-base-v2", "mdeberta-v3-base"), ("visobert", "mdeberta-v3-base")]
for m, e in pairs:
    print(f"loss({m}) - loss({e}):", np.round(ci(lossvec(V + f"/mono__sent__{m}__{{}}.npz") - lossvec(M + f"/vi__{e}__clean__{{}}.npz")), 1))
print("loss(visobert) - loss(phobert):", np.round(ci(lossvec(V + "/mono__sent__visobert__{}.npz") - lossvec(V + "/mono__sent__phobert-base-v2__{}.npz")), 1))
