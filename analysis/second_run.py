# Analysis of the second training run (lexicon source, pass-through restoration, Vietnamese mark layers, cross-domain lexicon, text statistics).
# Run from the repository root:  python analysis/second_run.py > analysis/output/second_run.txt
import numpy as np, pandas as pd, os
from scipy import stats as ss
P3 = os.environ.get("RES_EK3", "results/second_run"); P = os.environ.get("RES_MAIN", "results/main"); OUT = os.environ.get("OUT_DIR", "analysis/output")
rng = np.random.default_rng(20261129); B = 20000
MODELS = ["xlm-roberta-base", "bert-base-multilingual-cased", "mdeberta-v3-base"]; SHORT = dict(zip(MODELS, ["XLM-R", "mBERT", "mDeBERTa"]))
LANGS = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; SEEDS = [13, 42, 7]
pd.set_option("display.width", 280); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 60)
def new(l, m): return [np.load(f"{P3}/preds/ek3__{l}__{m}__{s}.npz") for s in SEEDS]
def old(l, m, reg): return [np.load(f"{P}/preds/{l}__{m}__{reg}__{s}.npz") for s in SEEDS]
def corr(zs, key): return np.stack([(z[key] == z["y"]).astype(float) for z in zs])
def ci(d):
    n = len(d); bs = np.concatenate([d[rng.integers(0, n, (2000, n))].mean(1) for _ in range(B // 2000)])
    return d.mean() * 100, round(np.percentile(bs, 2.5) * 100, 10) + 0.0, round(np.percentile(bs, 97.5) * 100, 10) + 0.0   # removes floating-point residue at endpoints that are exactly zero
def f(t): return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
FT = {l: pd.read_csv(f"{P3}/features/features_{l}.csv") for l in LANGS + ["pl_tw"]}
rows = []
for l in LANGS:
    for m in MODELS:
        zn = new(l, m); a = zn[0]["affected"]; zo, zm, zf = old(l, m, "clean"), old(l, m, "mixed"), old(l, m, "folded")
        assert (zn[0]["y"] == zo[0]["y"]).all() and (a == zo[0]["affected"]).all()
        N = {k: corr(zn, k) for k in ("r0", "r50", "r100", "restore", "restore_train", "restore_train1", "pass_r0", "pass_r50", "pass_train_r0", "pass_train_r50")}
        O0, O100, OR, M100, F = corr(zo, "r0"), corr(zo, "r100"), corr(zo, "restore"), corr(zm, "r100"), corr(zf, "fold")
        A = lambda X: X[:, a].mean(0)
        d = dict(lang=l, model=SHORT[m], n_aff=int(a.sum()), intact_new=N["r0"][:, a].mean() * 100, intact_old=O0[:, a].mean() * 100)
        for nm, v in (("loss_new", A(N["r0"] - N["r100"])), ("loss_old", A(O0 - O100)), ("loss_diff", A((N["r0"] - N["r100"]) - (O0 - O100))),
                      ("g_full", A(N["restore"] - N["r100"])), ("g_train", A(N["restore_train"] - N["r100"])), ("g_train1", A(N["restore_train1"] - N["r100"])),
                      ("d_train_full", A(N["restore_train"] - N["restore"])), ("d_train1_full", A(N["restore_train1"] - N["restore"])),
                      ("g_full_old", A(OR - O100)), ("g_mix_old", A(M100 - O100)), ("g_fold_old", A(F - O100)),
                      ("dg_train_mix", A((N["restore_train"] - N["r100"]) - (M100 - O100))), ("dg_train_fold", A((N["restore_train"] - N["r100"]) - (F - O100))),
                      ("dg_train1_mix", A((N["restore_train1"] - N["r100"]) - (M100 - O100))), ("dg_train1_fold", A((N["restore_train1"] - N["r100"]) - (F - O100))),
                      ("acc_train_mix", A(N["restore_train"] - M100)), ("acc_train_fold", A(N["restore_train"] - F)),
                      ("int_restore", A(N["restore"] - N["r0"])), ("int_pass", A(N["pass_r0"] - N["r0"])), ("int_pass_train", A(N["pass_train_r0"] - N["r0"])), ("int_restore_train", A(N["restore_train"] - N["r0"])),
                      ("h_loss", A(N["r0"] - N["r50"])), ("h_restore", A(N["restore"] - N["r50"])), ("h_pass", A(N["pass_r50"] - N["r50"])), ("h_pass_train", A(N["pass_train_r50"] - N["r50"])), ("h_pass_vs_restore", A(N["pass_r50"] - N["restore"])),
                      ("all_int_restore", (N["restore"] - N["r0"]).mean(0)), ("all_int_pass", (N["pass_r0"] - N["r0"]).mean(0))):
            c = ci(v); d[nm], d[nm + "_lo"], d[nm + "_hi"] = c
        rows.append(d)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/ek3_hucreler.csv", index=False)
sg = lambda c: (T[c + "_lo"] > 0)
T["sig_old"], T["sig_new"] = sg("loss_old"), sg("loss_new"); S = T[T.sig_old]; E = S[S.lang != "vi"]
print("== 1. Bağımsız yineleme (T4, aynı veri/ayar/tohum): aksanlı metinlerde kayıp ==")
print(T[["lang", "model", "intact_old", "intact_new", "loss_old", "loss_new", "loss_new_lo", "loss_new_hi", "loss_diff", "loss_diff_lo", "loss_diff_hi", "sig_old", "sig_new"]].round(2).to_string(index=False))
print("ölçülebilir kayıp: eski", int(T.sig_old.sum()), "| yeni", int(T.sig_new.sum()), "| ikisinde de", int((T.sig_old & T.sig_new).sum()), "| durumu değişen:", T[T.sig_old != T.sig_new][["lang", "model", "loss_old", "loss_new", "loss_new_lo", "loss_new_hi"]].round(2).values.tolist())
print("iki koşu arasında fark ölçülebilir olan hücre:", T[(T.loss_diff_lo > 0) | (T.loss_diff_hi < 0)][["lang", "model", "loss_diff"]].round(2).values.tolist())
print("kayıp bağıntısı (30 hücre): Pearson %.3f Spearman %.3f | Avrupa 27 hücre: Pearson %.3f Spearman %.3f | en büyük mutlak fark Avrupa %.2f" % (
    ss.pearsonr(T.loss_old, T.loss_new)[0], ss.spearmanr(T.loss_old, T.loss_new)[0], ss.pearsonr(T[T.lang != "vi"].loss_old, T[T.lang != "vi"].loss_new)[0], ss.spearmanr(T[T.lang != "vi"].loss_old, T[T.lang != "vi"].loss_new)[0], (T[T.lang != "vi"].loss_old - T[T.lang != "vi"].loss_new).abs().max()))
print("\n== 2. Sözlük kaynağı: bütün havuz / yalnız eğitim (sayı>=2) / yalnız eğitim (sayı>=1) — ana deneyde ölçülebilir kaybı olan 22 hücre ==")
for nm in ("full", "train", "train1"): S = S.assign(**{f"s_{nm}": 100 * S[f"g_{nm}"] / S.loss_new})
print(S[["lang", "model", "loss_new", "g_full", "g_train", "g_train_lo", "g_train_hi", "g_train1", "s_full", "s_train", "s_train1", "d_train_full", "d_train_full_lo", "d_train_full_hi", "g_mix_old", "g_fold_old"]].round(2).to_string(index=False))
E = S[S.lang != "vi"]
for nm, lab in (("full", "bütün havuz"), ("train", "yalnız eğitim, sayı>=2"), ("train1", "yalnız eğitim, sayı>=1")):
    print(f"  {lab}: kazanç ortanca {S[f'g_{nm}'].median():.2f} (Avrupa {E[f'g_{nm}'].median():.2f}; {E[f'g_{nm}'].min():.2f}..{E[f'g_{nm}'].max():.2f}) | pay ortanca %{S[f's_{nm}'].median():.1f} (Avrupa %{E[f's_{nm}'].median():.1f}; {S[f's_{nm}'].min():.1f}..{S[f's_{nm}'].max():.1f}) | kazancı ölçülebilir: {int((S[f'g_{nm}_lo'] > 0).sum())}/22")
print("  eski koşuda: bütün havuz ortanca %.2f | karma eğitim %.2f | tutarlı silme %.2f (Avrupa %.2f / %.2f / %.2f)" % (S.g_full_old.median(), S.g_mix_old.median(), S.g_fold_old.median(), E.g_full_old.median(), E.g_mix_old.median(), E.g_fold_old.median()))
print("  yalnız eğitim sözlüğü bütün havuzdan ölçülebilir düşük:", int((S.d_train_full_hi < 0).sum()), "/22; sayı>=1 ile:", int((S.d_train1_full_hi < 0).sum()), "/22 | ortanca fark %.2f ve %.2f puan" % (S.d_train_full.median(), S.d_train1_full.median()))
for nm, lab in (("train", "sayı>=2"), ("train1", "sayı>=1")):
    for o, ol in (("mix", "karma eğitim"), ("fold", "tutarlı silme")):
        c = f"dg_{nm}_{o}"
        print(f"  kazanç farkı, yalnız eğitim sözlüğü ({lab}) − {ol}: nokta kestirimi pozitif {int((S[c] > 0).sum())}/22, ölçülebilir yüksek {int((S[c + '_lo'] > 0).sum())}, ölçülebilir düşük {int((S[c + '_hi'] < 0).sum())}; ortanca {S[c].median():.2f} (Avrupa {E[c].median():.2f})")
print("  doğruluk farkı (aksansız metin), yalnız eğitim sözlüğü − karma: pozitif %d/22, ölç. yüksek %d, ölç. düşük %d | − tutarlı silme: pozitif %d/22, ölç. yüksek %d, ölç. düşük %d" % (
    (S.acc_train_mix > 0).sum(), (S.acc_train_mix_lo > 0).sum(), (S.acc_train_mix_hi < 0).sum(), (S.acc_train_fold > 0).sum(), (S.acc_train_fold_lo > 0).sum(), (S.acc_train_fold_hi < 0).sum()))
print(S[["lang", "model", "dg_train_mix", "dg_train_mix_lo", "dg_train_mix_hi", "dg_train_fold", "dg_train_fold_lo", "dg_train_fold_hi", "dg_train1_mix", "dg_train1_fold"]].round(2).to_string(index=False))
st = pd.read_csv(f"{P3}/ek3_stats_lang.csv").set_index("lang")
print(st.loc[LANGS + ["pl_tw"], ["n_pool", "lexicon_full", "lexicon_train", "lexicon_train1", "word_acc_affected_full", "word_acc_affected_train", "word_acc_affected_train1", "coverage_affected_full", "coverage_affected_train", "damage_unaffected_full", "damage_unaffected_train"]].round(1).to_string())
print("\n== 3. Özgün (aksanlı) metinde onarım: olağan (önce hepsini sil) ve sözcük düzeyinde dokunmama; aksanlı metinler ==")
print(T[["lang", "model", "int_restore", "int_restore_lo", "int_restore_hi", "int_pass", "int_pass_lo", "int_pass_hi", "int_pass_train", "int_pass_train_lo", "int_pass_train_hi", "all_int_restore", "all_int_pass", "all_int_pass_lo", "all_int_pass_hi"]].round(2).to_string(index=False))
print("  olağan onarım özgün metinde ölçülebilir düşürüyor:", T[T.int_restore_hi < 0][["lang", "model", "int_restore"]].round(2).values.tolist())
print("  dokunmama çeşidi ölçülebilir düşürüyor:", T[T.int_pass_hi < 0][["lang", "model", "int_pass", "int_pass_lo", "int_pass_hi"]].round(2).values.tolist(), "| ölçülebilir artırıyor:", T[T.int_pass_lo > 0][["lang", "model", "int_pass"]].round(2).values.tolist())
print("  bütün metinlerde dokunmama: düşüren", T[T.all_int_pass_hi < 0][["lang", "model", "all_int_pass"]].round(2).values.tolist(), "| artıran", T[T.all_int_pass_lo > 0][["lang", "model", "all_int_pass"]].round(2).values.tolist())
print("  Vietnamca: olağan", T[T.lang == "vi"].int_restore.round(2).tolist(), "dokunmama", T[T.lang == "vi"].int_pass.round(2).tolist(), "| Avrupa ortalama: olağan %.2f, dokunmama %.2f; en kötü dokunmama %.2f" % (T[T.lang != "vi"].int_restore.mean(), T[T.lang != "vi"].int_pass.mean(), T[T.lang != "vi"].int_pass.min()))
print("\n== 4. Yarı yarıya aksansız metin (aksanlı sözcüklerin %50'si silinmiş): kayıp ve iki onarımın kazancı ==")
H = T[T.sig_old]
print(H[["lang", "model", "h_loss", "h_loss_lo", "h_loss_hi", "h_restore", "h_restore_lo", "h_restore_hi", "h_pass", "h_pass_lo", "h_pass_hi", "h_pass_train", "h_pass_vs_restore", "h_pass_vs_restore_lo", "h_pass_vs_restore_hi"]].round(2).to_string(index=False))
print("  %50'de kayıp ölçülebilir:", int((H.h_loss_lo > 0).sum()), "/22 | olağan onarım kazancı ölçülebilir:", int((H.h_restore_lo > 0).sum()), "| dokunmama kazancı ölçülebilir:", int((H.h_pass_lo > 0).sum()), "| dokunmama olağandan ölçülebilir farklı:", H[(H.h_pass_vs_restore_lo > 0) | (H.h_pass_vs_restore_hi < 0)][["lang", "model", "h_pass_vs_restore"]].round(2).values.tolist())
print("\n== 5. Vietnamca: yalnız ton işaretleri / yalnız ünlü nitelik işaretleri + đ ==")
v = []
for m in MODELS:
    zn = new("vi", m); a = zn[0]["affected"]; C = {k: corr(zn, k)[:, a].mean(0) for k in ("r0", "r100", "tone_only", "quality_only")}
    pos = lambda k: 100 * np.mean([z[k][a].mean() for z in zn])
    print(f"  {SHORT[m]:8s} tümü {f(ci(C['r0'] - C['r100']))} | yalnız ton {f(ci(C['r0'] - C['tone_only']))} | yalnız nitelik {f(ci(C['r0'] - C['quality_only']))} | ton − nitelik {f(ci(C['quality_only'] - C['tone_only']))} | toplam − (ton + nitelik) {f(ci((C['r0'] - C['r100']) - (C['r0'] - C['tone_only']) - (C['r0'] - C['quality_only'])))} | olumlu tahmin payı: özgün {pos('r0'):.1f}, ton {pos('tone_only'):.1f}, nitelik {pos('quality_only'):.1f}, tümü {pos('r100'):.1f}")
print("  sözcüklerin ton işareti taşıyan payı %.1f, nitelik işareti/đ taşıyan payı %.1f" % (st.loc["vi", "pct_words_tone"], st.loc["vi", "pct_words_quality"]))
print("  ton yerleşimi: azınlık yerleşimindeki belirteç payı %.3f | tek-biçim onarım hatası %.2f → birleştirilince %.2f" % (st.loc["vi", "pct_tokens_minority_tone_placement"], st.loc["vi", "unigram_restore_error__full"], st.loc["vi", "unigram_restore_error__tone_unified"]))
sgm = pd.read_csv(f"{P3}/ek3_segmentation_vi.csv"); print("  bölütleyici: aksansız metinde aynı bölütleme %.1f%% | birleştirilen hece çifti özgün %d → aksansız %d" % (100 * sgm.same_segmentation.mean(), sgm.n_joined_intact.sum(), sgm.n_joined_stripped.sum()))
print("\n== 6. Lehçe: kendi alanının sözlüğü ve öbür alanın sözlüğü (aksansız metinde kazanç) ==")
for l, ms in (("pl", MODELS), ("pl_tw", ["xlm-roberta-base"])):
    for m in ms:
        zn = new(l, m); a = zn[0]["affected"]; C = {k: corr(zn, k)[:, a].mean(0) for k in ("r0", "r100", "restore", "restore_train", "restore_xdom")}
        print(f"  {l:5s} {SHORT[m]:8s} kayıp {f(ci(C['r0'] - C['r100']))} | kendi alanı {f(ci(C['restore'] - C['r100']))} | öbür alan {f(ci(C['restore_xdom'] - C['r100']))} | öbür − kendi {f(ci(C['restore_xdom'] - C['restore']))} | yalnız eğitim {f(ci(C['restore_train'] - C['r100']))}")
print("  sözcük doğruluğu: yorum→ kendi %.1f, tweet sözlüğüyle %.1f | tweet→ kendi %.1f, yorum sözlüğüyle %.1f" % (st.loc["pl", "word_acc_affected_full"], st.loc["pl", "word_acc_affected_xdom"], st.loc["pl_tw", "word_acc_affected_full"], st.loc["pl_tw", "word_acc_affected_xdom"]))
print("\n== 7. Yakın kopya denetimi: benzerliği >= 0,8 olan test metinleri dışarıda ==")
nd = []
for l in LANGS:
    ft = FT[l]
    for m in MODELS:
        zo, zn = old(l, m, "clean"), new(l, m); a = zo[0]["affected"]; k1 = a & (ft.maxsim_train.values < 0.8); k2 = a & (ft.maxsim_pool.values < 0.8) & (ft.maxsim_train.values < 0.8)
        D = corr(zo, "r0") - corr(zo, "r100"); G = corr(zo, "restore") - corr(zo, "r100"); Gt = corr(zn, "restore_train") - corr(zn, "r100")
        e1, e2 = ci(D[:, k1].mean(0)), ci(G[:, k2].mean(0))
        nd.append(dict(lang=l, model=SHORT[m], n_aff=int(a.sum()), drop_train=int(a.sum() - k1.sum()), drop_pool=int(a.sum() - k2.sum()), loss=D[:, a].mean() * 100, loss_excl=e1[0], lo=e1[1], hi=e1[2], gain=G[:, a].mean() * 100, gain_excl=e2[0], g_lo=e2[1], g_hi=e2[2], gain_train=Gt[:, a].mean() * 100, gain_train_excl=Gt[:, k2].mean() * 100))
ND = pd.DataFrame(nd); ND.to_csv(f"{OUT}/ek3_yakin_kopya.csv", index=False); print(ND.round(2).to_string(index=False))
ND["sig"] = ND.lo > 0; print("  yakın kopyalar dışarıda ölçülebilir kayıp:", int(ND.sig.sum()), "/30 | durumu değişen:", [(a_, b_) for a_, b_, s1, s2 in zip(ND.lang, ND.model, ND.sig, T.sig_old) if s1 != s2], "| en büyük mutlak fark: kayıp %.2f, kazanç %.2f" % ((ND.loss - ND.loss_excl).abs().max(), (ND.gain - ND.gain_excl).abs().max()))
print(st.loc[LANGS, ["pct_test_sim_train_ge_0.8", "pct_test_sim_train_ge_0.9", "pct_test_sim_pool_ge_0.8", "pct_test_sim_pool_ge_0.9"]].round(2).T.to_string())
print("\n== 8. 128 belirteç penceresi: penceresinde aksanlı sözcük kalmayan 'aksanlı' metinler ==")
tk = pd.read_csv(f"{P3}/ek3_stats_tokens.csv"); tk["tok"] = tk.tokenizer.str.split("/").str[-1]
print("  en büyük pay: %%%.2f (%s)" % (tk.pct_affected_without_mark_in_window.max(), tk.loc[tk.pct_affected_without_mark_in_window.idxmax(), "lang"]))
for l in ("fr", "tr", "pl", "cs"):
    for m in MODELS:
        ft = FT[l]; zo = old(l, m, "clean"); a = zo[0]["affected"]; w = ft[f"n_aff_in_window__{m}"].values > 0; D = corr(zo, "r0") - corr(zo, "r100")
        fracw = (ft[f"n_aff_in_window__{m}"].values[a] / ft.n_affected.values[a]).mean()
        print(f"  {l} {SHORT[m]:8s} aksanlı {int(a.sum())} → pencerede aksanlı {int((a & w).sum())} | kayıp {D[:, a].mean() * 100:.2f} → {D[:, a & w].mean() * 100:.2f} | aksanlı sözcüklerin pencerede kalan payı %{100 * fracw:.1f}")
print("\n== 9. mDeBERTa'nın tek başına sözcük sınırı belirteci: sözcük başına belirteç (özgün → aksansız), sayılarak ve sayılmadan ==")
x = tk[tk.lang.isin(["vi", "cs", "tr", "hu"])][["lang", "tok", "tokens_per_word_clean", "tokens_per_word_stripped", "tokens_per_word_clean_excl_bare", "tokens_per_word_stripped_excl_bare"]]; print(x.round(2).to_string(index=False))
print("\n== 10. Unicode ve gerçekleşen silme oranları ==")
print(st.loc[LANGS + ["pl_tw"], ["pct_not_nfc_train", "pct_not_nfc_test", "pct_not_nfc_pool", "pct_residual_marks_test", "pct_words_affected_test", "marks_per_affected_word", "pct_chars_changed_full", "realized_rate_r25", "realized_rate_r50", "realized_rate_r75", "pct_texts_changed_pass_r0", "pct_texts_changed_restore_r0"]].round(2).T.to_string())
