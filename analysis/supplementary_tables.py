# Builds Tables 6 and 10 of the article and the supplementary tables (supplement.tex) from the outputs of reviewer_checks.py and second_run.py.
# Run from the repository root after those two scripts:  python analysis/supplementary_tables.py
import numpy as np, pandas as pd, os
from decimal import Decimal, ROUND_HALF_UP
Y = os.environ.get("OUT_DIR", "analysis/output"); PAPER = os.environ.get("PAPER_DIR", "analysis/output"); P3 = os.environ.get("RES_EK3", "results/second_run"); P = os.environ.get("RES_MAIN", "results/main"); P5 = os.environ.get("RES_EK4", "results/turkish_rerun")
ORDER = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; EU_ORDER = ORDER[1:]; MS = ["XLM-R", "mBERT", "mDeBERTa"]
NAME = {"vi": "Vietnamese", "cs": "Czech", "hu": "Hungarian", "sk": "Slovak", "tr": "Turkish", "pl": "Polish", "sv": "Swedish", "fr": "French", "es": "Spanish", "de": "German", "pl_tw": "Polish (tweets)", "yo": "Yoruba"}
def rd(x, k=1): return str(Decimal(repr(round(float(x), 6))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP))
def f(x, k=1):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "--"
    t = rd(x, k); t = t if float(t) != 0 else rd(0, k)
    return t.replace("-", "$-$")
def ci(v, lo, hi, k=1, mark=False): return f"{f(v, k)}\\,{{\\scriptsize[{f(lo, k)}, {f(hi, k)}]}}" + ("$^{\\dagger}$" if mark and (lo > 1e-9 or hi < -1e-9) else "")
ZNOTE = " $^{\\dagger}$: the interval excludes zero (decided on unrounded values; an endpoint printed as 0.00 is rounded, and an interval that ends exactly at zero is not marked)."
T = pd.read_csv(f"{Y}/ek3_hucreler.csv"); C = pd.read_csv(f"{Y}/ek_careler.csv"); FU = pd.read_csv(f"{Y}/ek_tam_test.csv"); RG = pd.read_csv(f"{Y}/ek_baglanim.csv")
KR = pd.read_csv(f"{Y}/ek_kirpma.csv"); ND = pd.read_csv(f"{Y}/ek3_yakin_kopya.csv"); st = pd.read_csv(f"{P3}/ek3_stats_lang.csv").set_index("lang")
cell = lambda D, l, m: D[(D.lang == l) & (D.model == m)].iloc[0]
LT = pd.read_csv(f"{Y}/r2_loss_tests.csv"); SL = pd.read_csv(f"{Y}/r3_seed_losses.csv")
def pex(p): return rd(p, 4) if 0.045 <= p < 0.055 else rd(p, 3)          # exact permutation p near 0.05 gets a fourth decimal
def pfmt(p): return "$<$0.0001" if p <= 1 / 20000 + 1e-12 else (rd(p, 4) if p < 0.1 else rd(p, 3))

# ---------------- Makale tablosu: sözlük kaynağı ----------------
r = ["\\begin{table*}[t]",
     "\\caption{\\textbf{Source of the restoration lexicon (second training run). \\emph{Pool}: lexicon built from the training set and the lexicon pool, as in Table~\\ref{tab:remedies}; \\emph{Train}: lexicon built from the 6,000 training texts alone, with the same rule. Entries and word-level restoration accuracy on the test set are given for both. For each model: accuracy lost under complete removal and accuracy regained by restoring the input (percentage points, affected test texts). $^{\\dagger}$: the two lexicons differ measurably (95\\% interval). The losses are those of the second run; they equal those of Table~\\ref{tab:main} where the predictions of the two runs are identical and can differ by up to 3.3 points elsewhere (Supplementary Tables~S7 and~S15).}}",
     "\\label{tab:lexsrc}", "\\centering\\small\\setlength{\\tabcolsep}{3.6pt}", "\\begin{tabular}{l rr rr rrl rrl rrl}", "\\toprule",
     " & \\multicolumn{2}{c}{Entries} & \\multicolumn{2}{c}{Word acc. (\\%)} & \\multicolumn{3}{c}{XLM-R} & \\multicolumn{3}{c}{mBERT} & \\multicolumn{3}{c}{mDeBERTa} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\\cmidrule(lr){12-14}",
     "Language & Pool & Train & Pool & Train" + " & Loss & Pool & \\multicolumn{1}{c}{Train}" * 3 + " \\\\", "\\midrule"]
for l in ORDER:
    s = st.loc[l]; cells = [f"{int(s.lexicon_full):,}", f"{int(s.lexicon_train):,}", rd(s.word_acc_affected_full), rd(s.word_acc_affected_train)]
    for m in MS:
        x = cell(T, l, m); dag = "$^{\\dagger}$" if (x.d_train_full_hi < -1e-9 or x.d_train_full_lo > 1e-9) else ""
        cells += [f(x.loss_new), f(x.g_full), f(x.g_train) + dag]
    r.append(f"{NAME[l]} & " + " & ".join(cells) + " \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; open(f"{PAPER}/tab_lexsrc.tex", "w").write("\n".join(r) + "\n")

# ---------------- Makale tablosu: zararlı geçiş bağlanımı ----------------
LAB = {"frac_aff": "Words with diacritics", "frac_coll": "Words with a collision form", "frac_unseen_strip": "Words with unseen stripped form", "frac_unseen_orig": "Words with unseen intact form",
       "infl": "Token inflation (ratio)", "log_words": "Length (log words)"}
def orc(x): return "--" if np.isnan(x.OR) else rd(x.OR, 2) + ("$^{***}$" if x.p < .001 else "$^{**}$" if x.p < .01 else "$^{*}$" if x.p < .05 else "")
r = ["\\begin{table*}[t]",
     "\\caption{\\textbf{Logistic regression of a harmful change of prediction (correct on intact text, incorrect on stripped text) on properties of the test text. The unit is a text in one seed, restricted to texts classified correctly when intact; standard errors are clustered by text. Odds ratios per standard deviation of each predictor; the pooled European model includes language fixed effects. $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$. Intervals and collinearity diagnostics are given in Supplementary Table~S9.}}",
     "\\label{tab:regression}", "\\centering\\footnotesize\\setlength{\\tabcolsep}{7pt}", "\\begin{tabular}{l ccc ccc}", "\\toprule",
     " & \\multicolumn{3}{c}{European languages} & \\multicolumn{3}{c}{Vietnamese} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Predictor (share of the words of a text, unless noted) & XLM-R & mBERT & mDeBERTa & XLM-R & mBERT & mDeBERTa \\\\", "\\midrule"]
g = lambda sub, m, p: RG[(RG.subset == sub) & (RG.model == m) & (RG.pred == p)].iloc[0]
for p_ in LAB:
    r.append(LAB[p_] + " & " + " & ".join(orc(g(sub, m, p_)) for sub in ("Avrupa", "Vietnamca") for m in MS) + " \\\\")
r.append("\\midrule")
r.append("Observations (text $\\times$ seed) & " + " & ".join(f"{int(g(sub, m, 'frac_aff').n_obs):,}" for sub in ("Avrupa", "Vietnamca") for m in MS) + " \\\\")
r.append("Harmful changes (\\%) & " + " & ".join(rd(g(sub, m, 'frac_aff').harm_rate) for sub in ("Avrupa", "Vietnamca") for m in MS) + " \\\\")
r.append("McFadden pseudo-$R^2$ & " + " & ".join(rd(g(sub, m, 'frac_aff').pseudo_r2, 3) for sub in ("Avrupa", "Vietnamca") for m in MS) + " \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; open(f"{PAPER}/tab_regression.tex", "w").write("\n".join(r) + "\n")

# ---------------- Ek tablolar ----------------
S = []
def table(title, head, rows, spec, note="", size="\\footnotesize"):
    n = len(S) + 1
    S.append("\n".join(["\\begin{table}[p]", f"\\caption{{{title}}}", f"\\label{{tab:s{n}}}", f"\\centering{size}\\setlength{{\\tabcolsep}}{{4pt}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule"] + head + ["\\midrule"] + rows +
                       ["\\bottomrule", "\\end{tabular}"] + ([f"\\par\\medskip\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"] if note else []) + ["\\end{table}"]))
def lm(l, m, first): return (NAME[l] if first else "") + " & " + m
def grid(fn):
    out = []
    for l in ORDER:
        for i, m in enumerate(MS): out.append(lm(l, m, i == 0) + " & " + fn(l, m) + " \\\\")
        if l != ORDER[-1]: out.append("\\addlinespace[2pt]")
    return out
# S1
table("Accuracy on the affected test texts (\\%, mean of three seeds) by training regime, and standard deviation across seeds (percentage points). \\emph{Mixed, intact}: model fine-tuned on mixed text, tested on intact text. \\emph{Consistent stripping}: model fine-tuned and tested on stripped text. \\emph{SD intact} and \\emph{SD stripped}: standard deviation across the three seeds of the accuracy of the model fine-tuned on intact text, tested on intact and on fully stripped text; \\emph{SD loss}: standard deviation of the loss.",
      ["Language & Model & Intact & Mixed, intact & Consistent stripping & SD intact & SD stripped & SD loss \\\\"],
      grid(lambda l, m: " & ".join(f(cell(FU, l, m)[c], k) for c, k in (("aff_intact", 1), ("aff_mix_intact", 1), ("aff_fold", 1), ("sd_intact", 2), ("sd_strip", 2), ("sd_loss", 2)))), "ll rrr rrr")
# S2
table("All 2,000 test texts: accuracy and macro-averaged F1 score (\\%, mean of three seeds). \\emph{Intact} and \\emph{Stripped}: model fine-tuned on intact text, tested on intact and on fully stripped text; \\emph{Lex.}: stripped text restored with the pooled lexicon; \\emph{Mixed}: model fine-tuned on mixed text, stripped test text; \\emph{Strip.}: model fine-tuned and tested on stripped text. Intervals for the loss on all texts and macro-F1 on the affected texts are given in Table~S29.",
      [" & & \\multicolumn{5}{c}{Accuracy} & \\multicolumn{5}{c}{Macro-F1} \\\\", "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}", "Language & Model" + " & Intact & Stripped & Lex. & Mixed & Strip." * 2 + " \\\\"],
      grid(lambda l, m: " & ".join(f(cell(FU, l, m)[c]) for c in ("acc_intact", "acc_strip", "acc_lex", "acc_mix", "acc_fold", "f1_intact", "f1_strip", "f1_lex", "f1_mix", "f1_fold"))), "ll rrrrr rrrrr")
# S3
table("Remedies on fully stripped text (affected test texts, first training run): accuracy lost without a remedy, accuracy regained by each remedy with 95\\% bootstrap interval (percentage points, 20,000 resamples of test texts), and share of the loss regained (\\%). Shares are not meaningful where the loss is not measurable; they are conditional summaries of the 22 combinations selected by a measurable loss on the same test texts." + (lambda M: " Median share over these 22 combinations (95\\% interval from resampling texts within each language, 20,000 resamples; the 22 combinations are held fixed): lexicon " + "; ".join(f"{nm} {rd(M.loc[k, 'median'])}\\% [{rd(M.loc[k, 'lo'])}, {rd(M.loc[k, 'hi'])}]" for k, nm in (("LEX", "restoration"), ("MIX", "mixed training"), ("FOLD", "consistent stripping"))).replace("lexicon restoration", "restoration") + f"; over the 19 combinations that survive Holm's correction, restoration {rd(M.loc['LEX', 'median_holm19'])}\\%.")(pd.read_csv(f"{Y}/r3_median_share.csv").set_index("remedy")),
      ["Language & Model & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Lexicon} & \\multicolumn{1}{c}{Mixed} & \\multicolumn{1}{c}{Stripped} & \\multicolumn{3}{c}{Share regained (\\%)} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.loss, x.loss_lo, x.loss_hi, 2), ci(x.gain_lex, x.gain_lex_lo, x.gain_lex_hi, 2), ci(x.gain_mix, x.gain_mix_lo, x.gain_mix_hi, 2), ci(x.gain_fold, x.gain_fold_lo, x.gain_fold_hi, 2)] +
                                              [f(x[c]) if x.sig else "--" for c in ("share_lex", "share_mix", "share_fold")]))(cell(C, l, m))), "ll llll rrr")
# S4
table("Paired differences between remedies on fully stripped text (percentage points, affected test texts, first training run). First interval: resampling of test texts; second interval: resampling of seeds and test texts." + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{Lexicon $-$ mixed} & \\multicolumn{1}{c}{seeds + texts} & \\multicolumn{1}{c}{Lexicon $-$ stripped} & \\multicolumn{1}{c}{seeds + texts} & \\multicolumn{1}{c}{Mixed $-$ stripped} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.d_lex_mix, x.d_lex_mix_lo, x.d_lex_mix_hi, 2, True), f"{{\\scriptsize[{f(x.d_lex_mix_hlo, 2)}, {f(x.d_lex_mix_hhi, 2)}]}}" + ("$^{\\dagger}$" if x.d_lex_mix_hlo > 1e-9 or x.d_lex_mix_hhi < -1e-9 else ""), ci(x.d_lex_fold, x.d_lex_fold_lo, x.d_lex_fold_hi, 2, True),
                                               f"{{\\scriptsize[{f(x.d_lex_fold_hlo, 2)}, {f(x.d_lex_fold_hhi, 2)}]}}" + ("$^{\\dagger}$" if x.d_lex_fold_hlo > 1e-9 or x.d_lex_fold_hhi < -1e-9 else ""), ci(x.d_mix_fold, x.d_mix_fold_lo, x.d_mix_fold_hi, 2, True)]))(cell(C, l, m))), "ll lllll")
# S5
table("Effect of the remedies on intact text (percentage points, affected test texts, first training run): model fine-tuned on mixed text minus model fine-tuned on intact text; restoration pipeline (strip, then restore) applied to intact text minus no pipeline; model fine-tuned and tested on stripped text minus model fine-tuned and tested on intact text. Last columns: two-sided $p$-value of the accuracy loss from the paired bootstrap (20,000 resamples of test texts; smallest possible value 1/20,000 = 0.00005), the same value adjusted with Holm's procedure over the 30 tests, whether the loss remains significant at the family-wise level of 0.05, the $p$-value of a paired sign-flip permutation test (20,000 permutations; it assumes that, under the null hypothesis, the per-text difference is symmetric about zero), which gives the same 19 rejections, the 95\\% interval of the loss when seeds are resampled together with the test texts (20,000 resamples; $^{\\dagger}$ as below), and the loss in the seed with the smallest loss. The $p$-value, its adjustment and the interval of the loss in Table~4 of the article come from the same 20,000 resamples. $<$0.0001: no resample lies on the other side of zero; the floor 0.00005 is used in Holm's procedure." + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{Mixed training} & \\multicolumn{1}{c}{Restoration pipeline} & \\multicolumn{1}{c}{Consistent stripping} & $p$ (loss) & Holm-adj. $p$ & Holm & $p$ (perm.) & Loss, seeds + texts & Lowest seed \\\\"],
      grid(lambda l, m: (lambda x, t: " & ".join([ci(x.mix_intact, x.mix_intact_lo, x.mix_intact_hi, 2, True), ci(x.lex_intact, x.lex_intact_lo, x.lex_intact_hi, 2, True), ci(x.fold_intact, x.fold_intact_lo, x.fold_intact_hi, 2, True),
                                               pfmt(t.p_boot), pfmt(t.p_holm_boot), "yes" if t.holm_boot else "no", pfmt(t.p_perm), f"[{f(t.h_lo, 1)}, {f(t.h_hi, 1)}]" + ("$^{\\dagger}$" if t.h_lo > 1e-9 or t.h_hi < -1e-9 else ""), f(cell(SL, l, m).min_seed, 1)]))(cell(C, l, m), cell(LT, l, m))), "ll lll rrcr rr", size="\\scriptsize")
# S6
rows = []
for l in ORDER + ["pl_tw"]:
    s = st.loc[l]
    rows.append(f"{NAME[l]} & {int(s.n_pool):,} & {int(s.lexicon_full):,} & {int(s.lexicon_train):,} & {int(s.lexicon_train1):,} & " + " & ".join(rd(s[c]) for c in (
        "word_acc_affected_full", "word_acc_affected_train", "word_acc_affected_train1", "coverage_affected_full", "coverage_affected_train", "damage_unaffected_full", "damage_unaffected_train")) + f" & {rd(s['pct_test_sim_train_ge_0.8'])} & {rd(s['pct_test_sim_pool_ge_0.8'])} \\\\")
table("Restoration lexicons. \\emph{Pool}: training set and lexicon pool, forms that occur at least twice; \\emph{Train}: training set only, at least twice; \\emph{Train-1}: training set only, at least once. Word accuracy: share of diacritic-bearing test words restored to their original form; coverage: share whose stripped form is in the lexicon; altered: share of test words without diacritics that the lexicon changes. Last columns: share of all 2,000 test texts whose most similar training text (\\emph{train}) or lexicon-pool text (\\emph{pool}, pool only) has a cosine similarity of at least 0.8 (word unigrams and bigrams, TF-IDF weights, computed on the normalization key of Section~III-B, i.e. after compatibility normalization, case folding, stripping and removal of punctuation). Word accuracy, coverage and alteration are counted on lowercased words, as in Table~2 of the article (which prints the pooled-lexicon values of this table). For Turkish, the case-sensitive word accuracy of the restored text, which counts a word whose only diacritic is the dot of a capital~\\.{I} as an error when that dot is not restored, is given in Table~S24.",
      [" & Pool & \\multicolumn{3}{c}{Entries} & \\multicolumn{3}{c}{Word accuracy (\\%)} & \\multicolumn{2}{c}{Coverage (\\%)} & \\multicolumn{2}{c}{Altered (\\%)} & \\multicolumn{2}{c}{Near-duplicates (\\%)} \\\\",
       "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-14}", "Language & texts & Pool & Train & Train-1 & Pool & Train & Train-1 & Pool & Train & Pool & Train & train & pool \\\\"], rows, "l r rrr rrr rr rr rr")
# S7
_S = T.merge(LT[["lang", "model", "lo"]].rename(columns={"lo": "_llo"}), on=["lang", "model"]); _S = _S[_S._llo > 0].copy()
_S["sp"], _S["st"], _S["s1"] = 100 * _S.g_full / _S.loss_new, 100 * _S.g_train / _S.loss_new, 100 * _S.g_train1 / _S.loss_new; _E = _S[_S.lang != "vi"]
S7NOTE = (f" Medians over the 22 combinations: pooled lexicon {rd(_S.g_full.median(), 2)} points and {rd(_S.sp.median())}\\% of the loss, training-only lexicon {rd(_S.g_train.median(), 2)} points and {rd(_S.st.median())}\\%, Train-1 lexicon {rd(_S.s1.median())}\\%; "
          f"in the 19 European combinations {rd(_E.sp.median())}\\% and {rd(_E.st.median())}\\% for the pooled and the training-only lexicon. The pooled lexicon regains a median of {rd(_S.sp.median())}\\% here and of 92\\% in the first run (Table~S3) because the losses and restored accuracies of the 10 combinations whose predictions differ between the runs are not the same.")
table("Second training run (same data, settings and seeds; different hardware): accuracy loss in the first and second run, and accuracy regained on fully stripped text with the three lexicons of Table~S6 (percentage points, affected test texts; 95\\% bootstrap intervals). Last column: training-only lexicon minus pooled lexicon. The interval of the run-1 loss is that of Table~4 of the article. Where the loss is the same in both runs but the predictions of individual texts differ (Hungarian, mBERT), the intervals differ, because the resamples are seeded from the per-text differences. \\emph{Share}: accuracy regained as a share of the run-2 loss (\\%), for the pooled and the training-only lexicon; shown for the 22 combinations with a measurable loss." + S7NOTE + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{Loss, run 1} & \\multicolumn{1}{c}{Loss, run 2} & \\multicolumn{1}{c}{Pool} & \\multicolumn{1}{c}{Train} & \\multicolumn{1}{c}{Train-1} & \\multicolumn{1}{c}{Train $-$ pool} & Share, pool / train \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.loss_old, x.loss_old_lo, x.loss_old_hi, 2), ci(x.loss_new, x.loss_new_lo, x.loss_new_hi, 2), ci(x.g_full, x.g_full_lo, x.g_full_hi, 2), ci(x.g_train, x.g_train_lo, x.g_train_hi, 2), ci(x.g_train1, x.g_train1_lo, x.g_train1_hi, 2),
                                               ci(x.d_train_full, x.d_train_full_lo, x.d_train_full_hi, 2, True), (f"{rd(100 * x.g_full / x.loss_new)} / {rd(100 * x.g_train / x.loss_new)}" if LT[(LT.lang == l) & (LT.model == m)].lo.iloc[0] > 0 else "--")]))(cell(T, l, m))), "ll lllllll r", size="\\scriptsize")
# S8
table("Restoration applied to text that still carries diacritics (second training run; change in accuracy in percentage points, affected test texts). \\emph{Strip-first}: the text is stripped completely and then restored; \\emph{pass-through}: words that carry a diacritic are left untouched and only the remaining words are looked up. Left: intact text. Right: text in which half of the diacritic-bearing words have been stripped; loss without a remedy, accuracy regained, and the direct paired difference between the two pipelines (pass-through minus strip-first). The rule was tested only for whole words without any diacritic; a word that keeps some of its marks is left untouched." + ZNOTE,
      [" & & \\multicolumn{2}{c}{Intact text} & \\multicolumn{4}{c}{Half of the diacritic-bearing words stripped} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}",
       "Language & Model & \\multicolumn{1}{c}{Strip-first} & \\multicolumn{1}{c}{Pass-through} & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Strip-first} & \\multicolumn{1}{c}{Pass-through} & \\multicolumn{1}{c}{Difference} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.int_restore, x.int_restore_lo, x.int_restore_hi, 2, True), ci(x.int_pass, x.int_pass_lo, x.int_pass_hi, 2, True), ci(x.h_loss, x.h_loss_lo, x.h_loss_hi, 2), ci(x.h_restore, x.h_restore_lo, x.h_restore_hi, 2),
                                               ci(x.h_pass, x.h_pass_lo, x.h_pass_hi, 2), ci(x.h_pass_vs_restore, x.h_pass_vs_restore_lo, x.h_pass_vs_restore_hi, 2, True)]))(cell(T, l, m))), "ll llllll")
# S9
rows = []
for sub, sl in (("Avrupa", "European languages"), ("Vietnamca", "Vietnamese")):
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{sl}}}}} \\\\")
    for p_ in LAB:
        xs = [g(sub, m, p_) for m in MS]
        rows.append(LAB[p_] + " & " + " & ".join("--" if np.isnan(x.OR) else f"{rd(x.OR, 2)}\\,{{\\scriptsize[{rd(x.lo, 2)}, {rd(x.hi, 2)}]}}" for x in xs) + " & " + " & ".join("--" if np.isnan(x.vif) else rd(x.vif, 2) for x in xs) + " \\\\")
    xs = [g(sub, m, "frac_aff") for m in MS]
    rows.append("Texts correct when intact that become incorrect (\\%) & " + " & ".join(rd(x.harm_rate) for x in xs) + " & & & \\\\")
    rows.append("Texts incorrect when intact that become correct (\\%) & " + " & ".join(rd(x.benefit_rate) for x in xs) + " & & & \\\\")
    if sub == "Avrupa": rows.append("\\addlinespace[4pt]")
table("Logistic regression of harmful changes of prediction (Table~10 of the article): odds ratios per standard deviation with 95\\% intervals (standard errors clustered by text) and variance inflation factors of the standardized predictors.",
      [" & \\multicolumn{3}{c}{Odds ratio [95\\% interval]} & \\multicolumn{3}{c}{Variance inflation factor} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Predictor & XLM-R & mBERT & mDeBERTa & XLM-R & mBERT & mDeBERTa \\\\"], rows, "l lll rrr")
# S10
table("Truncation at 128 tokens (first training run): share of affected test texts whose intact or stripped form exceeds 128 tokens, and accuracy loss on all affected texts, on those that are not truncated and on those that are (percentage points; 95\\% bootstrap intervals; the last column is given where at least 50 texts are truncated).",
      ["Language & Model & Truncated (\\%) & Loss, all & \\multicolumn{1}{c}{Loss, not truncated} & \\multicolumn{1}{c}{Loss, truncated} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([rd(x.pct_cut), f(x.loss_all, 2), ci(x.loss_fit, x.fit_lo, x.fit_hi, 2), "--" if np.isnan(x.loss_cut) else ci(x.loss_cut, x.cut_lo, x.cut_hi, 2)]))(cell(KR, l, m))), "ll rrll")
# S11
table("Near-duplicate check: accuracy loss (first run) on the affected test texts, and on those whose most similar training text has a cosine similarity below 0.8; accuracy regained with the pooled lexicon (first run) and with the training-only lexicon (second run), on all affected texts and on those that also have no pool text with a similarity of 0.8 or more. The excluded counts refer to the affected test texts; \\emph{Excluded (pool)} counts texts with a similar training \\emph{or} pool text, whereas the pool column of Table~S6 counts pool texts only and refers to all test texts.",
      ["Language & Model & Excluded (train) & Loss, all & \\multicolumn{1}{c}{Loss, filtered} & Excluded (pool) & Pool lex., all & \\multicolumn{1}{c}{Pool lex., filtered} & Train lex., all & Train lex., filtered \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([str(int(x.drop_train)), f(x.loss, 2), ci(x.loss_excl, x.lo, x.hi, 2), str(int(x.drop_pool)), f(x.gain, 2), ci(x.gain_excl, x.g_lo, x.g_hi, 2), f(x.gain_train, 2), f(x.gain_train_excl, 2)]))(cell(ND, l, m))), "ll rrl rrl rr")
# ---------------- Second review round: tables S12 onwards (outputs of second_review_checks.py) ----------------
LM = pd.read_csv(f"{Y}/r2_language_measures.csv").set_index("lang"); PR = pd.read_csv(f"{Y}/r2_partial_removal.csv"); XR = pd.read_csv(f"{Y}/r2_cross_run.csv")
VL = pd.read_csv(f"{Y}/r2_vi_layers.csv").set_index("model"); KC = pd.read_csv(f"{Y}/r2_controls.csv"); XD = pd.read_csv(f"{Y}/r2_cross_domain.csv"); DF = pd.read_csv(f"{Y}/r2_diacritic_free.csv")
RS = pd.read_csv(f"{Y}/r2_regression_specs.csv"); PT = pd.read_csv(f"{Y}/r2_parallel_tests.csv"); CO = pd.read_csv(f"{Y}/r2_correlations.csv")
pr = lambda l, m, r: PR[(PR.lang == l) & (PR.model == m) & (PR.rate == r)].iloc[0]
# S12 language-level measures
rows = []
for l in ORDER:
    x = LM.loc[l]
    rows.append(f"{NAME[l]} & " + " & ".join([rd(x.density), rd(x.chars_changed), rd(x.realized25), rd(x.realized50), rd(x.realized75), rd(x.narrow), rd(x.broad), rd(x.entropy, 3)] +
                                          [f"{rd(x[f'tpw_intact_{m}'], 2)} / {rd(x[f'tpw_strip_{m}'], 2)} ({rd(x[f'infl_{m}'], 2)})" for m in MS]) + " \\\\")
table("Language-level measures (sentiment test sets and lexicon sources). \\emph{Density}: share of test words that carry a diacritic; \\emph{characters}: share of test characters changed by complete removal; \\emph{realized}: share of diacritic-bearing words stripped at nominal rates of 25, 50 and 75\\%. Collision rates (narrow and broad definitions of Section~III-G) and conditional entropy of the original form given the stripped form (bits) are computed on the training set and the lexicon pool. Last columns: mean subword tokens per word on intact / stripped test text, and in parentheses their ratio (stripped over intact, computed before rounding), the token inflation of Section~IV-F1.",
      [" & & & \\multicolumn{3}{c}{Realized rate (\\%)} & \\multicolumn{2}{c}{Collisions (\\%)} & & \\multicolumn{3}{c}{Tokens per word, intact / stripped (ratio)} \\\\", "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){10-12}",
       "Language & Density (\\%) & Characters (\\%) & 25 & 50 & 75 & Narrow & Broad & Entropy & XLM-R & mBERT & mDeBERTa \\\\"], rows, "l rr rrr rr r ccc")
# S13 loss by removal rate
table("Accuracy loss by removal rate (first training run, model fine-tuned on intact text; percentage points, affected test texts, 95\\% intervals over test texts; the 100\\% column is the loss of Table~4 of the article, with the same interval). $^{\\ddagger}$: the interval also excludes zero when seeds are resampled together with the test texts." + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{25\\%} & \\multicolumn{1}{c}{50\\%} & \\multicolumn{1}{c}{75\\%} & \\multicolumn{1}{c}{100\\%} \\\\"],
      grid(lambda l, m: " & ".join(ci(pr(l, m, r).loss, pr(l, m, r).lo, pr(l, m, r).hi, 2, True) + ("$^{\\ddagger}$" if pr(l, m, r).h_lo > 1e-9 or pr(l, m, r).h_hi < -1e-9 else "") for r in (25, 50, 75, 100))), "ll llll")
# S14 mixed training under partial removal
table("Mixed training under partial removal (first training run; percentage points, affected test texts). For each removal rate: accuracy of the model fine-tuned on mixed text minus that of the model fine-tuned on intact text, both tested on the same partly stripped text; and accuracy of the strip-first lexicon pipeline in front of the intact-regime model (which is the same at every rate) minus that of the mixed-training model." + ZNOTE,
      [" & & \\multicolumn{2}{c}{25\\%} & \\multicolumn{2}{c}{50\\%} & \\multicolumn{2}{c}{75\\%} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
       "Language & Model" + " & \\multicolumn{1}{c}{Mixed $-$ intact} & \\multicolumn{1}{c}{Lexicon $-$ mixed}" * 3 + " \\\\"],
      grid(lambda l, m: " & ".join(ci(pr(l, m, r).mix_gain, pr(l, m, r).mix_gain_lo, pr(l, m, r).mix_gain_hi, 2, True) + " & " + ci(pr(l, m, r).lex_minus_mix, pr(l, m, r).lmm_lo, pr(l, m, r).lmm_hi, 2, True) for r in (25, 50, 75))), "ll llllll", size="\\scriptsize")
# S15 remedies across runs
table("Remedies compared across the two training runs (fully stripped text; accuracy in \\%, affected test texts). Run 1: model fine-tuned on intact text tested on intact and stripped text, with the pooled lexicon, and the models fine-tuned on mixed and on stripped text. Run 2: intact-regime models trained again with the same seeds; pooled and training-only lexicon. \\emph{Same}: every prediction of the intact-regime models is identical in the two runs, so that the reference model is the same. Last columns: accuracy of the training-only lexicon (run 2) minus that of mixed training and of consistent stripping (run 1), paired over test texts." + ZNOTE,
      [" & & & \\multicolumn{5}{c}{Run 1} & \\multicolumn{4}{c}{Run 2} & \\multicolumn{2}{c}{Training-only lexicon minus} \\\\", "\\cmidrule(lr){4-8}\\cmidrule(lr){9-12}\\cmidrule(lr){13-14}",
       "Language & Model & Same & Intact & Stripped & Pool & Mixed & Strip. & Intact & Stripped & Pool & Train & \\multicolumn{1}{c}{mixed} & \\multicolumn{1}{c}{stripping} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join(["yes" if x.identical else "no"] + [f(x[c], 1) for c in ("intact1", "strip1", "lex1", "mix1", "fold1", "intact2", "strip2", "lex2", "train2")] +
                                              [ci(x.acc_train_mix, x.acc_train_mix_lo, x.acc_train_mix_hi, 2, True), ci(x.acc_train_fold, x.acc_train_fold_lo, x.acc_train_fold_hi, 2, True)]))(cell(XR, l, m))), "ll c rrrrr rrrr ll", size="\\scriptsize")
# S16 Vietnamese layers and controls
rows = []
for nm, k in (("Both layers (complete removal)", "full"), ("Tone marks only", "tone"), ("Segmental marks only (vowel quality and \\dj)", "seg")):
    rows.append(nm + " & " + " & ".join(ci(VL.loc[m, k], VL.loc[m, k + "_lo"], VL.loc[m, k + "_hi"], 2) for m in MS) + " & " + " & ".join(rd(VL.loc[m, {"full": "pos_full", "tone": "pos_tone", "seg": "pos_seg"}[k]]) for m in MS) + " \\\\")
rows.append("Tone-only loss minus segmental-only loss & " + " & ".join(ci(VL.loc[m, "tone_minus_seg"], VL.loc[m, "tms_lo"], VL.loc[m, "tms_hi"], 2, True) for m in MS) + " & & & \\\\")
rows.append("Interaction: sum of the two single-layer losses minus the full loss & " + " & ".join(ci(VL.loc[m, "inter"], VL.loc[m, "inter_lo"], VL.loc[m, "inter_hi"], 2, True) for m in MS) + " & & & \\\\")
rows.append("Intact text (accuracy, \\%) & " + " & ".join(rd(VL.loc[m, "intact"]) for m in MS) + " & " + " & ".join(rd(VL.loc[m, "pos_intact"]) for m in MS) + " \\\\")
CSH = pd.read_csv(f"{Y}/r3_vi_class_shift.csv").set_index("model")
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{First training run, complete removal (model fine-tuned on intact text)}} \\\\",
         "Positive predictions, intact / stripped (\\%) & " + " & ".join(f"{rd(CSH.loc[m, 'pos_intact'])} / {rd(CSH.loc[m, 'pos_stripped'])}" for m in MS) + " & & & \\\\",
         "Recall of negative texts, intact / stripped (\\%) & " + " & ".join(f"{rd(CSH.loc[m, 'rec_neg_intact'])} / {rd(CSH.loc[m, 'rec_neg_stripped'])}" for m in MS) + " & & & \\\\",
         "Recall of positive texts, intact / stripped (\\%) & " + " & ".join(f"{rd(CSH.loc[m, 'rec_pos_intact'])} / {rd(CSH.loc[m, 'rec_pos_stripped'])}" for m in MS) + " & & & \\\\"]
table("Vietnamese mark layers (second training run) and class shift under complete removal (both runs): accuracy lost when one or both layers of Vietnamese marks are removed (percentage points; every test text is affected), and share of texts assigned to the positive class (\\%). Tone marks occur on 72.4\\% and segmental marks on 52.5\\% of the alphabetic word tokens of the test set, so the two conditions are not equal in size. Under complete removal, the share of positive predictions of XLM-R differs between the first run (bottom block) and the second run (top block), together with a loss that is 3.3 points larger in the second run; see Supplementary Note~1." + ZNOTE,
      [" & \\multicolumn{3}{c}{Accuracy loss} & \\multicolumn{3}{c}{Positive predictions (\\%)} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Condition & XLM-R & mBERT & mDeBERTa & XLM-R & mBERT & mDeBERTa \\\\"], rows, "l lll rrr")
rows = []
for _, x in KC.iterrows():
    rows.append(f"{NAME[x.corpus]} & {'AfroXLMR' if 'afro' in x.model else 'XLM-R'} & {int(x.n_aff):,} / {int(x.n):,} & {f(x.intact)} & " + " & ".join(ci(x[k], x[k + '_lo'], x[k + '_hi'], 2, True) for k in ("loss", "lex", "mixed", "folded")) + " \\\\")
YS = pd.read_csv(f"{Y}/r5_yoruba_sib.csv").iloc[0]; YL = pd.read_csv(f"{Y}/r5_yoruba_llm.csv")
rows += ["\\addlinespace[4pt]", "\\multicolumn{8}{l}{\\emph{Yoruba topic data (SIB-200, cross-task lexicon; not part of Tables~7 and~8 of the article)}} \\\\",
         f"Yoruba (SIB-200) & AfroXLMR & {int(YS.n)} / 204 & {f(YS.clean)} & {ci(YS["drop"], YS.lo, YS.hi, 2, True)} & {ci(YS.restore_gain, YS.rg_lo, YS.rg_hi, 2, True)} & -- & -- \\\\"]
for _, y in YL.iterrows():
    rows.append(f"Yoruba (SIB-200) & {y.model}, zero-shot & {int(y.n)} / 204 & {f(y.clean)} & {ci(y["drop"], y.lo, y.hi, 2, True)} & {ci(y.restore_gain, y.rg_lo, y.rg_hi, 2, True)} & -- & -- \\\\")
table("Control corpora (first training run; percentage points, affected test texts): accuracy lost under complete removal and accuracy regained by each remedy. Bottom block: Yoruba topic classification with seven classes (Supplementary Note~5); the zero-shot language models are run once and are close to chance level for this language, so their Yoruba results are not interpreted." + ZNOTE,
      ["Corpus & Model & Affected / all & Intact (\\%) & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Lexicon} & \\multicolumn{1}{c}{Mixed} & \\multicolumn{1}{c}{Stripped} \\\\"], rows, "ll rr llll")
rows = []
for _, x in XD.iterrows():
    src = "tweets" if x.test == "pl" else "reviews"
    rows.append(f"{NAME[x.test] if x.test != 'pl' else 'Polish (reviews)'} & {x.model} & {src} & " + " & ".join(ci(x[k], x[k + '_lo'], x[k + '_hi'], 2, True) for k in ("loss", "own", "other", "diff")) + " \\\\")
table("Lexicon from another domain of the same task (Polish; second training run; percentage points, affected test texts): accuracy lost under complete removal, accuracy regained with the lexicon of the corpus itself and with the lexicon of the other Polish corpus, and their difference. Word-level restoration accuracy: reviews 88.9\\% with their own lexicon and 76.1\\% with the tweet lexicon; tweets 82.3\\% and 72.2\\%. The tweet loss itself is not measurable, so the reverse direction is uninformative." + ZNOTE,
      ["Test corpus & Model & Other lexicon from & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Own lexicon} & \\multicolumn{1}{c}{Other lexicon} & \\multicolumn{1}{c}{Other $-$ own} \\\\"], rows, "lll llll")
# S19 diacritic-free texts
rows = []
for l in ORDER:
    d = DF[DF.lang == l]
    if not len(d): continue
    for i, m in enumerate(MS + ["mean of three"]):
        x = d[d.model == m].iloc[0]; rows.append((NAME[l] if i == 0 else "") + f" & {m if m != 'mean of three' else 'Mean of the three'} & {int(x.n)} & " + ci(x["diff"], x.lo, x.hi, 2, True) + " \\\\")
    rows.append("\\addlinespace[2pt]")
table("Test texts that contain no diacritic at all (first training run): accuracy of the restoration pipeline in front of the model fine-tuned on intact text minus accuracy without it (percentage points; 95\\% intervals over texts, unadjusted). Whether the writers of these texts omitted diacritics is not known; the comparison is exploratory. Vietnamese has no such texts." + ZNOTE,
      ["Language & Model & Texts & \\multicolumn{1}{c}{Difference} \\\\"], rows[:-1], "ll rl")
# S20 regression specifications
SPEC = ["original", "log-frequency instead of unseen-intact", "log-frequency added", "without diacritic share", "unseen stripped + length + inflation only", "plus class and seed", "plus character burden", "without Spanish", "untruncated texts", "beneficial changes (original)"]
SLAB = {"original": "As in Table~10", "log-frequency instead of unseen-intact": "Mean log training frequency of the intact forms instead of the unseen-intact share", "log-frequency added": "Mean log training frequency added",
        "without diacritic share": "Without the share of diacritic-bearing words", "unseen stripped + length + inflation only": "Unseen stripped forms, length and token inflation only", "plus class and seed": "Class and seed indicators added",
        "plus character burden": "Share of characters changed by stripping added", "without Spanish": "Without Spanish", "untruncated texts": "Texts that fit into 128 tokens in both forms", "beneficial changes (original)": "Beneficial changes (incorrect $\\rightarrow$ correct) as outcome"}
gs = lambda sub, spec, pred, m: RS[(RS.subset == sub) & (RS.spec == spec) & (RS.pred == pred) & (RS.model == m)]
def _b(v): return rd(v, 3) if (0.995 <= v < 1.0 or 1.0 < v <= 1.005) else rd(v, 2)      # bounds next to one get a third decimal
def orci(d): return "--" if not len(d) else (lambda x: f"{rd(x.OR, 2)}\\,{{\\scriptsize[{_b(x.lo)}, {_b(x.hi)}]}}")(d.iloc[0])
rows = ["\\multicolumn{7}{l}{\\emph{A. Odds ratio of the share of words with an unseen stripped form, by specification}} \\\\"]
for sp in SPEC:
    if sp == "without Spanish": rows.append(SLAB[sp] + " & " + " & ".join(orci(gs("European", sp, "frac_unseen_strip", m)) for m in MS) + " & -- & -- & -- \\\\"); continue
    rows.append(SLAB[sp] + " & " + " & ".join(orci(gs(sub, sp, "frac_unseen_strip", m)) for sub in ("European", "Vietnamese") for m in MS) + " \\\\")
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{B. Other predictors in selected specifications}} \\\\"]
for sp, pred, lab in (("original", "frac_coll", "Collision share, as in Table~10"), ("without diacritic share", "frac_coll", "Collision share, without the share of diacritic-bearing words"),
                      ("original", "infl", "Token inflation, as in Table~10"), ("log-frequency added", "mean_logfreq", "Mean log training frequency of the intact forms"), ("plus character burden", "char_burden", "Share of characters changed by stripping")):
    rows.append(lab + " & " + " & ".join(orci(gs(sub, sp, pred, m)) for sub in ("European", "Vietnamese") for m in MS) + " \\\\")
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{C. Separate model per European language (unseen stripped forms and length only)}} \\\\"]
for l in EU_ORDER:
    rows.append(NAME[l] + " & " + " & ".join(orci(gs(l, "per language", "frac_unseen_strip", m)) for m in MS) + " & & & \\\\")
RX = pd.read_csv(f"{Y}/r3_regression_extra.csv")
rx = lambda an, sub, m: RX[(RX.analysis == an) & (RX.subset == sub) & (RX.model == m)]
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{D. Separate model per European language, share of diacritic-bearing words added}} \\\\"]
for l in EU_ORDER:
    rows.append(NAME[l] + " & " + " & ".join(orci(rx("per language, density added", l, m)) for m in MS) + " & & & \\\\")
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{E. As in Table~10, one seed left out}} \\\\"]
for sd_ in (13, 42, 7):
    rows.append(f"Without seed {sd_} & " + " & ".join(orci(rx("leave one seed out", f"without seed {sd_}", m)) for m in MS) + " & & & \\\\")
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{F. Predicted probability of a harmful change (\\%), model of Table~10, share of unseen stripped forms shifted for every text}} \\\\"]
for dz in ("+0", "+1"):
    rows.append({"-1": "One standard deviation lower (unconstrained)", "+0": "As observed", "+1": "+1 SD for every text (unconstrained)"}[dz] + " & " + " & ".join(rd(rx("predicted probability (%)", f"unseen stripped {dz} SD", m).iloc[0].OR, 2) for m in MS) + " & & & \\\\")
FE = pd.read_csv(f"{Y}/r5_regression_feasible.csv").set_index("model")
for k, lab in (("plus1sd_capped", "+1 SD, capped at the share of diacritic-bearing words"),):
    rows.append(lab + " & " + " & ".join(rd(FE.loc[m, k], 2) for m in MS) + " & & & \\\\")
LO = pd.read_csv(f"{Y}/r4_regression_lolo.csv")
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{G. As in Table~10, European languages left out one at a time (and Hungarian and Turkish together)}} \\\\"]
for sub in [f"without {l}" for l in EU_ORDER] + ["without hu and tr"]:
    lab = "Without Hungarian and Turkish" if sub == "without hu and tr" else "Without " + NAME[sub.split()[-1]]
    rows.append(lab + " & " + " & ".join(orci(LO[(LO.subset == sub) & (LO.pred == "frac_unseen_strip") & (LO.model == m)]) for m in MS) + " & & & \\\\")
table("Harmful-change regression (first training run): stability of the estimates. Odds ratios per standard deviation with 95\\% intervals (standard errors clustered by text); the pooled European models include language fixed effects. The coefficients describe associations with harmful changes among texts classified correctly when intact; they are not causal effects. A bound within 0.005 of one is printed with three decimals. Panel F (model-based illustration) changes this share for every text and holds the other predictors fixed; the unconstrained shift is impossible for about 42\\% of the texts, because the share cannot exceed that of diacritic-bearing words, so the article uses the capped rows.",
      [" & \\multicolumn{3}{c}{European languages} & \\multicolumn{3}{c}{Vietnamese} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Specification & XLM-R & mBERT & mDeBERTa & XLM-R & mBERT & mDeBERTa \\\\"], rows, "p{10.4cm} lll lll", size="\\scriptsize\\renewcommand{\\arraystretch}{0.8}")
# S21 parallel data tests and rank correlations
table("Parallel topic data (SIB-200, encoders fine-tuned on intact text): accuracy lost under complete removal (percentage points, affected test sentences), two-sided bootstrap $p$-value, Holm-adjusted $p$-value over the 30 tests, and whether the loss remains measurable when seeds are resampled together with the sentences. Each loss, its interval, its $p$-value and the outcome of Holm's procedure come from the same 20,000 resamples as the interval printed in Table~7 of the article. Three intervals end exactly at zero (XLM-R on Slovak, Swedish and French); their $p$-values are 0.05 or slightly above and they are not counted as measurable." + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{Loss} & $p$ & Holm-adj. $p$ & Seeds + texts \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.loss, x.lo, x.hi, 1, True), pfmt(x.p), pfmt(x.p_holm), "yes" if (x.h_lo > 0 or x.h_hi < 0) else "no"]))(cell(PT, l, m))), "ll lrrc")
CLAB = [("sentiment density", "Sentiment: share of diacritic-bearing words"), ("parallel density", "Parallel: share of diacritic-bearing words"), ("sentiment density, with Vietnamese", "Sentiment, with Vietnamese (10 languages)"),
        ("parallel density, with Vietnamese", "Parallel, with Vietnamese (10 languages)"), ("sentiment density, without Spanish", "Sentiment, without Spanish (8 languages)"), ("parallel density, without Spanish", "Parallel, without Spanish (8 languages)"),
        ("sentiment char share changed", "Sentiment: share of characters changed"), ("sentiment pct_tokens_collision_diacritized", "Sentiment: narrow collision rate"), ("sentiment pct_tokens_collision", "Sentiment: broad collision rate"), ("sentiment cond_entropy_bits", "Sentiment: conditional entropy")]
rows = []
for k, lab in CLAB:
    xs = [CO[CO.analysis == f"{k} | {m}"].iloc[0] for m in MS]
    rows.append(lab + " & " + " & ".join(f"{rd(x.rho, 2)} ({pex(x.p_exact)}; {rd(x.loo_min, 2)}..{rd(x.loo_max, 2)})" for x in xs) + " \\\\")
for a_, b_ in (("XLM-R", "mBERT"), ("XLM-R", "mDeBERTa"), ("mBERT", "mDeBERTa")):
    x = CO[CO.analysis == f"between models | {a_} vs {b_}"].iloc[0]; rows.append(f"Between models: {a_} and {b_} & \\multicolumn{{3}}{{l}}{{{rd(x.rho, 2)} ({pex(x.p_exact)}; {rd(x.loo_min, 2)}..{rd(x.loo_max, 2)})}} \\\\")
table("Spearman rank correlations between language-level quantities and the accuracy loss under complete removal (nine European languages unless noted). Each cell: $\\rho$ (exact two-sided permutation $p$-value over all orderings; range of $\\rho$ when one language is left out). With nine languages, an exact $p$ below 0.05 requires $\\rho$ of about 0.70 or more; values between 0.045 and 0.055 are printed with four decimals ($\\rho=0.68$ gives 0.0503, just above 0.05).",
      ["Quantity & XLM-R & mBERT & mDeBERTa \\\\"], rows, "p{7cm} lll")
# S23 reproducibility
EP = {"clean": "intact", "mixed": "mixed", "folded": "stripped"}
_r = pd.read_csv(f"{P}/results.csv"); _r = _r[_r.cond.isin(["r0", "fold"]) & _r.lang.isin(ORDER)].drop_duplicates("run_id")
_r["ep"] = _r.log.map(lambda t: int(np.argmax([float(x.split("doğr.F1=")[1].split()[0]) for x in str(t).split("|") if "doğr.F1=" in x])) + 1)
EPOCHS = ", ".join(f"{int(round(100 * (g.ep == 3).mean()))}\\% of the {EP[k]}-regime runs" for k, g in _r.groupby("regime")) + f" (epoch 1 in {int((_r.ep == 1).sum())} of {len(_r)} runs)"
env = pd.read_csv(f"{P3}/ek3_environment.csv").iloc[0]
rows = ["Random seeds (training) & 13, 42, 7; the data split and the removal masks use seed 13 (masks: one draw per word from \\texttt{random.Random(\"13-<text index>\")}) \\\\",
        "Checkpoints (Hugging Face) & \\texttt{xlm-roberta-base}, \\texttt{bert-base-multilingual-cased}, \\texttt{microsoft/mdeberta-v3-base}; \\texttt{Davlan/afro-xlmr-base} (Yoruba); \\texttt{vinai/phobert-base-v2}, \\texttt{uitnlp/visobert} \\\\",
        "Precision & XLM-R and mBERT with automatic mixed precision; mDeBERTa in 32-bit precision in every regime \\\\",
        "Epoch selection & highest validation macro-F1 (mixed regime: mean of intact and stripped validation text); selected epoch 3 in " + EPOCHS + " \\\\",
        "Word unit of the lexicon & maximal sequences of letters and combining marks (regular expression \\verb|(?:[^\\W\\d_]|[\\u0300-\\u036f])+|); punctuation and digits are never part of a key and are kept as they are \\\\",
        "Lowercasing and capitalization & keys are lowercased (Turkish: \\.{I}$\\rightarrow$i, I$\\rightarrow$\\i); after restoration an all-capital word is upper-cased and an initial capital is restored, with the Turkish mapping \\\\",
        "Ties between original forms & the form counted first in the lexicon source is kept (\\texttt{Counter.most\\_common}) \\\\",
        "Zero-shot LLM prompt (sentiment) & ``Classify the sentiment of the following <language> text as positive or negative. Answer with exactly one word: positive or negative.'' followed by a blank line and ``Text: <text>'', in the chat template with the reasoning mode switched off \\\\",
        "Zero-shot LLM prompt (topic) & ``Classify the topic of the following <language> sentence. Choose exactly one of: science, travel, politics, sports, health, entertainment, geography. Answer with exactly one word.'' (each SIB-200 category named by its first word), then ``Text: <sentence>'' \\\\",
        "LLM label scoring & next-token log-probabilities at the end of the prompt; each label scored by the log-sum-exp over its possible first tokens (the word in lower case and capitalized, with and without a leading space), first tokens shared by two labels removed; highest score wins. Mean probability on the label tokens per configuration: " + (lambda d: f"{rd(100 * d[d.task == 'sentiment'].label_mass.min())}--{rd(100 * d[d.task == 'sentiment'].label_mass.max())}\\% (sentiment), {rd(100 * d[d.task == 'topic'].label_mass.min())}--{rd(100 * d[d.task == 'topic'].label_mass.max())}\\% (topic)")(pd.read_csv("results/supplementary/llm_results.csv")) + "; models in bfloat16 \\\\",
        "Bootstrap & paired over test texts, correctness averaged over seeds; 20,000 resamples for every interval and $p$-value (texts; seeds and texts jointly; the median share of Table~S3), with no exception; one function (\\texttt{analysis/bootlib.py}) used by every script, whose generator is seeded from the resampled per-text differences, so that the same quantity has the same interval in every table; endpoints are the 500th smallest and the 500th largest of the 20,000 resampled means (no interpolation); resampled means are rounded to $10^{-10}$ so that ties at zero are recognized; two-sided $p = 2\\min(\\Pr[\\mathrm{mean}\\le 0], \\Pr[\\mathrm{mean}\\ge 0])$ over the resamples, with ties at zero counted in both tails and a floor of 1/20,000; with these rules an interval excludes zero exactly when $p<0.05$ \\\\",
        "Software (first run and earlier supplementary runs) & not recorded (Google Colab, November 2026; NVIDIA L4, A100 or T4 GPUs) \\\\",
        (lambda e: f"Software (Turkish rerun) & Python {e.python}, PyTorch {e.torch}, Transformers {e.transformers}, Tokenizers {e.tokenizers}, NumPy {e.numpy}, pandas {e.pandas}, scikit-learn {e.sklearn}, CUDA {e.cuda}, {e.gpu} \\\\")(pd.read_csv(f"{P5}/ek4_environment.csv").iloc[0]),
        f"Software (second run) & Python {env.python}, PyTorch {env.torch}, Transformers {env.transformers}, Tokenizers {env.tokenizers}, NumPy {env.numpy}, pandas {env.pandas}, scikit-learn {env.sklearn}, CUDA {env.cuda}, {env.gpu} \\\\"]
table("Reproducibility settings. The notebooks and analysis scripts in the code repository contain the complete code.", ["Setting & Value \\\\"], rows, "p{4.2cm} p{18cm}")

# ---------------- Third review round: tables S24 onwards ----------------
# S24 Turkish rerun with the corrected restoration of the dotted capital I
TS = pd.read_csv(f"{Y}/tr_rerun_sentiment.csv").set_index("model"); TT = pd.read_csv(f"{Y}/tr_rerun_topic.csv").set_index("model"); CS = pd.read_csv(f"{P5}/ek4_turkish_casing.csv")
c3 = lambda x, k: ci(x[k], x[k + "_lo"], x[k + "_hi"], 2, True)
rows = ["\\multicolumn{4}{l}{\\emph{Sentiment (2,000 test texts, 1,916 affected; three seeds)}} \\\\",
        "Intact accuracy (\\%) & " + " & ".join(rd(TS.loc[m, "intact"], 2) for m in MS) + " \\\\",
        "Loss under complete removal & " + " & ".join(c3(TS.loc[m], "loss") for m in MS) + " \\\\",
        "Regained, original rule & " + " & ".join(c3(TS.loc[m], "gain_old") for m in MS) + " \\\\",
        "Regained, corrected rule & " + " & ".join(c3(TS.loc[m], "gain_fix") for m in MS) + " \\\\",
        "Corrected minus original: pooled lexicon & " + " & ".join(c3(TS.loc[m], "fix_minus_old") for m in MS) + " \\\\",
        "\\quad training-only lexicon & " + " & ".join(c3(TS.loc[m], "train_fix_minus_old") for m in MS) + " \\\\",
        "\\quad train-1 lexicon & " + " & ".join(c3(TS.loc[m], "train1_fix_minus_old") for m in MS) + " \\\\",
        "\\quad pass-through pipeline, intact text & " + " & ".join(c3(TS.loc[m], "pass_r0_fix_minus_old") for m in MS) + " \\\\",
        "\\quad pass-through pipeline, half stripped & " + " & ".join(c3(TS.loc[m], "pass_r50_fix_minus_old") for m in MS) + " \\\\",
        "Text--seed pairs with a changed prediction (of 6,000) & " + " & ".join(str(int(TS.loc[m, "n_texts_pred_changed"])) for m in MS) + " \\\\",
        "Predictions identical to the first run & " + " & ".join("yes" if TS.loc[m, "same_as_run1"] else "no" for m in MS) + " \\\\",
        "\\addlinespace[4pt]", "\\multicolumn{4}{l}{\\emph{Topic, SIB-200 (204 test sentences, 203 affected; three seeds)}} \\\\",
        "Loss under complete removal & " + " & ".join(c3(TT.loc[m], "loss") for m in MS) + " \\\\",
        "Regained, original rule & " + " & ".join(c3(TT.loc[m], "gain_old") for m in MS) + " \\\\",
        "Regained, corrected rule & " + " & ".join(c3(TT.loc[m], "gain_fix") for m in MS) + " \\\\",
        "Corrected minus original & " + " & ".join(c3(TT.loc[m], "fix_minus_old") for m in MS) + " \\\\"]
cs = CS[(CS.corpus == "sentiment") & (CS.lexicon == "full")].iloc[0]; cb = CS[CS.corpus == "sib200"].iloc[0]
table("Turkish rerun with the corrected restoration of the dotted capital \\.{I} (models of the intact regime trained again with the same settings and seeds; percentage points, affected test texts, 95\\% bootstrap intervals over texts, 20,000 resamples). "
      f"Sentiment test set: {int(cs.n_words):,} words (letter sequences), {int(cs.n_words_with_capital_dotted_i)} with a capital \\.{{I}}, of which {int(cs.n_words_hit)} in {int(cs.n_texts_hit)} texts were not restored by the original rule; "
      f"the corrected rule changes {int(cs.n_texts_changed_by_fix)} restored texts, these {int(cs.n_texts_hit)} and {int(cs.n_texts_changed_by_fix - cs.n_texts_hit)} in which a capital I that is dotless in the source text is changed to \\.{{I}}. "
      f"Case-sensitive word accuracy of the restored text (share of all words of the test texts, with and without diacritics, whose form after stripping and restoring equals the original character by character, capitalization included, counted over the texts whose word count is unchanged; it is therefore not comparable with the restoration accuracy of Table~2 of the article and Table~S6, which counts lowercased diacritic-bearing words only): {rd(cs.case_sensitive_word_acc_old, 2)}\\% with the original and {rd(cs.case_sensitive_word_acc_new, 2)}\\% with the corrected rule; SIB-200, same definition (all words): {int(cb.n_texts_changed_by_fix)} sentences changed, "
      f"{rd(cb.case_sensitive_word_acc_old, 2)}\\% and {rd(cb.case_sensitive_word_acc_new, 2)}\\%. The topic results of this rerun differ from those of Table~7 of the article (first SIB-200 run) more than the sentiment results do: loss of XLM-R " + rd(TT.loc['XLM-R', 'loss'], 2) + " here against " + rd(PT[(PT.lang == 'tr') & (PT.model == 'XLM-R')].loss.iloc[0], 2) + " there, of mDeBERTa " + rd(TT.loc['mDeBERTa', 'loss'], 2) + " against " + rd(PT[(PT.lang == 'tr') & (PT.model == 'mDeBERTa')].loss.iloc[0], 2) + ", and accuracy regained by mDeBERTa " + f(TT.loc['mDeBERTa', 'gain_old'], 2) + " against " + f(PT[(PT.lang == 'tr') & (PT.model == 'mDeBERTa')].gain.iloc[0], 2) + "; the exact repeatability of mDeBERTa (Supplementary Note~1) holds for the sentiment task only." + ZNOTE,
      ["Quantity & XLM-R & mBERT & mDeBERTa \\\\"], rows, "p{7.2cm} lll")
# S25 parallel data: evaluation subsets
SS = pd.read_csv(f"{Y}/r3_sib_subsets.csv"); SC = pd.read_csv(f"{Y}/r3_sib_correlations.csv")
ssub = lambda l, m, k: SS[(SS.lang == l) & (SS.model == m) & (SS.subset == k)].iloc[0]
nsub = lambda l, k: int(SS[(SS.lang == l) & (SS.subset == k)].n.iloc[0])
def s25(l, m):
    a = cell(PT, l, m); al, co = ssub(l, m, "all"), ssub(l, m, "common")
    return " & ".join([str(int(a.n_aff)), ci(a.loss, a.lo, a.hi, 1, True), ci(al.loss, al.lo, al.hi, 1, True), ci(co.loss, co.lo, co.hi, 1, True)])
rows = grid(s25)
rows += ["\\addlinespace[4pt]", "\\multicolumn{6}{l}{\\emph{Spearman $\\rho$ between diacritic density and loss, nine European languages (exact $p$)}} \\\\"]
for m in MS:
    rows.append(f" & {m} & & " + " & ".join(f"{rd(x.rho, 2)} ({pex(x.p_exact)})" for x in [SC[(SC.subset == k) & (SC.model == m)].iloc[0] for k in ("affected", "all", "common")]) + " \\\\")
table("Parallel topic data (SIB-200): accuracy lost under complete removal on three evaluation sets (percentage points, 95\\% bootstrap intervals over sentences, 20,000 resamples). \\emph{Affected}: sentences that carry a diacritic in the language concerned (as in Table~7 of the article and Table~S21; these intervals are the same resamples as there); "
      f"\\emph{{All}}: all 204 sentences; \\emph{{Common}}: the {nsub('vi', 'common')} sentences that carry a diacritic in every one of the ten languages, so that the same sentences are compared across languages. The test sentences are in the same order in every language (identical label sequences). On these sentences the cross-task lexicon restores " + (lambda q: f"{rd(q.drop('vi').restore_word_acc_affected.min())}--{rd(q.drop('vi').restore_word_acc_affected.max())}\\% of the diacritic-bearing words of the European languages and {rd(q.loc['vi', 'restore_word_acc_affected'])}\\% in Vietnamese, where it alters {rd(q.loc['vi', 'restore_damage_unaffected'])}\\% of the words without a diacritic")(pd.read_csv("results/supplementary/sib_stats.csv").set_index("lang").loc[ORDER]) + "." + ZNOTE,
      ["Language & Model & Affected (n) & \\multicolumn{1}{c}{Affected} & \\multicolumn{1}{c}{All 204} & \\multicolumn{1}{c}{Common} \\\\"], rows, "ll r lll")
# S26 direct comparisons of the remedies with Holm's correction (all 30 combinations; Holm over the 44 conditional tests and over all 60)
RT = pd.read_csv(f"{Y}/r4_remedy_tests60.csv")
rows = []
for l in ORDER:
    sub = RT[RT.lang == l]
    for i, m in enumerate(MS):
        xs = [sub[(sub.model == m) & (sub.contrast == c)].iloc[0] for c in ("lexicon - mixed", "lexicon - stripped")]
        rows.append((NAME[l] if i == 0 else "") + f" & {m}{'' if xs[0].measurable_loss else '$^{\\circ}$'} & " + " & ".join(f"{ci(x['diff'], x.lo, x.hi, 2, True)} & {pfmt(x.p)} & {pfmt(x.p_holm44) + ('$^{\\ast}$' if x.holm44 else '') if x.measurable_loss else '--'} & {pfmt(x.p_holm60)}{'$^{\\ast}$' if x.holm60 else ''}" for x in xs) + " \\\\")
    if l != ORDER[-1]: rows.append("\\addlinespace[2pt]")
def _cnt(df, col):
    w = df.pivot_table(index=["lang", "model"], columns="contrast", values=col, aggfunc="first").astype(bool)
    return int(w["lexicon - mixed"].sum()), int(w["lexicon - stripped"].sum()), int((w["lexicon - mixed"] & w["lexicon - stripped"]).sum())
RT["meas"] = RT.lo > 0; RT["meas_h"] = RT.h_lo > 0; R22 = RT[RT.measurable_loss]
c1, c2, c3_, c4 = _cnt(R22, "meas"), _cnt(R22, "meas_h"), _cnt(R22, "holm44"), _cnt(RT, "holm60")
note = (f" In the 22 combinations, the lexicon is measurably ahead without adjustment of mixed training in {c1[0]}, of consistent stripping in {c1[1]} and of both in {c1[2]} ({c2[0]}, {c2[1]} and {c2[2]} when seeds are resampled together with the texts, Table~S4); "
        f"after Holm's correction over the 44 tests: {c3_[0]}, {c3_[1]} and {c3_[2]}. Over all 60 comparisons, which do not depend on the selection by the observed loss: {c4[0]}, {c4[1]} and {c4[2]}. No comparison favours a training-side remedy measurably. "
        "The comparison of the lexicon with consistent stripping for XLM-R on Slovak lies at the boundary of the 44-test procedure ($p$ = " + pfmt(RT[(RT.lang == 'sk') & (RT.model == 'XLM-R') & (RT.contrast == 'lexicon - stripped')].p.iloc[0]) + " against a threshold of 0.05/29 = 0.0017; with 200,000 resamples it is 0.0019 and no longer significant, which gives 8, 7 and 6; Table~S36). When the $p$-values come from resampling seeds together with texts, Holm's procedure leaves 3, 4 and 3 over all 60 comparisons and the same over the 44 (Table~S36).")
table("Direct comparison of the remedies on fully stripped text (first training run; percentage points, affected test texts): difference with 95\\% interval over texts, two-sided bootstrap $p$-value (20,000 resamples, floor 1/20,000), Holm-adjusted $p$-value over the 44 comparisons in the 22 combinations with a measurable loss (conditional family) and over all 60 comparisons in the 30 combinations (unconditional family); $^{\\ast}$: significant after adjustment (5\\% level); $^{\\circ}$: no measurable loss, not in the conditional family. These comparisons are exploratory." + note + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{Lexicon $-$ mixed} & $p$ & Holm (44) & Holm (60) & \\multicolumn{1}{c}{Lexicon $-$ stripped} & $p$ & Holm (44) & Holm (60) \\\\"], rows, "ll lrrr lrrr", size="\\scriptsize")
# S27 shortfall of restoration by restoration errors (three groups), with an adjusted linear model
RE = pd.read_csv(f"{Y}/r4_restoration_errors.csv"); RA = pd.read_csv(f"{Y}/r4_restoration_errors_adjusted.csv")
GR = ("no error on any word", "error only on words without diacritics", "error on a diacritic-bearing word")
rows = []
for l in ORDER:
    sub = RE[RE.lang == l]
    if not len(sub): continue
    for i, m in enumerate([m for m in MS if len(sub[sub.model == m])]):
        cells = []
        for g_ in GR:
            x = sub[(sub.model == m) & (sub.group == g_)]
            if not len(x): cells += ["--"] * 4; continue
            x = x.iloc[0]; cells += [str(int(x.n)), rd(x.mean_words), f(x.loss, 2), ci(x.shortfall, x.lo, x.hi, 2, True)]
        rows.append((NAME[l] if i == 0 else "") + f" & {m} & " + " & ".join(cells) + " \\\\")
    if l != ORDER[-1]: rows.append("\\addlinespace[2pt]")
ra = lambda mo, t: RA[(RA.model == mo) & (RA.term == t)].iloc[0]
adjn = "; ".join(f"{lab}: {f(ra(mo, 'wrong').coef, 2)} [{f(ra(mo, 'wrong').lo, 2)}, {f(ra(mo, 'wrong').hi, 2)}] and {f(ra(mo, 'damage').coef, 2)} [{f(ra(mo, 'damage').lo, 2)}, {f(ra(mo, 'damage').hi, 2)}]"
                 for mo, lab in (("length", "adjusted for length (principal model)"), ("unadjusted", "without adjustment"), ("length and per-text loss", "adjusted also for the loss of the text (sensitivity only: the shortfall and the loss share the term for intact text, and the loss is itself a response to stripping, so this adjustment is mathematically coupled with the outcome)")))
table("Accuracy lost and the part of it that restoration does not regain (shortfall), by the restoration errors of the pooled lexicon in a text (first training run, 22 combinations with a measurable loss; percentage points, affected test texts). Groups: no word of the text restored to a different lowercase form. Errors are counted on lowercased words, whereas the restorer rebuilds only lower-case, capitalized and upper-case words, so a word with mixed letter case (for example a hashtag written in camel case) can come back with different letter case without counting as an error; the shortfall in this group is therefore close to, but not exactly, zero. Of the 60,876 predictions in it (texts $\\times$ seeds $\\times$ models, first run), two differ between intact and restored input. One, for XLM-R on Swedish, recurs in the second run, where the predicted probability changes from 0.15 to 0.51, so the input differs; the other, for XLM-R on Vietnamese (seed 42), does not recur in the second run, where the two inputs receive the same probability, and is attributed to numerical differences in the first run, whose probabilities were not stored (\\texttt{r5\\_s27\\_noerror.csv}). Other groups: errors only on words that carry no diacritic in the intact text (a diacritic added wrongly); at least one diacritic-bearing word restored wrongly. \\emph{Shortfall}: accuracy on intact text minus accuracy on restored text, with 95\\% interval over texts. The groups differ in length (mean number of words) and in the loss, so the comparison is descriptive; groups with fewer than ten texts are omitted. "
      f"A linear model of the per-text shortfall (points; indicators for the two error types, combination fixed effects, standard errors clustered by text, {int(RA.n.iloc[0]):,} text--combination pairs) gives for at least one error on a diacritic-bearing word and for errors only on other words (indicators, not per-word effects): " + adjn + ". These are associations, not causal effects." + ZNOTE,
      [" & & \\multicolumn{4}{c}{No lowercase error} & \\multicolumn{4}{c}{Errors only on words without diacritics} & \\multicolumn{4}{c}{Error on a diacritic-bearing word} \\\\", "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}", "Language & Model" + " & Texts & Words & Loss & \\multicolumn{1}{c}{Shortfall}" * 3 + " \\\\"], rows, "ll rrrl rrrl rrrl", size="\\scriptsize")

doc = ["\\documentclass[10pt,a4paper]{article}", "\\usepackage[margin=1.6cm,landscape]{geometry}", "\\usepackage{cmap}", "\\usepackage[T1]{fontenc}", "\\usepackage{lmodern}", "\\input{glyphtounicode}\\pdfgentounicode=1", "\\usepackage{booktabs,array,caption}", "\\captionsetup{font=small,labelfont=bf,labelsep=period}",
       "\\renewcommand{\\thetable}{S\\arabic{table}}", "\\pagestyle{plain}", "\\begin{document}",
       "\\begin{center}{\\Large\\bfseries Supplementary Tables}\\\\[4pt]{\\large Missing Diacritics in User-Generated Text: A Cross-Lingual Robustness Study of Multilingual Sentiment Classifiers and Low-Cost Remedies}\\\\[4pt]\\\"Umit Albayrak\\end{center}",
       "\\noindent All tables are produced by the scripts in the \\texttt{analysis} folder of the code repository from the per-item predictions stored there. Unless noted otherwise, values are means over three random seeds on the affected test texts (texts with at least one diacritic-bearing word), and intervals are 95\\% paired bootstrap intervals over test texts.\\clearpage"]
# S28 mixed training with six epochs (notebook 06), if its outputs exist
if os.path.exists(f"{Y}/r3_mixed6.csv"):
    M6 = pd.read_csv(f"{Y}/r3_mixed6.csv"); E6 = pd.read_csv(f"{Y}/r3_mixed6_epochs.csv")
    c6 = lambda x, k: ci(x[k], x[k + "_lo"], x[k + "_hi"], 2, True)
    rows = []
    for l in ("vi", "hu"):
        for i, m in enumerate(MS):
            x = M6[(M6.lang == l) & (M6.model == m)].iloc[0]
            rows.append((NAME[l] if i == 0 else "") + f" & {m} & {x.selected.replace(' ', ', ')} & {f(x.strip1)} & {f(x.mix3)} & {f(x.mix6)} & {f(x.lex1)} & {f(x.share_mix3)} & {f(x.share_mix6)} & {c6(x, 'mix6_minus_mix3')} & {c6(x, 'lex1_minus_mix6')} & {c6(x, 'train2_minus_mix6')} & {c6(x, 'mix6_intact_cost')} \\\\")
        if l == "vi": rows.append("\\addlinespace[2pt]")
    rows += ["\\addlinespace[4pt]", "\\multicolumn{13}{l}{\\emph{Accuracy on fully stripped text after each epoch of the six-epoch schedule (\\%, mean of three seeds)}} \\\\"]
    for l in ("vi", "hu"):
        for i, m in enumerate(MS):
            e = E6[(E6.lang == l) & (E6.model == m)].sort_values("epoch")
            rows.append((NAME[l] if i == 0 else "") + f" & {m} & \\multicolumn{{11}}{{l}}{{" + ", ".join(f"{int(r_.epoch)}: {f(r_.stripped)}" for _, r_ in e.iterrows()) + "} \\\\")
    table("Mixed training with six instead of three epochs (Vietnamese and Hungarian; affected test texts). \\emph{Selected}: epoch chosen for each seed by the selection criterion of the main grid. Accuracy on fully stripped text (\\%): model fine-tuned on intact text (first run), mixed training with three epochs (first run) and six epochs, lexicon restoration with the pooled lexicon (first run); share of the first-run loss regained by mixed training (\\%); paired differences in final accuracy (percentage points, 95\\% intervals over texts, 20,000 resamples): six minus three epochs, pooled lexicon minus six epochs, training-only lexicon (second run) minus six epochs, and the change in accuracy on intact text relative to the model fine-tuned on intact text. The six-epoch runs are a separate training run, so these comparisons cross runs." + ZNOTE,
          [" & & & \\multicolumn{4}{c}{Accuracy on stripped text (\\%)} & \\multicolumn{2}{c}{Share (\\%)} & & & & \\\\", "\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}",
           "Language & Model & Selected & Intact model & Mixed, 3 & Mixed, 6 & Lexicon & 3 & 6 & \\multicolumn{1}{c}{6 $-$ 3} & \\multicolumn{1}{c}{Lexicon $-$ 6} & \\multicolumn{1}{c}{Train. lex. $-$ 6} & \\multicolumn{1}{c}{Intact cost, 6} \\\\"], rows, "ll c rrrr rr llll", size="\\scriptsize")

# ---------------- Fourth review round: tables S29 onwards (outputs of fourth_review_checks.py) ----------------
# S29 all texts: loss with interval; affected texts: macro-F1
AT = pd.read_csv(f"{Y}/r4_alltext.csv")
table("Complement to Table~S2 (first training run, model fine-tuned on intact text). Left: accuracy lost under complete removal on all 2,000 test texts (percentage points, 95\\% bootstrap interval over texts and $p$-value). Right: macro-averaged F1 score on the affected test texts (\\%, mean of three seeds), intact and fully stripped, and its loss (points)." + ZNOTE,
      [" & & \\multicolumn{2}{c}{All 2,000 texts} & \\multicolumn{3}{c}{Affected texts, macro-F1} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}", "Language & Model & \\multicolumn{1}{c}{Accuracy loss} & $p$ & Intact & Stripped & Loss \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.all_loss, x.all_lo, x.all_hi, 2, True), pfmt(x.all_p), f(x.f1_aff_intact), f(x.f1_aff_stripped), f(x.f1_aff_loss, 2)]))(cell(AT, l, m))), "ll lr rrr")
# S30 accuracy regained by restoration in Tables 7-9, with intervals
RG4 = pd.read_csv(f"{Y}/r4_regained.csv")
LN = {"vi": "Vietnamese", **NAME}
rows = ["\\multicolumn{5}{l}{\\emph{Table~7: parallel topic data (SIB-200), encoders fine-tuned on intact text, cross-task lexicon}} \\\\"]
for l in ORDER:
    x = [RG4[(RG4.table == 7) & (RG4.lang == l) & (RG4.model == m)].iloc[0] for m in MS]
    rows.append(f"{NAME[l]} & & " + " & ".join(ci(v.regained, v.lo, v.hi, 1, True) for v in x) + " \\\\")
for task, lab in (("sentiment", "sentiment"), ("topic", "topic (SIB-200)")):
    rows += ["\\addlinespace[4pt]", f"\\multicolumn{{5}}{{l}}{{\\emph{{Table~8: zero-shot language models, {lab}}}}} \\\\"]
    for l in ORDER:
        x = [RG4[(RG4.table == 8) & (RG4.task == task) & (RG4.lang == l) & (RG4.model == q)] for q in ("Qwen3-4B", "Qwen3-8B")]
        if not len(x[0]): continue
        rows.append(f"{NAME[l]} & & " + " & ".join(ci(v.iloc[0].regained, v.iloc[0].lo, v.iloc[0].hi, 1, True) for v in x) + " & \\\\")
rows += ["\\addlinespace[4pt]", "\\multicolumn{5}{l}{\\emph{Table~9: Vietnamese encoders (PhoBERT, ViSoBERT)}} \\\\"]
for task, lab in (("sent", "Sentiment"), ("sib", "Topic (SIB-200)")):
    x = [RG4[(RG4.table == 9) & (RG4.task == task) & (RG4.model == q)].iloc[0] for q in ("phobert-base-v2", "visobert")]
    rows.append(f"{lab} & & " + " & ".join(ci(v.regained, v.lo, v.hi, 1, True) for v in x) + " & \\\\")
table("Accuracy regained by restoring the input, with 95\\% bootstrap intervals over test items (percentage points; affected items; 20,000 resamples), for the values printed without interval in Tables~7, 8 and~9 of the article. Columns: XLM-R, mBERT, mDeBERTa (Table~7); Qwen3-4B, Qwen3-8B (Table~8); PhoBERT, ViSoBERT (Table~9). The language models are run once (no seeds). Share of the loss regained by the cross-task lexicon on the parallel data, in the 12 European combinations with a measurable loss: median " + (lambda e: f"{rd(e.median())}\\% (range {rd(e.min())}--{rd(e.max())}\\%)")(100 * PT[(PT.lo > 0) & (PT.lang != 'vi')].gain / PT[(PT.lo > 0) & (PT.lang != 'vi')].loss) + "; Vietnamese " + ", ".join(rd(100 * PT[(PT.lang == 'vi') & (PT.model == m)].gain.iloc[0] / PT[(PT.lang == 'vi') & (PT.model == m)].loss.iloc[0]) + "\\%" for m in MS) + ". Yoruba results are in Table~S17." + ZNOTE,
      ["Language & & \\multicolumn{3}{c}{Regained} \\\\"], rows, "ll lll")
# S31 cross-run comparisons: drift and seed sensitivity (complement to Table S15)
XB = pd.read_csv(f"{Y}/r4_cross_run.csv")
def s31(l, m):
    x = cell(XB, l, m)
    return " & ".join(["yes" if x.identical else "no", ci(x.intact2_minus_intact1, x.intact2_minus_intact1_lo, x.intact2_minus_intact1_hi, 2, True), ci(x.lex2_minus_lex1, x.lex2_minus_lex1_lo, x.lex2_minus_lex1_hi, 2, True)] +
                      [f"{{\\scriptsize[{f(x[k + '_hlo'], 2)}, {f(x[k + '_hhi'], 2)}]}}" + ("$^{\\dagger}$" if x[k + '_hlo'] > 1e-9 or x[k + '_hhi'] < -1e-9 else "") + f" & {f(x[k + '_seedmin'], 2)}..{f(x[k + '_seedmax'], 2)}" for k in ("train_minus_mix", "train_minus_fold")])
B22 = XB[XB.measurable_loss]
def _c(sub): return [int(((sub[k + "_lo"] > 0)).sum()) for k in ("train_minus_mix", "train_minus_fold")] + [int(((sub.train_minus_mix_lo > 0) & (sub.train_minus_fold_lo > 0)).sum())]
ci12, ci22 = _c(B22[B22.identical]), _c(B22)
table("Comparisons across the two training runs (complement to Table~S15; percentage points, affected test texts). Drift between the runs: accuracy of the run-2 model minus that of the run-1 model with the same seed, on intact text and on text restored with the pooled lexicon (zero where every prediction is the same). Training-only lexicon (run 2) minus mixed training and minus consistent stripping (run 1): interval when seeds are resampled together with the texts, and the range of the difference over the three seeds. "
      f"In the 12 combinations with a measurable loss in which the predictions of the two runs are identical, the training-only lexicon is measurably ahead of mixed training in {ci12[0]}, of consistent stripping in {ci12[1]} and of both in {ci12[2]}; over all 22 combinations, in {ci22[0]}, {ci22[1]} and {ci22[2]}." + ZNOTE,
      [" & & & \\multicolumn{2}{c}{Run 2 minus run 1} & \\multicolumn{2}{c}{Train. lex. $-$ mixed} & \\multicolumn{2}{c}{Train. lex. $-$ stripping} \\\\", "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
       "Language & Model & Same & \\multicolumn{1}{c}{Intact} & \\multicolumn{1}{c}{Pooled lexicon} & seeds + texts & seeds & seeds + texts & seeds \\\\"], grid(s31), "ll c ll lr lr", size="\\scriptsize")
# S32 six-epoch mixed training: seed sensitivity and partial removal (complement to Table S28)
XC = pd.read_csv(f"{Y}/r4_mixed6_extra.csv"); M6 = pd.read_csv(f"{Y}/r3_mixed6.csv")
rows = []
for l in ("vi", "hu"):
    for i, m in enumerate(MS):
        x = XC[(XC.lang == l) & (XC.model == m)].iloc[0]
        h = lambda k: f"{{\\scriptsize[{f(x[k + '_hlo'], 2)}, {f(x[k + '_hhi'], 2)}]}}" + ("$^{\\dagger}$" if x[k + '_hlo'] > 1e-9 or x[k + '_hhi'] < -1e-9 else "") + f" & {f(x[k + '_seedmin'], 2)}..{f(x[k + '_seedmax'], 2)}"
        rows.append((NAME[l] if i == 0 else "") + f" & {m} & " + " & ".join([h("lex_minus_mix6"), h("train_minus_mix6"), ci(x.loss50, x.loss50_lo, x.loss50_hi, 2, True), ci(x.mix3_gain50, x.mix3_gain50_lo, x.mix3_gain50_hi, 2, True), ci(x.mix6_gain50, x.mix6_gain50_lo, x.mix6_gain50_hi, 2, True), ci(x.pass_gain50, x.pass_gain50_lo, x.pass_gain50_hi, 2, True), (lambda w: ci(w.lex1_minus_mix6_at50, w.lex1_minus_mix6_at50_lo, w.lex1_minus_mix6_at50_hi, 2, True))(M6[(M6.lang == l) & (M6.model == m)].iloc[0])]) + " \\\\")
    if l == "vi": rows.append("\\addlinespace[2pt]")
table("Six-epoch mixed training (complement to Table~S28; percentage points, affected test texts). Left: pooled lexicon (run 1) and training-only lexicon (run 2) minus six-epoch mixed training on fully stripped text, with the interval when seeds are resampled together with the texts and the range over the three seeds. Right: half of the diacritic-bearing words stripped (removal rate 0.5): loss of the model fine-tuned on intact text (run 1), and the accuracy gained over that model by mixed training with three epochs (run 1), with six epochs, and by the pass-through lexicon pipeline in front of the run-2 intact-regime model (Table~S8); last column: the strip-first pooled lexicon (run 1, the same at every removal rate) minus six-epoch mixed training at rate 0.5, paired over texts." + ZNOTE,
      [" & & \\multicolumn{2}{c}{Lexicon $-$ mixed, 6} & \\multicolumn{2}{c}{Train. lex. $-$ mixed, 6} & \\multicolumn{5}{c}{Removal rate 0.5} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-11}",
       "Language & Model & seeds + texts & seeds & seeds + texts & seeds & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Mixed, 3} & \\multicolumn{1}{c}{Mixed, 6} & \\multicolumn{1}{c}{Pass-through} & \\multicolumn{1}{c}{Strip-first $-$ mixed, 6} \\\\"], rows, "ll lr lr lllll", size="\\scriptsize")
# S33 data cleaning flow
CL = pd.read_csv(f"{Y}/r4_cleaning.csv").set_index("lang")
rows = []
for l in ORDER + ["pl_tw", "yo"]:
    x = CL.loc[l]
    rows.append(f"{NAME[l]} & " + " & ".join(f"{int(x[c]):,}" for c in ("n_raw", "short_removed", "n_conflict_keys", "conflict_removed", "n_duplicates_removed", "n_clean", "n_train", "n_val", "n_test", "n_lex")) + " \\\\")
table("Data cleaning (notebook 01). \\emph{Read}: rows read from the source, at most 60,000 per corpus, half from each class where the corpus allows. Then removed in this order: texts with fewer than three words; all texts whose normalization key (Section~III-B) occurs with both labels (\\emph{conflicting keys} and the texts removed with them); repeated texts with the same key and label, of which one is kept. \\emph{Clean}: remaining texts, from which class-balanced training, validation and test sets are drawn with a fixed seed; the texts not drawn, together with texts of the same corpus that carry another label such as neutral, form the lexicon pool (\\emph{Pool}), from which texts whose key occurs in a validation or test set are excluded. Duplicates are removed within each corpus before the split, so the three sets share no normalization key. Only the text and the label were used: author, user or product identifiers were not used, so the splits are disjoint by normalized text but not by author or product. Among the affected test texts, the positive class makes up " + (lambda b: f"{rd(b.pos_share.min())}--{rd(b.pos_share.max())}\\%")(pd.read_csv(f"{Y}/r5_positive_share.csv")) + " in every language.",
      ["Corpus & Read & $<$3 words & Conflicting keys & Texts & Duplicates & Clean & Train & Validation & Test & Pool \\\\"], rows, "l rrrrrr rrrr")
# S34 truncation on all test texts and the input limit of the language models
TR = pd.read_csv(f"{Y}/r4_truncation.csv"); LL = pd.read_csv("results/turkish_rerun/ek4_llm_truncation.csv")
rows = []
for l in ORDER:
    xs = [cell(TR, l, m) for m in MS]; ls = LL[(LL.corpus == "sentiment") & (LL.lang == l)].iloc[0]
    rows.append(f"{NAME[l]} & " + " & ".join(f"{rd(x.intact_all)} / {rd(x.stripped_all)}" for x in xs) + f" & {int(ls.n_over)} ({rd(100 * ls.n_over / ls.n_test, 2)}\\%) & {int(ls.max_chars):,} \\\\")
table("Truncation on all 2,000 sentiment test texts. Encoders: share of texts (\\%) whose intact / fully stripped form exceeds 128 tokens (Table~S10 gives the same for the affected texts). Zero-shot language models: texts longer than 1,500 characters, which are cut to that length (number and share), and the longest text. No SIB-200 sentence exceeds either limit (longest: 415 characters). After truncation, at least one diacritic-bearing word remains inside the 128-token window for all but " + rd(pd.read_csv(f"{P3}/ek3_stats_tokens.csv").pct_affected_without_mark_in_window.max(), 2) + "\\% of the affected texts (largest share: Turkish).",
      [" & \\multicolumn{3}{c}{Above 128 tokens, intact / stripped (\\%)} & \\multicolumn{2}{c}{Language models} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}", "Language & XLM-R & mBERT & mDeBERTa & Above 1,500 characters & Longest \\\\"], rows, "l ccc rr")

# S35 near-duplicate check at three similarity thresholds (complement to Table S11)
NDT = pd.read_csv(f"{Y}/r2_near_duplicates.csv")
def s35(l, m):
    x = cell(NDT, l, m)
    return " & ".join([f(x.loss, 2)] + [f"{f(x[f'loss_{t}'], 2)} ({int(x[f'drop_train_{t}'])})" for t in ("0.7", "0.8", "0.9")] + [f(x.gain, 2)] + [f"{f(x[f'gain_{t}'], 2)} ({int(x[f'drop_pool_{t}'])})" for t in ("0.7", "0.8", "0.9")])
table("Near-duplicate check at three thresholds of cosine similarity (TF-IDF over word unigrams and bigrams of the normalization key; first run; percentage points, affected test texts). Loss on all affected texts and after excluding texts whose most similar training text reaches the threshold (number excluded in parentheses); accuracy regained with the pooled lexicon on all affected texts and after excluding texts with a similar training or pool text. Table~S11 gives the 0.8 threshold with intervals.",
      [" & & \\multicolumn{4}{c}{Loss} & \\multicolumn{4}{c}{Regained, pooled lexicon} \\\\", "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}", "Language & Model & All & $<$0.7 & $<$0.8 & $<$0.9 & All & $<$0.7 & $<$0.8 & $<$0.9 \\\\"], grid(s35), "ll rrrr rrrr", size="\\scriptsize")

# S36 remedy comparisons under stricter inference; decisions near a Holm threshold with 200,000 resamples; six minus three epochs
RJ = pd.read_csv(f"{Y}/r5_remedy_joint_holm.csv"); BL = pd.read_csv(f"{Y}/r5_borderline_200k.csv"); TR5 = pd.read_csv(f"{Y}/r5_truncation_remedies.csv"); G5 = pd.read_csv(f"{Y}/r5_mixed6_minus3.csv")
def _cnt2(df, col):
    w = df.pivot_table(index=["lang", "model"], columns="contrast", values=col, aggfunc="first").fillna(False).astype(bool)
    return int(w["lexicon - mixed"].sum()), int(w["lexicon - stripped"].sum()), int((w["lexicon - mixed"] & w["lexicon - stripped"]).sum())
R44 = RT[RT.measurable_loss].copy(); bl44 = BL[BL.family == "44 remedy contrasts"]
p2 = R44.merge(bl44[["lang", "model", "contrast", "p200k"]], how="left", on=["lang", "model", "contrast"]); p2["p2"] = p2.p200k.fillna(p2.p)
from bootlib import holm as _holm
R44["holm44_200k"] = _holm(p2.p2.values)[0]
RJ44 = RJ[RJ.measurable_loss]
crit = [("Resampling of texts, unadjusted (22 combinations)", _cnt(R22, "meas")), ("Resampling of seeds and texts, unadjusted (22)", _cnt(R22, "meas_h")),
        ("Holm over the 44 comparisons in the 22 combinations (20,000 resamples)", _cnt(R22, "holm44")), ("As above, decisions near the threshold recomputed with 200,000 resamples", _cnt2(R44, "holm44_200k")),
        ("Holm over all 60 comparisons in the 30 combinations (unchanged with 200,000 resamples)", _cnt(RT, "holm60")),
        ("Seeds and texts resampled, Holm over the 44 comparisons", _cnt2(RJ44, "h_holm44")), ("Seeds and texts resampled, Holm over all 60 comparisons", _cnt2(RJ, "h_holm60")),
        ("Texts that fit into 128 tokens intact and stripped, unadjusted (22)", (int((TR5.lex_mix_lo > 0).sum()), int((TR5.lex_fold_lo > 0).sum()), int(((TR5.lex_mix_lo > 0) & (TR5.lex_fold_lo > 0)).sum())))]
rows = ["\\multicolumn{4}{l}{\\emph{A. Combinations in which the pooled lexicon is measurably more accurate than \\dots}} \\\\", " & mixed training & consistent stripping & both \\\\", "\\addlinespace[2pt]"]
rows += [f"{lab} & {a} & {b} & {c} \\\\" for lab, (a, b, c) in crit]
rows += ["\\addlinespace[4pt]", "\\multicolumn{4}{l}{\\emph{B. Holm decisions within a factor of three of their threshold: $p$ with 20,000 and with 200,000 resamples}} \\\\", " & $p$ (20,000) & $p$ (200,000) & threshold \\\\", "\\addlinespace[2pt]"]
FAM = {"30 losses": "Loss (30 tests)", "60 remedy contrasts": "Remedies (60)", "44 remedy contrasts": "Remedies (44)"}
for _, x in BL.iterrows():
    ctr = "" if not isinstance(x.contrast, str) else (", lexicon $-$ mixed" if x.contrast == "lexicon - mixed" else ", lexicon $-$ stripped")
    chg = " (decision changes)" if ((x.p20k <= x.threshold) != (x.p200k <= x.threshold)) else ""
    rows.append(f"{FAM[x.family]}: {NAME[x.lang]}, {x.model}{ctr}{chg} & {rd(x.p20k, 4)} & {rd(x.p200k, 5)} & {rd(x.threshold, 5)} \\\\")
rows += ["\\addlinespace[4pt]", "\\multicolumn{4}{l}{\\emph{C. Six minus three epochs of mixed training (percentage points, affected texts; Table~S28)}} \\\\", " & stripped text, texts & stripped text, seeds + texts & intact text, texts \\\\", "\\addlinespace[2pt]"]
for l in ("vi", "hu"):
    for m in MS:
        a_ = G5[(G5.lang == l) & (G5.model == m) & (G5.input == "r100")].iloc[0]; b_ = G5[(G5.lang == l) & (G5.model == m) & (G5.input == "r0")].iloc[0]
        rows.append(f"{NAME[l]}, {m} & {ci(a_['diff'], a_.lo, a_.hi, 2, True)} & {{\\scriptsize[{f(a_.h_lo, 2)}, {f(a_.h_hi, 2)}]}}" + ("$^{\\dagger}$" if a_.h_lo > 1e-9 or a_.h_hi < -1e-9 else "") + f" & {ci(b_['diff'], b_.lo, b_.hi, 2, True)} \\\\")
table("Comparisons of the remedies under stricter inference (first training run; exploratory). A: counts of combinations under each criterion. With seeds resampled, $p$-values come from the same 20,000 joint resamples as the intervals of Table~S4. The pooled lexicon is ahead of both training-side remedies under the strictest criterion for XLM-R on Vietnamese, Hungarian and Polish. Restored inputs were not re-tokenized, so the 128-token subset is defined by the intact and stripped lengths. B: Holm decisions whose $p$-value lies within a factor of three of its threshold, recomputed with 200,000 resamples (the first 20,000 are the same resamples); only the comparison of XLM-R on Slovak with consistent stripping changes, in the 44-test family. C: six-epoch minus three-epoch mixed training; the two schedules also differ in learning-rate trajectory, augmented exposures and checkpoints available for selection, so the difference is that of the schedule, not of the number of epochs alone." + ZNOTE,
      ["Criterion & \\multicolumn{3}{c}{} \\\\"], rows, "p{9.4cm} lll", size="\\scriptsize")
# S37 absolute accuracy regained, without selection by the observed loss
HS = pd.read_csv(f"{Y}/r5_absolute_summary.csv").set_index("subset")
SUBL = {"all 30": "All 30 combinations", "all 30 without Vietnamese": "All 27 European combinations", "22 measurable": "22 with a measurable loss", "22 measurable, European": "19 European with a measurable loss",
        "loss >= 1 point": "Loss of at least 1 point", "loss >= 1 point, European": "Loss of at least 1 point, European", "loss >= 2 points": "Loss of at least 2 points", "loss >= 2 points, European": "Loss of at least 2 points, European"}
RM = ["lexicon", "mixed", "stripping", "lex_train", "lex_full2"]
rows = ["\\multicolumn{7}{l}{\\emph{A. Median accuracy regained (percentage points)}} \\\\"] + [f"{SUBL[k]} & {int(HS.loc[k, 'n'])} & " + " & ".join(f(HS.loc[k, 'median_' + r], 2) for r in RM) + " \\\\" for k in SUBL]
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{B. Mean over languages of the mean over models (percentage points)}} \\\\"] + [f"{SUBL[k]} & {int(HS.loc[k, 'n'])} & " + " & ".join(f(HS.loc[k, 'langw_' + r], 2) for r in RM) + " \\\\" for k in ("all 30", "all 30 without Vietnamese", "loss >= 1 point, European")]
rows += ["\\addlinespace[4pt]", "\\multicolumn{7}{l}{\\emph{C. Median share of the loss regained (\\%)}} \\\\"] + [f"{SUBL[k]} & {int(HS.loc[k, 'n'])} & " + " & ".join(rd(HS.loc[k, 'share_' + r], 1) for r in RM) + " \\\\" for k in SUBL]
table("Accuracy regained on fully stripped text by each remedy (affected test texts), without and with selection by the observed loss. Run 1: pooled lexicon, mixed training and consistent stripping, each against the model fine-tuned on intact text of run 1. Run 2: training-only and pooled lexicon against the intact-regime model of run 2. Thresholds use the run-1 loss. Absolute differences are the primary measure of the comparison; shares are conditional summaries that weight a combination with a small loss as much as a Vietnamese one and can exceed 100\\% or fall below zero.",
      [" & & \\multicolumn{3}{c}{Run 1} & \\multicolumn{2}{c}{Run 2} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}", "Subset & $n$ & Pooled lexicon & Mixed & Stripping & Training-only lexicon & Pooled lexicon \\\\"], rows, "p{6.6cm} r rrr rr")
# S38 expected accuracy over mixtures of input conditions
IM = pd.read_csv(f"{Y}/r5_mixtures.csv"); IC5 = pd.read_csv(f"{Y}/r5_mixtures_contrasts.csv")
METH = ["none (run 2)", "strip-first lexicon (run 2)", "pass-through lexicon (run 2)", "pass-through training-only lexicon (run 2)", "mixed training (run 1)", "consistent stripping (run 1)"]
MX = [("1/0/0", "intact only"), ("0.9/0.05/0.05", "10\\% stripped"), ("0.5/0.25/0.25", "50\\% stripped"), ("0/0/1", "fully stripped")]
mt = IM.groupby(["lang", "mix", "method"]).acc.mean()
rows = []
for l in ORDER:
    for i, (mx, lab) in enumerate(MX):
        vals = [mt.loc[(l, mx, k)] for k in METH]; b = int(np.argmax(vals))
        rows.append((NAME[l] if i == 0 else "") + f" & {lab} & " + " & ".join(("\\textbf{" + rd(v, 1) + "}") if j == b else rd(v, 1) for j, v in enumerate(vals)) + " \\\\")
    if l != ORDER[-1]: rows.append("\\addlinespace[2pt]")
pc = lambda mx, c: IC5[(IC5.mix == mx) & (IC5.contrast == c)]
cn = "; ".join(f"{lab}, {int((pc(mx, 'pass-through pooled - none').lo > 0).sum())} and {int((pc(mx, 'pass-through pooled - none').hi < 0).sum())}" for mx, lab in MX[:2] + [("0.7/0.15/0.15", "30\\% stripped")] + MX[2:3])
table("Expected accuracy (\\%, all 2,000 test texts, mean over the three models) when the input is a mixture of intact text, text with half of its diacritic-bearing words stripped (removal rate 0.5) and fully stripped text; \\emph{10\\% stripped} means 90\\% intact, 5\\% half-stripped and 5\\% fully stripped, and \\emph{50\\% stripped} means 50\\%, 25\\% and 25\\%. Each value is the weighted mean of the accuracies on the three versions of the same texts. Highest value of a row in bold. Columns from run 2 and run 1 cross runs (Table~S31). Pass-through pipelines fill in only words without diacritics; on fully stripped text they equal the strip-first pipeline with the same lexicon. Partly stripped input other than rate 0.5 was not evaluated with every pipeline and is not interpolated. Pass-through pipeline with the pooled lexicon minus no remedy: number of the 30 combinations of language and model in which the difference is measurably above and measurably below zero: " + cn + ".",
      [" & & & \\multicolumn{3}{c}{Lexicon pipelines (run 2)} & \\multicolumn{2}{c}{Retraining (run 1)} \\\\", "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}", "Language & Input & None & Strip-first & Pass-through & Pass-through, training-only & Mixed & Stripping \\\\"], rows, "ll rrrrrr", size="\\scriptsize")
# S39 shape of the loss curve: r * loss(1) - loss(r)
CV = pd.read_csv(f"{Y}/r5_curvature.csv")
rows = []
for m in MS:
    rows.append(("Vietnamese" if m == MS[0] else "") + f" & {m} & " + " & ".join(ci(x.contrast, x.lo, x.hi, 2, True) for x in [CV[(CV.lang == "vi") & (CV.model == m) & (CV.rate == r_)].iloc[0] for r_ in (0.25, 0.5, 0.75)]) + " \\\\")
rows.append("\\addlinespace[2pt]")
for l in EU_ORDER:
    for i, m in enumerate(MS):
        xs = [CV[(CV.lang == l) & (CV.model == m) & (CV.rate == r_)].iloc[0] for r_ in (0.25, 0.5, 0.75)]
        rows.append((NAME[l] if i == 0 else "") + f" & {m}{'' if xs[0].measurable else '$^{\\circ}$'} & " + " & ".join(ci(x.contrast, x.lo, x.hi, 2, True) for x in xs) + " \\\\")
    if l != EU_ORDER[-1]: rows.append("\\addlinespace[2pt]")
e5 = CV[(CV.lang != "vi") & CV.measurable]
table("Shape of the loss curve (first run, models fine-tuned on intact text; percentage points, affected test texts): $r$ times the loss under complete removal minus the loss at removal rate $r$. A positive value means that the loss at $r$ is smaller than proportional, that is, the loss grows faster than in proportion to the rate. "
      f"In Vietnamese the contrast is positive and measurable at every rate for every model. In the 19 European combinations with a measurable loss ($^{{\\circ}}$: no measurable loss), it is measurable in {int((e5.lo > 0).sum())} of {len(e5)} combinations of model and rate (above zero) and below zero in {int((e5.hi < 0).sum())}, so these curves cannot be distinguished from proportional. Each text has one fixed mask, so the contrasts are conditional on these masks." + ZNOTE,
      ["Language & Model & \\multicolumn{1}{c}{$r=0.25$} & \\multicolumn{1}{c}{$r=0.5$} & \\multicolumn{1}{c}{$r=0.75$} \\\\"], rows, "ll lll", size="\\scriptsize")

NOTES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "supplementary_notes.tex")
notes = ("\n\\clearpage\n" + open(NOTES, encoding="utf-8").read()) if os.path.exists(NOTES) else ""
open(f"{PAPER}/supplement.tex", "w").write("\n".join(doc) + "\n" + "\n\\clearpage\n".join(S) + notes + "\n\\end{document}\n")
print("tablolar:", len(S))
