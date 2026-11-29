# Builds Tables 6 and 10 of the article and the supplementary tables (supplement.tex) from the outputs of reviewer_checks.py and second_run.py.
# Run from the repository root after those two scripts:  python analysis/supplementary_tables.py
import numpy as np, pandas as pd, os
from decimal import Decimal, ROUND_HALF_UP
Y = os.environ.get("OUT_DIR", "analysis/output"); PAPER = os.environ.get("PAPER_DIR", "analysis/output"); P3 = os.environ.get("RES_EK3", "results/second_run"); P = os.environ.get("RES_MAIN", "results/main")
ORDER = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]; MS = ["XLM-R", "mBERT", "mDeBERTa"]
NAME = {"vi": "Vietnamese", "cs": "Czech", "hu": "Hungarian", "sk": "Slovak", "tr": "Turkish", "pl": "Polish", "sv": "Swedish", "fr": "French", "es": "Spanish", "de": "German", "pl_tw": "Polish (tweets)", "yo": "Yoruba"}
def rd(x, k=1): return str(Decimal(repr(round(float(x), 6))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP))
def f(x, k=1):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "--"
    t = rd(x, k); t = t if float(t) != 0 else rd(0, k)
    return t.replace("-", "$-$")
def ci(v, lo, hi, k=1): return f"{f(v, k)}\\,{{\\scriptsize[{f(lo, k)}, {f(hi, k)}]}}"
T = pd.read_csv(f"{Y}/ek3_hucreler.csv"); C = pd.read_csv(f"{Y}/ek_careler.csv"); FU = pd.read_csv(f"{Y}/ek_tam_test.csv"); RG = pd.read_csv(f"{Y}/ek_baglanim.csv")
KR = pd.read_csv(f"{Y}/ek_kirpma.csv"); ND = pd.read_csv(f"{Y}/ek3_yakin_kopya.csv"); st = pd.read_csv(f"{P3}/ek3_stats_lang.csv").set_index("lang")
cell = lambda D, l, m: D[(D.lang == l) & (D.model == m)].iloc[0]

# ---------------- Makale tablosu: sözlük kaynağı ----------------
r = ["\\begin{table*}[t]",
     "\\caption{\\textbf{Source of the restoration lexicon (second training run). \\emph{Pool}: lexicon built from the training set and the lexicon pool, as in Table~\\ref{tab:remedies}; \\emph{Train}: lexicon built from the 6,000 training texts alone, with the same rule. Entries and word-level restoration accuracy on the test set are given for both. For each model: accuracy lost under complete removal and accuracy regained by restoring the input (percentage points, affected test texts). $^{\\dagger}$: the two lexicons differ measurably (95\\% interval).}}",
     "\\label{tab:lexsrc}", "\\centering\\small\\setlength{\\tabcolsep}{3.6pt}", "\\begin{tabular}{l rr rr rrl rrl rrl}", "\\toprule",
     " & \\multicolumn{2}{c}{Entries} & \\multicolumn{2}{c}{Word acc. (\\%)} & \\multicolumn{3}{c}{XLM-R} & \\multicolumn{3}{c}{mBERT} & \\multicolumn{3}{c}{mDeBERTa} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\\cmidrule(lr){12-14}",
     "Language & Pool & Train & Pool & Train" + " & Loss & Pool & \\multicolumn{1}{c}{Train}" * 3 + " \\\\", "\\midrule"]
for l in ORDER:
    s = st.loc[l]; cells = [f"{int(s.lexicon_full):,}", f"{int(s.lexicon_train):,}", rd(s.word_acc_affected_full), rd(s.word_acc_affected_train)]
    for m in MS:
        x = cell(T, l, m); dag = "$^{\\dagger}$" if (x.d_train_full_hi < 0 or x.d_train_full_lo > 0) else ""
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
table("Accuracy on the affected test texts (\\%, mean of three seeds) by training regime, and standard deviation across seeds (percentage points). \\emph{Mixed, intact}: model fine-tuned on mixed text, tested on intact text. \\emph{Stripped}: model fine-tuned and tested on stripped text.",
      ["Language & Model & Intact & Mixed, intact & Stripped & SD intact & SD stripped test & SD loss \\\\"],
      grid(lambda l, m: " & ".join(f(cell(FU, l, m)[c], k) for c, k in (("aff_intact", 1), ("aff_mix_intact", 1), ("aff_fold", 1), ("sd_intact", 2), ("sd_strip", 2), ("sd_loss", 2)))), "ll rrr rrr")
# S2
table("All 2,000 test texts: accuracy and macro-averaged F1 score (\\%, mean of three seeds). \\emph{Intact} and \\emph{Stripped}: model fine-tuned on intact text, tested on intact and on fully stripped text; \\emph{Lex.}: stripped text restored with the pooled lexicon; \\emph{Mixed}: model fine-tuned on mixed text, stripped test text; \\emph{Strip.}: model fine-tuned and tested on stripped text.",
      [" & & \\multicolumn{5}{c}{Accuracy} & \\multicolumn{5}{c}{Macro-F1} \\\\", "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}", "Language & Model" + " & Intact & Stripped & Lex. & Mixed & Strip." * 2 + " \\\\"],
      grid(lambda l, m: " & ".join(f(cell(FU, l, m)[c]) for c in ("acc_intact", "acc_strip", "acc_lex", "acc_mix", "acc_fold", "f1_intact", "f1_strip", "f1_lex", "f1_mix", "f1_fold"))), "ll rrrrr rrrrr")
# S3
table("Remedies on fully stripped text (affected test texts, first training run): accuracy lost without a remedy, accuracy regained by each remedy with 95\\% bootstrap interval (percentage points, 20,000 resamples of test texts), and share of the loss regained (\\%). Shares are not meaningful where the loss is not measurable.",
      ["Language & Model & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Lexicon} & \\multicolumn{1}{c}{Mixed} & \\multicolumn{1}{c}{Stripped} & \\multicolumn{3}{c}{Share regained (\\%)} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.loss, x.loss_lo, x.loss_hi, 2), ci(x.gain_lex, x.gain_lex_lo, x.gain_lex_hi, 2), ci(x.gain_mix, x.gain_mix_lo, x.gain_mix_hi, 2), ci(x.gain_fold, x.gain_fold_lo, x.gain_fold_hi, 2)] +
                                              [f(x[c]) if x.sig else "--" for c in ("share_lex", "share_mix", "share_fold")]))(cell(C, l, m))), "ll llll rrr")
# S4
table("Paired differences between remedies on fully stripped text (percentage points, affected test texts, first training run). First interval: resampling of test texts; second interval: resampling of seeds and test texts.",
      ["Language & Model & \\multicolumn{1}{c}{Lexicon $-$ mixed} & \\multicolumn{1}{c}{seeds + texts} & \\multicolumn{1}{c}{Lexicon $-$ stripped} & \\multicolumn{1}{c}{seeds + texts} & \\multicolumn{1}{c}{Mixed $-$ stripped} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.d_lex_mix, x.d_lex_mix_lo, x.d_lex_mix_hi, 2), f"{{\\scriptsize[{f(x.d_lex_mix_hlo, 2)}, {f(x.d_lex_mix_hhi, 2)}]}}", ci(x.d_lex_fold, x.d_lex_fold_lo, x.d_lex_fold_hi, 2),
                                               f"{{\\scriptsize[{f(x.d_lex_fold_hlo, 2)}, {f(x.d_lex_fold_hhi, 2)}]}}", ci(x.d_mix_fold, x.d_mix_fold_lo, x.d_mix_fold_hi, 2)]))(cell(C, l, m))), "ll lllll")
# S5
table("Effect of the remedies on intact text (percentage points, affected test texts, first training run): model fine-tuned on mixed text minus model fine-tuned on intact text; restoration pipeline (strip, then restore) applied to intact text minus no pipeline; model fine-tuned and tested on stripped text minus model fine-tuned and tested on intact text. Last columns: two-sided bootstrap $p$-value of the accuracy loss and whether it remains significant under Holm's procedure over the 30 tests.",
      ["Language & Model & \\multicolumn{1}{c}{Mixed training} & \\multicolumn{1}{c}{Restoration pipeline} & \\multicolumn{1}{c}{Consistent stripping} & $p$ (loss) & Holm \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.mix_intact, x.mix_intact_lo, x.mix_intact_hi, 2), ci(x.lex_intact, x.lex_intact_lo, x.lex_intact_hi, 2), ci(x.fold_intact, x.fold_intact_lo, x.fold_intact_hi, 2),
                                               ("$<$0.0001" if x.p <= 1 / 20000 + 1e-12 else rd(x.p, 4)), "yes" if x.holm else "no"]))(cell(C, l, m))), "ll lll rc")
# S6
rows = []
for l in ORDER + ["pl_tw"]:
    s = st.loc[l]
    rows.append(f"{NAME[l]} & {int(s.n_pool):,} & {int(s.lexicon_full):,} & {int(s.lexicon_train):,} & {int(s.lexicon_train1):,} & " + " & ".join(rd(s[c]) for c in (
        "word_acc_affected_full", "word_acc_affected_train", "word_acc_affected_train1", "coverage_affected_full", "coverage_affected_train", "damage_unaffected_full", "damage_unaffected_train")) + f" & {rd(s['pct_test_sim_train_ge_0.8'])} & {rd(s['pct_test_sim_pool_ge_0.8'])} \\\\")
table("Restoration lexicons. \\emph{Pool}: training set and lexicon pool, forms that occur at least twice; \\emph{Train}: training set only, at least twice; \\emph{Train-1}: training set only, at least once. Word accuracy: share of diacritic-bearing test words restored to their original form; coverage: share whose stripped form is in the lexicon; altered: share of test words without diacritics that the lexicon changes. Last columns: share of test texts whose most similar training or pool text has a cosine similarity of at least 0.8 (word unigrams and bigrams, TF-IDF, after case folding and stripping).",
      [" & Pool & \\multicolumn{3}{c}{Entries} & \\multicolumn{3}{c}{Word accuracy (\\%)} & \\multicolumn{2}{c}{Coverage (\\%)} & \\multicolumn{2}{c}{Altered (\\%)} & \\multicolumn{2}{c}{Near-duplicates (\\%)} \\\\",
       "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-14}", "Language & texts & Pool & Train & Train-1 & Pool & Train & Train-1 & Pool & Train & Pool & Train & train & pool \\\\"], rows, "l r rrr rrr rr rr rr")
# S7
table("Second training run (same data, settings and seeds; different hardware): accuracy loss in the first and second run, and accuracy regained on fully stripped text with the three lexicons of Table~S6 (percentage points, affected test texts; 95\\% bootstrap intervals). Last column: training-only lexicon minus pooled lexicon.",
      ["Language & Model & Loss, run 1 & \\multicolumn{1}{c}{Loss, run 2} & \\multicolumn{1}{c}{Pool} & \\multicolumn{1}{c}{Train} & \\multicolumn{1}{c}{Train-1} & \\multicolumn{1}{c}{Train $-$ pool} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([f(x.loss_old, 2), ci(x.loss_new, x.loss_new_lo, x.loss_new_hi, 2), ci(x.g_full, x.g_full_lo, x.g_full_hi, 2), ci(x.g_train, x.g_train_lo, x.g_train_hi, 2), ci(x.g_train1, x.g_train1_lo, x.g_train1_hi, 2),
                                               ci(x.d_train_full, x.d_train_full_lo, x.d_train_full_hi, 2)]))(cell(T, l, m))), "ll rlllll")
# S8
table("Restoration applied to text that still carries diacritics (second training run; change in accuracy in percentage points, affected test texts). \\emph{Strip-first}: the text is stripped completely and then restored; \\emph{pass-through}: words that carry a diacritic are left untouched and only the remaining words are looked up. Left: intact text. Right: text in which half of the diacritic-bearing words have been stripped; loss without a remedy and accuracy regained.",
      [" & & \\multicolumn{2}{c}{Intact text} & \\multicolumn{3}{c}{Half of the diacritic-bearing words stripped} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
       "Language & Model & \\multicolumn{1}{c}{Strip-first} & \\multicolumn{1}{c}{Pass-through} & \\multicolumn{1}{c}{Loss} & \\multicolumn{1}{c}{Strip-first} & \\multicolumn{1}{c}{Pass-through} \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([ci(x.int_restore, x.int_restore_lo, x.int_restore_hi, 2), ci(x.int_pass, x.int_pass_lo, x.int_pass_hi, 2), ci(x.h_loss, x.h_loss_lo, x.h_loss_hi, 2), ci(x.h_restore, x.h_restore_lo, x.h_restore_hi, 2),
                                               ci(x.h_pass, x.h_pass_lo, x.h_pass_hi, 2)]))(cell(T, l, m))), "ll lllll")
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
table("Near-duplicate check: accuracy loss (first run) on the affected test texts, and on those whose most similar training text has a cosine similarity below 0.8; accuracy regained with the pooled lexicon (first run) and with the training-only lexicon (second run), on all affected texts and on those that also have no pool text with a similarity of 0.8 or more.",
      ["Language & Model & Excluded (train) & Loss, all & \\multicolumn{1}{c}{Loss, filtered} & Excluded (pool) & Pool lex., all & \\multicolumn{1}{c}{Pool lex., filtered} & Train lex., all & Train lex., filtered \\\\"],
      grid(lambda l, m: (lambda x: " & ".join([str(int(x.drop_train)), f(x.loss, 2), ci(x.loss_excl, x.lo, x.hi, 2), str(int(x.drop_pool)), f(x.gain, 2), ci(x.gain_excl, x.g_lo, x.g_hi, 2), f(x.gain_train, 2), f(x.gain_train_excl, 2)]))(cell(ND, l, m))), "ll rrl rrl rr")
doc = ["\\documentclass[10pt,a4paper]{article}", "\\usepackage[margin=1.6cm,landscape]{geometry}", "\\usepackage[T1]{fontenc}", "\\usepackage{booktabs,array,caption}", "\\captionsetup{font=small,labelfont=bf,labelsep=period}",
       "\\renewcommand{\\thetable}{S\\arabic{table}}", "\\pagestyle{plain}", "\\begin{document}",
       "\\begin{center}{\\Large\\bfseries Supplementary Tables}\\\\[4pt]{\\large Missing Diacritics in User-Generated Text: A Cross-Lingual Robustness Study of Multilingual Sentiment Classifiers and Low-Cost Remedies}\\\\[4pt]\\\"Umit Albayrak\\end{center}",
       "\\noindent All tables are produced by the scripts in the \\texttt{analysis} folder of the code repository from the per-item predictions stored there. Unless noted otherwise, values are means over three random seeds on the affected test texts (texts with at least one diacritic-bearing word), and intervals are 95\\% paired bootstrap intervals over test texts.\\clearpage"]
open(f"{PAPER}/supplement.tex", "w").write("\n".join(doc) + "\n" + "\n\\clearpage\n".join(S) + "\n\\end{document}\n")
print("tablolar:", len(S))
