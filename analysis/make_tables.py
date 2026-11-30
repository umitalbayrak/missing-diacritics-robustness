"""Makale tablolarını LaTeX olarak üretir -> tex/tables.tex (her tablo ayrı \\newcommand değil, doğrudan ortam)."""
import pickle, numpy as np, pandas as pd
D = pickle.load(open("analysis/output/figdata.pkl", "rb"))
rem, sib, llm, st, sst = D["rem"], D["sib"], D["llm"], D["stats"].set_index("lang"), D["sibstats"].set_index("lang")
meta = pd.read_csv("results/main/data_meta.csv").set_index("lang")
# restoration accuracy: the lexicon-level measure of Supplementary Table S6 (case-free; the same as the measure on restored text in every language except Turkish)
s3 = pd.read_csv("results/second_run/ek3_stats_lang.csv").set_index("lang")
ORDER = ["vi", "cs", "hu", "sk", "tr", "pl", "sv", "fr", "es", "de"]
NAME = {"vi": "Vietnamese", "cs": "Czech", "hu": "Hungarian", "sk": "Slovak", "tr": "Turkish", "pl": "Polish", "sv": "Swedish", "fr": "French", "es": "Spanish", "de": "German", "yo": "Yoruba", "pl_tw": "Polish (tweets)"}
ENC = [("xlm-roberta-base", "XLM-R"), ("bert-base-multilingual-cased", "mBERT"), ("mdeberta-v3-base", "mDeBERTa")]
SRC = {"vi": ("UIT-VSFC~\\cite{nguyen2018uitvsfc}", "student feedback", "unspecified"), "cs": ("Mall.cz reviews~\\cite{habernal2013czech}", "product reviews", "CC BY-NC-SA 3.0$^{\\ddagger}$"),
       "hu": ("Twitter sentiment~\\cite{mozetic2016twitter}", "tweets", "CC BY-SA 4.0"), "sk": ("Twitter sentiment~\\cite{mozetic2016twitter}", "tweets", "CC BY-SA 4.0"),
       "tr": ("Turkish sentiment set~\\cite{winvoker_turkish}", "reviews, tweets", "CC BY-SA 4.0"), "pl": ("PolEmo 2.0~\\cite{kocon2019polemo}", "reviews", "CC BY-SA 4.0"),
       "sv": ("Twitter sentiment~\\cite{mozetic2016twitter}", "tweets", "CC BY-SA 4.0"), "fr": ("Allocin\\'e~\\cite{blard2020allocine}", "film reviews", "MIT"),
       "es": ("Twitter sentiment~\\cite{mozetic2016twitter}", "tweets", "CC BY-SA 4.0"), "de": ("Twitter sentiment~\\cite{mozetic2016twitter}", "tweets", "CC BY-SA 4.0"),
       "pl_tw": ("Twitter sentiment~\\cite{mozetic2016twitter}", "tweets", "CC BY-SA 4.0"), "yo": ("AfriSenti~\\cite{muhammad2023afrisenti}", "tweets", "CC BY 4.0")}
from decimal import Decimal, ROUND_HALF_UP
def r1(x): return str(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
f1 = lambda x: ("0.0" if abs(round(float(x), 6)) < 0.05 else r1(x)).replace("-", "$-$")
def bold(v):
    t = f1(v)                                   # sınıf dosyasındaki \textbf matematik kipini kaldırmıyor: eksi işareti dışarıda
    return ("$-$\\textbf{" + t[3:] + "}") if t.startswith("$-$") else "\\textbf{" + t + "}"
def ci(v, lo, hi): return f"{f1(v)}\\,{{\\scriptsize[{f1(lo)}, {f1(hi)}]}}"
def sgn(v): return ("+" if round(float(v), 6) >= 0.05 else "") + f1(v)
T = []
# ---------- Tablo 1: veri
r = ["\\begin{table*}[t]", "\\caption{Sentiment corpora. All splits are class-balanced (positive/negative) and disjoint; diacritic statistics refer to the test split. Restoration accuracy is the share of diacritic-bearing test words that the pooled unigram lexicon (training set and lexicon pool) restores correctly, counted on lowercased words (as in Supplementary Table~S6).}", "\\label{tab:data}", "\\centering\\small\\setlength{\\tabcolsep}{2.9pt}",
     "\\begin{tabular}{lllrrrrr}", "\\toprule",
     "Language & Source corpus & Domain & Train / val / test & \\multicolumn{1}{c}{Texts with} & \\multicolumn{1}{c}{Words with} & \\multicolumn{1}{c}{Words} & \\multicolumn{1}{c}{Restoration} \\\\",
     " & & & & \\multicolumn{1}{c}{diacritics (\\%)} & \\multicolumn{1}{c}{diacritics (\\%)} & \\multicolumn{1}{c}{per text} & \\multicolumn{1}{c}{accuracy (\\%)} \\\\", "\\midrule"]
for l in ORDER + ["pl_tw", "yo"]:
    if l == "pl_tw": r.append("\\midrule")
    m, s = meta.loc[l], st.loc[l]
    r.append(f"{NAME[l]} & {SRC[l][0]} & {SRC[l][1]} & {int(m.n_train):,} / {int(m.n_val):,} / {int(m.n_test):,} & {r1(s.test_pct_texts_with_diacritics)} & {r1(s.test_pct_words_with_diacritics)} & {r1(s.test_mean_words)} & {r1(s3.loc[l, 'word_acc_affected_full'] if l in s3.index else s.restore_word_acc_affected)} \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
T.append("\n".join(r))
# ---------- Tablo 2: ana sonuç (duygu)
r = ["\\begin{table*}[t]", "\\caption{Sentiment classification: accuracy on intact text and accuracy lost when all diacritics are removed (percentage points; mean of three seeds; 95\\% bootstrap interval in brackets). Computed on test texts that contain at least one diacritic. An endpoint printed as 0.0 is either a rounded value or exactly zero; an interval counts as excluding zero only if it lies strictly on one side of zero (decided on the unrounded values). The same intervals appear in Supplementary Tables~S3, S7 and~S13. Values are rounded half away from zero from unrounded values, so a value printed with two decimals elsewhere (e.g., 2.05) can appear here as 2.0 when its unrounded value is below 2.05.}", "\\label{tab:main}", "\\centering\\small",
     "\\begin{tabular}{l rl rl rl}", "\\toprule", " & \\multicolumn{2}{c}{XLM-R} & \\multicolumn{2}{c}{mBERT} & \\multicolumn{2}{c}{mDeBERTa} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "Language & Intact & \\multicolumn{1}{c}{Loss} & Intact & \\multicolumn{1}{c}{Loss} & Intact & \\multicolumn{1}{c}{Loss} \\\\", "\\midrule"]
for l in ORDER:
    cells = []
    for m, _ in ENC:
        x = rem[(rem.model == m) & (rem.lang == l)].iloc[0]; cells += [f"{r1(x.clean)}", ci(-x.stripped, -x.stripped_hi, -x.stripped_lo)]
    r.append(f"{NAME[l]} & " + " & ".join(cells) + " \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; T.append("\n".join(r))
# ---------- Tablo 3: çareler
r = ["\\begin{table*}[t]", "\\caption{Remedies on fully stripped test text: accuracy relative to intact text (percentage points; 0 means full recovery). \\emph{None}: model fine-tuned on intact text, no remedy; \\emph{Lex.}: input restored with the pooled unigram lexicon; \\emph{Mixed}: fine-tuned on a mixture of intact and stripped text; \\emph{Strip.}: fine-tuned and tested on stripped text. The remedy with the highest point estimate is in bold where the loss without a remedy differs from zero (95\\% interval); for mBERT on Hungarian, restoration leads consistent stripping by 0.06 points. Direct comparisons between the remedies are in Supplementary Table~S4.}", "\\label{tab:remedies}", "\\centering\\small",
     "\\begin{tabular}{l rrrr rrrr rrrr}", "\\toprule", " & \\multicolumn{4}{c}{XLM-R} & \\multicolumn{4}{c}{mBERT} & \\multicolumn{4}{c}{mDeBERTa} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
     "Language" + " & None & Lex. & Mixed & Strip." * 3 + " \\\\", "\\midrule"]
for l in ORDER:
    cells = []
    for m, _ in ENC:
        x = rem[(rem.model == m) & (rem.lang == l)].iloc[0]; vals = [x.restore, x.mixed, x.folded]; b = int(np.argmax(vals)) if x.stripped_hi < 0 else -1
        cells.append(f1(x.stripped)); cells += [bold(v) if k == b else f1(v) for k, v in enumerate(vals)]
    r.append(f"{NAME[l]} & " + " & ".join(cells) + " \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; T.append("\n".join(r))
# ---------- Tablo 4: paralel veri
r = ["\\begin{table*}[t]", "\\caption{Topic classification on multi-way parallel sentences (SIB-200): accuracy on intact text, accuracy lost under complete removal, and the accuracy regained (in points, not as a share of the loss) by restoring the input with the lexicon built from the sentiment corpus of the same language (cross-task lexicon). Percentage points; 95\\% bootstrap intervals in brackets. An endpoint printed as 0.0 is either a rounded value or exactly zero; an interval counts as excluding zero only if it lies strictly on one side of zero (decided on the unrounded values). Intervals for the accuracy regained are given in Supplementary Table~S30.}", "\\label{tab:parallel}", "\\centering\\footnotesize\\setlength{\\tabcolsep}{3.6pt}",
     "\\begin{tabular}{l r rlr rlr rlr}", "\\toprule", " & \\multicolumn{1}{c}{Words with} & \\multicolumn{3}{c}{XLM-R} & \\multicolumn{3}{c}{mBERT} & \\multicolumn{3}{c}{mDeBERTa} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
     "Language & \\multicolumn{1}{c}{diacritics (\\%)}" + " & Intact & \\multicolumn{1}{c}{Loss} & Regained" * 3 + " \\\\", "\\midrule"]
for l in ORDER:
    cells = [f"{r1(sst.loc[l, 'test_pct_words_with_diacritics'])}"]
    for m, _ in ENC:
        x = sib[(sib.model == m) & (sib.lang == l)].iloc[0]; cells += [f"{r1(x.clean)}", ci(x["drop"], x.lo, x.hi), sgn(x.restore_gain)]
    r.append(f"{NAME[l]} & " + " & ".join(cells) + " \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; T.append("\n".join(r))
# ---------- Tablo 5: büyük dil modelleri
r = ["\\begin{table*}[t]", "\\caption{Zero-shot classification with instruction-tuned LLMs: accuracy on intact text, accuracy lost under complete removal, and the accuracy regained (in points, not as a share of the loss) by lexicon restoration (pooled lexicon for sentiment, cross-task lexicon for topic). Percentage points; 95\\% bootstrap intervals in brackets. An endpoint printed as 0.0 is either a rounded value or exactly zero; an interval counts as excluding zero only if it lies strictly on one side of zero (decided on the unrounded values). Intervals for the accuracy regained are given in Supplementary Table~S30.}", "\\label{tab:llm}", "\\centering\\footnotesize\\setlength{\\tabcolsep}{1.9pt}",
     "\\begin{tabular}{l rlr rlr rlr rlr}", "\\toprule", " & \\multicolumn{6}{c}{Sentiment (user-generated text)} & \\multicolumn{6}{c}{Topic (parallel sentences)} \\\\", "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}",
     " & \\multicolumn{3}{c}{Qwen3-4B} & \\multicolumn{3}{c}{Qwen3-8B} & \\multicolumn{3}{c}{Qwen3-4B} & \\multicolumn{3}{c}{Qwen3-8B} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}",
     "Language" + " & Intact & \\multicolumn{1}{c}{Loss} & Reg." * 4 + " \\\\", "\\midrule"]
for l in ORDER:
    cells = []
    for task in ("sentiment", "topic"):
        for m in ("Qwen3-4B", "Qwen3-8B"):
            x = llm[(llm.task == task) & (llm.model == m) & (llm.lang == l)].iloc[0]; cells += [f"{r1(x.clean)}", ci(x["drop"], x.lo, x.hi), sgn(x.restore_gain)]
    r.append(f"{NAME[l]} & " + " & ".join(cells) + " \\\\")
r += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; T.append("\n".join(r))
# ---------- Tablo 6: ilgili çalışmalarla karşılaştırma
r = ["\\begin{table*}[t]", "\\caption{Closest prior work on diacritic removal and its downstream effect.}", "\\label{tab:related}", "\\centering\\footnotesize",
     "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.75cm} >{\\raggedright\\arraybackslash}p{1.9cm} >{\\raggedright\\arraybackslash}p{3.1cm} >{\\raggedright\\arraybackslash}p{2.7cm} >{\\raggedright\\arraybackslash}p{1.9cm} >{\\raggedright\\arraybackslash}p{2.8cm}}", "\\toprule",
     "Study & Languages & Models & Task evaluated & Removal levels & Remedies compared \\\\", "\\midrule",
     "Gorman and Pinter~\\cite{gorman2025diacritics} & several, case studies & various & several & full & none \\\\",
     "Cohen and Pinter~\\cite{cohen2026diacriticity} & 15 & restoration models & diacritic restoration & -- & -- \\\\",
     "Ha et al.~\\cite{ha2026vietnamese} & Vietnamese & four zero-shot decision models & classification, 12 datasets & full & none \\\\",
     "Yu et al.~\\cite{yu2026french} & French & six zero-shot LLMs & seven tasks & 5\\% and 10\\% of all words & input repair, calibration \\\\",
     "\\midrule",
     "This work & 10 + Yoruba & three fine-tuned encoders, two zero-shot LLMs & sentiment; topic on parallel data & 25, 50, 75, 100\\% of diacritic-bearing words & lexicon restoration, mixed training, consistent stripping \\\\",
     "\\bottomrule", "\\end{tabular}", "\\end{table*}"]; T.append("\n".join(r))
import os; os.makedirs("analysis/output/tex", exist_ok=True)
open("analysis/output/tex/tables.tex", "w", encoding="utf-8").write("\n\n".join(T) + "\n")
open("analysis/output/tex/preview.tex", "w", encoding="utf-8").write(r"""\documentclass[10pt,twocolumn]{article}
\usepackage[a4paper,margin=1.6cm]{geometry}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{mathptmx}\usepackage{booktabs,array}
\begin{document}\input{tables.tex}\end{document}
""")
print("tablo sayısı:", len(T))
