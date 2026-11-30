# Missing Diacritics in User-Generated Text

Code, split identifiers and text-free results for the article

> Ü. Albayrak, "Missing Diacritics in User-Generated Text: A Cross-Lingual Robustness Study of Multilingual Sentiment Classifiers and Low-Cost Remedies," submitted to *IEEE Access*, 2027.

The study fine-tunes multilingual encoders (XLM-R, mBERT, mDeBERTa) for binary sentiment classification on user-generated text in ten Latin-script languages (Vietnamese, Czech, Hungarian, Slovak, Turkish, Polish, Swedish, French, Spanish, German), removes a controlled share of diacritics from the test text, and compares three low-cost remedies: lexicon-based restoration of the input, fine-tuning on mixed text, and consistent stripping. Supplementary experiments use multi-way parallel topic data (SIB-200), two zero-shot LLMs (Qwen3-4B and Qwen3-8B), Vietnamese-specific encoders (PhoBERT, ViSoBERT) and two control corpora (Polish tweets, Yoruba tweets). A second training run of the reference configuration evaluates variants of the restoration step (lexicon built from the training texts alone, pass-through restoration, a lexicon from another domain) and separates tone marks from segmental marks in Vietnamese. A Turkish rerun measures the effect of correcting the restoration of the dotted capital İ.

**No text from any corpus is redistributed in this repository.** It contains code, model predictions, aggregate statistics and hashed text identifiers only.

## Contents

| Path | What it contains |
|---|---|
| `notebooks/01_main_experiment.ipynb` | Data download and cleaning, splits, diacritic removal, restoration lexicon, 288 fine-tuning runs, test conditions, statistics |
| `notebooks/02_parallel_data_and_llms.ipynb` | SIB-200 parallel topic classification (93 runs) and zero-shot evaluation of two Qwen3 models (42 jobs) |
| `notebooks/03_vietnamese_models_and_split_ids.ipynb` | PhoBERT and ViSoBERT on Vietnamese (12 runs); export of the split identifiers |
| `notebooks/04_second_run_and_restoration_variants.ipynb` | Second training run of the intact regime (93 runs) with additional test conditions; text statistics computed without exporting text (Unicode normalization, 128-token window, near-duplicates, lexicon accuracy, Vietnamese tone placement and word segmentation) |
| `notebooks/05_turkish_casing_and_text_audits.ipynb` | Turkish models of the intact regime trained again (sentiment and topic, 18 runs) and tested with the original and the corrected restoration of the dotted capital İ; text audits without exporting text (overlap between lexicon sources and other test sets, near-duplicates within test sets, input lengths for the LLM limit) |
| `notebooks/06_mixed_training_longer_schedule.ipynb` | Mixed training repeated with six instead of three epochs for Vietnamese and Hungarian (18 runs), with test accuracy after every epoch |
| `analysis/` | Scripts that produce every table, figure and number in the article from `results/` |
| `results/main/` | Per-run scores (`results.csv`), per-item predictions (`preds/*.npz`), language and tokenizer statistics, text-level features |
| `results/supplementary/` | SIB-200 and LLM scores and predictions |
| `results/vietnamese_models/` | PhoBERT and ViSoBERT scores and predictions |
| `results/second_run/` | Scores, per-item predictions and class probabilities of the second run; per-text numeric features; language-level and tokenizer-level statistics; package versions (`ek3_environment.csv`) |
| `results/turkish_rerun/` | Scores and per-item predictions of the Turkish rerun (notebook 05) and the text audits |
| `results/mixed_training_long/` | Scores and per-item predictions (every epoch) of the six-epoch mixed training (notebook 06) |
| `paper/supplementary_tables.pdf` | Supplementary Tables S1-S39 and Supplementary Notes 1-5 |
| `split_ids/<lang>.csv` | For each training, validation and test text: split, label, and the first 20 hexadecimal digits of the SHA-256 digest of its NFC-normalized text |

The notebooks were written for Google Colab; their comments and messages are in Turkish, while all code identifiers, file names and outputs are in English.

## Reproducing the experiments

1. Open `notebooks/01_main_experiment.ipynb` in Google Colab with a GPU runtime. Store a Hugging Face access token as the Colab secret `HF_TOKEN` (needed for some dataset downloads). Run all cells. The notebook downloads the corpora from their original sources, builds the splits with a fixed seed (13), and resumes where it stopped if the session ends. The main grid took about 17 hours on an NVIDIA L4 GPU.
2. Run notebooks 02, 03 and 04 in the same Google Drive account; they reuse the data folder created in step 1. Model weights are not stored by notebook 01, which is why notebook 04 trains the models of the intact regime again; with the same seeds it reproduced the predictions of the first run exactly in 19 of 30 language-model combinations on different hardware.
3. To check that your splits match ours, compare the digests in `split_ids/` with those of your own split files (the last section of notebook 03 computes them).

Seeds were 13, 42 and 7 for model training. Results can differ slightly across GPU types and library versions; the article reports means over the three seeds with bootstrap intervals.

## Reproducing the tables, figures and numbers

Python 3.10 or later with `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels` and `scikit-learn`. Run the scripts **from the repository root**:

```bash
python analysis/reviewer_checks.py > analysis/output/reviewer_checks.txt            # harmful-change regression, truncation, pairwise remedy comparisons, full-test metrics
python analysis/second_run.py > analysis/output/second_run.txt                      # second run: lexicon source, pass-through restoration, Vietnamese mark layers, near-duplicates
python analysis/second_review_checks.py > analysis/output/second_review_checks.txt  # loss tests (one set of 20,000 resamples for intervals, p-values and Holm), remedies across runs, parallel-data subsets, correlations, regression specifications, controls
python analysis/turkish_rerun.py > analysis/output/turkish_rerun.txt                # Turkish rerun with the corrected capital I (notebook 05)
python analysis/mixed_training_long.py > analysis/output/mixed_training_long.txt    # six-epoch mixed training (notebook 06)
python analysis/vietnamese_models.py > analysis/output/vietnamese_models.txt        # Vietnamese-specific encoders
python analysis/fourth_review_checks.py > analysis/output/fourth_review_checks.txt  # 60-comparison Holm, drift between runs, six-epoch seeds and rate 0.5, regained intervals (Tables 7-9), all-text losses and F1, restoration errors, leave-one-language-out regression, truncation, cleaning flow
python analysis/fifth_review_checks.py > analysis/output/fifth_review_checks.txt    # PhoBERT vs mDeBERTa on SIB-200, positive-class shares, Yoruba topic results, shares regained; Holm with seeds resampled, borderline decisions with 200,000 resamples, absolute gains, input mixtures, loss-curve shape, truncation subset for the remedies, capped predicted probabilities, Table S27 check
python analysis/fig_data.py            # collects results into analysis/output/figdata.pkl (needs the loss tests above)
python analysis/fig0_overview.py       # Fig. 1 (study design)
python analysis/fig1_loss.py           # Fig. 2
python analysis/fig2_dose.py           # Fig. 3
python analysis/fig3_remedy.py         # Fig. 4
python analysis/fig4_density.py        # Fig. 5 (exact permutation p-values from second_review_checks.py)
python analysis/fig5_tokens.py         # Fig. 6
python analysis/make_tables.py         # data, main, remedies, parallel-data and LLM tables (LaTeX) in analysis/output/tex/
python analysis/supplementary_tables.py   # Tables 6 and 10 and supplement.tex (tables S1-S39 and the notes in supplementary_notes.tex)
```

Every bootstrap interval and bootstrap p-value comes from one function, `analysis/bootlib.py`, with 20,000 resamples and no exception. Its random generator is seeded from the per-text differences being resampled, so the same quantity gets the same interval in every script and table, whatever the order of the calls. The interval runs from the 500th smallest to the 500th largest resampled mean, and the two-sided p-value counts ties at zero in both tails, so that an interval excludes zero exactly when p < 0.05. The p-value has a floor of 1/20,000 and a ceiling of 1. Holm decisions whose p-value lies within a factor of three of its threshold are also recomputed with 200,000 resamples (Table S36). The exact permutation tests of the rank correlations, the sign-flip test and the regressions (standard errors clustered by text) are separate procedures and do not use `bootlib.py`. The scripts take a few minutes each (`reviewer_checks.py` and `second_review_checks.py` about ten). `facts.py` and `robustness_checks.py` belong to an earlier version of the analysis and are kept for reference only.

The figures use the Liberation Sans and Liberation Serif fonts (metric-compatible with Arial and Times New Roman). All bootstrap computations are deterministic (generators seeded from the data, see `bootlib.py`).

## Data sources and licenses

The corpora are downloaded from their original distributors and remain subject to their own licenses. Please cite the original authors when you use them.

| Language | Corpus | License as stated by the distributor |
|---|---|---|
| Vietnamese | UIT-VSFC (Nguyen et al., KSE 2018) | not specified on the Hugging Face card; used for research with attribution |
| Czech | Mall.cz product reviews (Habernal et al., WASSA 2013), via the MMS collection | CC BY-NC-SA (most likely 3.0; not stated separately for this subset) |
| Turkish | Turkish Sentiment Analysis Dataset (winvoker, Hugging Face), positive and negative rows | CC BY-SA 4.0 |
| Hungarian, Slovak, Swedish, Spanish, German; Polish tweets | Twitter sentiment corpus (Mozetič et al., PLoS ONE 2016), via the MMS collection | CC BY-SA 4.0 |
| Polish reviews | PolEmo 2.0 (Kocoń et al., CoNLL 2019), via the MMS collection | CC BY-SA 4.0 |
| French | Allociné reviews (Blard, 2020) | MIT |
| Yoruba | AfriSenti (Muhammad et al., EMNLP 2023) | CC BY 4.0 |
| — | MMS multilingual sentiment collection (Augustyniak et al., NeurIPS 2023) | CC BY-NC 4.0 (packaging) |
| 10 languages + Yoruba | SIB-200 (Adelani et al., EACL 2024), built on Flores-200 | CC BY-SA 4.0 |
| — | Qwen3-4B, Qwen3-8B | Apache 2.0 |
| — | PhoBERT base v2 | AGPL-3.0 |
| — | ViSoBERT | released for research purposes |

The prediction files in `results/` contain the gold labels of the test sets (needed to recompute every interval). These label vectors are derived from the corpora above and are shared for non-commercial research under the same terms as their sources.

## License

The code in `notebooks/` and `analysis/` is released under the MIT License (see `LICENSE`). The derived results in `results/` and `split_ids/` are released under CC BY 4.0, subject to the source licenses noted above.

## Citation

If you use this repository, please cite the article (see `CITATION.cff`). The archived release has a DOI on Zenodo.

## Use of generative AI

Generative artificial intelligence (Claude, Anthropic; Claude Fable 5.2 and Claude Opus 5.5) was used extensively in this work, under the direction and supervision of the author: in planning the experiments, in writing and testing the code for the experiments and the analysis, in preparing all figures and tables, and in drafting and editing the text of the article. Three further systems, used through their chat interfaces in November 2026, reviewed four drafts critically before submission: ChatGPT (OpenAI; GPT-6, highest reasoning setting), Gemini (Google; the model labelled 4 Neon in the Gemini app, high reasoning setting) and Claude (Anthropic; Claude Opus 5.5); they produced review reports only, and every change made in response to them was checked by the author against the stored predictions and the cited sources; every number in the article and its supplement is produced by the analysis scripts of this repository from the stored predictions; the notebooks and scripts that mention a "review" refer to these checks. The author defined the research goal, decided on the design and scope of the study, ran all experiments, verified the results, the references and the text, and takes full responsibility for the content. The same statement appears in the Acknowledgment section of the article.
