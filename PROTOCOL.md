# Study protocol (written 30 December 2026, before any assurance experiment was run)

This is an internal plan, not a public pre-registration. Deviations are listed at the end.

**Question.** When a decision threshold is set to reach a target sensitivity on a small breast-lesion dataset,
how often does the deployed classifier reach that target, and what does a real guarantee cost?

**Data.** WDBC (569, 212 malignant, 30 features); original Wisconsin (699 rows, 241 malignant, 9 features, grouped by
sample code); mammographic masses, KEEL complete cases (830, 403 malignant; age, shape, margin, density).
The BI-RADS assessment is *not* a predictor. It is kept as a clinical comparator.

**Models.** LR, RBF-SVM, kNN, RF, GB, MLP with the fixed settings of `wdbc/models.py::fixed_models`; the repository's
Keras DNN with fewer repeats. SVM uses its decision function (thresholds only need ranks).

**Threshold rules.** With n calibration positives, the threshold is the (k+1)-th smallest positive score, so k are missed.
* Empirical: k = floor(n(1-s)).
* Conformal (expected sensitivity >= s): k+1 = floor((n+1)(1-s)).
* Assured (Neyman-Pearson; sensitivity >= s with probability >= 1-delta): largest k with P(Bin(n,1-s) <= k) <= delta.
* If no k qualifies the rule is reported as infeasible (threshold minus infinity, everyone flagged).
* Reference: default 0.5 (SVM: decision value 0).

**Calibration scores.** (a) resubstitution; (b) split: 40% of development data held out, model fitted on 60%;
(c) cross-fitted: 5-fold out-of-fold scores, model refitted on all development data.

**Targets.** s = 0.90, 0.95 (primary), 0.98; delta = 0.05.

**Study 1, real data.** 200 random stratified (grouped where needed) 75/25 development/test splits. DNN: 30 splits.
Outcomes: test sensitivity, shortfall (test sensitivity < s), specificity, against the beta-binomial prediction.

**Study 2, known truth.** Class-conditional Gaussian-copula populations fitted to each dataset. Development sets with
30, 60, 150, 300, 600 and 1200 positives at the original class ratio; 300 replicates; LR, SVM, RF.
Primary outcome: proportion of replicates whose population sensitivity is below s.

**Study 3, choosing a model.** 100 random divisions of each dataset into disjoint halves; all six models assessed by 5-fold
CV in each half. Outcome: how often both halves name the same best model, by accuracy, AUC and specificity at 95% sensitivity.
Patients needed for 80% power to separate two models, from paired disagreement (McNemar).

**Study 4, model or rule?** Share of variation in test sensitivity and specificity explained by model, threshold rule and split.

**Deviations and additions.**
1. The first DNN run stopped on programming errors before producing results. It was rerun with the same design after they were fixed.
2. Study 5 (hyperparameter tuning inside every fit; future cancers shifted towards benign values) and the paired comparison of
   logistic regression with the other models were added after Studies 1 to 3 had been seen. They are exploratory.

---

# Part 2 (written 31 December 2026, about 00:12 IST, before Studies 6 to 8 were run)

Studies 6 to 8 were planned after the results of Studies 1 to 5 were known. Study 5 had shown that assurance is lost when
future cancers differ, so these studies ask what can be done about it and whether published studies have enough cancers.

**Margin rule.** Let D = sup_t [F_future(t) - F_calibration(t)] for the scores of cancers. Sensitivity at any threshold falls
by at most D. Assuring s + e on calibration cancers therefore assures s in future patients whenever D <= e. It is impossible if s + e >= 1.

**Study 6, change in patients, known truth.** The populations of Study 2; LR and RF; 300 and 600 development cancers; future
cancers moved 0, 5, 10 and 20% of the way to the benign mean; 95% target; 300 replicates; cross-fitted scores.
(a) Assured rule with margins 0, 1, 2, 3 and 4%. (b) Model kept fixed, threshold reset by the assured rule on 60, 100, 150 or
300 cancers from the new population. Outcomes: share of runs with true sensitivity < 95%, specificity, and D. Expected:
(a) at most about 5% failures where D <= margin; (b) at most 5% at every shift.

**Study 7, later patients, real data.** The original Wisconsin data arrived in dated groups. Development: group 1 (January 1989,
rows 1 to 367). Test: groups 2 to 8 (October 1989 to November 1991), without rows whose sample code occurs in group 1.
Six scikit-learn models, three rules, cross-fitted and training scores, 50 cross-fitting seeds; margins 0 and 2%.
Outcomes: sensitivity and specificity in later patients, and D. One dataset, so descriptive.

**Study 8, published studies.** All PubMed records returned on 31 December 2026 (IST) by one fixed query (in
`experiments/study8_query.txt`), publication date 2025/01/01 to 2026/12/30. Include: original studies that report the sensitivity of
an AI, machine-learning or radiomics model for telling malignant from benign breast lesions (or cancer from no cancer) in patients not used
for fitting. Evaluation set: external test set if there is one (largest if several), else internal test or validation set, else
cross-validation. Model: the one the authors present as main or best. Record: cancers in that set, sensitivity,
whether an interval for sensitivity is given, how the threshold was chosen.
Outcomes: share reporting the number of cancers; share with at least 59; exact one-sided 95% lower limit of
sensitivity; for claims of at least 90%, whether the limit reaches 90%. Extraction by a language model, single pass;
the authors must check it before submission.

**Additions after Part 2 was written (31 December 2026, about 00:20 IST).** Formal statements with proofs (Additional file 2), a script that checks
each of them numerically (`experiments/verify_proofs.py`), and planning tables for the chance of certifying a target and for several subgroups.
In Study 8, whether a sensitivity value was found decided inclusion; records with none were excluded and are listed with the reason.
Full texts were searched by keyword and the matching passages read; they were not read from start to end.
In Study 6 the worst-case loss D after a 5% or 10% shift exceeded every margin tested, so the planned check "at most 5% failures where D <= margin"
applies almost only to runs without a shift (0.5% failures in 21,113 runs). Results for D above the margin are reported as observed, without a guarantee.

---

# Part 3 (written 31 December 2026, 01:11 IST, before Studies 9 to 12 were run and before any CMMD data were seen)

Reason: the main gap left by parts 1 and 2 was data from other hospitals. The case tables of CBIS-DDSM (United States; TCIA,
doi 10.7937/K9/TCIA.2016.7O02S9CY) hold the reader's description of 1,005 mass lesions (462 malignant) and 1,045 calcification
lesions (381 malignant) in 1,566 patients. When this was written only counts of rows, categories and labels had been looked at.

**CBIS-DDSM coding.** One record per lesion (patient, breast, lesion number). With two views, the more suspicious category of each
descriptor is kept. Malignant: MALIGNANT in any view. Mass shape: round 1, oval 2, lobulated 3, irregular or architectural distortion 4.
Margin: circumscribed 1, microlobulated 2, obscured 3, ill-defined 4, spiculated 5 (same order as the German mammographic mass data).
Other values are missing and are replaced by the training median. BI-RADS assessment is a reader's judgement and is used only in a
secondary "reader-assisted" model. All splits are by patient.

**Study 9a.** Study 1 repeated on two more datasets, CBIS masses (shape, margin, breast density, subtlety) and CBIS calcifications
(indicators of each type and distribution, breast density, subtlety): 200 splits, six models, same rules and score sources.
**Study 9b, another country.** Model and threshold from the German data (403 cancers; shape and margin; secondary: plus BI-RADS), tested unchanged on all
CBIS masses, and the reverse. Six models, 50 cross-fitting seeds, margins 0 to 4 points. Outcomes: sensitivity, specificity, D.
**Study 9c, local reset on real patients.** The German model is kept fixed and the threshold is reset by each rule on m = 59, 100, 150 or 200 cancers
from randomly chosen CBIS patients (one lesion each), 2,000 draws; tested on the cancers of all other patients. The share of draws below 95% is compared with the
beta-binomial prediction. Expected: at or below the prediction (ties can only lower it).
**Study 9d, counting images.** As 9c with the logistic model fitted to single views, comparing m images from m patients with m images from m/2 patients
(two views each) treated as independent. Expected: more failures than nominal when images are counted.
**Study 10, can accuracy be raised?** Five datasets; 10 repeats of 5-fold cross-validation (by patient or sample code). Fixed logistic regression against tuned logistic
regression, SVM, random forest, gradient boosting, their average, and a stacked model. Tuning by 3-fold cross-validation inside the training part only.
Outcomes: accuracy, AUC, Brier score, sensitivity and specificity at the assured 95% threshold. Corrected t-test, Holm within dataset. Whatever the result, all models are reported.
**Study 11, repeated cross-fitting.** Copula populations, 150 and 300 cancers, LR and SVM, 300 runs: threshold from one cross-fitting against the mean score of 10 repeats.
Outcomes: failure, specificity, and spread of the threshold between fold assignments.
**Study 12, consequences per 1,000 patients.** Missed cancers and unnecessary biopsies at prevalences of 10, 20 and 35%, from the observed sensitivities and specificities.
**Study 8, second pass.** Cancer counts not stated are rebuilt from the reported percentages when exactly one pair of whole numbers fits all of them. Conclusions are recalculated.
**Study 13, CMMD (China, planned; data not yet available).** Breast-level records; image features from a network pretrained on natural images and frozen (no tuning on CMMD);
analysis as in Studies 1 and 9c, with results by age group and lesion type. The code is fixed before the data arrive.

**Deviations and additions, Part 3 (31 December 2026).** After the first run of Study 9c we saw that some shares exceeded the prediction for the assured rule. The cause was
patients with several malignant lesions in the test set. We added a check with one lesion per test patient (columns `short1`, `expected1`) and reran 9c and 9d; the first results were unchanged.
The comparison of conventions for the minimum number of cancers (`table_conventions.csv`) and the simulation of 59-cancer studies in `verify_proofs.py` were added to check the figure of 59.
Studies 13 and 14 (`study13_cmmd.py`, `study14_hospital.py`) have been tested only on made-up data. No CMMD or hospital results are reported.
The CBIS-DDSM tables were taken from public copies on GitHub, whose row and patient counts match the official release; the authors should compare them with the official files.

**Study 15 (exploratory; written 31 December 2026 after the results of Study 9a, before it was run).** In Study 9a the multilayer perceptron missed its target on both US datasets
more often than predicted, although the assured rule and cross-fitted scores were used (42% and 44% of test sets below 95%, prediction 20% and 18%). The other five classifiers did not.
Question: is the cause the difference between the fold models and the refitted model, and does deploying the average of the five fold models, instead of refitting, remove it?
15a: first 100 splits of Study 1 and 9a, five datasets, six models, assured rule at 95%: refitted model against average of the fold models. 15b: known truth, multilayer perceptron, simulated populations
fitted to all five datasets, 300 cancers, 150 runs: refitted, fold average, and held-out scores. All results are reported.

**Study 16 (written 31 December 2026, 13:10 IST, before it was run).** A diagnosis on splits 1 to 40 of Study 9a (`experiments/study16_cause.py`, function `diagnose`) suggested a cause for the network's failure.
On the US masses the fold networks stopped after 183 passes over the data on average and the refitted network after 800, the maximum. A network fitted once on a random 80% of the development data,
the size of a fold, missed 2.0% of cancers, against 4.5% for the refitted network. Averaging five refitted networks with other random seeds did not help (4.2%). Hypothesis: the refitted network is trained for longer than the
networks that produced the threshold, and so gives lower scores to difficult new cancers. Tests, on splits 101 to 200, which were not used for the diagnosis or for Study 15:
16a: multilayer perceptron, both US datasets: refitted as before; refitted for exactly the mean number of passes of the fold networks ("matched"); average of the fold networks; any fold network
(a patient is flagged if at least one of the five flags). Prediction: matched, average and any miss no more cancers than theory predicts.
16b: known truth, population fitted to the US masses, 150 runs, development sets of the size of the real ones (347 cancers and 407 benign): same four versions. Prediction: only the refitted version fails in clearly more than 5% of runs.
16c: all five datasets and six models, splits 101 to 200: refitted, average, any. All results are reported.

**Study 17, BUS-BRA (Brazil, planned; data not yet available; written 31 December 2026).** Breast ultrasound images of 1,064 patients with biopsy results (doi 10.5281/zenodo.8231412). Features: 14 plain measurements of the outlined lesion and the output
of a network pretrained on natural images and frozen (64 principal components, fitted on training data only). One record per patient (mean of the patient's images).
17a: as Study 1 (200 splits, six models, three rules), with training, held-out and cross-fitted scores and the three ways to deploy a cross-fitted classifier of Study 16. 17b: thresholds set on m images from m patients or from m/2 patients.
The code (`experiments/study17_busbra.py`) is fixed before the data arrive.

**Outcome of the predictions of Study 16 (added after the run).** 16a: held for the average and the any-fold rule in both datasets and for the matched refit in the US masses; the matched refit missed slightly more cancers than predicted in the US calcifications (3.5% against 3.1%).
16b: the refitted network failed in 91% of runs as expected, but the matched refit also failed in 23%, against our prediction. Training length is therefore the main cause, not the only one. 16c: reported in full in Additional file 1.
**Study 8, third reading.** Every count was compared with its source passage. Three changed: Fusco 2025 (33 cancers in the test set instead of 113 in the whole study), Luo 2025 (114 instead of 127) and Hao 2025 (18 instead of 17).
Supported claims of at least 90% sensitivity fell from 4 to 3 of 15.

**Study 17, change before the features were computed (31 December 2026, 14:20 IST).** The authors supplied BUSBRA.zip (md5 1f8b2be6476d58fc97bfb5e5a1ea9bab, the value on the official Zenodo page). The planned network (EfficientNetB0) was replaced by ResNet50 (Keras, ImageNet weights,
md5 4d473c1dd8becc155b73f8504c6f6626), because the EfficientNetB0 weights could not be downloaded in the working environment. ResNet50 was also used by the authors of BUS-BRA. No result had been seen; only file names, the first rows of the table and the counts had been looked at. Everything else is as planned.
Added at the same time: **17c, another scanner.** The dataset lists the ultrasound scanner of every image. The classifier and the assured cross-fitted threshold are built on patients of all scanners but one and applied unchanged to the patients of the scanner left out, for every scanner with at least 40 cancers.
**17d, BI-RADS.** Sensitivity and specificity of BI-RADS 4 or higher in the same patients, as a description only.
Correction to the note above (written while Study 17 was running, before any result was seen): the clock time was 14:10, not 14:20. The remark that the authors of BUS-BRA also used ResNet50 was written from memory and has not been checked; it is not used in the paper.

**Study 17e (written 31 December 2026, after 17a to 17d were seen; exploratory).** Study 10 is repeated on BUS-BRA (one record per patient, 10 repeats of five-fold cross-validation, the same tuning grids, average and stacked model; principal components fitted inside every training part).
Two more fixed logistic regressions use only the 14 measurements or only the network features. Same corrected t-test, Holm adjustment over all comparisons in this dataset. All results are reported.

**Outcome of Study 17.** 17a: with the assured rule on cross-fitted scores, 8.4% of test sets fell below 95% after a refit (11.1% predicted; only the neural network, 12.5%, was above it), 4.2% with the average of the fold models and 0.3% with any fold. 17b: no clear difference between images and patients.
17c: sensitivity was kept on both scanners (97.7% or more, average of the folds) and most of the specificity was lost. 17e (exploratory): no model raised accuracy significantly; the average of four models and the stacked model raised specificity at the assured threshold.
**Journal version.** The table of accuracy results was moved from the paper to the supplement (Table S3) to keep the paper at eight pages.

**Study 8, fourth reading (31 December 2026, by the language model, not by the author).** All 59 records were compared with the articles again: full text where PubMed Central supplied it, otherwise the abstract. None of the 40 counts of the third reading changed.
Xia 2026 had been excluded for having no sensitivity value, but its Table 3 gives one (0.919 in three-fold cross-validation, 51 cancers); it is now included. Four missing counts were rebuilt: Yang 2026 (PMID 42528422; total stated, one solution; 51 of 121 is 42.1%, reported 42.2%) and, with the total not stated,
Zhi 2025 (47 cancers), Iima 2025 (85) and Sharma 2026 (PMID 42926176; 186 images). For these three the earlier rule (total stated, exactly one solution) was relaxed to the smallest set of whole numbers that fits every percentage; multiples of the set fit as well. This change was made after the earlier result was known. Without the three, 3 of 16 claims of 90% or more are supported; with them, 3 of 17.
Kalita 2025 is not counted: its percentages fit 330 and 244 images, 20% of an augmented set, so copies of one cancer may be counted more than once. Counted as separate cancers, they would give a lower limit above 90%.
Ju 2025, Chetla 2025 and Li 2026, the three studies whose claim of 90% or more is supported, were then read once more by the language model against the PubMed abstract and, for the last two, the full text; nothing changed (31/31, 87/90, 204/212).
A computer search for every number of the sheet in the stored article text is recorded in `data/study8_check_sheet.csv`. "No" means that the number is not printed there and was calculated as described in the note. The columns for the check by hand are for the author and are empty.

**Study 8, check by the author (31 December 2026).** The planned check of every row was replaced by a check of the studies that decide the result and a random sample. The author read the printed numbers of 30 studies in the articles: the 22 that report a sensitivity of 90% or more, and 8 of the other 28 with counts (Python `random.sample`, seed 20261231, over the PubMed numbers in sorted order).
The entry form showed the extracted values only after the first entry. At first entry 22 studies agreed. Of the other 8, six were slips of entry (two values in one box, a digit too many, decimals left out, a number in the wrong box) and two came from another row of the same table (Sun: ResNet 34 instead of ResNet 101; Teymur: low-energy instead of recombined images). After correction, made with the extracted values in view, all 30 agreed.
No count changed. Counts that are calculated from percentages were not recalculated by the author; the check covers the printed numbers they rest on. The other 20 included studies and the 9 excluded records were read only by the language model. Entries: `data/study8_author_check.csv`.
