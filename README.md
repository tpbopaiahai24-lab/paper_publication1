# Sensitivity assurance for breast lesion classifiers

Code, data and results for the study *How many cancers does a safe threshold need?* It builds on an earlier benchmark and three
small apps, which are also in this repository (see [README_APPS.md](README_APPS.md)). Research software only. Not a medical device.

**The question:** when a decision threshold is set to reach 95% sensitivity on a small breast-lesion dataset, does it hold for new
patients, and how many cancers are needed before that can be claimed?

## Quick use
```
python -m pip install -r requirements.txt
python -m assurance plan --target 0.95                    # cancers needed for a 95% sensitivity claim
python -m assurance plan --target 0.95 --margin 0.02      # the same if new patients may lower sensitivity by 2 points
python -m assurance check --positives 100 --missed 5      # what an observed 95% really assures
python -m assurance threshold scores.csv --target 0.95    # threshold from columns score,label (1 = cancer)
python -m streamlit run assurance_app.py                  # the same in a browser
```
Use held-out or cross-fitted scores. Never use scores from the data the model was trained on.

## Reproduce the paper
```
python experiments/study1_real.py 200          # 27 min on 2 CPU cores
python experiments/study2_simulation.py 300    # 86 min
python experiments/study3_halves.py 100        # 16 min
python experiments/study1_dnn.py 30            # needs TensorFlow
python experiments/study5_robustness.py 300    # 13 min
python experiments/study6_shift.py 300         # 29 min
python experiments/study7_temporal.py          # 2 min
python experiments/study8_audit.py             # summary of data/study8_audit.csv
python experiments/study8_rebuild_counts.py    # second pass: rebuilds cancer counts from percentages
python experiments/study1_real.py 200 results/assurance cbis   # Study 9a: two datasets from the United States
python experiments/study9_other_country.py     # Studies 9b to 9d: Germany and the United States, local reset, images against patients
python experiments/study11_repeated.py 300     # one against ten cross-fittings
python experiments/study10_accuracy.py 10      # tuned, averaged and stacked models (slowest)
python experiments/study15_deployment.py 100 150   # refitted model against the average of the fold models
python experiments/study16_cause.py 100 200 150 results/assurance   # why the refitted network failed; refit, fold average, any fold
python experiments/study17_busbra.py data/busbra_features.npz 200   # ultrasound images from Brazil, 50 min
python experiments/study17e_accuracy.py        # accuracy on the ultrasound data, 30 min
python experiments/analyse_part3.py            # tables for part 3 of the protocol (run after analyse.py)
python experiments/verify_proofs.py            # numerical check of the proofs
python experiments/analyse.py                  # all tables and summary.json
python experiments/figures.py                  # figures
python -m unittest discover -s tests           # tests
```
Set `OMP_NUM_THREADS=1` first to stop the numerical libraries competing for cores. `analyse.py` and `figures.py` use the
stored raw results, so you can run them without repeating the experiments. Exact versions are in `environment_assurance.txt`.

## Contents
| Path | Content |
|---|---|
| `assurance/` | threshold rules, datasets, calibration designs, simulated populations, command line tool |
| `experiments/` | one script per study, analysis and figures |
| `results/assurance/` | raw results, tables, `summary.json`, figures |
| `PROTOCOL.md` | plan in three parts, each written before its experiments, with deviations |
| `data/study8_audit.csv` | 59 audited PubMed records, one row each, with notes. Extracted by a language model; 30 studies checked by the author |
| `data/study8_targets.csv` | published thresholds set for a target sensitivity and tested in other patients |
| `data/cbis_ddsm/` | reader descriptors and pathology of 1,005 mass and 1,045 calcification lesions (CBIS-DDSM), without image paths |
| `data/busbra_features.npz` | 14 lesion measurements and 2,048 network outputs for each of 1,875 ultrasound images (BUS-BRA), with the dataset's own table |
| `data_kit/` | tools to prepare datasets: BUS-BRA, CMMD (notebooks and scripts) and a template for your own hospital data |
| `data/mammographic_keel.csv` | BI-RADS, age, shape, margin, density, malignant (830 complete records) |

## Changes to existing files
`wdbc/data.py`: feature names are converted to ordinary strings, because scikit-learn 1.9 rejects NumPy string column names.

## Data
WDBC ships with scikit-learn. The original Wisconsin and mammographic mass data come from the UCI Machine Learning Repository.
The mammographic file is the KEEL-format copy in the `common-datasets` package 0.3.10. Please cite the original authors.
CBIS-DDSM: Sawyer-Lee R, Gimenez F, Hoogi A, Rubin D (2016), The Cancer Imaging Archive, doi 10.7937/K9/TCIA.2016.7O02S9CY, CC BY 3.0;
Lee RS et al. (2017), Sci Data 4:170177. The tables here come from public copies of the official case description files. Compare them with the originals before publication.
BUS-BRA: Gómez-Flores W, Gregorio-Calas MJ, Coelho de Albuquerque Pereira W (2024), Med Phys 51(4):3110-3123, doi 10.1002/mp.16812 (must be cited by all users); data on Zenodo, doi 10.5281/zenodo.8231412, CC BY 4.0.

## Add a new dataset
**BUS-BRA (Brazil, ultrasound) is included** as `data/busbra_features.npz` (values calculated from the images, not the images). To rebuild it, download BUSBRA.zip (doi 10.5281/zenodo.8231412) and the ResNet50 weights without the top layer from the keras-applications releases on GitHub, then run
`python data_kit/busbra_extract.py --zip BUSBRA.zip --out data/busbra_features.npz --net ResNet50 --weights resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5`.
Analysis: `python experiments/study17_busbra.py` (about 50 minutes on two cores) and `python experiments/study17e_accuracy.py`. The Colab notebook gives the network that was planned first (EfficientNetB0).
**CMMD (China).** Run `data_kit/CMMD_extract_Colab.ipynb` in Google Colab, download `cmmd_features.npz`, then `python experiments/study13_cmmd.py cmmd_features.npz`.
**Your own hospital.** Fill in `data_kit/hospital_template.csv` (one row per patient, no names, ethics approval first), then `python experiments/study14_hospital.py your_file.csv`.
CMMD and the hospital template have not been run on real data yet. Optional packages: `pydicom`, `tcia-utils`, `openpyxl`.

## Manuscript and audit
The manuscript is not in this repository, because it has not been published yet. `experiments/figures_ieee.py` draws its four figures as vector files.
`data/study8_check_sheet.csv` lists, for each audited article, the numbers taken from it and where they stand, with the result of the check by hand for 30 studies. `data/study8_author_check.csv` holds what the author read in the articles, first and final entries.
`data/study8_audit_first_pass.csv`, `data/study8_audit_second_pass.csv` and `data/study8_audit_third_pass.csv` are the earlier extractions, kept so that every change can be traced.
A large language model (Claude, Anthropic) wrote most of the code and extracted the audit data.

## Licence
The code is under the MIT licence (`LICENSE`). The data files keep the licences of their sources, listed under Data.
