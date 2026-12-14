<h1>Reducing Calibration in Motor-Imagery BCIs: A Controlled Comparison of
Source-Subject Pretraining, Euclidean Alignment, Labeled Trials and an EEG Foundation
Model</h1>

Code and per-subject results for the paper
**"Alignment, Not Architecture: A Controlled Comparison of Pretraining,
Euclidean Alignment, Calibration Data and a Foundation Model for
Cross-Subject Motor-Imagery Decoding"**
(A. Bhattacharjee, N. Deb; manuscript under review).

We compare pretraining on other subjects, label-free Euclidean alignment (EA),
a few labeled trials and a 5M-parameter EEG foundation model (CBraMod) on 105
subjects of the PhysioNet EEG Motor Movement/Imagery dataset, using one
subject-wise protocol (5 folds, validation-only tuning, paired Wilcoxon tests
with Holm correction).

## Repository contents

| Folder | Content |
|---|---|
| `notebooks/` | the 11 Kaggle notebooks used for all experiments (see table below) |
| `results/` | per-subject results, hyperparameters, fold assignments, master table |
| `figures/` | figures used in the paper |

### Notebooks

| Notebook | Original Kaggle name | Purpose |
|---|---|---|
| `01_eda_and_dataset_audit` | Project EEG part 1 | ERD figures, dataset audit (excludes S088, S092, S100, S104) |
| `02_preprocessing_and_qc` | part 2 – preprocessing | filtering, epoching, quality control, fold assignment |
| `03_pilot_deep_models` | part 3 | pilot experiments (superseded by 05) |
| `04_pilot_statistics` | part 4A | pilot statistics (superseded by 06) |
| `05_main_experiments` | part 4B | main experiments: classical decoders, EEGNet, ShallowConvNet, with and without EA |
| `06_paired_tests` | part 4C | paired Wilcoxon tests, Holm correction, bootstrap CIs |
| `07_unlabeled_budget_and_occlusion` | part 4D | unlabeled-trial budget; band and electrode occlusion |
| `08_foundation_model_cbramod` | part 4E | CBraMod, pretrained vs random initialization |
| `09_final_analysis` | part 4F | master table, final statistics and figures |
| `10_alignment_variants_adabn` | part 4G | standard EA, CAR+EA, Riemannian alignment, AdaBN |
| `11_figure_fix` | final 2 – diagrams clearer | corrected alignment-budget figure |

The numbers in the paper come from notebooks 05 to 11. Notebooks 03 and 04 are
earlier pilot runs with untuned settings and are kept only for provenance.

## Data

The data are **not** included. Download the PhysioNet EEG Motor Movement/Imagery
Dataset (version 1.0.0, doi:10.13026/C28G6P) from
https://physionet.org/content/eegmmidb/1.0.0/ (Open Data Commons Attribution License).

We used runs 4, 8, 12 (left vs right fist imagery) and 6, 10, 14 (both fists vs
both feet imagery). Subjects S088, S092, S100 (128 Hz) and S104 (43 trials) are
excluded, leaving 105 subjects.

## How to run

The notebooks were written for Kaggle (free Tesla T4 GPU) and read the dataset
from a Kaggle dataset path of the form
`/kaggle/input/datasets/<owner>/eeg-motor-movementimagery-dataset/files/Sxxx/SxxxRyy.edf`.
To run them yourself, either upload the PhysioNet files as a Kaggle dataset or
change the data path in the first configuration cell of notebooks 01 and 02.

Suggested order: `02` (creates the cached epochs, `cache/`), then `05`, `06`,
`07`, `08`, `10`, `09`, `11`. Later notebooks read the outputs of earlier ones
from `/kaggle/input/notebooks/<owner>/<notebook-slug>/...`; update these paths
if you rename notebooks or run locally. The experiment notebooks have a
`QUICK` switch for a fast smoke test; set `QUICK = False` for the full run.
Results are saved per fold, so interrupted runs can be resumed.

Approximate GPU time on a T4: notebook 07 about 1.8 h, notebook 08 about 4.1 h,
notebook 05 several hours. A weekly free Kaggle quota is enough for the full set.

## Environment

See `requirements.txt`. Main libraries: MNE-Python, PyTorch, scikit-learn,
braindecode (CBraMod weights from Hugging Face: `braindecode/cbramod-pretrained`).
Seeds are fixed (base seed 42, fold seed 42 + fold).

## Results files

- `results/preprocessing/splits.json`: the five subject-wise folds (train / validation / test).
- `results/main_4b/results_full.csv`: per-subject accuracies for all models and settings.
- `results/final_4f/master_table.csv`: main table of the paper.

## Known issue

In notebook 05, the stored hyperparameter key for the classical decoders
(`"{fold}|classical"` in `hp_full.json`) was overwritten by the HF run. The
results of notebook 05 are unaffected. The LR EA+CSP curves in notebook 07 used
component counts tuned on HF (68.3% versus 68.5% at u = 30); no test data were
involved. This is disclosed in the paper.

## License

Code: MIT License (see `LICENSE`). The PhysioNet data have their own license
and must be cited as described on the PhysioNet page.

## Citation

If you use this code, please cite the paper (reference to be added after
publication) and the dataset:
Schalk G. et al., BCI2000, IEEE Trans. Biomed. Eng. 51(6):1034-1043, 2004;
Goldberger/PhysioNet citation as requested on the dataset page.
