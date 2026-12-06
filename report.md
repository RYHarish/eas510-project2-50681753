# EAS 510 – Project 2: Detecting Windows Malware from Static Features

**Author:** Harish Ganesh Rajagopalan

## Abstract

_To be written once the full results are in._

## 1. Introduction

Antivirus engines have to judge a Windows executable before it runs. Static detectors do this from
properties that can be measured without executing the file: byte statistics, printable strings,
PE header fields, section layout and imported functions. Machine-learning models trained on such
features are reported to reach very high accuracy on benchmark data. Most of those numbers,
however, come from a random train/test split, where training and test files are drawn from the
same period. A deployed detector faces a different problem: it is trained on files that already
exist and must classify files that appear later, including new malware families and new versions
of benign software. If the data drift over time, a random split leaks information about the future
into training and overstates real-world performance.

This project asks: **how much does detection quality drop when classical machine-learning models
trained on older Windows executables are tested on newer ones, compared with what a random split
of the same data reports?** Secondary questions are which model family holds up best under drift,
which feature groups the models rely on, and which malware the models miss.

Scope. I use only the pre-extracted EMBER 2018 features (no executable is downloaded, handled or
run), a 150,000-row stratified subsample that fits on a laptop, and five scikit-learn models:
L1- and L2-regularised logistic regression and a decision tree as baselines, and a random forest
and histogram gradient boosting as stronger comparison models. Every model is trained, tuned and
evaluated under two splits that differ only in how rows are assigned to training and test.

## 2. Background and related work

**EMBER.** Anderson and Roth [1] released EMBER, a benchmark of static features for about one
million Windows PE files, together with a feature extractor and a LightGBM baseline that reached a
test ROC-AUC above 0.999 on the 2017 release. The 2018 release was built to be harder, and EMBER
also records the month each file was first seen, which makes time-based evaluation possible.

**Temporal bias.** Pendlebury et al. [2] (TESSERACT) showed that malware classifiers evaluated with
random splits suffer from *temporal* and *spatial* experimental bias: training on data from the
future and testing on an unrealistic class ratio. They recommend training strictly before testing
and reporting performance over time. Jordaney et al. [3] (Transcend) studied *concept drift*, the
gradual loss of accuracy as malware evolves away from what a model was trained on.

**This project.** I do not propose a new detector. My contribution is a controlled comparison: the
same pool of 2018 files, the same model families and the same tuning budget, evaluated once with a
random split and once with a time split, with fixed-false-positive-rate operating points chosen on
held-out validation data rather than on the test set. I also re-implemented the EMBER v2 feature
vectorizer from the published description and the raw JSON fields (`src/features.py`), because
the original extractor depends on an old, hard-to-install version of the `lief` library.

## 3. Data

**Source and permissions.** EMBER 2018 (feature version 2) [1], downloaded from
`https://ember.elastic.co/ember_dataset_2018_2.tar.bz2` (1.6 GB) by `data/download.py`. The
archive contains JSON-lines files of pre-extracted features and metadata only; it is distributed
publicly by Elastic for research use. No executables are included, and none were used.

**Observations, features and target.** One row is one Windows PE file. The raw JSON for each file
holds its SHA-256, first-seen month (`appeared`), label (0 = benign, 1 = malicious, -1 =
unlabelled) and AVClass malware family [4], plus raw feature fields. These are vectorised into
2,381 numeric features in nine groups:

| Group | Columns | Content |
|---|---:|---|
| histogram | 256 | normalised byte histogram |
| byteentropy | 256 | joint byte/entropy histogram |
| strings | 104 | string counts, lengths, printable-character distribution, URL/path/registry counts |
| general | 10 | file and virtual size, import/export counts, debug/resource/signature flags |
| header | 62 | COFF and optional-header fields (categoricals feature-hashed) |
| section | 255 | section counts and hashed per-section size, entropy and virtual size |
| imports | 1,280 | hashed imported libraries (256) and library:function pairs (1,024) |
| exports | 128 | hashed exported function names |
| datadirectories | 30 | size and address of the 15 PE data directories |

**Pool and subsample.** The release has 1,000,000 files, of which 800,000 are labelled. 50,000 of
the labelled files are benign files first seen before 2018. I excluded them, because they exist
only on the benign side and only in the earliest period, so they would let a time-split model
learn "old means benign". The resulting pool is the 750,000 labelled files first seen January to
December 2018. To fit the experiment on a laptop I drew a 20% subsample (149,999 rows) at random
*within every (month × label) cell* with seed 42, so the subsample keeps each month's size and class
ratio. The exact rows are listed in `data/processed/meta.csv`, which `main.py` rebuilds
deterministically.

| Month | Benign | Malicious | Malicious share |
|---|---:|---:|---:|
| 2018-01 | 5,885 | 6,498 | 0.525 |
| 2018-02 | 4,583 | 6,244 | 0.577 |
| 2018-03 | 4,275 | 4,030 | 0.485 |
| 2018-04 | 5,038 | 5,378 | 0.516 |
| 2018-05 | 4,744 | 4,439 | 0.483 |
| 2018-06 | 4,657 | 5,023 | 0.519 |
| 2018-07 | 4,960 | 5,324 | 0.518 |
| 2018-08 | 4,727 | 4,358 | 0.480 |
| 2018-09 | 5,141 | 7,412 | 0.590 |
| 2018-10 | 5,991 | 11,292 | 0.653 |
| 2018-11 | 10,000 | 10,000 | 0.500 |
| 2018-12 | 10,000 | 10,000 | 0.500 |

_Source: `results/full/eda/class_balance_by_month.csv`._ November and December are larger and
exactly balanced because they come from EMBER's held-out test set; earlier months come from its
training set.

**Cleaning and missingness.** The vectorised subsample has no missing or infinite values
(`results/full/eda/summary.csv`). 41 columns are constant (mostly hashed header and section
buckets that no file used); they were kept, since all models tolerate them. Feature scales differ
by up to ten orders of magnitude: histogram features lie in [0, 1], while sizes, timestamps and
addresses reach about 4.3 × 10⁹ (`results/full/eda/feature_scales_by_group.csv`). Linear models
therefore get a signed log transform and standardisation (Section 4); tree models use raw values.

**Bundled sample.** The repository ships `data/sample/ember_sample.npz`: 1,999 vectorised rows
drawn from the subsample with the same (month × label) stratification. It lets `python main.py`
run end to end without the 1.6 GB download, but it has only about 810 training rows and no family
labels, so its numbers check that the pipeline works and are not evidence about model quality.

**Limitations and biases.** EMBER's labels come from antivirus vendor consensus at collection
time, so some labels are noisy. The class ratio (about 1:1) is far from the real-world ratio,
where malware is a small minority; this is why I report recall at fixed false-positive rates
rather than accuracy. AVClass families are missing for some malicious files. Finally, one year of
data is a short horizon for drift.

## 4. Methodology

_To be written._

## 5. Results

_To be written once the full results are in._

## 6. Discussion

_To be written once the full results are in._

## 7. Conclusion

_To be written once the full results are in._

## References

[1] H. S. Anderson and P. Roth, "EMBER: An Open Dataset for Training Static PE Malware Machine
Learning Models," arXiv:1804.04637, 2018.

[2] F. Pendlebury, F. Pierazzi, R. Jordaney, J. Kinder, and L. Cavallaro, "TESSERACT: Eliminating
Experimental Bias in Malware Classification across Space and Time," in *Proc. USENIX Security
Symposium*, 2019.

[3] R. Jordaney, K. Sharad, S. K. Dash, Z. Wang, D. Papini, I. Nouretdinov, and L. Cavallaro,
"Transcend: Detecting Concept Drift in Malware Classification Models," in *Proc. USENIX Security
Symposium*, 2017.

[4] M. Sebastián, R. Rivera, P. Kotzias, and J. Caballero, "AVclass: A Tool for Massive Malware
Labeling," in *Proc. Research in Attacks, Intrusions, and Defenses (RAID)*, 2016.

[5] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning
Research*, vol. 12, pp. 2825–2830, 2011.

## Contributions and AI Assistance

_To be completed._
