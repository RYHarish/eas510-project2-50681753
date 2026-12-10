# EAS 510 – Project 2: Detecting Windows Malware from Static Features

## Abstract

We can detect malware using ML models without actually running them on a machine, just by looking into and extracting features from a PE file that is called static malware detection. The Ember dataset is usually used to evaluate models based on a random split of data, but I have done an analysis of how this performance couldn't be generalized to production data due to the data drift that happens during different time periods. I have trained various ML models like L1 and L2 regression, random forest, decision trees and histogram gradient boost on a stratified dataset of about 150000 sampled from the Ember 2018 dataset and have compared their performance on both random split and time based split. The time based split contains training samples from January - June 2018 for training and tests on June - December 2018. In my observation, based on the fixed false positive threshold of 1% every model did not perform well on the time based splits. The gradient boosting model performed better compared to all the other models, but it also struggled to maintain the same accuracy on time based split compared to the random split, 0.978 vs 80.3%.


## 1. Introduction

Static analysis can examine windows executables and determine their type without actually running them. Information analysed includes file bytes, strings, headers, sections and imports. Models can achieve impressive accuracy on standard datasets. Usually this is achieved using a random train/test division, where both training and test data are taken from the same time period. However, in practice, a deployed model is trained on historical data and has to analyse future data. This may include novel malware and also updated non-malware. If there is temporal data drift then a random division allows information about the future to enter the training set and the resulting model will perform better than it actually would in practice.

How does performance degrade when a classical ML model trained on old Windows files is applied to new Windows files, compared to a randomly generated train/test division? Further, which class of model performs best in the presence of data drift? What type of file characteristics does each model utilise? And which malware can each model fail to recognise? Scope. Only EMBER 2018 extracted features are used (there is no downloading, handling or executing of files). A stratified 150 000 row subset is used so that analysis can occur on a laptop. Five models are analysed; baseline models of L1 and L2 regularised logistic regression and a decision tree, alongside more advanced models of random forest and histogram gradient boosting. All models are trained, optimised and analysed using two train/test divisions, which differ only in the method of allocating rows to train and test.


## 2. Background and related work

**EMBER.** Anderson and Roth [1] developed EMBER, containing a static analysis feature representation of ~1 million Windows PE files. It also includes a feature extraction tool and a base LightGBM classifier achieving a test ROC-AUC of >0.999 on the 2017 EMBER release. The 2018 release was designed to be more challenging, and EMBER also stores the initial observation month of files so that chronological assessment can be conducted. 

**Temporal bias.** Pendlebury et al. [2] (TESSERACT) highlighted how arbitrary data division can allow models to be trained on future data – they advise that models should only be trained using past data and that temporal model assessment is advised. Jordaney et al. [3] (Transcend) explored ‘concept drift’, where a model’s accuracy degrades as malware diverges from the training data. 

This project I am not introducing a novel detection method. However, I provide a comparative assessment of both random and chronological data division using the identical body of 2018 files, model types and optimisation resource. Constant false positive rate decision points were determined using separate validation data, not test data. Furthermore, I re-created the EMBER v2 feature vectoriser described in the literature alongside the underlying JSON data fields (src/features.py). This was necessary as the original feature extraction process relies on an outdated and difficult to install version of the lief library.

## 3. Data

**Data.** Data was downloaded using data/download.py from https://ember.elastic.co/ember_dataset_2018_2.tar.bz2 (size 1.6GB). The publically available dataset provided by Elastic for research contains only feature and metadata files; feature extraction has already occurred. No software is included in this data and so was not used.

**Data, attributes and aim** For every Windows PE file analysed, the JSON contains its SHA-256 hash value, month of first observation (appeared), 0 = benign, 1 = malicious and -1 = unknown. It also includes AVClass results for the malware type [4]. All the raw data is converted into a 2,381 dimensional numerical vector comprising 9 categories of:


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

**Pool and sub-sampling.** There are 1,000,000 files in total with 800,000 files having labels. Within these, 50,000 are pre-2018 benign files. These were removed as they are only present within the benign class and only within the initial time period. Therefore they could be used to train a time partitioning model that assumes “old means benign”. My pool therefore contains the 750,000 labelled files from January-December 2018. To enable the experiment to run on a laptop, I randomly selected a 20% sub-sample (149,999 rows) from within each (month x label) cell using seed 42. This maintains the monthly and class distributions. The specific rows can be found in `data/processed/meta.csv`. `main.py` deterministically re-creates this sub-sample.

There are between 8300 and 17300 files per month. 48%-65% of these are malicious. (results/full/eda/class_balance_by_month.csv) November and December are both larger and perfectly balanced as these originate from EMBER's reserved test set. Previous months are from EMBER's training set.There are between 8300 and 17300 files per month. 48%-65% of these are malicious. (results/full/eda/class_balance_by_month.csv) November and December are both larger and perfectly balanced as these originate from EMBER's reserved test set. Previous months are from EMBER's training set.

**Data processing.** There are no missing or infinite values in the sub-sampled data. 41 columns of hashes were also retained (these were not used). Data can be in the range [0, 1] for histograms and up to ~4.3 × 10⁹ for measurements such as size and address. Linear models are fitted with signed log-transformed and normalised data. Tree models are trained on the original data. (results/full/eda/)

**Bundled sample.** Sample data can be found in data/sample/ember_sample.npz which is a subset of similar strata. Therefore, python main.py can be executed without needing to download any data. Comprising around 810 training examples, it does not contain family information and so simply confirms that the pipeline functions appropriately.

**Limitations and biases.** Antivirus category consensus can be unreliable. Not all malware can even be grouped into families. Furthermore, the 1:1 class to sample ratio is also highly unrealistic. For these reasons, I analyse models in terms of their recall at constant false positive rates, not accuracy. Finally, one year is a short period within which to observe change.

## 4. Methodology

**Splitting data** Both data splits contain identical numbers of rows. Time split: training data is that from January to June 2018 (89,205 rows), and test data is that from July to December 2018. Random split: a stratified random sample of 60,794 rows (same number as the training data) is taken from across all 12 months. Again, the remaining 89,205 rows form the test data.

For both data splits I further divide the training data into a validation set. For the time split this is June 2018 (9,680 rows). For the random split it is a stratified random sample of the same size. The rest of the data (51,114 rows) is used for model training. (results/full/splits.csv)

**Leakage safeguards.**
1. Test data is only used for final assessment.

2. Hyperparameters are tuned using 3-fold cross-validation on the training data. The time-based cross-validation is done using an increasing window (training on Jan-Feb, validation on March; training on Jan-Mar, validation on Apr; training on Jan-Apr, validation on May). Thus, no time ‘over-optimism’ occurs. Cross-validation for the random split is done using stratified shuffling. As discussed in my latest update, using shuffling for time-based cross-validation produced CV results that were much higher than those obtained on the true test data. The time-sequenced cross-validation avoids this over-optimism.

3. Log and scale processing is also included in each model’s scikit-learn Pipeline. Therefore, this is refitted for each cross-validation fold but does not come into contact with any validation or test data.

4. Decision rules for constant FPR are determined using the validation data. These are then directly transferred to the test data (see below).


**Models.** All from scikit-learn 1.9.1, with grids in `config.py`.

| Model | Role | Preprocessing | Tuned by CV |
|---|---|---|---|
| Logistic regression, L1 (SGD) | baseline; L1 for feature selection | signed log1p + standardise | α ∈ {10⁻⁵ … 10⁻¹} |
| Logistic regression, L2 (SGD) | baseline | signed log1p + standardise | α ∈ {10⁻⁵ … 10⁻²} |
| Decision tree | baseline | none | depth {10, 20, 40} × min leaf {1, 10, 50} |
| Random forest (100 trees) | comparison | none | min leaf {1, 5} |
| Histogram gradient boosting (300 rounds) | comparison | none (binned) | max leaf nodes {31, 63} |

Logistic regression is optimised using stochastic gradient descent. I use averaged SGD for L2 as this ensures convergence. For L1, I use the final iterate as averaging the iterates causes almost all weights to become non-zero, so the sparsity that L1 is supposed to exhibit is not apparent (which is why I did not see sparsity in my update above).

**Metrics.** Higher is better for all of them.

1. ROC-AUC quantifies ranking performance.

2. Precision, recall and F1 using each model's default decision threshold.

3. Recall at 0.1% and 1% FPR. Due to the high cost of falsely identifying good software in a security setting, software detectors operate at a very low FPR. I determine the decision threshold on the validation data such that no more than 0.1% (or 1%) of validation good software is identified as bad. I then state the test recall and resulting test FPR for this threshold. On the time-split, the achieved FPR can differ from this target -- this is interesting. I also record the optimistic recall that could be achieved (by reading values off the test ROC curve) (`roc_recall@…`). 

4. Time-split test month-by-month results to indicate how performance varies according to how distant the test months are from the training period.

**Interpretation. ** Group permutation importance (permuting values of a group of features in the validation data and analysing the impact on AUC), tree impurity importance, linear model coefficient importance and monthly and AVClass family breakdown of malware that was not detected at 1% FPR.

**Configuration and reproducibility.** Parameters including seed, size, split and grid can be set in `config.py`. The seed is set to 42 for subsampling, splitting and both estimators. Information about each run including environment, time and memory is saved in `results//run_info_.json`.

## 5. Results

All data is from a full run (python main.py --full) using the configuration in config.py. All scores are to be maximised, except for the attained test FPR which should equal the target. Full results can be seen in results/full/models/metrics.csv and results/full/models/time_split_by_month.csv. The full run log is in results/full/full_run.log.

### 5.1 Random split vs. time split

| Model | ROC-AUC random | ROC-AUC time | F1 random | F1 time | Recall@1% FPR random | Recall@1% FPR time | Recall@0.1% FPR random | Recall@0.1% FPR time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic regression L1 | 0.942 | 0.859 | 0.895 | 0.737 | 0.333 | 0.195 | 0.028 | 0.015 |
| Logistic regression L2 | 0.965 | 0.922 | 0.907 | 0.855 | 0.605 | 0.379 | 0.290 | 0.066 |
| Decision tree | 0.957 | 0.909 | 0.898 | 0.843 | 0.000 | 0.176 | 0.000 | 0.000 |
| Random forest | 0.987 | 0.962 | 0.945 | 0.884 | 0.834 | 0.649 | 0.669 | 0.456 |
| Hist. gradient boosting | 0.994 | 0.978 | 0.967 | 0.932 | 0.915 | 0.803 | 0.787 | 0.590 |

Recall at a fixed FPR uses the threshold chosen on validation rows. Test rows: 89,205 per split.

All models suffer from reduced accuracy when trained on data from January to June and tested on that from July to December. The reduction in ROC-AUC is between 0.017 for gradient boosting and 0.083 for L1 logistic regression. Moreover, the difference is even more pronounced when the model is evaluated within an operational setting. At 1% false positive rate, gradient boosting identifies 91.5% of malware in the random split, compared to 80.3% for the time split. For L2 logistic regression this reduces further to 37.9% from 60.5%. Recall is reduced by 25% (for gradient boosting) to 77% (for L2) of that achieved in the random split at 0.1% FPR.

Gradient boosting achieves the required performance (ROC-AUC ≥ 0.99 and >90% recall with 1% FPR) on the random split. None of the models achieve this on the time split. Tree ensembles outperform the baselines on both splits and have the smallest performance drop. The best model is the same on both splits however, the random split only affects how well this model performs.

![Figure: ROC curves (log FPR axis) for the five models on the random split (left) and time split (right).](results/full/models/roc_curves.png)

## 5.2 Operating points drift under the time split

Whilst the FPR is achieved on training data, the resulting test FPR demonstrates whether that remains the case. With a random split, the 1% threshold for gradient boosting results in a test FPR of 0.81%. With a temporal split, it results in 1.57%. As benign files in later months are assigned a greater score than those in June, the detector generates more false positives than it was optimised for. However, it continues to identify less malware. All time-split models have test FPRs above their 1% target (ranging from 1.35-2.06%). Random split models maintain test FPRs between 0.81-1.08% (the decision tree does not identify any items; Section 5.6). During my exploratory analysis I extracted the test recall value from the test ROC curve. This curve utilises test class labels to determine the threshold and fixes the test FPR at 1%. Consequently it is unable to illustrate the changing FPR. Assessed in this way (roc_recall@1.0%fpr), the temporal split gradient boosting model achieves 0.740.

## 5.3 Performance over time

![Figure: ROC-AUC (left) and recall at 1% FPR (right) by test month for the time-split models; dashed lines are random-split values.](results/full/models/time_split_by_month.png)

### Gradient boosting, time split

| Metric | Jul | Aug | Sep | Oct | Nov | Dec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ROC-AUC | 0.992 | 0.987 | 0.982 | 0.961 | 0.978 | 0.975 |
| Recall@1% FPR | 0.882 | 0.816 | 0.775 | 0.773 | 0.824 | 0.786 |
| Test FPR at the 1% threshold | 0.009 | 0.009 | 0.012 | 0.023 | 0.018 | 0.018 |
| Malware missed (share) | 0.118 | 0.184 | 0.225 | 0.227 | 0.176 | 0.214 |

July also performs very well after training (AUC 0.992). Performance then deteriorates in the month with the greatest number of malwares (October). There is partial recovery in November and December. However, these months were sampled differently (Section 3) so the recovery may not be due to reduced drift. Linear models also perform poorest in October (L1 AUC 0.771). Decision tree and random forest models are poorest in December.

## 5.4 Which feature groups the models use

![Figure: Heatmap of validation ROC-AUC drop when each feature group is shuffled, per model and split.](results/full/models/importance_by_group.png)

Various model types utilise different file components:

1. Linear models predominantly use imported information. Import feature permutation reduces L2 logistic regression AUCs by 0.113-0.116. Imports also account for 52-64% of the total absolute value of coefficients (logreg_coef_mass_by_group.csv).

2. The decision tree predominantly utilises data directories (AUC reduction 0.17-0.19) and then byte entropy and byte histogram. Header fields are also used on the time division.

3. Within the random forest, byte histograms, byte entropy and strings share out the importance of impurity. No one component has a detrimental effect on AUC of over 0.06.

4. Gradient boosting does not suffer an AUC reduction from any one group of over 0.05 (data directories on the time division). Therefore, information is redundant between groups. This is likely to be one reason why gradient boosting performs best.

Despite correcting the SGD mean calculation, cross-validation still favoured an L1 regularisation value of 10⁻⁴. This allowed 2151 (random) and 2175 (time) of the 2381 weights to remain non-zero. Models with higher penalties (and so with more zeros in weight vectors) performed worse at cross-validation (cv_time_logreg_l1.csv). Overall, L1 was also the poorest model. Hence, I assessed the importance of different features using permutation importance rather than L1.

## 5.5 Which malware is missed

I also investigated if families of ‘missed’ malware were present in the rows that fitted the model (missed_seen_vs_unseen.csv).

### Gradient boosting

| Split type | Family seen in training | Family not seen in training |
| :--- | :---: | :---: |
| Random split: test files / share missed | 45,527 / 7.0% | 715 / 47.4% |
| Time split: test files / share missed | 45,574 / 17.8% | 1,964 / 51.4% |

Whilst unseen families are also under detected in both splits, the time split has almost three times as many. Furthermore, even for known families, the under-detection rate is higher at 17.8% compared to 7.0% as previously there are fewer and more aged examples in the training set. Again, the random forest method exhibits the same issue (32.6% vs. 79.4%).

![Figure: Share of malicious test files missed by gradient boosting for the 15 largest test-period families, random vs. time split.](results/full/models/missed_by_family.png)

Looking at the results by family (missed_by_family.csv) we can see that the less common families prior to July are most commonly missed. Kovter (14 training samples) is 79% missed, wapomi (55) is 63% and ursnif (32) is 44%. However using a random split with hundreds of training samples, both wapomi and ursnif are only 5% and 2% missed respectively. Two large file infecting families, ramnit and sality are also around 33% missed using the time split. This compares to 6% and 13% for the random split. Families with a high number of training samples including vtflooder (2042) and adposhel (1242) are nearly always detected. Interestingly xtrat which only had 30 training samples, had just 0.6% of its 7121 test files missed. Finally, undetected families are most problematic to detect - on the time split 53% are missed.

## 5.6 Unsuccessful attempts and surprises

Low FPR. For random splitting the fine-tuned decision tree (max depth 40, min leaf size 50+) gives 255 unique scores. Even the best performing score has a proportion of good files above 1%, so no decision can be made without exceeding 1% FPR. Therefore, despite consulting the test ROC curve, the recall is 0. Again, the system now displays the number of unique scores (distinct_test_scores) to indicate this behaviour rather than just returning 0. Shuffled cross-validation. Cross-validated AUC for L2 logistic regression was 0.966 using shuffled cross-validation. Ordered by month (on the marginally reduced fitting data), this falls to 0.954 (test AUC 0.922). Although the difference is reduced, it does not fully disappear as cross-validation for January-May does not account for subsequent trends. Resources. The complete analysis ran in 18.4 minutes on a 14 core laptop (peak memory usage 8.1Gb) (run_info_all.json). Joblib also issued 3 alerts that an individual process had terminated but all models still successfully finished.

## 6. Discussion

Results. All models had an ROC-AUC and recall between 0.017-0.083 and 11-23 points respectively for 1% FPR (except decision tree, which does not detect anything at 1% FPR for the random split) therefore leads to an inflated estimate of a static detectors’ performance on new files. The best model, gradient boosting, achieves the set aim using the random split (AUC 0.994, 91.5% recall at 1% FPR). However, it does not do so using the time split (AUC 0.978, 80.3%). Why? Novel and evolving malware was identified as a source of error. Approximately half of the missing malware families were again absent from detection on both splits, but there were almost three times as many on the time split. Furthermore, malware families that were in the training data but were uncommon pre-July (kovter, ursnif and wapomi) were much more frequently undetected on the time split than the random split. The decision boundary also changes, as later goodware is assigned a higher score. Thus, a decision boundary optimised in June results in 1.6% rather than 1% FPR. Again, the random split obscures these issues as the training data includes goodware from all months and families. Compromises. Tree ensembles provided the most accurate and resilient models, but at the expense of processing power (around 3.5 minutes per split was required to optimise gradient boosting, and less than one minute for L2) and of model transparency. Linear models were highly reliant on imported data hashed into features and therefore suffered most. Additionally, the poor granularity of decision tree scores meant that it was not suitable for operation at low FPR. For an operational detector, I would advise using histogram gradient boosting. This should be frequently retrained and its decision boundary should again be verified against recent goodware. As previously discussed, the optimal decision boundary for training is not necessarily optimal in operation.

## 7. Conclusion

Within a 150,000 file subset of EMBER 2018, a random train/test division is biased to over-estimate a model’s static malware identification performance. Using the same data and sample size, models trained on older files and tested on newer files reduced ROC-AUC by 0.017-0.083 and 1% false positive recall by 11-23 points (apart from decision tree). This is mainly attributed to new and uncommon malware families not being recognised and changing decision boundaries. Histogram gradient boosting produced the most accurate and resilient model in both train/test divisions.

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

I independently selected the research question, data set, model(s) and assessment methods (including both proposal and progress report). I also independently designed and implemented the data processing pipeline and re-implemented features. In addition, I independently carried out exploratory data analysis and week-2 baseline experiments. Finally, I independently performed all experiments using the complete data set on my laptop.

I used Claude for getting code snippets and ideas
