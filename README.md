# Credit risk: PD model and IFRS 9 ECL

[![tests](https://github.com/davidepellegrino-stack/credit-scoring-model/actions/workflows/tests.yml/badge.svg)](https://github.com/davidepellegrino-stack/credit-scoring-model/actions/workflows/tests.yml)

![IFRS 9 ECL as % of EAD by scenario, 12-month / 3-year: baseline 4.59 / 10.48, adverse 5.14 / 12.78, severely adverse 5.78 / 16.15, weighted 4.99 / 12.31](assets/ecl_by_scenario.svg)

**The main results with charts, in two minutes: [davide-pellegrino.github.io/credit-risk-model](https://davide-pellegrino.github.io/credit-risk-model/)**

Two connected pieces, both run on real data. Part 1 builds a probability-of-default (PD) model on the 307,511 Home Credit loans (logistic regression, random forest, gradient boosting, plus a WoE points scorecard), with discrimination, calibration and out-of-time checks. Part 2 (`ifrs9/`) links US credit-card charge-offs to macro variables from FRED, runs three macro scenarios, shifts the loan-level PDs accordingly and computes IFRS 9 expected credit loss (ECL) with staging and a sensitivity table. A synthetic generator is kept only for the unit tests.

Built as part of a self-directed quantitative finance project alongside M2 Financial Economics studies at Université Paris 1 Panthéon-Sorbonne.

## Data: Home Credit (real loans)

The upgrade path for this repo is real data. `src/data_home_credit.py` downloads, caches (in the git-ignored `data/home_credit/`) and validates the application, bureau and previous-application tables of the **Home Credit Default Risk** dataset (Home Credit Group, Kaggle competition, 2018). Kaggle needs credentials, so the script fetches the same tables from a public Hugging Face mirror (`mohameddhameem/home-credit-default-risk`) for convenience. Raw data is never committed.

```bash
python src/data_home_credit.py
```

Checked on the actual download:

| Table | Rows | Notes |
|---|---|---|
| `application_train` | 307,511 | 123 columns, 24,825 defaults, **8.07% default rate** |
| `application_test` | 48,744 | target held out by the competition |
| `bureau` | 1,716,428 | credits reported by other lenders, 305,811 applicants |
| `previous_application` | 1,670,214 | earlier Home Credit applications (2 shards), 338,857 applicants |

`TARGET = 1` is Home Credit's "payment difficulties" flag: a late payment of more than X days on at least one of the first Y instalments (X and Y are not disclosed). It is a default-like event within an observation window, not a Basel 90-days-past-due default. The mirror adds an `application_date` column (2018-01-01 to 2020-12-31) that is not in the Kaggle original; it is treated as a synthetic timestamp and only used for an out-of-time split. Schema checks cover required columns, unique IDs, binary target and sign conventions.

## Results on real loans

```bash
python src/run_home_credit.py
```

Stratified 80/20 split (246,008 train / 61,503 test, seed 42), 8.07% default rate. The baseline features come from the application form only (`src/features_home_credit.py`): age, employment length (the `365243` "not employed" sentinel becomes NaN plus a flag), credit/income, annuity/income, goods/credit, credit term, income per family member, the three `EXT_SOURCE` scores and their mean/min/product/missing count, plus seven categoricals. Missing values: median imputation with missing-indicators for Logistic Regression and Random Forest, native NaN handling for gradient boosting; imputers are fitted inside the pipeline, on training data only.

Application-form features only:

| Model | Test AUC | Avg Precision | Brier |
|---|---|---|---|
| Logistic Regression | 0.746 | 0.233 | 0.0684 |
| Random Forest | 0.749 | 0.237 | 0.0685 |
| Gradient Boosting (HistGB) | **0.764** | 0.254 | 0.0673 |

### Adding credit history: bureau and previous applications

`src/features_history.py` collapses two one-to-many tables to one row per applicant: `bureau` (credits reported by other lenders: counts of active/closed/bad-debt credits, overdue days and amounts, active debt-to-limit, oldest and latest credit age) and `previous_application` (earlier Home Credit applications: approved/refused/cancelled counts, refusal share, approved amounts, credit-to-application ratio, time since last decision). Rows dated after the application are dropped. 85.7% of loans have bureau history and 94.6% have earlier applications; applicants without history get count features of 0 and a `has_*` flag, while ratios stay missing and are imputed inside the pipeline. Money amounts are `log1p`-transformed and the debt-to-limit ratio is capped at 2.

Same split, same models, with and without the 29 history features (paired bootstrap over the test set, 300 resamples):

| Model | AUC, application only | AUC, + history | Gain (95% CI) |
|---|---|---|---|
| Logistic Regression | 0.746 | 0.761 | +0.014 (0.012 to 0.017) |
| Random Forest | 0.749 | 0.755 | +0.006 (0.005 to 0.009) |
| Gradient Boosting (HistGB) | 0.764 | **0.773** | +0.009 (0.007 to 0.011) |

The gain is real but modest (about one AUC point), and largest for the linear model, which cannot build these interactions itself. Brier scores barely move (HistGB 0.0673 to 0.0667) against 0.0742 for a constant prediction at the base rate, so the PDs are sharper but not yet calibrated for ECL use. The bootstrap interval only reflects test-set sampling, not the choice of split or hyperparameters; the installment, POS-cash and credit-card tables are not used.

### Rank-ordering metrics: Gini, KS and decile gains

`src/metrics.py` adds the measures credit-risk teams quote next to AUC: Gini = 2·AUC − 1, the KS statistic (largest gap between the score distributions of defaulters and non-defaulters, i.e. max TPR − FPR) and a gains/lift table over ten equal-size bins ranked by predicted PD. Test set, all six model/feature combinations:

| Features | Model | AUC | Gini | KS |
|---|---|---|---|---|
| Application only | Logistic Regression | 0.746 | 0.492 | 0.367 |
| Application only | Random Forest | 0.749 | 0.498 | 0.368 |
| Application only | Gradient Boosting | 0.764 | 0.528 | 0.395 |
| + Bureau & previous | Logistic Regression | 0.761 | 0.521 | 0.384 |
| + Bureau & previous | Random Forest | 0.755 | 0.511 | 0.379 |
| + Bureau & previous | Gradient Boosting | **0.773** | **0.546** | **0.409** |

Decile table for the champion (HistGB with history); decile 1 holds the 10% of loans with the highest predicted PD, and the overall default rate is 8.07%:

| Decile | Default rate | Mean PD | Lift | Cumulative share of defaults |
|---|---|---|---|---|
| 1 | 29.1% | 28.0% | 3.60 | 36.0% |
| 2 | 15.1% | 14.7% | 1.86 | 54.6% |
| 3 | 10.2% | 10.1% | 1.27 | 67.3% |
| 4 | 7.3% | 7.5% | 0.90 | 76.4% |
| 5 | 6.1% | 5.8% | 0.75 | 83.9% |
| 6 | 4.3% | 4.5% | 0.54 | 89.2% |
| 7 | 3.2% | 3.6% | 0.39 | 93.2% |
| 8 | 2.6% | 2.8% | 0.32 | 96.4% |
| 9 | 1.7% | 2.2% | 0.22 | 98.6% |
| 10 | 1.2% | 1.4% | 0.15 | 100.0% |

The riskiest decile defaults 3.6 times as often as average and holds 36% of all defaults; the top three deciles hold 67%. Default rates fall monotonically. Mean PD tracks the observed rate closely in every decile, with a slight overestimate in the safest deciles (e.g. 2.2% vs 1.7% in decile 9); calibration is checked in the next section. The table is also written to `outputs/tables/home_credit_deciles.csv`.

### Permutation importance: what does the champion rely on?

`python src/run_importance.py` (about 3 minutes once the data is cached) shuffles one feature of the 20% test loans at a time, keeps the fitted champion unchanged and records the drop in AUC (mean of 5 shuffles, baseline 0.773). Shuffling a group of columns together shows what a family of variables contributes jointly:

| Shuffled | Columns | AUC drop (std) |
|---|---|---|
| External scores (3 raw + 4 derived) | 7 | 0.128 (0.002) |
| `ext_source_mean` alone | 1 | 0.086 (0.003) |
| Previous-application features | 12 | 0.014 (0.001) |
| Bureau features | 17 | 0.012 (0.001) |
| `credit_term_months` (credit / annuity) | 1 | 0.009 (0.001) |
| `CODE_GENDER` | 1 | 0.006 (0.001) |
| `goods_credit_ratio` | 1 | 0.005 (0.001) |

With the external scores shuffled the fitted model's AUC falls to about 0.645 (0.773 - 0.128; no refit, so a retrained model without them would recover part of this from the other columns). Single-column drops understate correlated variables: `EXT_SOURCE_1` alone costs only 0.002 because `ext_source_mean` still carries most of it, which is why the seven external-score columns are also shuffled as one group. A permutation drop measures reliance of this fitted model on this test set, not causal effect, and the drops of correlated variables do not add up. All 59 features and the groups are in `outputs/tables/home_credit_importance.csv`.

### Calibration: are the PDs real probabilities?

IFRS 9 expected credit loss multiplies PD by LGD and EAD, so the PD must match observed default frequencies, not just rank loans. `src/calibration.py` and `src/run_calibration.py` test this for the champion. The champion is refit on 75% of the training loans (184,506); Platt scaling (logistic regression on logit of the score) and isotonic regression are fitted on the remaining 25% (61,502 loans); the 61,503-loan test set is only used for the comparison below.

| Version | Brier | Log loss | ECE | Mean PD − default rate |
|---|---|---|---|---|
| Raw HistGB | 0.06680 | 0.24157 | 0.00245 | −0.00006 |
| Platt scaling | 0.06680 | 0.24155 | 0.00221 | −0.00052 |
| Isotonic | 0.06685 | 0.24168 | 0.00380 | −0.00054 |

ECE is the loan-weighted mean gap between mean PD and observed default rate over ten equal-count bins. The result is that the raw gradient-boosting PDs are already well calibrated: the model is trained with log loss and no class weights, so its portfolio mean PD matches the default rate almost exactly and ECE is about 0.25 percentage points. Platt scaling changes nothing material and isotonic regression is slightly worse (it adds step-function noise), so I keep the raw PDs. The one visible bias is the one the decile table hinted at: the two safest bins are overestimated (bin 1: mean PD 1.36% vs 1.06% observed; bin 2: 2.12% vs 1.69%), which is small in absolute terms but matters for low-risk stage 1 ECL. `python src/run_calibration.py` (about 35 s once the data is cached) writes the reliability-curve PNG to `outputs/figures/home_credit_reliability.png` and the tables `home_credit_calibration.csv` and `home_credit_reliability.csv` to `outputs/tables/`.

### WoE / Information Value scorecard

Banks usually ship the PD model as a points scorecard, because every bin and its points can be read, challenged and audited. `src/scorecard.py` bins each variable (quantile pre-bins merged until the bad rate is monotone and every bin holds at least 5% of loans; missing values get their own bin; rare categories pool into "other"), computes the Weight of Evidence (ln of good share over bad share, smoothed by 0.5) and the Information Value, fits a logistic regression on the WoE values and rescales the log-odds to points: 600 points at 50:1 odds of good, 20 points to double the odds (PDO). Bins are fitted on the training loans only. `python src/run_scorecard.py` (about 20 s once the data is cached) keeps the 15 variables with the highest IV (all at least 0.02) and writes `home_credit_iv.csv`, `home_credit_scorecard_points.csv`, `home_credit_scorecard_metrics.csv` and `home_credit_scorecard_reliability.csv` to `outputs/tables/`.

Information value on the training loans (reading: 0.1-0.3 medium, 0.3-0.5 strong, above 0.5 very strong, often a sign of a dominant variable to check for leakage):

| Variable | IV |
|---|---|
| ext_source_mean | 0.598 |
| ext_source_min | 0.465 |
| EXT_SOURCE_3 | 0.323 |
| EXT_SOURCE_2 | 0.302 |
| ext_source_prod | 0.252 |
| EXT_SOURCE_1 | 0.146 |
| employed_years | 0.112 |
| age_years | 0.088 |

The three external scores (anonymised third-party scores supplied with the data) dominate, so the high IV of their aggregates is expected rather than leakage. They are strongly correlated with each other, so their IV is not additive; the logistic regression shares the weight among them.

Test-set result (61,503 loans): AUC 0.742, Gini 0.483, KS 0.358, against Gini 0.546 and KS 0.409 for the gradient-boosting champion. The scorecard gives up about 0.06 Gini for a model that can be audited line by line. Scores run from 471 to 644 (median 569); the default rate falls monotonically across score deciles, from 25.4% in the lowest-score decile to 1.4% in the highest.

![Scorecard points per bin for EXT_SOURCE_2, EXT_SOURCE_3, EXT_SOURCE_1 and prev_refused_share, with the share of loans and default rate of each bin](assets/scorecard_points.svg)

The four variables with the widest spread of points are shown above (`python src/plot_scorecard.py` redraws the figure from `home_credit_scorecard_points.csv`). Points rise as the default rate falls, bin by bin, for the three external scores and fall as the share of refused earlier applications rises; this follows from the monotone binning rule and is what makes each line of the card defensible. The `missing` bin of `EXT_SOURCE_1` holds 56% of the loans (8.5% default, 36.4 points) and that of `EXT_SOURCE_3` 20% (9.3% default, 35.0 points): missing values are informative here, and the card prices them instead of imputing.

![Scorecard points per bin for the other 11 scorecard variables, on the same scale as the figure above](assets/scorecard_points_rest.svg)

The other 11 variables are drawn on the same scale, so bar lengths compare across both figures. None of them spreads the points as much as the external scores (widest here: `goods_credit_ratio` and `ext_source_min`, about 15 points each; narrowest: `ext_source_prod`, 0.5 points). `ext_source_mean` has the highest IV of all variables but only the tenth-widest spread of points (`home_credit_scorecard_variables.csv`). `bureau_debt_to_credit_active` and `bureau_share_active` are the only numeric variables whose default rate rises with the value, and `NAME_INCOME_TYPE` is a category, so it has no direction.

The figure shows four of the 15 variables. `variable_summary.py` (called by `run_scorecard.py`, table `home_credit_scorecard_variables.csv`) puts every variable on one line, ranked by spread of points, with its IV rank beside it:

| Variable | IV (rank) | Spread of points (rank) | Missing | Default rate with the value |
|---|---|---|---|---|
| EXT_SOURCE_2 | 0.302 (4) | 31.7 (1) | 0.2% | falls |
| EXT_SOURCE_3 | 0.323 (3) | 26.3 (2) | 19.8% | falls |
| EXT_SOURCE_1 | 0.146 (6) | 22.8 (3) | 56.3% | falls |
| prev_refused_share | 0.069 (13) | 16.6 (4) | 5.4% | rises |
| goods_credit_ratio | 0.071 (12) | 15.2 (5) | 0.1% | falls |
| ext_source_min | 0.465 (2) | 15.0 (6) | 0.1% | falls |
| bureau_debt_to_credit_active | 0.059 (14) | 14.1 (7) | 33.8% | rises |
| NAME_INCOME_TYPE | 0.056 (15) | 12.2 (8) | 0% | categorical |
| employed_years | 0.112 (7) | 11.9 (9) | 17.9% | falls |
| ext_source_mean | 0.598 (1) | 10.3 (10) | 0.1% | falls |

The other five (`bureau_share_active`, `age_years`, `bureau_last_credit_years`, `bureau_oldest_credit_years`, `ext_source_prod`) move the score by 7.2 points or less. The two rankings disagree on purpose: `ext_source_mean` has the highest IV (0.598) but only the tenth-widest spread (10.3 points), and `ext_source_prod` has an IV of 0.252 and moves the score by 0.5 points, most likely because the regression already gets the same information from the three scores it is built from. A low IV with a wide spread is the reverse case: `prev_refused_share` (IV 0.069, rank 13) is the fourth-largest mover, so it carries information the external scores do not. IV says how much a variable separates good from bad alone; the spread says what it adds to this card. The default rate is monotone over the numeric bins for every numeric variable, as the binning rule requires.

How much of that gap is test-set noise? `python src/run_rank_ci.py` (about 30 s once the data is cached) refits both models on the same split and resamples the 61,503 test loans 500 times, scoring both on each draw (95% percentile intervals):

| Metric | Champion | Scorecard | Champion - scorecard |
|---|---|---|---|
| Gini | 0.546 (0.533 to 0.559) | 0.483 (0.469 to 0.495) | 0.063 (0.056 to 0.070) |
| KS | 0.409 (0.398 to 0.423) | 0.358 (0.347 to 0.372) | 0.051 (0.040 to 0.060) |

The champion's advantage is well outside sampling noise. The intervals do not cover the choice of split or the model fit.

Are the scorecard's probabilities usable as PDs? On the same test loans its ECE is 0.0019 and the mean PD is 0.03 percentage points below the observed default rate, with no recalibration step. Unlike the champion, it does not visibly overstate the two safest of ten equal-count bins (1.44% and 2.32% predicted against 1.37% and 2.31% observed). Brier is higher (0.0688 against 0.0668 for the champion) because it ranks loans less well, not because it is miscalibrated. The champion figure in the calibration table above is from a refit on 75% of the training loans, so the comparison is indicative. `run_scorecard.py` prints these figures and writes the ten-bin table to `home_credit_scorecard_reliability.csv`.

Does a correlation filter help? The 15 highest-IV variables include near-duplicates (`ext_source_min` and `ext_source_mean` have a WoE correlation of 0.86), and one variable has a variance inflation factor (VIF) of 9.4. `python src/run_scorecard_filter.py` (about 30 s once the data is cached) goes through the 33 variables with IV >= 0.02 from the highest IV down and drops any whose WoE is correlated above 0.7 (absolute) with one already kept, then keeps the first 15. Five variables go: `ext_source_min`, `EXT_SOURCE_2`, `prev_n_refused`, `bureau_n_closed`, `unemployed_flag`. Same split and test loans:

| Scorecard | Variables | AUC | Gini | KS | Max VIF |
|---|---|---|---|---|---|
| Top 15 by IV | 15 | 0.7415 | 0.4830 | 0.3581 | 9.4 |
| Filtered (WoE correlation <= 0.7) | 15 | 0.7440 | 0.4879 | 0.3665 | 2.0 |

The filtered card is no worse (Gini +0.005, KS +0.008; a paired bootstrap over the same test loans gives 95% intervals of 0.001 to 0.009 for the Gini gap and 0.000 to 0.014 for the KS gap, so the gain is small and covers only test-set sampling, not the choice of split) and has no variable with a VIF above 5, so each coefficient is easier to defend. The filter makes room for `NAME_EDUCATION_TYPE` and `prev_credit_to_application`. The 0.7 threshold is a common convention, not tuned. Tables: `home_credit_scorecard_filter.csv`, `home_credit_scorecard_filter_ci.csv`, `home_credit_scorecard_dropped.csv`.

Does the threshold matter? The same script repeats the filter at five values (15 variables each, same split):

| Max WoE correlation | AUC | Gini | KS | Max VIF |
|---|---|---|---|---|
| 0.5 | 0.7453 | 0.4906 | 0.3685 | 1.6 |
| 0.6 | 0.7440 | 0.4880 | 0.3664 | 1.8 |
| 0.7 | 0.7440 | 0.4879 | 0.3665 | 2.0 |
| 0.8 | 0.7438 | 0.4875 | 0.3652 | 6.3 |
| 0.9 | 0.7415 | 0.4830 | 0.3581 | 9.4 |

From 0.5 to 0.8 the Gini moves by 0.003, so discrimination hardly depends on the choice. The VIF does: a threshold of 0.8 or higher lets a variable with a VIF above 5 back in, and at 0.9 the card is the unfiltered one. The values were compared on the test set, so the slightly higher figure at 0.5 is not a reason to switch (`home_credit_scorecard_thresholds.csv`).

### Cross-validation: how much does the split matter?

The bootstrap intervals above resample the test loans of one fitted model. `python src/run_cv.py` (about 2 minutes once the data is cached) refits both models on five stratified folds of all 307,511 loans, with binning and variable selection redone inside each training fold:

| AUC over 5 folds | Mean | Std | Min | Max |
|---|---|---|---|---|
| Champion (HistGB + history) | 0.774 | 0.004 | 0.770 | 0.779 |
| WoE scorecard | 0.739 | 0.006 | 0.732 | 0.746 |
| Champion - scorecard, same fold | 0.035 | 0.002 | 0.033 | 0.038 |

The hold-out figures (0.773 and 0.742) are inside the fold ranges, and the champion is ahead in every fold. The folds share training loans, so the standard deviation describes this spread and is not a standard error. Hyperparameters are fixed, not tuned inside each fold.

Does the filtered scorecard keep its edge when the variables are chosen on each training fold? `python src/run_cv_scorecard_filter.py` (about 75 s once the data is cached) repeats the comparison of the two cards on the same five folds, with the IV ranking, the correlation filter and the bins redone inside each training fold:

| Over 5 folds | Plain (top 15 by IV) | Filtered (|corr| <= 0.7) | Filtered - plain, same fold |
|---|---|---|---|
| AUC mean (std) | 0.7391 (0.0055) | 0.7408 (0.0070) | +0.0016 (0.0021) |
| Gini mean (std) | 0.478 (0.011) | 0.482 (0.014) | +0.0033 (0.0042) |

The filtered card is ahead in four folds (Gini gap +0.004 to +0.006) and behind in one (-0.004), and in every fold the two cards share 13 of their 15 variables. So the single-split gain of 0.005 Gini is real but small: the average over folds is 0.003, and it is about as large as its fold-to-fold spread. The reason to prefer the filtered card is the lower VIF, not discrimination. Tables: `home_credit_cv_filter_folds.csv`, `home_credit_cv_filter_summary.csv`.

### Out-of-time check

A bank validates a PD model on loans originated after the ones it was fitted on. `src/run_out_of_time.py` (about 50 s once the data is cached) trains the champion (gradient boosting with bureau and previous-application history) on loans applied in 2018-2019 (205,007) and tests it on 2020 (102,504), next to the same model trained on a random sample of the same size and tested on the same 2020 loans.

| Training set | AUC | Gini | KS | Brier | Mean PD | Default rate |
|---|---|---|---|---|---|---|
| Out-of-time (2018-2019) | 0.7757 | 0.5514 | 0.4145 | 0.0662 | 8.07% | 7.98% |
| Random, same size | 0.7760 | 0.5519 | 0.4153 | 0.0661 | 8.07% | 7.98% |

The two are indistinguishable, and AUC is stable by quarter (0.772 to 0.778). This is not evidence that the model is stable over time. The `application_date` column exists only in the Hugging Face mirror (the Kaggle original has no dates), its rank correlation with `SK_ID_CURR` is 1.00000 (dates were assigned in id order), and the default rate is flat at 7.9-8.4% in all twelve quarters. So the split is a mechanical test of the pipeline (no leakage through ids or dates, no dependence on sample size) and the numbers here cannot show drift. A real OOT test needs genuine origination dates, for example the Freddie Mac loan-level data planned for the mortgage extension.

### Cut-off by expected cost

Accepting a defaulter costs the loss given default; rejecting a good applicant costs the lost margin. With calibrated PDs the cost-minimising rule rejects when PD > 1 / (1 + r), where r is the cost of a missed default in units of one lost good applicant. `src/run_cost_threshold.py` (about 20 s once the data is cached) chooses the cut-off on the scorecard's training PDs by grid search and measures cost per applicant on the test loans, next to the closed form and the two trivial policies (default rate 8.07%):

| r | Closed-form cut-off | Empirical cut-off | Cost, empirical | Cost, accept all | Rejected | Defaults caught |
|---|---|---|---|---|---|---|
| 2 | 33.3% | 34.2% | 0.158 | 0.162 | 1.0% | 5.4% |
| 4 | 20.0% | 19.6% | 0.295 | 0.323 | 7.8% | 26.2% |
| 8 | 11.1% | 10.9% | 0.483 | 0.646 | 23.9% | 55.4% |

At r = 4 the cut-off cuts the cost by 9% against accepting everyone, and the closed form is within 0.001 of the empirical cut-off's cost in every row (full table with r = 1, 3, 5 in `home_credit_cost_threshold.csv`). The ratio r is an assumption, not an estimate: the costs here are in units of one lost good applicant and ignore exposure size, so this is a decision rule to adapt, not a pricing result. For r = 1 the best policy is to accept everyone; the grid only reaches the 99th percentile of PD, so the table shows the cheapest cut-off it can reach.

### Score stability (PSI)

A bank monitors a live scorecard with the population stability index of its points: PSI = sum over score bands of (a - e) ln(a / e), with e the share of development loans in a band and a the share of new loans. `src/run_psi.py` (about 20 s once the data is cached) fits the scorecard on the 2018-2019 loans, cuts the points into ten bands of equal development share, and measures PSI for the 2020 loans, for a random split, and for 2020 loans where `EXT_SOURCE_2` is deliberately lowered. Usual reading: below 0.10 stable, 0.10-0.25 some shift, above 0.25 significant.

| Comparison | PSI | Reading |
|---|---|---|
| 2020 loans vs 2018-2019 | 0.0000 | stable |
| Random half of the training loans vs the rest | 0.0002 | stable |
| 2020 loans, `EXT_SOURCE_2` lowered by 0.25 sd | 0.011 | stable |
| 2020 loans, `EXT_SOURCE_2` lowered by 0.5 sd | 0.038 | stable |
| 2020 loans, `EXT_SOURCE_2` lowered by 1 sd | 0.114 | some shift |

The first two rows are zero because the mirror's dates are synthetic (see the out-of-time check), so this shows no drift in the data. The last three are a sensitivity check of the monitor itself: a one standard deviation fall in one of the strongest external scores is needed to cross 0.10, so the index is not a sensitive alarm for a shift in a single variable. The thresholds are conventions, not tests; with 100,000 loans a PSI of 0.01 is already far from sampling noise, so what matters is the trend across vintages.

**PSI per variable.** The score-level index averages over all inputs, so it can stay below 0.10 while one input has moved a lot. `psi.psi_by_variable` computes the same index for each scorecard input (numeric variables: ten reference quantile bands plus a band for missing values; categorical: one band per development category, missing and unseen categories together). `run_psi.py` writes `home_credit_psi_variables.csv`. On the 2020 loans every variable is below 0.0004, as expected with synthetic dates. With `EXT_SOURCE_2` lowered by 1 sd it reads 2.90 (significant shift) while the score-level PSI is only 0.114, and the ranking puts it first. The derived columns built from it (`ext_source_mean`, `ext_source_min`) are not recomputed in this check, so they show no shift; in a real monitor the shift would show up in them too.

## IFRS 9 expected credit loss under macro scenarios

Pipeline, one script per step (each prints its tables; `ifrs9/` scripts download and cache FRED data themselves):

| Step | Module | What it does |
|---|---|---|
| 1 | `ifrs9/fred.py` | FRED series aligned to quarters, macro regressors |
| 2 | `ifrs9/satellite.py` | logit AR(1) model of card charge-offs on unemployment change and GDP growth |
| 3 | `ifrs9/scenarios.py` | baseline / adverse / severely adverse paths over 12 quarters (my own assumptions) |
| 4 | `ifrs9/pd_shift.py` | logit shift of the champion's PDs to the scenario charge-off multiplier |
| 5 | `ifrs9/ecl.py` | SICR staging, discounted PD x LGD x EAD, 50/30/20 scenario weights |
| 6 | `ifrs9/sensitivity.py` | one-at-a-time changes of the main assumptions |

Headline: probability-weighted ECL is 4.99% of EAD (1,835 m on 36.8 bn); +2 pp unemployment adds 11.4%, LGD +/-10 pp adds/removes 15.4%. LGD (65%), EAD (flat `AMT_CREDIT`) and the 3-year horizon are assumptions because the data has no recoveries or payment history, and the macro link comes from US bank card charge-offs, not from the Home Credit book. Details and caveats are in the subsections below.

### Macro data (`ifrs9/fred.py`)

`ifrs9/fred.py` downloads ten US macro and bank-credit series from FRED (unemployment, real GDP, fed funds, 10y yield, CPI, Case-Shiller, and the all-bank delinquency / charge-off rates for credit cards, consumer loans and mortgages), caches them under `data/fred/` (git-ignored) and aligns them to calendar quarters. Monthly and daily series are averaged within the quarter and left missing if the quarter is incomplete; quarterly series are kept as published. It also builds the regressors for the satellite model (GDP growth y/y, 4-quarter change in unemployment, inflation, house-price growth, term spread). Run `python ifrs9/fred.py` for the coverage table. Card delinquency starts in 1991Q1 and charge-offs in 1985Q1; the unemployment rate for 2025Q4 is missing because October 2025 was never published. These are US bank-portfolio series, not Home Credit's own book, so the satellite model is a macro-to-credit-cycle link, not a fit to the Home Credit loans (the mirror's dates carry no cycle).

### Macro satellite model (`ifrs9/satellite.py`)

The satellite model links the all-US-bank credit-card charge-off rate to the economy. It is an autoregressive model on the logit of the rate with two macro drivers:

`logit(c_t) = a + rho * logit(c_(t-1)) + b_u * d_unrate_4q_t + b_g * gdp_growth_yoy_t + e_t`

Estimated by OLS with Newey-West standard errors (4 lags, implemented in numpy and unit-tested against the textbook formulas). Quarters with a missing regressor are dropped, not interpolated. The COVID window 2020Q1-2021Q4 is excluded from the fit: stimulus and payment holidays lowered charge-offs while unemployment jumped, and including it removes the unemployment effect (full-sample b_u = 0.009, t = 0.5). That exclusion is a modelling choice; `python ifrs9/run_satellite.py` prints both fits.

| 1985Q2-2026Q2, n = 156 | coefficient | Newey-West SE | t |
|---|---|---|---|
| constant | -0.512 | 0.092 | -5.6 |
| lagged logit (rho) | 0.854 | 0.026 | 33.2 |
| change in unemployment, 4 quarters (pp) | 0.047 | 0.011 | 4.3 |
| real GDP growth y/y (pp) | -0.008 | 0.006 | -1.4 |

A permanent +1 pp rise in the four-quarter unemployment change multiplies the long-run charge-off rate by about 1.38 (exp(0.047 / (1 - 0.854))). GDP growth has the expected sign but is not significant once unemployment is in the model.

Out-of-sample check: expanding-window one-step-ahead forecasts from 2005Q1 (77 quarters, COVID quarters not scored). RMSE is 0.269 pp for the model against 0.344 pp for the AR(1)-only benchmark (ratio 0.78; Diebold-Mariano t = 2.2, p = 0.03), so the macro terms add real, if modest, forecasting power.

![Card charge-off rate, actual vs fitted](assets/satellite_fit.svg)

`python ifrs9/plot_satellite.py` draws the figure above: the actual rate against the in-sample one-step prediction (the model estimated without the COVID window, applied to every quarter). The fit is close outside COVID (RMSE 0.21 pp) and misses the 2020-2021 quarters (0.76 pp): the model predicts a spike in charge-offs from the unemployment jump that never came, which is the reason that window is excluded. The 2008-2010 peak is tracked but slightly under-shot at the top.

Limits: residuals still show autocorrelation (Ljung-Box(4) p < 0.01, Durbin-Watson 1.84), so the standard errors rely on the HAC correction and the model is a transparent baseline, not a final forecasting tool. The series describes US bank card portfolios, not the Home Credit book. Scenario paths are in the next section; the mapping to loan-level PDs comes after that.

### Macro scenarios (`ifrs9/scenarios.py`)

Three 12-quarter paths (2026Q3 to 2029Q2) feed the satellite model: baseline, adverse and severely adverse. They are **our own transparent assumptions, not the Federal Reserve's published scenarios**: piecewise-linear knots for the unemployment change and for GDP growth y/y, shaped like a supervisory stress (GDP contraction, unemployment up for about two years, partial recovery). The four-quarter unemployment change the model needs is computed from the observed history joined to the scenario level path (the missing 2025Q4 unemployment value is interpolated for this step only).

| Scenario | Unemployment peak | GDP growth y/y trough | Card charge-offs, peak | 3-year mean |
|---|---|---|---|---|
| Baseline | 4.3% (flat) | 2.0% | 2.65% | 2.64% |
| Adverse | 6.8% | -1.5% | 3.80% (2028Q1) | 3.31% |
| Severely adverse | 9.8% | -6.0% | 5.68% (2028Q2) | 4.35% |

Starting point: 2.66% in 2026Q2. `python ifrs9/run_scenarios.py` prints the quarterly paths and writes the chart to `outputs/figures/`. Read the severe path with care: the model is estimated on 1985-2026 without COVID and its unemployment coefficient is modest (a 5.5 pp unemployment rise lifts charge-offs to about 5.7%, roughly twice the baseline), below the 2010Q1 peak of 6.6% in the data. It is a calibrated-to-history response, not a worst case; if a harsher path is needed, change the knots in `SCENARIOS`.

### Scenario PDs (`ifrs9/pd_shift.py`)

The champion's loan-level PDs (61,503 test loans, mean 8.06% vs 8.07% observed) are treated as through-the-cycle 12-month PDs that hold under the baseline. For each future quarter the portfolio mean PD is scaled by the satellite multiplier (scenario charge-off rate / baseline charge-off rate), implemented as one common shift of every loan's logit PD found by bisection. This keeps PDs inside (0, 1) and the loan ranking unchanged. Quarterly PDs are read as annual rates and converted to hazards, `1 - (1 - PD)^(1/4)`; cumulative PD is `1 - prod(1 - hazard)`. Lifetime PD uses the 12-quarter horizon as an assumed remaining life, with no prepayment or amortisation, so it is an upper bound for shorter loans.

| Scenario | Peak multiplier | Mean 12-month PD | Mean 3-year PD |
|---|---|---|---|
| Baseline | 1.00 | 8.06% | 20.56% |
| Adverse | 1.42 (q8) | 9.04% | 25.06% |
| Severely adverse | 2.15 (q8) | 10.19% | 31.67% |

`python ifrs9/run_pd_shift.py` refits the champion (about 40 s once the data are cached) and writes `outputs/tables/pd_by_scenario.csv`. Caveat: the multiplier comes from US bank card charge-offs, not from the Home Credit book, so it transfers the shape of the credit cycle, not Home Credit's own sensitivity.

### Expected credit loss (`ifrs9/ecl.py`)

ECL per loan = sum over quarters of marginal PD x LGD x EAD, discounted at the effective interest rate, with defaults in mid-quarter. Stage 1 uses the next 4 quarters, stage 2 the whole 12-quarter horizon; scenario ECLs are weighted 50% baseline / 30% adverse / 20% severely adverse. Assumptions, all mine and all changeable in `ifrs9/run_ecl.py`: EAD = `AMT_CREDIT` (no amortisation, 36.8 bn on the 61,503 test loans), LGD 65% flat (unsecured consumer credit; the data has no recoveries), discount rate 15%. The SICR rule moves a loan to stage 2 if its probability-weighted lifetime PD is at least 2x its origination PD (baseline lifetime PD) and at least 1 pp higher. No loan is stage 3: the book is treated as performing at the reporting date, and the realised default flag is not used for staging (look-ahead). There is no 30+ days-past-due backstop because the application table has no payment history.

| ECL as % of EAD | 12-month | Lifetime (3 years) |
|---|---|---|
| Baseline | 4.59 | 10.48 |
| Adverse | 5.14 | 12.78 |
| Severely adverse | 5.78 | 16.15 |
| Probability-weighted | 4.99 | 12.31 |

Result: with the 2x rule every loan stays in stage 1, so the reported ECL is the weighted 12-month figure, 1,835 m or 4.99% of EAD. The macro scenarios lift the multiplier by at most about 2.2 in one quarter, which is not enough for a cumulative lifetime PD to double. Staging is sensitive to the threshold: at 1.25x, 23% of loans move to stage 2 under the weighted view (71% under adverse only, 97% under severe only); at 1.5x only the severe view triggers it (85%). Treat the 2x choice as a policy parameter, not a finding; the sensitivity table below puts a number on it. `python ifrs9/run_ecl.py` prints all of this and writes `outputs/tables/ecl_summary.csv` and `ecl_by_scenario.csv`; `python ifrs9/plot_ecl.py` turns the latter into the figure at the top of this README.

Where the ECL sits: ranking the 61,503 loans by baseline 12-month PD and cutting them into deciles (`outputs/tables/ecl_by_pd_decile.csv`), coverage (reported ECL / EAD) rises from 0.95% in the safest decile to 18.1% in the riskiest, and that top decile carries 31% of the total ECL on 9% of the EAD. The observed default rate follows the mean PD closely in every decile (1.2% vs 1.4% at the bottom, 29.1% vs 28.0% at the top), so the split is not an artefact of the PD shape. The realised default flag is used only for this check, never for staging.

### ECL sensitivity (`ifrs9/sensitivity.py`)

`python ifrs9/run_sensitivity.py` (about 5 s once the champion PDs are cached) changes one assumption at a time from the base case and reports the reported ECL (stage-appropriate, probability-weighted) and the share of loans in stage 2. For the macro rows, every scenario's unemployment path is raised by 1 or 2 pp (ramped in over four quarters, then held), the satellite model is re-run, and the PD shift and ECL are recomputed. The charge-off multiplier is measured against the original baseline, so the baseline gets worse too, and the origination PD in the SICR test stays the original one.

| Case | ECL (m) | % of EAD | Change vs base | Stage 2 |
|---|---:|---:|---:|---:|
| Base (LGD 65%, discount 15%, weights 50/30/20, SICR 2x) | 1,835 | 4.99 | - | 0.0% |
| Unemployment +1 pp | 1,935 | 5.26 | +5.4% | 0.0% |
| Unemployment +2 pp | 2,043 | 5.56 | +11.3% | 0.0% |
| SICR ratio 1.25x | 2,084 | 5.67 | +13.5% | 23.0% |
| SICR ratio 1.5x | 1,835 | 4.99 | 0.0% | 0.0% |
| LGD 55% / 75% | 1,553 / 2,118 | 4.22 / 5.76 | -15.4% / +15.4% | 0.0% |
| Discount rate 10% / 20% | 1,876 / 1,798 | 5.10 / 4.89 | +2.2% / -2.1% | 0.0% |
| Weights 70/20/10 | 1,771 | 4.82 | -3.5% | 0.0% |
| Weights 30/40/30 | 1,899 | 5.17 | +3.5% | 0.0% |
| Weights 100/0/0 (baseline only) | 1,687 | 4.59 | -8.1% | 0.0% |

Reading it: LGD is the largest single lever (ECL is linear in it, and the data has no recoveries, so 65% is an assumption, not an estimate). The staging threshold matters as much as a 2 pp unemployment shock because it switches loans from a 12-month to a 3-year horizon; at 1.5x the weighted view triggers nothing. Scenario weights move ECL by under 4% each way, and moving all weight to the baseline removes about 8%. The macro rows inherit the limits of the satellite model: the unemployment effect comes from US card charge-offs, not from this book. Results are written to `outputs/tables/ecl_sensitivity.csv`. `python ifrs9/plot_sensitivity.py` draws the same changes as a tornado chart (`assets/ecl_sensitivity_tornado.svg`): one bar per assumption from its lowest to its highest case, so the ranking is visible at a glance.

![Tornado chart: change in ECL vs base case by assumption](assets/ecl_sensitivity_tornado.svg)

## Synthetic demo (used by the unit tests)

The original pipeline below (`python src/main.py`) runs on the synthetic generator; its numbers are not real-world performance.

### Synthetic-data results

| Model | CV AUC | Test AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| Logistic Regression | 0.691 ± 0.012 | 0.669 | 0.548 | 0.694 |
| Random Forest | 0.680 ± 0.007 | 0.643 | 0.421 | 0.768 |
| Gradient Boosting | 0.664 ± 0.005 | 0.646 | 0.404 | 0.787 |

Logistic Regression achieves the best ROC-AUC, consistent with established findings in credit scoring literature that interpretable linear models are competitive when features are well-engineered.

## Features

**10 numeric:** age, income, employment years, loan amount, loan duration, loan-to-income ratio, existing debts, credit utilization, number of previous loans, months since last default.

**3 categorical:** loan purpose, housing status, employment type.

**Target:** binary default indicator (1 = default within loan term).

Dataset: 5,000 synthetic applicants, ~26% default rate, generated with realistic correlations between applicant characteristics and default probability.

## Pipeline Architecture

Each model uses a full sklearn `Pipeline` to prevent data leakage:

```
ColumnTransformer
  ├── Numeric features  → StandardScaler
  └── Categorical       → OneHotEncoder (handle_unknown='ignore')
        ↓
  Classifier (LR / RF / GBM)
```

## Outputs

Every script writes into `outputs/` (git-ignored; the committed figures are `assets/ecl_by_scenario.svg`, `assets/ecl_sensitivity_tornado.svg`, `assets/satellite_fit.svg`, `assets/scorecard_points.svg` and `assets/scorecard_points_rest.svg`).

| Script | Writes |
|---|---|
| `src/run_home_credit.py` | `tables/home_credit_models.csv`, `home_credit_history_gain.csv`, `home_credit_deciles.csv` |
| `src/run_calibration.py` | `tables/home_credit_calibration.csv`, `home_credit_reliability.csv`, `figures/home_credit_reliability.png` |
| `src/run_scorecard.py` | `tables/home_credit_iv.csv`, `home_credit_scorecard_points.csv`, `home_credit_scorecard_metrics.csv`, `home_credit_scorecard_reliability.csv`, `home_credit_scorecard_variables.csv` |
| `src/run_scorecard_filter.py` | `tables/home_credit_scorecard_filter.csv`, `home_credit_scorecard_filter_ci.csv`, `home_credit_scorecard_dropped.csv` |
| `src/run_rank_ci.py` | `tables/home_credit_rank_ci.csv` |
| `src/run_out_of_time.py` | `tables/home_credit_oot.csv`, `home_credit_oot_quarterly.csv` |
| `src/run_cv.py` | `tables/home_credit_cv_folds.csv`, `home_credit_cv_summary.csv` |
| `src/run_importance.py` | `tables/home_credit_importance.csv` |
| `src/run_cost_threshold.py` | `tables/home_credit_cost_threshold.csv` |
| `src/run_psi.py` | `tables/home_credit_psi.csv` |
| `src/run_cv_scorecard_filter.py` | `tables/home_credit_cv_filter_folds.csv`, `home_credit_cv_filter_summary.csv` |
| `ifrs9/run_scenarios.py` | `figures/scenario_chargeoffs.png` |
| `ifrs9/run_pd_shift.py` | `tables/pd_by_scenario.csv`, `champion_test_pd.csv` (cache of the champion's test PDs) |
| `ifrs9/run_ecl.py` | `tables/ecl_summary.csv`, `ecl_by_scenario.csv`, `ecl_by_pd_decile.csv` |
| `ifrs9/run_sensitivity.py` | `tables/ecl_sensitivity.csv` |
| `ifrs9/plot_sensitivity.py` | `assets/ecl_sensitivity_tornado.svg` (committed) |
| `ifrs9/plot_satellite.py` | `assets/satellite_fit.svg` (committed) |
| `src/main.py` (synthetic demo) | charts and tables of the synthetic pipeline |

`ifrs9/run_satellite.py` only prints the fit, diagnostics and out-of-sample scores.

## Quick Start

```bash
git clone https://github.com/davidepellegrino-stack/credit-scoring-model.git
cd credit-scoring-model
pip install -r requirements.txt

# Part 1: PD model on the real Home Credit loans (downloads the data on first run)
python src/run_home_credit.py
python src/run_calibration.py
python src/run_scorecard.py
python src/run_scorecard_filter.py
python src/run_rank_ci.py
python src/run_out_of_time.py
python src/run_cv.py
python src/run_importance.py
python src/run_cv_scorecard_filter.py
python src/run_cost_threshold.py
python src/run_psi.py

# Part 2: IFRS 9 ECL under macro scenarios (downloads FRED series on first run)
python ifrs9/run_satellite.py
python ifrs9/run_scenarios.py
python ifrs9/run_pd_shift.py    # first run refits the champion model (a few minutes)
python ifrs9/run_ecl.py
python ifrs9/run_sensitivity.py
python ifrs9/plot_ecl.py        # redraws assets/ecl_by_scenario.svg
python ifrs9/plot_sensitivity.py   # redraws assets/ecl_sensitivity_tornado.svg
python ifrs9/plot_satellite.py     # redraws assets/satellite_fit.svg (needs the FRED cache)
python src/plot_scorecard.py    # redraws assets/scorecard_points.svg and scorecard_points_rest.svg (needs run_scorecard.py first)

# Synthetic demo only
python src/main.py
```

The steps of part 2 depend on the earlier ones: `run_pd_shift.py` caches the champion's test PDs, and `run_ecl.py` and `run_sensitivity.py` read that cache and the scenario PDs.

### Tests

```bash
pip install pytest
pytest -q
```

The suite needs no network and no downloaded data: the real-data code is tested on small fixtures and the synthetic generator. It covers the loaders and schema checks, the application and history features, metrics (Gini, KS, deciles), calibration, the WoE scorecard, the out-of-time split, the cross-validation folds, permutation importance, the FRED alignment, the satellite model, the scenarios, the PD shift, ECL staging and discounting, the sensitivity table and the figure, plus the synthetic generator and the sklearn pipelines. It runs on every push via GitHub Actions (Python 3.10 and 3.12).

## Project Structure

```
credit-scoring-model/
├── src/
│   ├── config.py           # All parameters and paths
│   ├── generate_data.py    # Synthetic dataset generator (tests)
│   ├── data_home_credit.py # Home Credit download, cache, validation
│   ├── features_home_credit.py # Application-form features
│   ├── features_history.py # Bureau and previous-application aggregates
│   ├── run_home_credit.py  # LR / RF / GBM on the real loans, with and without history
│   ├── calibration.py      # ECE, reliability table, Platt and isotonic calibrators
│   ├── run_calibration.py  # Calibration of the champion on a held-out split
│   ├── scorecard.py        # WoE binning, Information Value, points scorecard
│   ├── run_scorecard.py    # Scorecard on the real loans vs the champion
│   ├── run_scorecard_filter.py  # Scorecard with a WoE correlation filter, VIF check
│   ├── plot_scorecard.py   # README figure: points per bin (SVG)
│   ├── variable_summary.py # One line per scorecard variable: IV, points spread, direction
│   ├── run_rank_ci.py      # Bootstrap intervals for Gini and KS, champion vs scorecard
│   ├── out_of_time.py      # Time split, date/id diagnostic, per-quarter table
│   ├── run_out_of_time.py  # Train 2018-2019, test 2020
│   ├── cross_validation.py # Stratified k-fold AUC with shared folds
│   ├── run_cv.py           # 5-fold AUC of champion and scorecard
│   ├── importance.py       # Permutation importance (single columns and groups)
│   ├── run_importance.py   # Importance of the champion on the test set
│   ├── run_cost_threshold.py  # cut-off by expected cost
│   ├── run_psi.py          # PSI of the scorecard points, with a deliberate shift
│   ├── psi.py              # population stability index by score band
│   ├── cost_threshold.py   # expected cost, closed-form and empirical cut-off
│   ├── run_cv_scorecard_filter.py  # 5-fold AUC / Gini of plain vs filtered scorecard
│   ├── models.py           # sklearn pipelines + evaluation
│   ├── visualizations.py   # All charts
│   └── main.py             # End-to-end pipeline
├── ifrs9/
│   ├── fred.py             # FRED download, quarterly alignment, macro regressors
│   ├── satellite.py        # macro satellite model: ARX logit, Newey-West SEs, OOS check
│   ├── run_satellite.py    # fit, diagnostics and out-of-sample scores
│   ├── plot_satellite.py   # README figure: fitted vs actual charge-off rate (SVG)
│   ├── scenarios.py        # baseline / adverse / severely adverse macro paths
│   ├── run_scenarios.py    # scenario charge-off paths and chart
│   ├── pd_shift.py         # logit shift of loan PDs to a scenario multiplier
│   ├── run_pd_shift.py     # 12-month and 3-year PD by scenario
│   ├── ecl.py              # SICR staging, discounted ECL, scenario weighting
│   ├── run_ecl.py          # ECL table by scenario and stage
│   ├── plot_ecl.py         # README figure: ECL by scenario (SVG)
│   ├── sensitivity.py      # ECL sensitivity: unemployment shift, SICR, LGD, discount rate, weights
│   ├── plot_sensitivity.py # README figure: tornado chart of the sensitivity table (SVG)
│   └── run_sensitivity.py  # sensitivity table
├── tests/                  # pytest suite (fixtures only, no network)
├── data/                   # Downloaded Home Credit and FRED caches (git-ignored)
├── outputs/
│   ├── figures/            # PNG charts
│   └── tables/             # CSV result tables
├── requirements.txt
└── README.md
```

## Methodology Notes

**Why three models?** Logistic regression is the interpretable baseline usual in retail credit; random forest and gradient boosting are challengers that capture non-linearities and interactions. On the real loans gradient boosting is the champion, and the WoE scorecard shows what the auditable alternative gives up.

**Discrimination and calibration:** with an 8% default rate, accuracy says little (predicting "no default" for everyone scores 92%). Ranking is measured with AUC, Gini and KS, and the level of the PDs with the Brier score and ECE, because expected credit loss uses the PD itself, not only its rank.

**Class weighting:** none of the three models fitted on Home Credit reweights or resamples the classes, so their scores stay on the scale of the observed default rate (see the calibration section for the champion). Only the synthetic demo uses `class_weight="balanced"` for logistic regression and random forest; that inflates predicted probabilities, so its outputs should not be read as PDs.

## Requirements

- Python 3.10+ (CI runs 3.10 and 3.12)
- scikit-learn, pandas, numpy, scipy, matplotlib, seaborn, pyarrow (see `requirements.txt`)

## Author

Davide Pellegrino · M2 Financial Economics, Université Paris 1 Panthéon-Sorbonne · [LinkedIn](https://www.linkedin.com/in/pellegrino-davide/)

Other projects: [Sanctions and privacy coins (M1 thesis)](https://github.com/davidepellegrino-stack/sanctions-privacy-coins) · [Portfolio risk analyzer](https://github.com/davidepellegrino-stack/portfolio-risk-analyzer)
