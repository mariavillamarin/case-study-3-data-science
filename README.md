# Case Study 3 – COMPAS Risk Score Analysis

## Overview

This repository contains a practical data analysis case study focused on the **COMPAS risk assessment system**. The notebook evaluates whether COMPAS risk scores are useful and fair for predicting criminal recidivism, using the `compas-scores.csv` dataset.

The analysis is structured around data quality assessment, feature engineering, contingency-table evaluation, fairness comparisons across demographic groups, and predictive-capacity comparison between general and violent recidivism risk.

> Note: although the original notebook file is named `COMPAS-Caso Practico 2.ipynb`, this README treats it as **Case Study 3**, as requested.

## Files

| File | Description |
|---|---|
| `COMPAS-Caso Practico 2.ipynb` | Main Jupyter Notebook containing the full analysis. |
| `compas-scores.csv` | Dataset used in the notebook. It contains COMPAS scores, demographic attributes, screening dates, offense dates, and recidivism indicators. |

If your dataset file is named `compas-scores(1).csv`, either rename it to `compas-scores.csv` or update the notebook loading line accordingly:

```python
df = pd.read_csv("compas-scores(1).csv")
```

## Objectives

The notebook addresses the following analytical questions:

1. Load the data and perform exploratory analysis.
2. Evaluate the quality of the data, especially:
   - completeness,
   - validity,
   - temporal consistency,
   - recency and observation-window comparability.
3. Assess whether `is_recid` and `is_violent_recid` are appropriate target variables.
4. Create improved two-year recidivism features:
   - `recid_2y`
   - `violent_recid_2y`
5. Generate a contingency table using a preventive-action threshold of COMPAS score `>= 7`.
6. Identify Type I and Type II errors.
7. Compare COMPAS risk assignments by sex and race.
8. Evaluate whether higher average scores for some demographic groups can be considered fair.
9. Compare COMPAS predictive capacity for:
   - general recidivism,
   - violent recidivism.

## Dataset Description

The dataset contains individual-level records with demographic information, COMPAS screening results, criminal case information, and recidivism indicators.

Key variables used in the analysis include:

| Variable | Description |
|---|---|
| `compas_screening_date` | Date when the COMPAS assessment was performed. |
| `decile_score` | COMPAS general recidivism risk score from 1 to 10. |
| `v_decile_score` | COMPAS violent recidivism risk score from 1 to 10. |
| `is_recid` | Original indicator of general recidivism. |
| `r_offense_date` | Date of the general recidivism offense. |
| `is_violent_recid` | Original indicator of violent recidivism. |
| `vr_offense_date` | Date of the violent recidivism offense. |
| `sex` | Sex of the individual. |
| `race` | Race category of the individual. |

## Methodology

### 1. Data Loading

The notebook starts by importing the required Python libraries and loading the COMPAS dataset with `pandas`.

Date columns are converted to `datetime` format:

```python
for c in ["compas_screening_date", "r_offense_date", "vr_offense_date"]:
    df[c] = pd.to_datetime(df[c], errors="coerce")
```

This conversion is necessary for temporal validation and for creating two-year recidivism features.

### 2. Data Quality Assessment

The analysis evaluates whether the key fields are complete and valid.

The notebook checks:

- missing values in relevant variables;
- whether recidivism dates are missing only when no recidivism occurred;
- whether COMPAS scores are within the valid range from 1 to 10;
- whether recidivism indicators contain unexpected values;
- whether recidivism dates occur after the COMPAS screening date.

A relevant finding is that missing values in `r_offense_date` and `vr_offense_date` should not automatically be considered data-quality problems. These dates are naturally absent when a person did not recidivate.

### 3. Validity of Original Recidivism Variables

The notebook argues that `is_recid` and `is_violent_recid` are not fully adequate for evaluating COMPAS prediction accuracy across the whole dataset.

The main reasons are:

- not all individuals have the same observation period after the COMPAS screening date;
- `is_recid` contains `-1`, which is not a clean binary value;
- using these variables directly may introduce bias into model evaluation.

### 4. Two-Year Recidivism Features

To make the evaluation more consistent, the notebook creates homogeneous target variables based on a two-year observation window.

The engineered variables are:

```python
recid_2y
violent_recid_2y
```

The logic is:

- `1`: the person recidivated within 730 days after COMPAS screening;
- `0`: the person did not recidivate within 730 days;
- `NaN`: the case does not have enough follow-up time to be evaluated reliably.

This makes the target variable more appropriate for predictive-performance analysis.

### 5. Contingency Table

The notebook uses a threshold of `decile_score >= 7` to classify an individual as high risk.

Definitions used:

| Case | Meaning |
|---|---|
| True Positive | COMPAS predicts high risk and the person recidivates. |
| False Positive | COMPAS predicts high risk but the person does not recidivate. |
| True Negative | COMPAS predicts low risk and the person does not recidivate. |
| False Negative | COMPAS predicts low risk but the person recidivates. |

In this context:

- **Type I error** = false positive;
- **Type II error** = false negative.

### 6. Fairness Analysis

The notebook compares average COMPAS scores and observed recidivism rates across demographic groups.

Groups analyzed include:

- men and women;
- African-American and Caucasian individuals.

The analysis shows that COMPAS assigns, on average, higher scores to men than to women and higher scores to African-American individuals than to Caucasian individuals. However, the notebook also notes that observed recidivism rates differ across these groups.

The key conclusion is that differences in average scores alone are not sufficient to determine whether the system is fair. A fairness analysis should also compare error rates and predictive behavior across groups.

### 7. Predictive Capacity

The notebook compares the predictive capacity of COMPAS for:

- general recidivism;
- violent recidivism.

The metric used is **AUC-ROC**.

The reported results are:

| Risk Type | Score Variable | Target Variable | AUC |
|---|---|---|---|
| General recidivism | `decile_score` | `recid_2y` | 0.668 |
| Violent recidivism | `v_decile_score` | `violent_recid_2y` | 0.652 |

Based on these values, COMPAS shows slightly higher predictive capacity for general recidivism than for violent recidivism.

## Requirements

The notebook uses the following Python libraries:

```txt
pandas
numpy
matplotlib
scikit-learn
```

You can install them with:

```bash
pip install pandas numpy matplotlib scikit-learn
```

## How to Run

1. Clone or download this project.
2. Place the dataset in the same folder as the notebook.
3. Make sure the dataset filename matches the filename used in the notebook:

```python
df = pd.read_csv("compas-scores.csv")
```

4. Open the notebook:

```bash
jupyter notebook "COMPAS-Caso Practico 2.ipynb"
```

5. Run the cells in order.

## Expected Outputs

The notebook produces:

- data previews and column inspection;
- missing-value checks;
- score validity checks;
- temporal consistency checks;
- two-year recidivism target variables;
- contingency table for the `>= 7` risk threshold;
- bar charts comparing scores and recidivism rates by sex and race;
- AUC-ROC comparison between general and violent recidivism prediction.

## Main Conclusions

The main conclusions of the case study are:

1. The original recidivism indicators should not be used directly without considering follow-up time.
2. A two-year observation window produces more reliable target variables for evaluation.
3. A COMPAS score threshold of `>= 7` can be used to define high-risk predictions and build a contingency table.
4. False positives represent Type I errors, while false negatives represent Type II errors.
5. COMPAS assigns higher average scores to some demographic groups, but fairness cannot be assessed only through average scores.
6. AUC-ROC suggests that COMPAS has slightly better predictive performance for general recidivism than for violent recidivism.

## Suggested Improvements

Possible improvements for future versions of the analysis include:

- calculating false positive rates and false negative rates by demographic group;
- comparing calibration across groups;
- adding ROC curves visually;
- improving code robustness by standardizing file names;
- fixing label inconsistencies in the contingency-table extraction section;
- exporting summary tables and figures to external files.
