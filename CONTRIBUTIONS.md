# Contributions – Group AALT (DIA4)

## Timéo Brajon – Data quality and EDA
Notebook: notebooks/01_eda_data_quality.ipynb
Missing values, duplicates, variable types, class imbalance, outliers, zero grades, cohort variables, correlations.
Reviewed by: Léo

## Léo Chen – Cleaning, features and split
Files: src/features.py, notebooks/02_preprocessing_split.ipynb, data/processed/
Column renaming, engineered features, scenarios A/B/C, encoding pipeline, train/test split, leakage checks.
Reviewed by: Adam

## Adam Gaabi – Baseline and evaluation
Notebook: notebooks/03_baseline.ipynb
CV protocol, metrics, dummy and logistic regression baselines, tuning of C, calibration, sensitivity test.
Reviewed by: Axel

## Axel Warot – AutoML v0.1
Notebook: notebooks/04_automl_v0_1.ipynb
Search space, randomised search over 6 models, comparison with the baseline.
Reviewed by: Timéo

# Week 3

## Léo Chen – Limitations of v0.1 and gradient boosting
Notebook: notebooks/05_boosting_nested_cv.ipynb
Nested CV protocol, random forest, HistGradientBoosting, LightGBM, XGBoost, paired comparison with the baseline, final hyperparameters.
Reviewed by: Adam

## Adam Gaabi – Class imbalance and decision threshold
Notebook: notebooks/06_imbalance_threshold.ipynb
Class weights vs SMOTE vs undersampling, dropout threshold chosen inside the training folds.
Reviewed by: Timéo

## Timéo Brajon – Out-of-course model (TabNet)
Notebook: notebooks/07_tabnet.ipynb
TabNet (Arik & Pfister, 2021) and MLP, early stopping, feature importance from the masks.
Reviewed by: Axel

## Axel Warot – AutoML v0.2, ensembles and final comparison
Files: src/evaluation.py, notebooks/08_automl_v0_2_ensembles.ipynb
Shared evaluation folds, soft voting and stacking, scenarios A/B/C, leave-one-cohort-out, overfitting check, comparison of all models.
Reviewed by: Léo

# Week 4

## Adam Gaabi – Final evaluation on the test set
Files: src/final_model.py, notebooks/09_final_test_evaluation.ipynb
Final model and threshold frozen on the training set, single evaluation on the test set, bootstrap confidence intervals, scenarios A/B/C.
Reviewed by: Léo

## Léo Chen – Interpretation and error analysis
Notebook: notebooks/10_interpretation_errors.ipynb
Permutation importance, errors by class and by course, missed dropouts, calibration on the test set.
Reviewed by: Adam

## Timéo Brajon – Presentation
Slides of the final presentation.
Reviewed by: Axel

## Axel Warot – Final report
File: report/Report_Group_AALT_DIA4.tex / .pdf (structure of the course template, LaTeX).
Reviewed by: Timéo

## Shared
Reports and ai_governance files: everyone, compiled by Axel.
