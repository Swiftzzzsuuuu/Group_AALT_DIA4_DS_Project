# AI audit – Group AALT (DIA4)

We used Claude to draft code and text. We ran every notebook and compared the outputs with what the AI had written. Errors found so far (the prompts they come from are in PROMPT_LOG.md):

# Week 2

## 1. Wrong version of the dataset (Léo – data)
The first CSV the AI found was the Kaggle re-upload: 34 features instead of 36 (no admission grade, no previous qualification grade) and course codes 1–17 instead of the UCI codes.
Caught: column count and codes did not match the UCI variable table.
Fix: used a copy with the UCI format (37 columns, 2209 / 1421 / 794 students per class), checked against a second copy.

## 2. Silent failure in the AutoML search (Axel – AutoML)
The L1 feature selector used solver="liblinear", which does not handle 3 classes. With the default error_score=nan, all these configurations failed without any message and were just left out of the ranking.
Caught: re-ran with error_score="raise", which gave "liblinear does not support multiclass".
Fix: solver="saga", and error_score="raise" kept.

## 3. Calibration conclusion written before the results (Adam – baseline)
The text said class weights over-estimate the dropout probability.
Caught: the output shows a mean predicted probability of 0.309 vs a real rate of 0.321, so no over-estimation.
Fix: conclusion rewritten from the actual numbers.

## 4. Wrong comment on the C parameter (Adam – baseline)
The text said the score is flat for C >= 0.1.
Caught: nested CV picked C between 0.03 and 0.3, best score at C = 0.1.
Fix: text corrected (differences smaller than one std, C = 1 kept as reference).

## 5. False claim about column names (Timéo – EDA)
The summary said the column names contained a hidden tab.
Caught: the check cell printed an empty list for our file.
Fix: claim removed.

# Week 3

## 6. Optimistic score in the nested CV (Léo – boosting)
The first version returned the best_score_ of the inner search as the result of each fold, so the score was measured on the folds used for tuning.
Caught: the scores were higher than the outer fold scores for every model.
Fix: only the outer fold score is reported (run_folds), the search stays inside the outer training fold.

## 7. SMOTE in a scikit-learn Pipeline (Adam – imbalance)
The AI put SMOTE as a step of a sklearn Pipeline, which does not accept samplers.
Caught: TypeError when fitting the pipeline.
Fix: imblearn Pipeline, so SMOTE and undersampling are only applied to the training folds.

## 8. Early stopping on the validation fold (Timéo – TabNet)
The example used the outer validation fold as eval_set for early stopping, so this fold was used to choose the number of epochs. The text also said TabNet should beat boosting.
Caught: reading the code; the results then showed TabNet is the weakest model (0.626 vs 0.702 for LightGBM).
Fix: 15% inner validation split for early stopping and the choice of configuration; claim replaced by the critical benchmark (Grinsztajn et al., 2022) and our results.

## 9. Macro variables in the cohort validation (Axel – AutoML v0.2)
The leave-one-cohort-out code kept unemployment, inflation and GDP as features, but they define the cohort and are constant in the test cohort.
Caught: checking which columns were used in each fold.
Fix: the 3 macro variables are removed from the preprocessor for this validation.

## 10. Wrong conclusion on XGBoost (Léo – boosting)
The text said XGBoost has a lower dropout recall and Enrolled F1 because it favours the majority class.
Caught: the output shows the highest dropout recall of all models (0.759) and the lowest Enrolled F1 (0.423).
Fix: text corrected: without class weights XGBoost neglects Enrolled, not Dropout.

## 11. Wrong ranking of the imbalance strategies (Adam – imbalance)
The text said class weights and SMOTE give close results and that undersampling has the lowest accuracy.
Caught: class weights are clearly better (LightGBM 0.703 vs 0.679 with SMOTE) and the lowest accuracy is LogReg + SMOTE (0.712), not undersampling.
Fix: conclusions rewritten from the table.

## 12. One-hot names mapped to the wrong feature (Timéo – TabNet)
To sum the TabNet importances back to the original features, the first version matched column names by prefix: num__previous_qualification_grade would have been counted as a category of previous_qualification.
Caught: reading the mapping line before running it.
Fix: prefix matching only for the one-hot (nom__) columns, longest match first; exact name for the others.
Also corrected: the conclusion claimed that the masks rank tuition fees high and that TabNet is less stable; the outputs show tuition fees outside the top 10 and a std (0.023) similar to the other models.

## 13. Duplicated models and wrong claim in the final comparison (Axel – ensembles)
The final table counted "LogReg + weights (argmax)" (identical to the baseline) and "LightGBM + weights (argmax)" as separate models, and the analysis said soft voting is more stable than LightGBM.
Caught: identical rows in the table; std 0.027 for soft voting vs 0.025–0.028 for LightGBM.
Fix: duplicates removed from the comparison, "more stable" removed.

## Points from week 2, checked in week 3
- SMOTE before the split: checked, resampling is only inside the imblearn pipeline on the training folds (notebook 06).
- Enrolled F1 of 0.84 (Villar & de Andrade, 2024): not reached with our protocol (best Enrolled F1 = 0.527, soft voting). Their resampling protocol is not detailed enough to check it; we do not resample the validation data and we only use semester-1 information, so the results are not directly comparable (see the literature part of the report).

# Week 4

## 14. Over-claims in the final report summary (Axel – report)
The first draft of the report said that "12 models" were compared and that the gain over the baseline was positive "in all bootstrap resamples".
Caught: counting the models in the comparison table, and the notebook prints the share of positive resamples rounded to 2 decimals (1.00), which does not mean all of them.
Fix: "about ten models" and "more than 99% of the resamples".

## Checks done in week 4
- The test set is only read in notebooks 09 and 10; the final model and the dropout threshold (t = 0.31) are fixed on the training set before (src/final_model.py).
- Every number quoted in the final report and in the slides was checked against results/final_test_results.json and results/final_test_metrics.csv.
