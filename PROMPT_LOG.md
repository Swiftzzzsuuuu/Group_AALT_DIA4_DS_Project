# Prompt log – Group AALT (DIA4)

Main prompts sent to Claude for code and text drafting. For each one: who sent it, the prompt, and what we kept or rejected.
Errors found in the answers are detailed in AI_AUDIT.md.

## Week 1 – specification

We did not use AI for the week 1 report.

## Week 2 – prompts

### 1. Timéo – EDA

**Prompt:**
```
I have the UCI student dropout dataset (data.csv, separator ";", 4424 rows, 37 columns, target = Dropout /
Enrolled / Graduate). Write the data quality checks in pandas: missing values, duplicates, types, outliers
with IQR, and the target distribution. Don't scale or encode anything here, it's only exploration.
Only write comments that the outputs actually show.
```
**Kept / Rejected:** kept the checks; removed the comment about a hidden tab in column names, our file
had none (AI_AUDIT §5).

### 2. Léo – features and split

**Prompt:**
```
For the same dataset, write a function that adds approval_rate = approved / enrolled and a no_grade flag
for semester 1 and 2. Then do a stratified 80/20 train/test split with random_state=42 and save both files.
Scenario A must not use any semester column and scenario B no semester 2 column.
The encoding and scaling must not be fitted here, only later in a Pipeline.
```
**Kept / Rejected:** kept the functions; checked that the dataset version had the 37 UCI columns
(the first one was a Kaggle copy, AI_AUDIT §1).

### 3. Adam – baseline

**Prompt:**
```
Using only train.csv, compare a DummyClassifier and a LogisticRegression (with and without
class_weight="balanced") with 5-fold stratified CV repeated 3 times. Metrics: macro-F1, balanced accuracy
and recall on Dropout. Put the preprocessing inside the Pipeline so there is no leakage.
Don't write the conclusions, I will write them from the results.
```
**Kept / Rejected:** kept the code; rewrote two conclusions that didn't match the outputs
(AI_AUDIT §3, §4).

### 4. Axel – AutoML v0.1

**Prompt:**
```
Write a RandomizedSearchCV on scenario B that tries several models (logistic regression, tree, KNN, SVM,
naive Bayes, random forest) and some feature selection methods, scored with macro-F1. Everything must be
in one Pipeline. The target has 3 classes so check that the solvers support multiclass, and use
error_score="raise" so errors are not hidden.
```
**Kept / Rejected:** kept the search; replaced solver="liblinear" by "saga" for the L1 selector because it
failed on 3 classes (AI_AUDIT §2).

## Week 3 – prompts

### 5. Léo – boosting and nested CV

**Prompt:**
```
I want to add HistGradientBoosting, LightGBM and XGBoost to our project and compare them with the
logistic regression baseline on scenario B. Can you write the search spaces for RandomizedSearchCV
(20 iterations, inner 3-fold, macro-F1)? I already have a run_folds function for the outer 5-fold, the
search must be done inside each outer training fold (nested CV). Keep the preprocessing in the Pipeline.
```
**Kept / Rejected:** kept the search spaces (reduced some ranges); rejected the first version that
reported best_score_ of the search instead of the outer fold score (AI_AUDIT §6) and the conclusion on
XGBoost, which did not match the outputs (AI_AUDIT §10). Comments on the results written by us.

### 6. Adam – imbalance and threshold

**Prompt:**
```
How can I compare class_weight="balanced", SMOTE and random undersampling for LogReg and LightGBM
without leakage? The resampling must only be done on the training folds. Then I need a decision
threshold on P(Dropout) to reach 80% dropout recall: how do I choose it without using the validation fold?
```
**Kept / Rejected:** kept the idea of choosing the threshold on inner out-of-fold probabilities; replaced
the sklearn Pipeline by the imblearn Pipeline because SMOTE raised an error (AI_AUDIT §7); rewrote the
ranking of the strategies from the table (AI_AUDIT §11). We wrote the threshold loop and the business
interpretation ourselves.

### 7. Timéo – TabNet

**Prompt:**
```
Explain TabNet (Arik & Pfister, 2021) in a few lines: attentive transformer, sparsemax masks, feature
importance. Then give an example of how to train pytorch_tabnet TabNetClassifier with early stopping and
class weights on a numpy array. I have about 3,500 rows with 3 classes.
```
**Kept / Rejected:** used the explanation as a starting point for the markdown (checked against the
paper); rejected the early stopping on the outer validation fold and the claim that TabNet should beat
boosting (AI_AUDIT §8); fixed the mapping of one-hot columns back to the original features
(AI_AUDIT §12). Added the inner 15% validation split and the MLP comparison ourselves.

### 8. Axel – AutoML v0.2 and ensembles

**Prompt:**
```
Using the best params saved in best_params.json, how do I build a soft VotingClassifier and a
StackingClassifier with LogReg, random forest and LightGBM, each in a Pipeline with our preprocessor?
Also, how do I do a leave-one-group-out validation where the group is the cohort
(unemployment, inflation, GDP)?
```
**Kept / Rejected:** kept the VotingClassifier / StackingClassifier syntax and the LeaveOneGroupOut call;
removed the macro variables from the preprocessor because they are constant in the test cohort
(AI_AUDIT §9); removed duplicated models and the "more stable" claim from the final comparison
(AI_AUDIT §13). The final comparison table and the analysis are ours.

### 9. Shared – week 3 report

**Prompt:**
```
Turn this CSV (week3_comparison.csv) into a LaTeX table with booktabs, 3 decimals, best macro-F1 in bold.
```
**Kept / Rejected:** kept the table format; the numbers were checked against the CSV.

## Week 4 – prompts

### 10. Adam – final model and threshold (src/final_model.py)

**Prompt:**
```
Our final model chosen in week 3 is a soft VotingClassifier (LogReg + random forest + LightGBM, class
weights, params from best_params.json) on scenario B. Write a small module final_model.py with:
- baseline(scenario): our LogReg baseline in a Pipeline with preprocessor(scenario)
- final_model(scenario): the soft voting model in the same kind of Pipeline
- choose_threshold(model, X, y): the dropout threshold computed on out-of-fold probabilities of the
  training set (cross_val_predict with our OUTER folds), largest t such that dropout recall >= 0.80.
The test set must not be used for any of these choices.
```
**Kept / Rejected:** kept the three functions; checked that the threshold (t = 0.31) is computed from
train.csv only, before the test set is read for evaluation. The module is used by notebooks 09 and 10.

### 11. Adam – single evaluation on the test set and bootstrap

**Prompt:**
```
Now I fit the baseline and the final model on the whole train.csv and evaluate them once on test.csv
(885 students): macro-F1, balanced accuracy, dropout recall and precision, Enrolled F1, ROC-AUC and Brier
score on P(Dropout), for the final model with argmax and with the frozen threshold. How do I get 95%
bootstrap confidence intervals (2,000 resamples, seed 42) for these metrics and for the macro-F1
difference between the final model and the baseline? Use the same resample for both models so the
difference is paired.
```
**Kept / Rejected:** kept the paired bootstrap loop; added ourselves the comparison with the week 3 CV
scores and scenarios A and C on the test set. Conclusions (gain over the baseline, 78.9% dropout recall
just below the 80% target, drop of about 0.02 vs CV) written by us from the outputs.

### 12. Léo – permutation importance

**Prompt:**
```
Our final model is a Pipeline (preprocessing + soft VotingClassifier), so there is no
feature_importances_. How do I compute permutation importance on the test set with macro-F1 as the score,
on the raw features and not on the one-hot columns? 20 repeats, random_state=42, and a horizontal bar
plot of the top 12 with the std as error bars.
```
**Kept / Rejected:** kept passing the whole Pipeline to permutation_importance so that the raw columns are
shuffled; the interpretation (semester-1 results and tuition fees first, correlated features sharing
their importance, macro variables outside the top 12) is ours.

### 13. Léo – error analysis and calibration

**Prompt:**
```
With the threshold frozen in notebook 09 (read from final_test_results.json), I want to analyse the
errors of the final model on the test set: confusion matrix normalised by true class, accuracy and
dropout recall per course (only courses with at least 30 students), and the mean of the main semester-1
features for missed dropouts, detected dropouts and graduates. Then a calibration curve of P(Dropout)
with quantile bins and the Brier score. Give me the pandas / sklearn code only, I will write the analysis.
```
**Kept / Rejected:** kept the code; the analysis (Enrolled still the hardest class, missed dropouts looking
like graduates after semester 1, course groups too small for firm conclusions, probability well
calibrated) written by us from the outputs.

### 14. Timéo – final presentation slides

**Prompt:**
```
We present our ML project (early detection of students at risk of dropout, UCI dataset, 3 classes) to the
class. Here is our final report. Propose a plan of about 12 slides: business problem and goal (80% dropout
recall), data, protocol (sealed test set, nested CV, no leakage), models compared, final results on the
test set with confidence intervals, threshold, interpretation and errors, limits and next steps.
One key message per slide, at most 3 bullets, and tell me which figure of report/figures fits each slide.
```
**Kept / Rejected:** kept the plan and the one-message-per-slide structure, adapted to our time slot.
Every number on the slides was taken from final_test_results.json and the report, not from the AI answer.

### 15. Axel – final report

**Prompt:**
```
Here are our week 2 and week 3 report sections and the outputs of notebooks 09 and 10. Help me
restructure the final report following the course template (business scope, formalisation and methods,
methodology, results, discussion and conclusion), draft the summary, and draft the new parts on the final
evaluation on the test set and on the interpretation. Only use numbers that appear in the outputs I give
you, and turn final_test_metrics.csv into a LaTeX booktabs table with 3 decimals.
```
**Kept / Rejected:** kept the structure and the table format; removed two over-claims from the summary
("12 models", "in all bootstrap resamples", AI_AUDIT §14). Every number in the report was checked against
final_test_results.json and the CSV files in results/.
