# Machine Learning Methodology

Run these commands from the project root in the activated virtual environment, after installing requirements and obtaining the dataset.

```powershell
python src/eda.py
python src/preprocessing.py
python src/train_baseline.py
python src/train_imbalance.py
python src/train_advanced.py
python src/tune_models.py
python src/optimize_threshold.py
python src/select_final_model.py
python src/evaluate_final_model.py
python src/explain_model.py
```

## Experimental design

EDA examines missing values, duplicates, distributions, imbalance and correlations. Preprocessing removes exact duplicates, uses stratified 70/15/15 splits and scales Time and Amount. The dummy majority classifier provides a reference for the accuracy trap.

Experiments compare logistic regression, class weighting, random oversampling, SMOTE, Random Forest and XGBoost. Ten non-dummy candidate configurations are compared. Randomized hyperparameter search uses six candidates and three stratified folds per tuned estimator, with average precision as the scoring objective.

Threshold selection compares default 0.5, maximum F1, maximum F2 and minimum 80% validation recall. The selected Random Forest minimizes false positives among candidates satisfying the validation recall constraint. Its model, scaler and threshold are locked before final testing. No threshold adjustment follows test evaluation.

SHAP TreeExplainer provides global importance and local contributions. Additivity is checked against model scores. The global sample contains 1,000 validation rows, including two fraud cases; local examples cover all four confusion matrix outcomes.

## Caveats

EDA used the full dataset before splitting. Scaling was fitted on the training partition before cross-validation rather than independently within each fold. The limited search is not exhaustive. These are limitations to address in future experiments.
