# Project notes

## Problem
- Predict APS failures in Scania trucks.
- Cost = 10 x false alarms + 500 x missed failures.

## Data and preprocessing
- 60,000 x 171 training rows; missing values written as "na"; 20 lines of licence text at the top.
- Stratified 80/20 split, random_state=42: 800 and 200 failures.
- Six columns (br, bq, bp, bo, bn, bm) are missing far more often in non-APS rows.
- Median imputation with missing flags: 170 features became 339 columns.

## Experiments (validation set)
- No inspections: cost 100,000.
- Balanced logistic regression: cost 12,090.
- XGBoost: cost 15,810 at 0.5, and 6,470 at 0.002.
- Optuna XGBoost: cost 7,140 at 0.00067 (threshold from 3-fold CV).

## Final model
- XGBoost with Optuna settings: n_estimators 428, max_depth 9, learning_rate 0.075,
  subsample 0.915, colsample_bytree 0.805.
- Chosen by 5-fold CV cost. Threshold 0.0048.
- Test: 287 false alarms, 17 missed, cost 11,370 (no inspections: 187,500).

## Problems I hit and fixed
- y was still text, so sum() joined strings: map neg/pos to 0/1.
- Misspelled Optuna parameter names were ignored: check names and warnings.
- cross_val_score used where cross_val_predict was needed.
- Typo in requirements.txt broke the Docker build.
- Port 8501 already in use: stop the other app or map another port.

## Interview practice
- Why not accuracy?
- How did you avoid data leakage?
- Why is the threshold so low?
- What did Optuna do, and did it help?
- What would you improve next?