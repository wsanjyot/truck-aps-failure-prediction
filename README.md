# 🚚 Truck APS Failure Prediction

[![Live demo](https://img.shields.io/badge/Live_demo-Open_app-FF4B4B?logo=streamlit&logoColor=white)](https://wsanjyot-truck-aps-failure-prediction.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006600)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

**Cuts estimated maintenance cost by 94% against a no-inspection baseline, catching 95% of APS failures on unseen test data.**

👉 **[Try the live demo](https://wsanjyot-truck-aps-failure-prediction.streamlit.app/)**: pick a truck and see whether the model sends it to a mechanic.

---

## 🎯 Problem statement

The Air Pressure System (APS) supplies compressed air for functions such as braking and gear changes. Given sensor readings from a truck with a fault, the task is to predict whether the **APS** caused it.

The two mistakes don't cost the same:

| Mistake | What happens | Cost |
|---|---|---|
| False alarm | A mechanic does an unnecessary check | 10 |
| Missed failure | The truck may break down | 500 |

So the goal is the **lowest total cost**, not the highest accuracy.

## 📊 Data

[APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), UCI Machine Learning Repository.

- 60,000 training and 16,000 test rows
- 170 anonymised sensor features
- Only 1,000 of the training rows are APS failures (about 1.7%)
- Many missing values

## 🏆 Final results (test set)

| Metric | Value |
|---|---|
| Failures caught | 358 of 375 (recall 95.5%) |
| False alarms | 287 |
| Precision | 55.5% |
| PR-AUC | 0.930 |
| Total cost | **11,370** |
| Cost with no inspections | 187,500 |

## 🔄 Workflow

```mermaid
flowchart LR
    A[Raw data] --> B[EDA] --> C[Preprocessing] --> D[Compare models]
    D --> E[Optuna tuning] --> F[Threshold tuning] --> G[Test once] --> H[Streamlit and Docker]
```

1. **Explore:** found severe class imbalance and heavy missingness.
2. **Preprocess:** stratified 80/20 split, median imputation and missing-value flags, inside a pipeline to avoid leakage.
3. **Model:** compared logistic regression, random forest, XGBoost and LightGBM.
4. **Tune:** ran 30 Optuna trials on XGBoost, optimising cross-validated PR-AUC.
5. **Set the threshold:** chose the cut-off with the lowest cross-validation cost (about 0.0048).
6. **Evaluate:** ran the saved model on the test set.
7. **Ship:** built a Streamlit app and a Docker image.

## 🔍 Key insights

**Missing data is a signal.** For example, `br_000` was blank for 83% of non-APS rows but only 9% of APS failures. Six columns showed this pattern. The names are anonymised, so the cause is unknown.

**Accuracy misleads.** Predicting "no APS failure" every time scores over 98% and catches nothing.

**Model comparison** (validation set, default 0.5 threshold):

| Model | Precision | Recall | PR-AUC | Cost |
|---|---|---|---|---|
| Logistic regression (balanced) | 0.338 | 0.915 | 0.719 | 12,090 |
| Logistic regression (unweighted) | 0.746 | 0.645 | 0.760 | 35,940 |
| Random forest | 0.741 | 0.785 | 0.860 | 22,050 |
| XGBoost | 0.845 | 0.845 | **0.911** | 15,810 |
| LightGBM | 0.833 | 0.845 | 0.905 | 15,840 |

**The threshold matters.** Before Optuna, moving XGBoost from 0.5 to 0.002 cut validation cost from 15,810 to 6,470.

**Tuning isn't automatically better.** The Optuna model cost more on validation (7,140) but won the 5-fold cross-validation comparison, so it was kept.

## 🛠️ Tech stack

| Purpose | Tools |
|---|---|
| 🐍 Language | Python 3.12 |
| 🧮 Data | pandas, NumPy |
| 📈 Plots | Matplotlib |
| 🤖 Modelling | scikit-learn, XGBoost, LightGBM |
| 🎛️ Tuning | Optuna |
| 🌐 App | Streamlit |
| 📦 Packaging | Docker, joblib |

## 📁 Project structure

```
├── app/            # Streamlit app and sample trucks
├── models/         # saved model and threshold
├── notebooks/      # EDA, preprocessing, modelling, tuning, evaluation
├── reports/        # plots
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🚀 Run it yourself

```bash
git clone https://github.com/wsanjyot/truck-aps-failure-prediction.git
cd truck-aps-failure-prediction
```

With Docker:

```bash
docker build -t truck-aps .
docker run -p 8501:8501 truck-aps
```

Or without Docker:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Then open `http://localhost:8501`. To rerun the notebooks, install `requirements-dev.txt` and put the UCI files in `data/raw/`.

## ⚠️ Limitations

- Costs are the dataset's challenge units, not measured money.
- Scores are ranking signals, not exact probabilities.
- The demo's 30 trucks contain far more failures than real life.
- Anonymised features limit the engineering explanation.

## 📚 What I learned

- **Metrics:** recall, precision and PR-AUC say more than accuracy on imbalanced data.
- **Leakage:** split first, and fit preprocessing on training data only.
- **Thresholds:** 0.5 is only a default, and each model needs its own.
- **Tuning:** Optuna uses earlier trials to choose what to try next.
- **Honest testing:** choose with cross-validation and use the test set for the final check.
- **Deployment:** pinned versions help a saved model load elsewhere.

## 🔮 Next steps

- Tune and compare thresholds for all models in the same way
- Add feature importance to explain predictions
- Add automated tests

---

**Made by sanjyotsing, 2026** · [GitHub](https://github.com/wsanjyot) · [Portfolio](https://wsanjyot.github.io)