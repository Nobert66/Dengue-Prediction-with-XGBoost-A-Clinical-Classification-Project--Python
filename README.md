# Dengue-Prediction-with-XGBoost-A-Clinical-Classification-Project
Built an XGBoost classifier to predict dengue from clinical symptoms and blood counts (1,018 patients). Tuned with 5-fold cross-validation, it reached 99% test accuracy and 0.991 ROC-AUC, with no missed positive cases. WBC and platelet count were the top predictors. Tools: Python, pandas, scikit-learn, XGBoost, matplotlib.

## Project Overview

Dengue is a mosquito-borne disease that can become severe if it is not detected early. Doctors often rely on symptoms and routine blood tests to decide who needs further testing and care, so a model that can flag likely dengue cases from this information could support faster screening.

This project asks one question:

> Can clinical symptoms and routine blood counts be used to classify whether a patient is dengue-positive or dengue-negative?

To answer it, I trained and tuned an **XGBoost classifier** on 1,018 patient records. The data included demographics, symptoms (fever, headache, muscle pain, rash, vomiting), platelet count, and white blood cell (WBC) count. The model was tuned with 5-fold stratified cross-validation and evaluated on a held-out test set.

**Headline result:** the model reached **99.02% accuracy** and an **ROC-AUC of 0.991** on unseen data, correctly identifying every dengue-positive patient in the test set. WBC and platelet count were the most influential predictors.

## Dataset

- **File:** `Dengue_clinical_dataset.csv` *File is attached to this repository*
- **Records:** 1,018 patients
- **Columns:** 13 in total (11 predictors after removing `Id` and the target `Outcome`)
- **Target variable:** `Outcome` (Positive = 697, Negative = 321), so about 68% of patients are dengue-positive
- **Data quality:** no missing values and no duplicate rows

### Variable Dictionary

| Variable | Type | Description |
|---|---|---|
| `Id` | Integer | Patient identifier (dropped before modelling) |
| `Gender` | Categorical | Male or Female |
| `Age` | Integer | Age in years (1 to 87) |
| `Platelet Count` | Integer | Platelet count (56,852 to 347,793) |
| `WBC` | Integer | White blood cell count (3,300 to 13,785) |
| `Location` | Categorical | Patient's area (Keraniganj, Nagerhat, Louhajang, Balasur, Tongibari, Sreenagar) |
| `Fever` | Boolean | Fever present |
| `Duration_of_Fever` | Integer | Days of fever (0 to 7) |
| `Headache` | Boolean | Headache present |
| `Muscle_Pain` | Boolean | Muscle pain present |
| `Rash` | Boolean | Rash present |
| `Vomiting` | Boolean | Vomiting present |
| `Outcome` | Categorical | **Target:** Positive or Negative |

## Project Structure

```
dengue-xgboost-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   └── Dengue_clinical_dataset.csv
├── notebooks/
│   └── xgboost_dengue.ipynb
├── models/
│   └── xgb_model.pkl
└── images/
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

| Folder / File | Purpose |
|---|---|
| `data/` | The dataset used for training and testing |
| `notebooks/` | The Jupyter notebook with the full analysis |
| `models/` | The saved trained XGBoost model |
| `images/` | Plots used in this README |
| `requirements.txt` | Python packages needed to run the project |

## Methodology

1. **Data exploration:** Checked the shape, data types, target distribution, missing values, and duplicates.
2. **Data preparation:** Dropped the `Id` column and label-encoded the categorical variables (`Gender`, `Location`, and the target `Outcome`).
3. **Train/test split:** Split the data 80/20 (814 training rows, 204 test rows) with `random_state=42`.
4. **Feature scaling:** Applied `MinMaxScaler`, fitted on the training set only and then applied to the test set, so no test information leaked into training.
5. **Model building and tuning:** Trained an XGBoost classifier and tuned it with `GridSearchCV` using 5-fold stratified cross-validation, optimising macro F1.
6. **Evaluation:** Assessed the best model on the test set with a classification report, confusion matrix, ROC-AUC, and feature importance.

### Hyperparameter Search

```python
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8],
    'colsample_bytree': [0.8, 1.0]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=XGBClassifier(eval_metric='logloss', random_state=42, n_jobs=-1),
    param_grid=param_grid,
    scoring='f1_macro',
    cv=cv,
    n_jobs=-1
)
```

The grid had 16 parameter combinations, each fitted across 5 folds, for 80 model fits in total.

### Best Parameters

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `max_depth` | 3 |
| `learning_rate` | 0.05 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |

**Best cross-validated macro F1:** 0.9858

## Results

### Classification Report (Test Set, n = 204)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Negative (0) | 1.00 | 0.97 | 0.98 | 64 |
| Positive (1) | 0.99 | 1.00 | 0.99 | 140 |
| **Accuracy** | | | **0.99** | 204 |
| Macro average | 0.99 | 0.98 | 0.99 | 204 |

The model performed strongly on both classes. Precision for the negative class was perfect, and recall for the positive class was perfect.

### Confusion Matrix

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 62 | 2 |
| **Actual Positive** | 0 | 140 |

![Confusion Matrix](images/confusion_matrix.png)

The model correctly classified 202 of 204 patients. It identified all 140 dengue-positive patients (no false negatives), and its only errors were 2 healthy patients wrongly flagged as positive.

### ROC Curve

![ROC Curve](images/roc_curve.png)

The ROC-AUC of **0.991** shows excellent separation between dengue-positive and dengue-negative patients. The no-skill baseline is 0.5, which represents random guessing.

## Feature Importance

![Feature Importance](images/feature_importance.png)

### Top Predictors

| Rank | Feature | Importance |
|---|---|---|
| 1 | WBC (white blood cell count) | 56.50% |
| 2 | Platelet Count | 28.70% |
| 3 | Fever | 4.09% |

### Clinical Interpretation

WBC and platelet count together account for about 85% of the model's total importance, so the predictions rely mainly on the two blood counts. This fits what is known about dengue: the infection typically lowers both white blood cells and platelets, which is why these counts are routinely checked when dengue is suspected.

The remaining variables, including the other symptoms (headache, muscle pain, rash, vomiting), age, gender, and location, contributed much less. Fever ranked third but at only 4.09%.

**Note:** Feature importance shows what the model relied on to make its predictions. It does not prove that a feature causes the disease.

## Discussion

**Blood counts carry most of the signal.** WBC and platelet count drove the model's predictions, which matches how dengue affects the blood. This suggests the model learned a clinically sensible pattern rather than a random one.

**Performance was consistent.** The best cross-validated macro F1 (0.986) was very close to the test macro F1 (0.989). Because the two scores agree, the result is unlikely to come from one lucky train/test split.

## Limitations

- **Small dataset:** The model was trained on 1,018 patients from a limited set of locations, so it may not generalise to other populations or hospitals.
- **Single train/test split:** Results come from one random 80/20 split. A stratified split would guarantee the same class ratio in both sets.
- **Location encoding:** `Location` was label-encoded, which imposes an artificial order on the areas. One-hot encoding would be more appropriate.
- **Data origin:** Near-perfect scores on clinical data call for a check on how the data was collected and how the labels were assigned. The dataset's source should be confirmed.
- **Unnecessary scaling:** Tree-based models like XGBoost do not need feature scaling, so `MinMaxScaler` added no benefit.
- **Saved model is incomplete:** `xgb_model.pkl` expects scaled and encoded inputs, but the scaler and encoders were not saved with it, so it cannot yet make predictions on new data by itself.
- **Not for clinical use:** This project is for learning and demonstration only and must not be used for real medical decisions.

**The error profile suits a screening setting.** The model produced no false negatives, so no infected patient in the test set was missed. The cost was 2 false positives, meaning 2 healthy patients were flagged for follow-up. In screening, a false alarm is usually less harmful than a missed case.

**The evidence is strong but limited.** The test set contains only 204 patients, so each error shifts the metrics noticeably. The scores are best read as an estimate of performance, not a guarantee that the model will do as well on new patients or in other regions.

## Next Steps

- **Use a stratified split:** Re-run the pipeline with `train_test_split(..., stratify=y)` so both sets keep the same class ratio.
- **Build a full Pipeline:** Combine encoding, scaling, and the model into a single scikit-learn `Pipeline`, and save that so predictions on new data work end to end.
- **Compare baseline models:** Test Random Forest, LightGBM, CatBoost, and logistic regression against XGBoost.
- **Improve encoding:** One-hot encode `Location` and `Gender` instead of label encoding.
- **Explain predictions:** Add SHAP values to show how each feature affects individual patients.
- **Validate externally:** Test the model on a dengue dataset from a different region or hospital.
- **Build a demo app:** Wrap the model in a small Streamlit app for interactive predictions.

  ## How to Run

**1. Clone the repository**

```bash
git clone https://github.com/Nobert66/dengue-xgboost-classifier.git
cd dengue-xgboost-classifier
```

**2. Install the dependencies**

```bash
pip install -r requirements.txt
```

**3. Add the dataset**

Place `Dengue_clinical_dataset.csv` in the `data/` folder.

**4. Launch the notebook**

```bash
jupyter notebook notebooks/xgboost_dengue.ipynb
```

### requirements.txt

```
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
joblib
jupyter
```

## Author

**Nobert Wafula**

- GitHub: [@Nobert66](https://github.com/your-username)
- LinkedIn: [Nobert Wafula](https://www.linkedin.com/in/nobert-wafula)
- Email: your.wafulawakasala@gmail.com

## License

This project is released under the MIT License. See the `LICENSE` file for details.

The dataset may be covered by its own license, so check its terms before redistributing the data.
