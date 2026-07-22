
# House-Prices-Prediction

## Project Overview

This notebook builds a full regression pipeline to predict the final sale price of residential homes using **79 explanatory variables** describing almost every aspect of a house — size, quality, location, age, garage, basement, and more.

**Evaluation Metric:** Root Mean Squared Error (RMSE) between the log of the predicted price and the log of the actual price.

**Pipeline:**
1. Exploratory Data Analysis (EDA)
2. Data cleaning & missing value handling
3. Feature engineering
4. Categorical encoding & skew correction
5. Model training & comparison (Linear Regression, Random Forest, XGBoost)
6. Hyperparameter tuning
7. Final prediction & Kaggle submission
8. Interactive demo with Gradio

---

##Dataset

The dataset comes from the Kaggle competition and includes:

| File | Description |
|---|---|
| `train.csv` | 1,460 rows × 81 columns — training data with the target `SalePrice` |
| `test.csv` | 1,459 rows × 80 columns — test data to generate predictions for |
| `data_description.txt` | Full description of every column/feature |
| `sample_submission.csv` | Expected submission format |

Each row represents a house sale, with features covering lot size, zoning, building type, overall quality/condition, basement, garage, year built/remodeled, and more.

---

##Exploratory Data Analysis

**Target variable (`SalePrice`) is right-skewed**, so a log transform was applied to make it closer to a normal distribution — this is important since the competition scores on log-scale RMSE.

<img width="1389" height="490" alt="01_saleprice_distribution" src="https://github.com/user-attachments/assets/63d5aced-c44b-4685-9fae-c1aa3e9254da" />


**Missing values** were analyzed column by column. Most "missing" values didn't mean missing data — they meant the feature simply doesn't exist for that house (e.g. no pool → `PoolQC` is empty).

<img width="924" height="701" alt="02_missing_values" src="https://github.com/user-attachments/assets/502746df-7be3-4a64-bbe2-236725bccd6d" />


**Correlation with `SalePrice`** was checked to identify the strongest numeric predictors (`OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, etc.).

<img width="855" height="772" alt="03_correlation_heatmap" src="https://github.com/user-attachments/assets/27763574-e1cb-40ab-a824-4836e068aa4d" />


**Outlier detection** revealed two houses with very large living area but unusually low sale price — these were removed before modeling.


## Data Cleaning & Feature Engineering

- Combined train and test sets temporarily so cleaning/encoding is applied consistently, then split them apart again.
- Filled missing values based on meaning (`"None"` / `0` for "doesn't exist" cases, median/mode elsewhere).
- Corrected data types — some numeric-looking columns are actually categorical (e.g. `MSSubClass`), and quality columns were mapped to an ordinal scale (Poor < Fair < Good < Excellent).
- **Engineered new features**, including:
  - `TotalSF` – total square footage (basement + 1st + 2nd floor)
  - `HouseAge` – years since built
  - `TotalBath` – combined full/half bathrooms
- Encoded remaining categorical variables with one-hot encoding.
- Applied log transforms to other heavily skewed numeric features (not just `SalePrice`).

---

## Models Trained

| Model | Notes |
|---|---|
| Linear Regression | Baseline model |
| Random Forest Regressor | 300 trees, ensemble of decision trees |
| XGBoost (default params) | Gradient boosting, sequential error correction |
| XGBoost (tuned via `GridSearchCV`) | Hyperparameter-tuned, final model |

All models were evaluated using cross-validated RMSE on the log-transformed target.

---

## Results

| Model | Mean CV RMSE |
|---|---|
| Linear Regression | 0.2663 *(unstable — one fold spiked to 0.78)* |
| Random Forest | 0.1369 |
| XGBoost (default) | 0.1179 |
| **XGBoost (tuned)** | **0.1167 ✅ Best model** |

<img width="948" height="547" alt="05_model_comparison" src="https://github.com/user-attachments/assets/e94b464f-8526-4b5e-9cba-ca0ada09cbe9" />


The tuned XGBoost model was retrained on the full training set and used to generate the final predictions on the test set (reversing the log transform) for Kaggle submission.

<img width="1389" height="490" alt="06_predicted_vs_actual" src="https://github.com/user-attachments/assets/63d5d87b-efad-4875-95f5-5194f73bcaea" />


## Interactive Demo

The notebook includes a simple **Gradio** interface where you can enter key house features — Overall Quality, Living Area, Garage Capacity, Basement Area, Year Built, Full Bathrooms — and get an instant predicted sale price from the trained model.

<img width="927" height="408" alt="gardio interface" src="https://github.com/user-attachments/assets/9f5a2b37-e53e-4740-bb17-764722dfa359" />

## Key Learnings

- Log-transforming skewed data (target **and** features) meaningfully improves model performance, especially for linear models.
- Feature engineering (`TotalSF`, `HouseAge`, `TotalBath`) added signal beyond the raw columns.
- Gradient boosting (XGBoost) outperformed simpler models on this tabular dataset, as expected.
- Hyperparameter tuning via `GridSearchCV` gave a measurable improvement over XGBoost's default settings.

---

## Tech Stack

- **Python 3**
- `pandas`, `numpy` – data processing
- `matplotlib`, `seaborn` – visualization
- `scikit-learn` – Linear Regression, Random Forest, GridSearchCV
- `xgboost` – gradient boosting model
- `gradio` – interactive demo

---

## 🚀 How to Run

1. Clone this repo and install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost gradio
   ```
2. Download the dataset from the [Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place `train.csv` / `test.csv` in the project folder (update the file paths in the notebook if needed).
3. Open `house-prices-prediction.ipynb` in Jupyter Notebook / JupyterLab and run all cells.

## Author
 Muhmmmad Mubashir Aziz
## 📄 License

This project is for educational purposes as part of the Kaggle House Prices competition.
