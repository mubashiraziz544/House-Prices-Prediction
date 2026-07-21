# House-Prices-Prediction

A machine learning project that predicts house sale prices using the **House Prices: Advanced Regression Techniques** Kaggle dataset. This project includes data preprocessing, exploratory data analysis (EDA), feature engineering, model training, evaluation, and submission file generation.

## 📌 Project Overview

The objective is to predict the final sale price of houses in Ames, Iowa, using 79 explanatory features. The notebook follows a complete machine learning workflow:

- Data Loading
- Exploratory Data Analysis (EDA)
- Missing Value Handling
- Feature Engineering
- Data Preprocessing
- Model Training
- Model Evaluation
- Hyperparameter Tuning
- Prediction Generation
- Kaggle Submission File Creation

## Dataset

Dataset: **House Prices - Advanced Regression Techniques**

The dataset contains:
- `train.csv`
- `test.csv`

Download from Kaggle:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Machine Learning Models

The notebook trains and compares:

- Random Forest Regressor
- Gradient Boosting Regressor

Model performance is evaluated using Cross Validation and RMSE.

## Workflow

1. Load Dataset
2. Explore Dataset (EDA)
3. Handle Missing Values
4. Feature Engineering
5. Encode Categorical Features
6. Train Machine Learning Models
7. Evaluate Performance
8. Generate Predictions
9. Create Submission File

## Project Structure

```
House-Prices-Prediction/
│
├── house-prices-prediction.ipynb
├── README.md
└── submission.csv
```

## Evaluation Metric

The competition uses:

**Root Mean Squared Error (RMSE)** on the logarithm of predicted and actual house prices.


## Output

The project generates the following outputs:

- **submission.csv** – Prediction file for Kaggle competition submission.
- **Gradio Web Interface** – An interactive web application that allows users to enter house features and get predicted house prices instantly.
<img width="927" height="408" alt="gardio interface" src="https://github.com/user-attachments/assets/f6304510-3db4-4117-aefd-bce95d33a4de" />

## Author

**Mubashir Aziz**

## License
This project was developed for the Kaggle House Prices Prediction competition and educational purposes.
