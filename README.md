# Low Income Solar Project 

## Project Overview

This project leverages the **STEADy (Solar and Technology Equity Analysis Dataset, May 2024)** to identify U.S. regions where **solar energy investments** can simultaneously maximize **economic return** and **social impact**. A renewable energy company aims to direct its future investments toward **low-income communities** where solar adoption can contribute to **energy equity** and **sustainability goals**.

---

## Problem Definition

The energy company struggles to determine which areas will yield both high solar energy output and high social benefit. While wealthier neighborhoods can afford solar systems, lower-income regions remain underrepresented despite high solar potential. The problem: **How can the company strategically prioritize solar installations in low-income areas to achieve both economic and social returns?**

---

##  Objectives

* Identify low-income tracts with high solar generation potential.
* Train ML models to predict the **priority score** of each tract based on socio-economic and solar features.
* Create an interpretable and fair system for future solar investment recommendations.

---

##  Methodology

### 1. Data Preprocessing

* Read STEADy dataset → clean and normalize relevant columns.
* Handle missing values with `SimpleImputer`.
* Create derived metrics:

  * `aland_km2`, `pop_density`, `solar_per_capita`
  * `is_low_income` = median_income < $45,000
  * `priority_score` = f(income, solar potential, population density)

### 2. Exploratory Data Analysis (EDA)

* Distributions: income, solar potential, population.
* Correlations between economic and solar indicators.
* Outlier detection & normalization.
* Visualizations with **Matplotlib / Seaborn / Power BI** (choropleth, scatter, heatmaps).

### 3. Feature Engineering

* Encoding categorical variables (state, county).
* Scaling numeric variables using `StandardScaler`.
* Combine pipelines with `ColumnTransformer`.

### 4. Model Training & Evaluation

* Algorithms: `RandomForestRegressor`, `XGBRegressor`, `LightGBM`.
* Validation: `GroupKFold` by state.
* Metrics:

  * Regression: RMSE, R²
  * Classification (top-priority tracts): ROC-AUC, Precision@K
* Hyperparameter tuning using **Optuna**.

### 5. Explainability & Fairness

* **SHAP** values for feature importance & local explanations.
* Fairness evaluation:

  * Compare performance across income & race groups.
  * Apply reweighting if bias detected.

### 6. Output & Deployment

* Export ranked tracts as `priority_ranked_all.csv`.
* Save top 20 tracts to `priority_top20.csv`.
* Save trained model as `priority_rf_model.joblib`.
* Generate `shap_summary.png` and `fairness_report.csv`.
* (Optional) Deploy REST API with **FastAPI** for batch scoring.

---

##  Example Code Snippet

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_excel('STEADy_May2024.xlsx', sheet_name='Data')

# Select & clean columns
cols = ['StateName', 'CountyName', 'Median_HH_Income', 'ResSolar_kWh_p', 'GOV1_kWh_p']
df = df[cols].dropna()

# Feature engineering
df['Total_Solar_Potential'] = df['ResSolar_kWh_p'] + df['GOV1_kWh_p']
df['is_low_income'] = (df['Median_HH_Income'] < 45000).astype(int)

# Target & features
X = df[['Median_HH_Income', 'Total_Solar_Potential']]
y = df['is_low_income']

# Split & train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
rmse = mean_squared_error(y_test, preds, squared=False)
print(f'RMSE: {rmse:.4f}')

# Save output
df['priority_score'] = model.predict(X)
df.to_csv('priority_ranked_all.csv', index=False)
```

---

##  Deliverables

| File                       | Description                                      |
| -------------------------- | ------------------------------------------------ |
| `priority_ranked_all.csv`  | Full list of tracts ranked by predicted priority |
| `priority_top20.csv`       | Top 20 most promising low-income solar regions   |
| `priority_rf_model.joblib` | Saved trained model                              |
| `shap_summary.png`         | SHAP feature importance plot                     |
| `fairness_report.csv`      | Fairness evaluation report                       |
| `eda_visuals/`             | Visualizations and correlation maps              |

---

## Technologies

* Python (Pandas, Scikit-learn, XGBoost, SHAP, Optuna)
* Jupyter Notebook
* Power BI / Streamlit (optional dashboard)
* FastAPI (optional deployment)

---

## Expected Impact

* **Strategic decision-making**: Identify high-impact, low-income regions for solar investment.
* **Social equity**: Advance clean energy access for underserved communities.
* **Data-driven sustainability**: Support corporate ESG and carbon neutrality goals.

---

##  Author

Developed by **İlknur Yılmaz**
Email: [ilknurylmz.1707@gmail.com](mailto:ilknurylmz.1707@gmail.com)
GitHub: [github.com/ilknurylmz](https://github.com/ilknurylmz)
