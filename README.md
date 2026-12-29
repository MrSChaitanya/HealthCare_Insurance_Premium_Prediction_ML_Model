# Health Insurance Premium Prediction

## 📌 Overview

This project builds machine learning models that predict the **annual health insurance premium** a customer should be charged, based on demographic, lifestyle, financial and medical-history information.

Early experiments showed that a single model worked well for older customers but poorly for younger ones. The project therefore **segments customers by age** (≤ 25 and > 25), trains a separate model for each segment, and shows how adding a **genetical risk** feature fixes the weak young-customer model.

## 📂 Project Structure

```
HealthCare_Premium_Model/
├── app/                                         # Streamlit web app
│   ├── main.py                                  # Streamlit UI (input form + Predict button)
│   ├── prediction_helper.py                     # Preprocessing, scaling and model inference
│   └── artifacts/                               # Trained models and scalers
│       ├── model_young.joblib                   # Model for customers aged <= 25
│       ├── model_rest.joblib                    # Model for customers aged > 25
│       ├── scaler_young.joblib                  # MinMax scaler + scaled columns (young)
│       └── scaler_rest.joblib                   # MinMax scaler + scaled columns (rest)
├── data_segmentation.ipynb                      # Splits the dataset into young (<=25) and rest (>25) segments
├── ml_premium_prediction.ipynb                  # Baseline model on the full dataset
├── ml_premium_prediction_young.ipynb            # Young segment model (without genetical risk)
├── ml_premium_prediction_young_with_gr.ipynb    # Young segment model (with genetical risk) -> exported
├── ml_premium_prediction_rest.ipynb             # Rest segment model (without genetical risk)
├── ml_premium_prediction_rest_with_gr.ipynb     # Rest segment model (genetical risk column added) -> exported
├── premiums.xlsx                                # Full dataset (50,000 rows)
├── premiums_young.xlsx                          # Customers aged 18-25 (20,096 rows)
├── premiums_young_with_gr.xlsx                  # Young customers + Genetical_Risk (20,096 rows)
├── premiums_rest.xlsx                           # Customers older than 25 (29,904 rows)
├── premiums_rest_with_gr.xlsx                   # Header-only placeholder (0 rows) - not used by any notebook
├── README.md                                    # Project documentation
```

## 📊 Dataset

`premiums.xlsx` contains 50,000 policyholder records with the following features:

| Feature | Description |
| --- | --- |
| **Age** | Age of the customer |
| **Gender** | Male / Female |
| **Region** | Northeast, Northwest, Southeast, Southwest |
| **Marital_status** | Married / Unmarried |
| **Number Of Dependants** | Number of dependants covered |
| **BMI_Category** | Underweight, Normal, Overweight, Obesity |
| **Smoking_Status** | No Smoking, Occasional, Regular |
| **Employment_Status** | Salaried, Self-Employed, Freelancer |
| **Income_Level** | Income bracket (`<10L`, `10L - 25L`, `25L - 40L`, `> 40L`) |
| **Income_Lakhs** | Annual income in lakhs |
| **Medical History** | One or two conditions (diabetes, high blood pressure, heart disease, thyroid) or none |
| **Insurance_Plan** | Bronze, Silver or Gold |
| **Annual_Premium_Amount** | **Target variable** – yearly premium |
| **Genetical_Risk** | Score from 0 to 5 (only in the `*_with_gr` young dataset) |

## 🚀 Installation

### 1️⃣ Clone the repository:

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2️⃣ Install dependencies:

Ensure you have the following Python packages installed:

- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `statsmodels`
- `xgboost`
- `joblib`
- `openpyxl` (for reading `.xlsx` files)
- `streamlit` (for the web app)

You can install them using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels xgboost joblib openpyxl streamlit
```

### 3️⃣ Run the notebooks:

```bash
jupyter notebook
```

Suggested order: `ml_premium_prediction.ipynb` → `data_segmentation.ipynb` → young notebooks → rest notebooks. The notebooks read the Excel files from the same folder, and the `*_with_gr` notebooks save the models and scalers to an `artifacts/` folder, so create it first (`mkdir artifacts`). Copy the four `.joblib` files into `app/artifacts/` for the app to use.

### 4️⃣ Run the Streamlit app:

```bash
cd app
streamlit run main.py
```

Enter the customer details (age, dependants, income, genetical risk, insurance plan, employment, gender, marital status, BMI, smoking status, region and medical history) and click **Predict** to see the estimated annual premium.

> **Note:** `prediction_helper.py` loads models with Windows-style paths (`artifacts\model_young.joblib`). If you run on Linux or macOS, change them to forward slashes (`artifacts/model_young.joblib`).

## 🔍 Methodology

### 1. **Data Preprocessing & Cleaning**

- **Column names**: standardized to lowercase with underscores.
- **Missing values**: dropped rows with nulls (`smoking_status`, `employment_status`, `income_level`).
- **Invalid dependants**: negative `number_of_dependants` values were converted to their absolute value.
- **Age outliers**: removed impossible ages (> 100, e.g. 124, 224, 356).
- **Income outliers**: the IQR rule removed too many legitimate records, so a 99.9th-percentile cap (100 lakhs) was used instead.
- **Inconsistent labels**: `Smoking=0`, `Does Not Smoke` and `Not Smoking` were merged into `No Smoking`.

### 2. **Exploratory Data Analysis (EDA)**

- Box plots, histograms and KDE plots for numeric columns.
- Scatter plots of age, income and dependants against the premium.
- Percentage distribution bar charts for every categorical column.
- Cross-tabulation and heatmap of income level vs. insurance plan.
- Correlation heatmap across all features.

### 3. **Feature Engineering**

- **Medical risk score**: each condition is weighted (heart disease 8, diabetes 6, high blood pressure 6, thyroid 5, none 0), summed per customer and min-max normalized to `normalized_risk_score`.
- **Ordinal encoding**: `insurance_plan` (Bronze/Silver/Gold → 1/2/3) and `income_level` (4 brackets → 1–4).
- **One-hot encoding**: gender, region, marital status, BMI category, smoking status and employment status.
- **Scaling**: `MinMaxScaler` on numeric columns.
- **Multicollinearity check**: Variance Inflation Factor (VIF) showed `income_level` and `income_lakhs` were highly correlated (VIF > 11), so `income_level` was dropped.

### 4. **Data Segmentation**

The dataset is split on age: **young (≤ 25)** and **rest (> 25)**, so each group gets a model tuned to its own pricing behavior.

### 5. **Model Building & Evaluation**

- 70/30 train-test split (`random_state=10`).
- **Linear Regression** and **Ridge Regression** as baselines.
- **XGBoost Regressor**, tuned with `RandomizedSearchCV` (3-fold CV, R² scoring).
- Metrics: R², MSE, RMSE, and the share of **extreme errors** (customers over- or under-charged by more than 10%).
- Best models and their scalers are saved with `joblib` for reuse.

## 📈 Results

| Notebook | Best model | Test R² | Extreme errors (> 10%) |
| --- | --- | --- | --- |
| Full dataset (baseline) | Tuned XGBoost | ~0.98 (CV 0.981) | ~30% (≈ 549 customers off by > 50%) |
| Young, without genetical risk | Linear Regression | ~0.60 | ~73% |
| **Young, with genetical risk** | **Linear Regression** | **~0.99** | **~2.1%** |
| **Rest (> 25)** | **Tuned XGBoost** (`n_estimators=50`, `max_depth=5`, `learning_rate=0.1`) | ~0.997 (CV) | ~0.3% |

Key takeaways:

- A single model over-/under-charged about 30% of customers by 10% or more, mostly because the young segment behaves differently.
- The young-segment model scored only ~0.60 R² on the available features. Adding **genetical risk** lifted it to ~0.99 R² and cut extreme errors from 73% to about 2%.
- For customers over 25, XGBoost is very accurate, with only 0.3% extreme errors. A constant `genetical_risk = 0` column is added in `ml_premium_prediction_rest_with_gr.ipynb` so both models share the same feature layout.
- Final exported artifacts: `model_young.joblib` / `scaler_young.joblib` and `model_rest.joblib` / `scaler_rest.joblib`.

## 🖥️ Web App

The `app/` folder contains a **Streamlit** app for getting live premium estimates:

- `main.py` builds the input form and displays the predicted premium.
- `prediction_helper.py` turns the form input into the same features used in training (medical risk score, one-hot encodings, plan encoding), scales them with the saved scaler, and routes the customer to the **young (≤ 25)** or **rest (> 25)** model based on age.

## 🛠️ Technologies Used

- **Python**
- **Pandas & NumPy**
- **Matplotlib & Seaborn**
- **Scikit-learn**
- **Statsmodels**
- **XGBoost**
- **Joblib**
- **Streamlit**
- **Jupyter Notebook**

## 📌 Future Improvements

- **Deploy the App**: host the Streamlit app online or expose the models through an API.
- **More Models**: try other regressors (Random Forest, LightGBM) and further hyperparameter tuning.
- **Error Analysis**: investigate the remaining extreme-error cases for pricing issues.
- **Interactive Dashboards**: explore premium drivers across segments dynamically.
