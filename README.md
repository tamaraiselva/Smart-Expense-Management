# Smart Expense Management System

An intelligent system for corporate expense management that automates expense categorization, detects anomalies, and forecasts future expenses using machine learning and AI techniques.

## Features

- **Automated Expense Categorization**: ML-powered classification using NLP techniques
- **Anomaly Detection**: Identify unusual expenses that may indicate fraud or errors
- **Expense Forecasting**: Predict future expenses by category using time-series models
- **Explainable AI**: SHAP and LIME explanations for model decisions
- **Comprehensive Visualizations**: Interactive charts and plots for insights

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd smart-expense-management
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the main pipeline:

```bash
python main.py
```

## Project Structure

```
├── config/
│   └── config.yaml          # Configuration parameters
├── data/
│   ├── input/               # Input data files
│   └── output/              # Generated outputs and visualizations
├── src/
│   ├── preprocessing.py     # Data cleaning and EDA
│   ├── categorization.py    # Expense classification models
│   ├── anomaly_detection.py # Fraud/anomaly detection
│   ├── forecasting.py       # Time-series forecasting
│   ├── explainability.py    # Model interpretability
│   └── utils.py            # Utility functions
├── notebooks/
│   └── exploration.ipynb    # Jupyter notebook for exploration
├── main.py                  # Main pipeline script
└── README.md               # This file
```

## Sample Input/Output

### Input Format (CSV)

```csv
Date,Employee_ID,Vendor,Description,Amount,Category
2025-08-01,E001,Starbucks,Coffee meeting with client,12.50,Beverages
2025-08-02,E002,Uber,Taxi from airport to hotel,35.00,Travel
```

### Expected Outputs

1. **Categorized Expenses** (`data/output/categorized_expenses.csv`)
2. **Anomaly Detection** (`data/output/anomalies.csv`)
3. **Forecasted Expenses** (`data/output/forecasts.csv`)
4. **Feature Importance** (`data/output/feature_importances.csv`)
5. **Visualizations** (Various PNG files in `data/output/`)

## Model Approach

### 1. Data Preprocessing

- Date parsing and feature engineering (day of week, month)
- Text preprocessing (lowercasing, tokenization)
- Missing value handling

### 2. Expense Categorization

- TF-IDF vectorization of text features
- Random Forest classifier with hyperparameter tuning
- Performance evaluation with accuracy, precision, recall, F1-score

### 3. Anomaly Detection

- Isolation Forest for outlier detection
- Statistical methods (Z-score, IQR)
- Confidence scoring for flagged expenses

### 4. Forecasting

- ARIMA models for time-series prediction
- Prophet for handling seasonality and holidays
- Feature engineering with rolling averages and trends

### 5. Explainability

- SHAP values for model interpretability
- LIME for local explanations
- Feature importance analysis