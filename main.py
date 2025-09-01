import logging
import pandas as pd
import os

from src.utils import setup_logging, create_output_directory, load_config, validate_data, get_business_insights
from src.preprocessing import preprocess_data, perform_eda
from src.categorization import categorize_expenses
from src.anomaly_detection import detect_anomalies
from src.forecasting import forecast_expenses
from src.explainability import explain_models

# Setup
logger = setup_logging()
config = load_config()
create_output_directory()

# Preprocessing and EDA
df = preprocess_data()
df = validate_data(df)
perform_eda(df)

# Categorization
df, model, vectorizer = categorize_expenses(df)

# Anomaly Detection
df = detect_anomalies(df)

# Forecasting
forecast_df = forecast_expenses(df)

# Explainability
imp_df = explain_models(model, vectorizer, df)

# Business Insights
insights = get_business_insights(df)
logger.info("Business Insights:")
for insight in insights:
    logger.info(insight)

logger.info("Pipeline complete. Results saved to %s", config['data']['output_path'])
print("Pipeline complete. Check data/output/ for results and visualizations.")