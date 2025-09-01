import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime
import yaml

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('data/output/pipeline.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def create_output_directory():
    os.makedirs('data/output', exist_ok=True)

def load_config():

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def validate_data(df):

    required_columns = ['Date', 'Employee_ID', 'Vendor', 'Description', 'Amount', 'Category']
    
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        try:
            df['Date'] = pd.to_datetime(df['Date'])
        except:
            raise ValueError("Date column cannot be converted to datetime")
    
    if (df['Amount'] < 0).any():
        print("Warning: Found negative amounts in the data")
    
    missing_data = df.isnull().sum()
    if missing_data.any():
        print("Missing data summary:")
        print(missing_data[missing_data > 0])
    
    return df

def generate_sample_data(n_samples=1000, output_path='data/input/expenses.csv'):

    np.random.seed(42)
    
    vendors = ['starbucks', 'amazon', 'uber', 'marriott', 'office depot', 'mcdonalds', 
               'delta airlines', 'shell', 'best buy', 'walmart']
    
    categories = ['Beverages', 'Office Supply', 'Travel', 'Accommodation', 'Food', 'Miscellaneous']
    
    descriptions = {
        'Beverages': ['coffee meeting with client', 'team coffee break', 'morning latte'],
        'Office Supply': ['pens and notebooks', 'printer paper', 'office supplies'],
        'Travel': ['taxi from airport to hotel', 'flight to conference', 'gas for company car'],
        'Accommodation': ['hotel stay for business trip', 'conference accommodation'],
        'Food': ['business lunch', 'team dinner', 'client meeting meal'],
        'Miscellaneous': ['software subscription', 'conference registration', 'training materials']
    }
    
    data = []
    start_date = pd.Timestamp('2024-01-01')
    end_date = pd.Timestamp('2025-08-31')
    
    for i in range(n_samples):
        category = np.random.choice(categories)
        vendor = np.random.choice(vendors)
        description = np.random.choice(descriptions[category])
        
        amount_ranges = {
            'Beverages': (5, 50),
            'Office Supply': (10, 300),
            'Travel': (20, 500),
            'Accommodation': (100, 800),
            'Food': (15, 200),
            'Miscellaneous': (50, 1000)
        }
        
        min_amt, max_amt = amount_ranges[category]
        amount = round(np.random.uniform(min_amt, max_amt), 2)
        
        if np.random.random() < 0.05:
            amount *= np.random.uniform(3, 10)
        
        date = start_date + pd.Timedelta(days=np.random.randint(0, (end_date - start_date).days))
        employee_id = f"E{np.random.randint(1, 11):03d}"
        
        data.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Employee_ID': employee_id,
            'Vendor': vendor,
            'Description': description,
            'Amount': amount,
            'Category': category
        })
    
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Generated {n_samples} sample records and saved to {output_path}")
    return df

def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive classification metrics"""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def format_currency(amount):

    return f"${amount:,.2f}"

def get_business_insights(df):

    insights = []
    
    total_spending = df['Amount'].sum()
    insights.append(f"Total expenses: {format_currency(total_spending)}")
    
    top_category = df.groupby('Category')['Amount'].sum().idxmax()
    top_amount = df.groupby('Category')['Amount'].sum().max()
    insights.append(f"Highest spending category: {top_category} ({format_currency(top_amount)})")
    
    avg_transaction = df['Amount'].mean()
    insights.append(f"Average transaction: {format_currency(avg_transaction)}")
    
    if 'Flag' in df.columns:
        anomaly_rate = (df['Flag'] == 'Yes').mean() * 100
        insights.append(f"Anomaly rate: {anomaly_rate:.1f}%")
    
    return insights