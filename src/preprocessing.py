import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from wordcloud import WordCloud
import yaml
from datetime import datetime
import os
import logging
import sys

# Add parent directory to sys.path for standalone execution
if __name__ == '__main__':
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config  # Use absolute import for clarity

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Define holidays (for forecasting feature)
holidays = [
    '2024-01-01',  # New Year's Day
    '2024-07-04',  # Independence Day
    '2024-12-25',  # Christmas
    '2025-01-01',  # New Year's Day
    '2025-07-04',  # Independence Day
]

def preprocess_data():
    """Load and preprocess the expense dataset."""
    try:
        config = load_config()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        input_path = os.path.join(project_root, config['data']['input_path'])
        logger.info(f"Loading data from {input_path}")
        
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        
        df = pd.read_csv(input_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        df['Month'] = df['Date'].dt.to_period('M')
        df['Description'] = df['Description'].str.lower()
        df['Vendor'] = df['Vendor'].str.lower()
        df['Text'] = df['Description'] + ' ' + df['Vendor']
        df['Is_Holiday'] = df['Date'].isin([pd.to_datetime(h) for h in holidays]).astype(int)
        df = df.dropna()
        logger.info(f"Data preprocessed successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        raise

def perform_eda(df):
    """Perform exploratory data analysis and generate visualizations."""
    try:
        # Load config and set up paths
        config = load_config()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_path = os.path.join(project_root, config['data']['output_path'])
        
        # Ensure output directory exists
        os.makedirs(output_path, exist_ok=True)
        logger.info(f"Output directory ensured: {output_path}")
        
        print("=== Dataset Overview ===")
        print(df.describe())
        print(f"\nDataset shape: {df.shape}")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        
        print("\n=== Category Distribution ===")
        print(df['Category'].value_counts())
        
        print("\n=== Top Vendors ===")
        print(df['Vendor'].value_counts().head(10))
        
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Total Amount by Category
        plt.figure(figsize=(12, 6))
        category_amounts = df.groupby('Category')['Amount'].sum().sort_values(ascending=False)
        category_amounts.plot(kind='bar')
        plt.title('Total Amount by Category')
        plt.xlabel('Category')
        plt.ylabel('Total Amount ($)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "category_amounts.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved category_amounts.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save category_amounts.png: {e}")
            raise
        plt.close()
        
        # Monthly Expense Trend
        plt.figure(figsize=(12, 6))
        monthly_trend = df.groupby('Month')['Amount'].sum()
        monthly_trend.plot(marker='o')
        plt.title('Monthly Expense Trend')
        plt.xlabel('Month')
        plt.ylabel('Total Amount ($)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "monthly_trend.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved monthly_trend.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save monthly_trend.png: {e}")
            raise
        plt.close()
        
        # Amount Distribution by Category
        plt.figure(figsize=(12, 8))
        sns.boxplot(data=df, x='Category', y='Amount')
        plt.title('Amount Distribution by Category')
        plt.xlabel('Category')
        plt.ylabel('Amount ($)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "amount_by_category_boxplot.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved amount_by_category_boxplot.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save amount_by_category_boxplot.png: {e}")
            raise
        plt.close()
        
        # Top 10 Vendors
        plt.figure(figsize=(12, 6))
        top_vendors = df['Vendor'].value_counts().head(10)
        top_vendors.plot(kind='bar')
        plt.title('Top 10 Vendors by Transaction Count')
        plt.xlabel('Vendor')
        plt.ylabel('Number of Transactions')
        plt.xticks(rotation=45)
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "top_vendors.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved top_vendors.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save top_vendors.png: {e}")
            raise
        plt.close()
        
        # Monthly Spending by Category
        plt.figure(figsize=(14, 8))
        monthly_category = df.groupby(['Month', 'Category'])['Amount'].sum().unstack(fill_value=0)
        monthly_category.plot(kind='bar', stacked=True, figsize=(14, 8))
        plt.title('Monthly Spending by Category')
        plt.xlabel('Month')
        plt.ylabel('Amount ($)')
        plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "monthly_spending_by_category.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved monthly_spending_by_category.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save monthly_spending_by_category.png: {e}")
            raise
        plt.close()
        
        # Word Cloud
        plt.figure(figsize=(12, 8))
        text = ' '.join(df['Description'].astype(str))
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Most Common Words in Expense Descriptions')
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "description_wordcloud.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved description_wordcloud.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save description_wordcloud.png: {e}")
            raise
        plt.close()
        
        # Correlation Heatmap
        plt.figure(figsize=(8, 6))
        numeric_cols = ['Amount', 'DayOfWeek', 'Is_Holiday']
        corr_matrix = df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "correlation_heatmap.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved correlation_heatmap.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save correlation_heatmap.png: {e}")
            raise
        plt.close()
        
        # Amount Histogram
        plt.figure(figsize=(10, 6))
        plt.hist(df['Amount'], bins=50, edgecolor='black', alpha=0.7)
        plt.title('Distribution of Expense Amounts')
        plt.xlabel('Amount ($)')
        plt.ylabel('Frequency')
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(output_path, "amount_histogram.png"), dpi=300, bbox_inches='tight')
            logger.info(f"Saved amount_histogram.png to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save amount_histogram.png: {e}")
            raise
        plt.close()
        
        print(f"\n=== EDA visualizations saved to {output_path} ===")
        logger.info(f"EDA completed successfully")
    except Exception as e:
        logger.error(f"EDA failed: {e}")
        raise

if __name__ == '__main__':
    df = preprocess_data()
    perform_eda(df)