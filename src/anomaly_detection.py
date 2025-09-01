from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import OneClassSVM
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
import yaml
import joblib
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(project_root, 'config', 'config.yaml')

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

def detect_anomalies(df):
    
    le = LabelEncoder()
    df['Category_code'] = le.fit_transform(df['Category'])
    
    df['Amount_log'] = np.log1p(df['Amount'])
    df['Month_num'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    
    df['Amount_zscore'] = np.abs(stats.zscore(df['Amount']))
    df['Statistical_Anomaly'] = df['Amount_zscore'] > 2.5
    
    category_stats = df.groupby('Category')['Amount'].agg(['mean', 'std']).reset_index()
    df = df.merge(category_stats, on='Category', suffixes=('', '_cat'))
    df['Category_zscore'] = np.abs((df['Amount'] - df['mean']) / df['std'])
    df['Category_Anomaly'] = df['Category_zscore'] > 2
    
    features = ['Amount', 'DayOfWeek', 'Category_code', 'Month_num', 'Day', 'Is_Holiday']
    X_anom = df[features]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_anom)
    
    iso = IsolationForest(
        contamination=config['models']['anomaly']['contamination'], 
        random_state=42,
        n_estimators=100
    )
    df['ISO_Anomaly'] = iso.fit_predict(X_scaled)
    df['ISO_Score'] = -iso.decision_function(X_scaled)
    
    svm = OneClassSVM(gamma='scale', nu=config['models']['anomaly']['contamination'])
    df['SVM_Anomaly'] = svm.fit_predict(X_scaled)
    df['SVM_Score'] = svm.decision_function(X_scaled)
    
    os.makedirs('model', exist_ok=True)
    joblib.dump(iso, 'model/isolation_forest.pkl')
    joblib.dump(svm, 'model/one_class_svm.pkl')
    joblib.dump(scaler, 'model/anomaly_scaler.pkl')
    print('Anomaly detection models saved to model/')
    
    df['Ensemble_Score'] = (
        (df['Amount_zscore'] / df['Amount_zscore'].max()) * 0.3 +
        (df['Category_zscore'] / df['Category_zscore'].max()) * 0.3 +
        ((df['ISO_Score'] - df['ISO_Score'].min()) / (df['ISO_Score'].max() - df['ISO_Score'].min())) * 0.4
    )
    
    df['Final_Anomaly'] = (
        (df['ISO_Anomaly'] == -1) | 
        (df['SVM_Anomaly'] == -1) | 
        (df['Statistical_Anomaly']) |
        (df['Category_Anomaly'])
    )
    
    df['Anomaly_Score'] = df['Ensemble_Score']
    df['Flag'] = df['Final_Anomaly'].map({True: 'Yes', False: 'No'})
    
    anomalies = df[df['Flag'] == 'Yes'].copy()
    print(f"Total anomalies detected: {len(anomalies)} ({len(anomalies)/len(df)*100:.2f}%)")
    
    if len(anomalies) > 0:
        print("\nAnomaly breakdown by detection method:")
        print(f"  Statistical (Z-score): {df['Statistical_Anomaly'].sum()}")
        print(f"  Category-based: {df['Category_Anomaly'].sum()}")
        print(f"  Isolation Forest: {(df['ISO_Anomaly'] == -1).sum()}")
        print(f"  One-Class SVM: {(df['SVM_Anomaly'] == -1).sum()}")
        
        print(f"\nAnomaly distribution by category:")
        print(anomalies['Category'].value_counts())
        
        print(f"\nTop 5 highest anomaly scores:")
        top_anomalies = anomalies.nlargest(5, 'Anomaly_Score')[['Date', 'Vendor', 'Description', 'Amount', 'Category', 'Anomaly_Score']]
        print(top_anomalies.to_string(index=False))
    
    anomaly_output = anomalies[['Date', 'Employee_ID', 'Vendor', 'Description', 'Amount', 'Category', 'Anomaly_Score', 'Flag']]
    anomaly_output.to_csv(f"{config['data']['output_path']}/anomalies.csv", index=False)
    
    plt.figure(figsize=(15, 6))
    normal = df[df['Flag'] == 'No']
    anomalous = df[df['Flag'] == 'Yes']
    
    plt.scatter(normal['Date'], normal['Amount'], alpha=0.6, label='Normal', color='blue', s=30)
    plt.scatter(anomalous['Date'], anomalous['Amount'], alpha=0.8, label='Anomaly', color='red', s=50)
    plt.title('Expense Anomalies Over Time')
    plt.xlabel('Date')
    plt.ylabel('Amount ($)')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{config['data']['output_path']}/anomalies_timeline.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(12, 6))
    plt.hist(df['Anomaly_Score'], bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(df[df['Flag'] == 'Yes']['Anomaly_Score'].min(), color='red', linestyle='--', label='Anomaly Threshold')
    plt.title('Distribution of Anomaly Scores')
    plt.xlabel('Anomaly Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{config['data']['output_path']}/anomaly_score_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    if len(anomalies) > 0:
        plt.figure(figsize=(10, 6))
        anomaly_by_category = anomalies['Category'].value_counts()
        anomaly_by_category.plot(kind='bar')
        plt.title('Anomalies by Category')
        plt.xlabel('Category')
        plt.ylabel('Number of Anomalies')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{config['data']['output_path']}/anomalies_by_category.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Category', y='Anomaly_Score')
    plt.title('Anomaly Scores by Category')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{config['data']['output_path']}/anomaly_scores_by_category.png", dpi=300)
    plt.close()
    
    return df