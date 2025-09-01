import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from lime.lime_text import LimeTextExplainer
import yaml
from scipy import sparse
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(project_root, 'config', 'config.yaml')

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

def explain_models(model, vectorizer, df):
    
    text_features = list(vectorizer.get_feature_names_out())
    numerical_features = ['Amount', 'DayOfWeek', 'Is_Holiday']
    all_features = text_features + numerical_features
    
    importances = model.feature_importances_
    
    imp_df = pd.DataFrame({
        'Feature': all_features,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\n=== Top 20 Most Important Features ===")
    top_features = imp_df.head(20)
    print(top_features.to_string(index=False))
    
    plt.figure(figsize=(12, 8))
    top_20 = imp_df.head(20)
    sns.barplot(data=top_20, x='Importance', y='Feature')
    plt.title('Top 20 Feature Importances - Expense Categorization')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(f"{config['data']['output_path']}/feature_importance_plot.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    text_importance = imp_df[imp_df['Feature'].isin(text_features)].head(10)
    numerical_importance = imp_df[imp_df['Feature'].isin(numerical_features)]
    
    print(text_importance.to_string(index=False))
    
    print(numerical_importance.to_string(index=False))
    
    try:
        X_text = vectorizer.transform(df['Text'])
        X_numerical = df[['Amount', 'DayOfWeek', 'Is_Holiday']].values
        X_combined = sparse.hstack((X_text, X_numerical))
        
        sample_size = min(100, len(df))
        sample_indices = np.random.choice(len(df), sample_size, replace=False)
        X_sample = X_combined[sample_indices]
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        if len(shap_values) > 1:  # multiclass
            mean_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        else:
            mean_shap = np.abs(shap_values[0])
        
        shap_importance = np.mean(mean_shap, axis=0)
        shap_df = pd.DataFrame({
            'Feature': all_features,
            'SHAP_Importance': shap_importance
        }).sort_values('SHAP_Importance', ascending=False).head(20)
        
        print("Top 20 features by SHAP importance:")
        print(shap_df.to_string(index=False))
        
        shap_df.to_csv(f"{config['data']['output_path']}/shap_importance.csv", index=False)
        
    except Exception as e:
        print(f"SHAP analysis failed: {e}")
        print("Continuing with basic feature importance...")
    
    try:
        
        def predict_fn(texts):
            X_text = vectorizer.transform(texts)
            mean_amount = df['Amount'].mean()
            mean_day = df['DayOfWeek'].mean()
            mean_holiday = df['Is_Holiday'].mean()
            X_numerical = np.full((len(texts), 3), [mean_amount, mean_day, mean_holiday])
            X_combined = sparse.hstack((X_text, X_numerical))
            return model.predict_proba(X_combined)
        
        explainer = LimeTextExplainer(class_names=model.classes_)
        
        sample_texts = df['Text'].sample(3, random_state=42).tolist()
        lime_explanations = []
        
        for i, text in enumerate(sample_texts):
            exp = explainer.explain_instance(text, predict_fn, num_features=10)
            
            print(f"\nLIME Explanation for sample {i+1}: '{text[:50]}...'")
            print("Top contributing words:")
            for word, score in exp.as_list():
                print(f"  {word}: {score:.4f}")
            
            lime_explanations.append({
                'text': text,
                'explanation': exp.as_list()
            })
        
        lime_df = pd.DataFrame([
            {'Sample': i+1, 'Text': exp['text'][:100], 'Word': word, 'Score': score}
            for i, exp in enumerate(lime_explanations)
            for word, score in exp['explanation']
        ])
        lime_df.to_csv(f"{config['data']['output_path']}/lime_explanations.csv", index=False)
        
    except Exception as e:
        print(f"LIME analysis failed: {e}")
        print("Continuing without LIME analysis...")
    
    if 'Flag' in df.columns:
        anomalies = df[df['Flag'] == 'Yes']
        
        if len(anomalies) > 0:
            print(f"Total anomalies detected: {len(anomalies)}")
            
            print("\nAnomaly distribution by category:")
            anomaly_by_category = anomalies['Category'].value_counts()
            print(anomaly_by_category)
            
            print("\nAnomaly statistics by category:")
            anomaly_stats = anomalies.groupby('Category')['Amount'].agg(['count', 'mean', 'std', 'min', 'max'])
            print(anomaly_stats)
            
            normal = df[df['Flag'] == 'No']
            comparison = pd.DataFrame({
                'Normal_Mean': normal.groupby('Category')['Amount'].mean(),
                'Anomaly_Mean': anomalies.groupby('Category')['Amount'].mean(),
                'Normal_Std': normal.groupby('Category')['Amount'].std(),
                'Anomaly_Std': anomalies.groupby('Category')['Amount'].std()
            }).fillna(0)
            
            comparison['Mean_Ratio'] = comparison['Anomaly_Mean'] / comparison['Normal_Mean']
            print(f"\nAnomaly vs Normal comparison:")
            print(comparison)
            
            comparison.to_csv(f"{config['data']['output_path']}/anomaly_analysis.csv")
            
            print(f"\n=== Key Insights ===")
            print(f"1. Most anomalous category: {anomaly_by_category.index[0]} ({anomaly_by_category.iloc[0]} anomalies)")
            
            highest_ratio_cat = comparison['Mean_Ratio'].idxmax()
            if not pd.isna(comparison.loc[highest_ratio_cat, 'Mean_Ratio']):
                print(f"2. Highest anomaly-to-normal ratio: {highest_ratio_cat} ({comparison.loc[highest_ratio_cat, 'Mean_Ratio']:.2f}x)")
            
            top_anomalies = anomalies.nlargest(5, 'Anomaly_Score')[['Date', 'Vendor', 'Description', 'Amount', 'Category', 'Anomaly_Score']]
            print(f"\n3. Top 5 most anomalous transactions:")
            print(top_anomalies.to_string(index=False))
    
    imp_df.to_csv(f"{config['data']['output_path']}/feature_importances.csv", index=False)

    print(f"Results saved to {config['data']['output_path']}/")
    
    return imp_df