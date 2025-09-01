from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy import sparse
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import yaml
import joblib
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(project_root, 'config', 'config.yaml')

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

def categorize_expenses(df):
    
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=2
    )
    
    X_text = vectorizer.fit_transform(df['Text'])
    X_amount = df[['Amount', 'DayOfWeek', 'Is_Holiday']].values
    X = sparse.hstack((X_text, X_amount))
    y = df['Category']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    model = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    print(f"\n=== Model Performance ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title('Confusion Matrix - Expense Categorization')
    plt.xlabel('Predicted Category')
    plt.ylabel('True Category')
    plt.tight_layout()
    plt.savefig(f"{config['data']['output_path']}/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    df['Predicted_Category'] = model.predict(X)
    df['Prediction_Confidence'] = model.predict_proba(X).max(axis=1)
    
    output_cols = ['Date', 'Employee_ID', 'Vendor', 'Description', 'Amount', 'Category', 'Predicted_Category', 'Prediction_Confidence']
    df[output_cols].to_csv(f"{config['data']['output_path']}/categorized_expenses.csv", index=False)
    
    test_df = df.iloc[y_test.index].copy()
    test_df['Predicted'] = y_pred
    test_df['Actual'] = y_test.values
    
    errors = test_df[test_df['Predicted'] != test_df['Actual']]
    
    print(f"\n=== Error Analysis ===")
    print(f"Total errors: {len(errors)}")
    print(f"Error rate: {len(errors)/len(test_df):.4f}")
    
    if len(errors) > 0:
        print("\nMost common error patterns:")
        error_patterns = errors.groupby(['Actual', 'Predicted']).size().sort_values(ascending=False).head(5)
        for (actual, predicted), count in error_patterns.items():
            print(f"  {actual} -> {predicted}: {count} cases")
        
        print("\nSample misclassified expenses:")
        sample_errors = errors[['Description', 'Vendor', 'Amount', 'Actual', 'Predicted']].head(10)
        print(sample_errors.to_string(index=False))
        
        errors.to_csv(f"{config['data']['output_path']}/classification_errors.csv", index=False)
    
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, 'model/categorization_model.pkl')
    joblib.dump(vectorizer, 'model/vectorizer.pkl')
    print("Categorization model and vectorizer saved to model/")
    
    return df, model, vectorizer