import statsmodels.api as sm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')
import yaml
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(project_root, 'config', 'config.yaml')

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

def forecast_expenses(df):

    print("=== Expense Forecasting ===")
    
    monthly = df.groupby(['Month', 'Category'])['Amount'].sum().reset_index()
    monthly['Month'] = monthly['Month'].dt.to_timestamp()
    
    date_range = pd.date_range(start=monthly['Month'].min(), end=monthly['Month'].max(), freq='MS')
    
    forecasts = []
    model_performance = []
    
    for cat in monthly['Category'].unique():
        print(f"\nForecasting for category: {cat}")
        
        cat_data = monthly[monthly['Category'] == cat].set_index('Month')['Amount'].reindex(date_range, fill_value=0)
        
        if len(cat_data) < 3:
            print(f"  Insufficient data for {cat} (only {len(cat_data)} months)")
            continue
            
        train_size = max(1, len(cat_data) - 2)
        train = cat_data[:train_size]
        test = cat_data[train_size:]
        
        try:
            arima_model = sm.tsa.ARIMA(train, order=tuple(config['models']['forecasting']['arima_order']))
            arima_fit = arima_model.fit()
            arima_pred = arima_fit.forecast(len(test))
            arima_mae = mean_absolute_error(test, arima_pred) if len(test) > 0 else 0
            full_arima = sm.tsa.ARIMA(cat_data, order=tuple(config['models']['forecasting']['arima_order']))
            full_arima_fit = full_arima.fit()
            arima_forecast = full_arima_fit.forecast(1)[0]
        except Exception as e:
            print(f"  ARIMA failed for {cat}: {e}")
            arima_forecast = cat_data.mean()
            arima_mae = float('inf')
        
        try:
            prophet_df = pd.DataFrame({
                'ds': cat_data.index,
                'y': cat_data.values
            })
            prophet_model = Prophet(
                yearly_seasonality=False,
                weekly_seasonality=False,
                daily_seasonality=False,
                changepoint_prior_scale=0.05
            )
            prophet_model.add_regressor('is_holiday')
            prophet_df['is_holiday'] = df.groupby('Month')['Is_Holiday'].max().reindex(cat_data.index, fill_value=0).values
            prophet_model.fit(prophet_df)
            
            if len(test) > 0:
                test_dates = pd.DataFrame({'ds': test.index, 'is_holiday': df.groupby('Month')['Is_Holiday'].max().reindex(test.index, fill_value=0).values})
                prophet_pred = prophet_model.predict(test_dates)['yhat'].values
                prophet_mae = mean_absolute_error(test, prophet_pred)
            else:
                prophet_mae = 0
            
            future_date = cat_data.index[-1] + pd.DateOffset(months=1)
            future_df = pd.DataFrame({'ds': [future_date], 'is_holiday': [0]})
            prophet_forecast = prophet_model.predict(future_df)['yhat'].iloc[0]
        except Exception as e:
            print(f"  Prophet failed for {cat}: {e}")
            prophet_forecast = cat_data.mean()
            prophet_mae = float('inf')
        
        window = min(3, len(cat_data))
        ma_forecast = cat_data.rolling(window=window).mean().iloc[-1]
        ma_mae = mean_absolute_error(test, [ma_forecast] * len(test)) if len(test) > 0 else 0
        
        models = {
            'ARIMA': (arima_forecast, arima_mae),
            'Prophet': (prophet_forecast, prophet_mae),
            'Moving Average': (ma_forecast, ma_mae)
        }
        
        best_model = min(models.items(), key=lambda x: x[1][1])
        best_forecast = max(0, best_model[1][0])
        
        print(f"  Best model: {best_model[0]} (MAE: {best_model[1][1]:.2f})")
        print(f"  Forecast: ${best_forecast:.2f}")
        
        forecasts.append({
            'Category': cat,
            'Forecasted_Amount': best_forecast,
            'Best_Model': best_model[0],
            'MAE': best_model[1][1]
        })
        
        model_performance.append({
            'Category': cat,
            'ARIMA_MAE': arima_mae,
            'Prophet_MAE': prophet_mae,
            'MA_MAE': ma_mae,
            'Best_Model': best_model[0]
        })
        
        plt.figure(figsize=(12, 6))
        plt.plot(cat_data.index, cat_data.values, 'o-', label='Historical', linewidth=2, markersize=6)
        next_month = cat_data.index[-1] + pd.DateOffset(months=1)
        plt.plot(next_month, best_forecast, 'ro', markersize=10, label=f'Forecast ({best_model[0]})')
        if len(cat_data) > 1:
            z = np.polyfit(range(len(cat_data)), cat_data.values, 1)
            p = np.poly1d(z)
            plt.plot(cat_data.index, p(range(len(cat_data))), "--", alpha=0.5, label='Trend')
        plt.title(f'{cat} - Expense Forecast')
        plt.xlabel('Date')
        plt.ylabel('Amount ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{config['data']['output_path']}/forecast_{cat.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    forecast_df = pd.DataFrame(forecasts)
    forecast_df.to_csv(f"{config['data']['output_path']}/forecasts.csv", index=False)
    
    performance_df = pd.DataFrame(model_performance)
    performance_df.to_csv(f"{config['data']['output_path']}/forecast_performance.csv", index=False)
    
    if len(forecasts) > 0:
        plt.figure(figsize=(12, 8))
        categories = [f['Category'] for f in forecasts]
        amounts = [f['Forecasted_Amount'] for f in forecasts]
        
        bars = plt.bar(categories, amounts, color='skyblue', edgecolor='navy', alpha=0.7)
        plt.title('Forecasted Monthly Expenses by Category')
        plt.xlabel('Category')
        plt.ylabel('Forecasted Amount ($)')
        plt.xticks(rotation=45)
        
        for bar, amount in zip(bars, amounts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(amounts)*0.01,
                    f'${amount:.0f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{config['data']['output_path']}/forecast_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n=== Forecast Summary ===")
        print(f"Total forecasted monthly expenses: ${sum(amounts):.2f}")
        for cat, amount in zip(categories, amounts):
            print(f"  {cat}: ${amount:.2f}")
    
    return forecast_df