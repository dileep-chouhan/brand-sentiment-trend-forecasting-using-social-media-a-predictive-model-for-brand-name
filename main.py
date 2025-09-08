import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
dates = pd.date_range(start='2023-01-01', periods=365)
sentiment_scores = np.random.normal(loc=0.5, scale=0.2, size=365) # Generate random sentiment scores with noise
sales = 1000 + 50 * np.sin(2 * np.pi * np.arange(365) / 30) + 100 * np.random.randn(365) # Simulate seasonal sales with noise
marketing_spend = 100 + 20 * np.random.rand(365) # Simulate random marketing spend
df = pd.DataFrame({'Date': dates, 'Sentiment': sentiment_scores, 'Sales': sales, 'MarketingSpend': marketing_spend})
# --- 2. Data Cleaning and Feature Engineering ---
# Smooth the sentiment scores using Savitzky-Golay filter to reduce noise
df['SmoothedSentiment'] = savgol_filter(df['Sentiment'], window_length=7, polyorder=2)
# Add lagged sentiment as a predictor
df['LaggedSentiment'] = df['SmoothedSentiment'].shift(1)
df.dropna(inplace=True) #remove the first row with NaN
# --- 3. Analysis (Simple Correlation) ---
correlation = df['Sales'].corr(df['SmoothedSentiment'])
print(f"Correlation between Sales and Smoothed Sentiment: {correlation:.2f}")
# --- 4. Visualization ---
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Sales'], label='Sales')
plt.plot(df['Date'], df['SmoothedSentiment'] * 1000, label='Smoothed Sentiment (scaled)') #Scale for better visualization
plt.xlabel('Date')
plt.ylabel('Value')
plt.title('Sales and Smoothed Sentiment Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
output_filename = 'sales_sentiment_trend.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
plt.figure(figsize=(8,6))
sns.regplot(x='SmoothedSentiment', y='Sales', data=df)
plt.xlabel('Smoothed Sentiment')
plt.ylabel('Sales')
plt.title('Sales vs. Smoothed Sentiment')
plt.grid(True)
plt.tight_layout()
output_filename = 'sales_vs_sentiment.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Note:  This is a simplified example. A real-world project would involve more sophisticated modeling techniques (e.g., ARIMA, Prophet, or machine learning models) for forecasting.  Feature engineering would also be significantly more extensive.