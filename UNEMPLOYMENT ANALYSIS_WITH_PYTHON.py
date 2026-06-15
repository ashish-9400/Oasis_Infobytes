import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# 1. Load the Dataset
# Ensure the CSV file is in the same directory as your Python script
df = pd.read_csv("Unemployment in India.csv")

# 2. Data Preprocessing
print("Initial Dataset Info:")
print(df.info())

# Remove leading/trailing spaces from column names (a common issue in this dataset)
df.columns = df.columns.str.strip()

# Drop any rows with missing values
df.dropna(inplace=True)

# Convert the 'Date' column to proper datetime objects
df['Date'] = pd.to_datetime(df['Date'])

# Extract Month and Year for granular analysis
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

# 3. Summary Statistics
print("\nSummary Statistics:")
print(df.describe())

# 4. Visualizing State-Wise Average Unemployment
# Calculate average unemployment rate per state (Region)
state_unemp = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().reset_index()
state_unemp = state_unemp.sort_values(by='Estimated Unemployment Rate (%)', ascending=False)

plt.figure(figsize=(12, 10))
sns.barplot(x='Estimated Unemployment Rate (%)', y='Region', data=state_unemp, palette='magma')
plt.title('Average Unemployment Rate by State in India')
plt.xlabel('Average Unemployment Rate (%)')
plt.ylabel('State')
plt.tight_layout()
plt.show()

# 5. Analyzing the Covid-19 Impact (Trend Over Time)
# Grouping data by date to observe the spike during lockdown months (April-May 2020)
time_series = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean().reset_index()

# Using Plotly for an interactive line chart
fig = px.line(time_series, x='Date', y='Estimated Unemployment Rate (%)', 
              title='Unemployment Rate in India Over Time (Spike indicates Covid-19 impact)',
              markers=True,
              labels={'Estimated Unemployment Rate (%)': 'Unemployment Rate (%)'})

# Enhance the layout of the interactive plot
fig.update_layout(xaxis_title="Date", yaxis_title="Unemployment Rate (%)", template='plotly_dark')
fig.show()

# 6. Urban vs Rural Analysis (If 'Area' column exists)
if 'Area' in df.columns:
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='Area', y='Estimated Unemployment Rate (%)', data=df, palette='Set2')
    plt.title('Unemployment Rate: Urban vs Rural')
    plt.show()