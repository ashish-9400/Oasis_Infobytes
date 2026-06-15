import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the dataset
# Ensure 'Advertising.csv' is in the same folder as your script
df = pd.read_csv("Advertising.csv")

# 2. Data Cleaning
# The dataset often comes with an unnecessary index column named 'Unnamed: 0'. 
# We drop it if it exists so it doesn't confuse the model.
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

print("First 5 rows of the dataset:")
print(df.head())

# 3. Exploratory Data Analysis (EDA)
# Let's visualize how each advertising channel correlates with Sales
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.scatterplot(data=df, x='TV', y='Sales', color='blue')
plt.title('TV vs Sales')

plt.subplot(1, 3, 2)
sns.scatterplot(data=df, x='Radio', y='Sales', color='green')
plt.title('Radio vs Sales')

plt.subplot(1, 3, 3)
sns.scatterplot(data=df, x='Newspaper', y='Sales', color='red')
plt.title('Newspaper vs Sales')

plt.tight_layout()
# plt.show() # Uncomment to view the plots locally

# 4. Separate Features (X) and Target (y)
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# 5. Split into Training and Testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Initialize and Train the Model
print("\nTraining the Linear Regression Model...")
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Make Predictions
y_pred = model.predict(X_test)

# 8. Evaluate the Model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n--- Model Performance ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared Score: {r2:.4f} (Closer to 1.0 is better)")

# 9. Extracting Business Insights (Coefficients)
# This is the most important part for a Data Scientist advising a business!
print("\n--- Advertising ROI Insights ---")
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print(coefficients)

print("\nInterpretation:")
print(f"- For every $1000 spent on TV ads, sales increase by ~{model.coef_[0]*1000:.2f} units.")
print(f"- For every $1000 spent on Radio ads, sales increase by ~{model.coef_[1]*1000:.2f} units.")
print(f"- For every $1000 spent on Newspaper ads, sales increase by ~{model.coef_[2]*1000:.2f} units.")