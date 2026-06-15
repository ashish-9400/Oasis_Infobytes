import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import datetime

# 1. Load the dataset
# Ensure 'car data.csv' is in the same folder as your script
df = pd.read_csv("car data.csv")

print("First 5 rows of the dataset:")
print(df.head())

# 2. Feature Engineering
# It's better to calculate the age of the car rather than using the raw 'Year'
current_year = datetime.datetime.now().year
df['Car_Age'] = current_year - df['Year']

# Drop 'Year' (replaced by Car_Age) and 'Car_Name' 
# (Car_Name usually has too many unique values and can cause the model to overfit)
df.drop(['Year', 'Car_Name'], axis=1, inplace=True)

# 3. Encoding Categorical Variables
# Machine learning models only understand numbers. 
# We need to convert text columns (like Fuel_Type: Petrol/Diesel) into 1s and 0s.
# drop_first=True helps avoid the "dummy variable trap"
df = pd.get_dummies(df, drop_first=True)

print("\nDataset after One-Hot Encoding:")
print(df.head())

# 4. Separate Features (X) and Target (y)
# Assuming the target column is named 'Selling_Price'
X = df.drop('Selling_Price', axis=1) 
y = df['Selling_Price']              

# 5. Split into Training and Testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Initialize and Train the Model
print("\nTraining the Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Make Predictions
y_pred = model.predict(X_test)

# 8. Evaluate the Model
# R-squared explains how much of the variance in price is explained by the model (closer to 1.0 is better)
r2 = r2_score(y_test, y_pred)
# Mean Absolute Error tells us how far off our predictions are on average
mae = mean_absolute_error(y_test, y_pred)

print(f"\n--- Model Performance ---")
print(f"R-squared Score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.4f}")

# 9. Visualize the Results
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue')
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")

# Draw a diagonal line representing perfect predictions
max_val = max(max(y_test), max(y_pred))
min_val = min(min(y_test), min(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--') 

plt.tight_layout()
plt.show()