import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

# Load data
df = pd.read_csv("../data/processed/bangalore_apartments_with_labels.csv")

# Clean data
df = df.dropna(subset=['price_per_sqft', 'price_gap', 'project_size', 'area_sqft', 'absorption_pct'])

# Features and target
features = ['price_per_sqft', 'price_gap', 'project_size', 'area_sqft']
X = df[features]
y = df['absorption_pct']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training {X_train.shape[0]} samples...")

# Train models
models = {
    'linear_regression': LinearRegression(),
    'random_forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}
os.makedirs("../models", exist_ok=True)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    results[name] = {'mae': mae, 'rmse': rmse}
    print(f"{name}: MAE={mae:.2f}, RMSE={rmse:.2f}")
    
    # Save best model (Random Forest usually wins)
    if name == 'random_forest':
        joblib.dump(model, "../models/absorption_model.pkl")
        print("✅ Best model saved: models/absorption_model.pkl")

print("\nModel comparison:")
comparison_df = pd.DataFrame(results).T
print(comparison_df)
comparison_df.to_csv("../models/model_comparison.csv")
