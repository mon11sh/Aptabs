import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Load and prepare data
df = pd.read_csv("../data/processed/bangalore_apartments_with_labels.csv")
df = df.dropna(subset=['price_per_sqft', 'price_gap', 'project_size', 'area_sqft', 'absorption_pct'])

features = ['price_per_sqft', 'price_gap', 'project_size', 'area_sqft']
X = df[features]
y = df['absorption_pct']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training {X_train.shape[0]} samples with {len(features)} features...\n")

# Model suite
models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=1.0),
    'RandomForest': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=200, random_state=42, verbosity=0),
    'LightGBM': LGBMRegressor(n_estimators=200, random_state=42, verbose=-1),
    'SVR': SVR(kernel='rbf')
}

results = {}
best_model = None
best_score = float('inf')

os.makedirs("../models", exist_ok=True)

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
    
    print(f"{name:15} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | R²: {r2:5.3f}")
    
    # Save each model after training
    filename = f"../models/{name.lower()}_model.pkl"
    joblib.dump(model, filename)
    print(f"✅ Saved {name} model to {filename}")
    
    # Track best model (lowest MAE)
    if mae < best_score:
        best_score = mae
        best_model = model
        best_name = name

# Save the best model with a common name as well
joblib.dump(best_model, "../models/best_absorption_model.pkl")
print(f"\n🏆 BEST MODEL: {best_name} (MAE: {best_score:.2f})")
print("✅ Saved best model as best_absorption_model.pkl")

# Results table
results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('MAE')
print("\n📊 FULL COMPARISON:")
print(results_df.round(3))

results_df.to_csv("../models/model_comparison_full.csv")
print("\n📈 Results saved to models/model_comparison_full.csv")
