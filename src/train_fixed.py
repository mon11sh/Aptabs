import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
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

# FIXED DATASET
df = pd.read_csv("../data/processed/bangalore_apartments_fixed_labels.csv")
df = df.dropna(subset=['price_per_sqft', 'price_vs_locality', 'project_size', 'project_popularity', 'absorption_pct'])

features = ['price_per_sqft', 'price_vs_locality', 'project_size', 'project_popularity']
X = df[features]
y = df['absorption_pct']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"✅ FIXED DATA: Training {X_train.shape[0]} samples...\n")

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

os.makedirs("../models", exist_ok=True)
results = {}
best_score = float('inf')
best_model = None
best_name = None

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
    print(f"{name:15} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | R²: {r2:5.3f}")
    
    # Save ALL models
    filename = f"../models/{name.lower()}_model.pkl"
    joblib.dump(model, filename)
    
    if mae < best_score:
        best_score = mae
        best_model = model
        best_name = name

joblib.dump(best_model, "../models/best_absorption_model.pkl")
print(f"\n🏆 BEST: {best_name} (MAE: {best_score:.2f})")

results_df = pd.DataFrame(results).T.sort_values('MAE')
print("\n📊 FIXED RESULTS:")
print(results_df.round(3))
results_df.to_csv("../models/model_comparison_fixed.csv")
