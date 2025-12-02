import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
from scipy import stats
import os

print("🔬 Generating REAL DM Test Results...")

# Load fixed data
df = pd.read_csv("../data/processed/bangalore_apartments_fixed_labels.csv")
df = df.dropna(subset=['price_per_sqft', 'price_vs_locality', 'project_size', 'project_popularity', 'absorption_pct'])

features = ['price_per_sqft', 'price_vs_locality', 'project_size', 'project_popularity']
X = df[features]
y_true = df['absorption_pct']

# Same train/test split as models
X_train, X_test, y_train, y_test = train_test_split(X, y_true, test_size=0.2, random_state=42)

# Load top models
models = {}
model_files = ['randomforest_model.pkl', 'xgboost_model.pkl', 'gradientboosting_model.pkl', 'ridge_model.pkl']
for filename in model_files:
    try:
        models[filename.replace('_model.pkl', '')] = joblib.load(f"../models/{filename}")
        print(f"✅ Loaded {filename}")
    except:
        print(f"❌ Missing {filename}")

# Generate predictions on test set
predictions = {}
for name, model in models.items():
    pred = model.predict(X_test)
    predictions[name] = pred
    print(f"{name}: MAE={np.mean(np.abs(y_test - pred)):.3f}")

# Save predictions for app
test_results = pd.DataFrame(predictions)
test_results['y_true'] = y_test.values
test_results.to_csv("../models/test_predictions.csv", index=False)
print("✅ Saved test_predictions.csv")

# REAL DM Test between top models
dm_results = []
model_names = list(predictions.keys())

for i in range(len(model_names)):
    for j in range(i+1, len(model_names)):
        name1, name2 = model_names[i], model_names[j]
        
        # DM test
        errors1 = np.abs(y_test - predictions[name1])
        errors2 = np.abs(y_test - predictions[name2])
        d = errors1 - errors2
        
        mean_d = np.mean(d)
        var_d = np.var(d, ddof=1)
        dm_stat = mean_d / np.sqrt(var_d / len(d))
        p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
        
        dm_results.append({
            'Model1': name1,
            'Model2': name2,
            'DM_Stat': dm_stat,
            'P_Value': p_value,
            'Superior': name1 if mean_d > 0 else name2
        })

dm_df = pd.DataFrame(dm_results)
dm_df.to_csv("../models/dm_test_results.csv", index=False)
print("\n🔬 DM Test Results:")
print(dm_df.round(4))
print("\n✅ DM test results saved to models/dm_test_results.csv")
