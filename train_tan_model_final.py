# 1. Import necessary libraries
import sys, joblib, datetime as dt
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load the dataset and build the features
file = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "tan_data_simulated.csv"
df = pd.read_csv(file, parse_dates=["timestamp"]).sort_values(["tank_id", "timestamp"])
g = df.groupby("tank_id")
df["last_tan"] = g["tan_mg_n_l"].shift(1)                                    # an EARLIER test of the same tank
df["tan_age_min"] = (df["timestamp"] - g["timestamp"].shift(1)).dt.total_seconds() / 60
# physics feature: TAN produced per day = feed x protein x 0.144 (rule of thumb), spread over the tank volume (mg N/L)
df["tan_load_mg_l_24h"] = df["feed_g_last_24h"] * df["protein_pct"] / 100 * 0.144 * 1000 / df["tank_volume_l"]
hr = df["timestamp"].dt.hour
df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
df["min_since_feed"] = df["min_since_feed"].fillna(1440)
features = ["last_tan", "tan_age_min", "feed_g_last_24h", "min_since_feed", "est_do", "ph", "temp_c",
            "biomass_kg", "water_exchange_pct_24h", "tan_load_mg_l_24h", "hour_sin", "hour_cos"]
df = df.dropna(subset=features + ["tan_mg_n_l"]).sort_values("timestamp").reset_index(drop=True)

# 3. Data separation into X (features) and y (target)
X, y = df[features], df["tan_mg_n_l"]

# 4. Split by TIME: 60% train | 20% calibration (sets the range) | 20% test
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
X_train, y_train = X.iloc[:a], y.iloc[:a]
X_cal, y_cal = X.iloc[a:b], y.iloc[a:b]
X_test, y_test = X.iloc[b:], y.iloc[b:]

# 5. Build and train the model: Ridge (linear) predicts the level of TAN
model = make_pipeline(StandardScaler(), Ridge(alpha=3.0))
model.fit(X_train, y_train)
# The low/high range comes from the model's past errors on the calibration block (10th and 90th percentile)
resid = y_cal - model.predict(X_cal)
q_low, q_high = float(np.quantile(resid, 0.10)), float(np.quantile(resid, 0.90))

# 6. Apply model to make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
low_test, high_test = np.maximum(0, y_test_pred + q_low), y_test_pred + q_high

# 7. Model evaluation (against the baseline: repeat the last test)
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)
base_mae = mean_absolute_error(y_test, X_test["last_tan"])
coverage = ((y_test >= low_test) & (y_test <= high_test)).mean()

# 8. Display results
print("Ridge Regression (TAN) Performance:")
print(f"Train rows: {len(X_train)} | Calibration rows: {len(X_cal)} | Test rows: {len(X_test)}")
print(f"Training MAE:       {train_mae:.4f}")
print(f"Test MAE:           {test_mae:.4f}")
print(f"Baseline test MAE:  {base_mae:.4f}   <- model must be lower than this")
print(f"Test MSE:           {test_mse:.4f}")
print(f"Test R2:            {test_r2:.4f}")
print(f"80% range coverage: {coverage:.0%}   (target about 80%)")
coef = pd.Series(model[-1].coef_, features)
print("\nStrongest inputs (standardised coefficient):")
print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(6).round(3).to_string())

# 9. Refit on train + calibration data, then save
model.fit(pd.concat([X_train, X_cal]), pd.concat([y_train, y_cal]))
model_id = "tan_ridge_" + dt.datetime.now().strftime("%Y%m%d_%H%M")
joblib.dump({"model": model, "q_low": q_low, "q_high": q_high, "features": features, "model_id": model_id}, "tan_model_final.joblib")
print("\nSaved tan_model_final.joblib | model_id =", model_id)
