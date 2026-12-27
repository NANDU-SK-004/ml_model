# 1. Import necessary libraries
import sys, joblib, datetime as dt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load the dataset
file = "oman_do_model_ready.csv"
df = pd.read_csv(file, parse_dates=["timestamp"]).sort_values("timestamp")
features = ["last_do", "slope_per_h", "mean_3", "temp_c", "temp_change_1h", "ph", "ph_change_1h",
            "hour_sin", "hour_cos", "min_since_feed", "feeds_last_24h", "water_change_pct_24h"]
df = df.dropna(subset=features + ["do_mg_l"])
df = df[df["do_age_min"] <= 60]                       # keep clean "1 hour ahead" rows

# 3. Data separation into X (features) and y (target)
# Target = CHANGE in DO since the last reading (the estimate = last_do + predicted change)
y = df["do_mg_l"] - df["last_do"]
X = df[features]

# 4. Split data into training and testing sets (by TIME, not random)
cut = int(len(df) * 0.75)
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]
last_train, last_test = df["last_do"].iloc[:cut], df["last_do"].iloc[cut:]
do_train, do_test = df["do_mg_l"].iloc[:cut], df["do_mg_l"].iloc[cut:]

# 5. Build and train the models
#    Gradient Boosting with absolute-error loss (robust to DO spikes) -> the DO estimate
#    Two quantile models (10% and 90%) -> the low / high range
params = dict(n_estimators=150, max_depth=2, learning_rate=0.03, random_state=0)
gb = GradientBoostingRegressor(loss="absolute_error", subsample=0.8, **params).fit(X_train, y_train)
gb_low = GradientBoostingRegressor(loss="quantile", alpha=0.1, **params).fit(X_train, y_train)
gb_high = GradientBoostingRegressor(loss="quantile", alpha=0.9, **params).fit(X_train, y_train)

# 6. Apply model to make predictions (add the predicted change back to last_do)
y_train_pred = last_train + gb.predict(X_train)
y_test_pred = last_test + gb.predict(X_test)
low_test = last_test + gb_low.predict(X_test)
high_test = last_test + gb_high.predict(X_test)

# 7. Model evaluation (compared with the baseline: repeat the last reading)
train_mae = mean_absolute_error(do_train, y_train_pred)
test_mae = mean_absolute_error(do_test, y_test_pred)
test_mse = mean_squared_error(do_test, y_test_pred)
test_r2 = r2_score(do_test, y_test_pred)
base_mae = mean_absolute_error(do_test, last_test)
coverage = ((do_test >= low_test) & (do_test <= high_test)).mean()

# 8. Display results
print("Gradient Boosting (absolute-error loss) Performance:")
print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
print(f"Training MAE:       {train_mae:.4f}")
print(f"Test MAE:           {test_mae:.4f}")
print(f"Baseline test MAE:  {base_mae:.4f}   <- model must be lower than this")
print(f"Test MSE:           {test_mse:.4f}")
print(f"Test R2:            {test_r2:.4f}")
print(f"80% range coverage: {coverage:.0%}   (target about 80%)")
print("\nTop features:")
print(pd.Series(gb.feature_importances_, features).sort_values(ascending=False).head(6).round(3).to_string())

# 9. Save the trained model
model_id = "do_gb_" + dt.datetime.now().strftime("%Y%m%d_%H%M")
joblib.dump({"mid": gb, "lo": gb_low, "hi": gb_high, "features": features, "model_id": model_id}, "do_model_final.joblib")
print("\nSaved do_model_final.joblib | model_id =", model_id)
