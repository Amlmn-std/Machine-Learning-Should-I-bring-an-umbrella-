import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "zhuhai_weather.csv"
parser = argparse.ArgumentParser(description="Run B's weather models for a single forecast horizon.")
parser.add_argument("--horizon", type=int, choices=(1, 3, 7), default=1)
horizon = parser.parse_args().horizon
if horizon == 1:
    df = pd.read_csv(DATA_PATH)
else:
    from evaluation_utils import horizon_data, read_weather

    aligned = horizon_data(read_weather(DATA_PATH), horizon)
    df = aligned.assign(target_rain_next=aligned.rain, target_temp_avg_next=aligned.temp).reset_index()
print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df["split"].value_counts())
print(df.isnull().sum())
print(df["target_rain_next"].value_counts())
feature_cols = ["temp_max", "temp_min", "temp_avg", "humidity", "pressure",
                "wind_speed", "rainfall", "temp_avg_lag1", "temp_avg_lag2",
                "humidity_lag1", "pressure_lag1", "rainfall_lag1",
                "temp_avg_roll3", "rain_lag1", "month",
                "wind_dir_sin", "wind_dir_cos"]
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]
test = df[df["split"] == "test"]
X_train = train[feature_cols]
y_temp_train = train["target_temp_avg_next"]
y_rain_train = train["target_rain_next"]

X_val = val[feature_cols]
y_temp_val = val["target_temp_avg_next"]
y_rain_val = val["target_rain_next"]

X_test = test[feature_cols]
y_temp_test = test["target_temp_avg_next"]
y_rain_test = test["target_rain_next"]
print(X_train.shape, X_val.shape, X_test.shape)
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import numpy as np
pred_temp_base = test["temp_avg"]
pred_rain_base = test["rain_lag1"]
rmse_temp_base = np.sqrt(mean_squared_error(y_temp_test, pred_temp_base))
print("Baseline temp RMSE:", rmse_temp_base)
acc_rain_base = accuracy_score(y_rain_test, pred_rain_base)
print("Baseline rain Accuracy:", acc_rain_base)
cm_base = confusion_matrix(y_rain_test, pred_rain_base)
print("Baseline confusion matrix:")
print(cm_base)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score, precision_score, recall_score, f1_score,roc_auc_score
lr_temp = LinearRegression()
lr_temp.fit(X_train, y_temp_train)
pred_temp_lr = lr_temp.predict(X_test)
rmse_temp_lr = np.sqrt(mean_squared_error(y_temp_test, pred_temp_lr))
mae_temp_lr = mean_absolute_error(y_temp_test, pred_temp_lr)
r2_temp_lr = r2_score(y_temp_test, pred_temp_lr)
print("LR temp RMSE:", rmse_temp_lr)
print("LR temp MAE:", mae_temp_lr)
print("LR temp R2:", r2_temp_lr)
ss_temp_lr = 1 - rmse_temp_lr / rmse_temp_base
print("LR temp Skill Score:", ss_temp_lr)
from sklearn.linear_model import LogisticRegression
lr_rain = LogisticRegression(max_iter=5000)
lr_rain.fit(X_train, y_rain_train)
pred_rain_lr = lr_rain.predict(X_test)
acc_rain_lr = accuracy_score(y_rain_test, pred_rain_lr)
print("LR rain Accuracy:", acc_rain_lr)
print("LR rain confusion matrix:")
print(confusion_matrix(y_rain_test, pred_rain_lr))
ss_rain_lr = (acc_rain_lr - acc_rain_base) / (1 - acc_rain_base)
print("LR rain Skill Score:", ss_rain_lr)
from sklearn.ensemble import RandomForestRegressor
rf_temp = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
rf_temp.fit(X_train, y_temp_train)
pred_temp_rf = rf_temp.predict(X_test)
rmse_temp_rf = np.sqrt(mean_squared_error(y_temp_test, pred_temp_rf))
print("RF temp RMSE:", rmse_temp_rf)
print("RF temp R2:", r2_score(y_temp_test, pred_temp_rf))
print("RF temp Skill Score:", 1 - rmse_temp_rf / rmse_temp_base)
from sklearn.ensemble import RandomForestClassifier
rf_rain = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf_rain.fit(X_train, y_rain_train)
pred_rain_rf = rf_rain.predict(X_test)
acc_rain_rf = accuracy_score(y_rain_test, pred_rain_rf)
print("RF rain Accuracy:", acc_rain_rf)
print("RF rain confusion matrix:")
print(confusion_matrix(y_rain_test, pred_rain_rf))
print("RF rain Skill Score:", (acc_rain_rf - acc_rain_base) / (1 - acc_rain_base))
imp = pd.Series(rf_temp.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("RF temp feature importance:")
print(imp)
check = df[["date", "temp_avg", "temp_avg_lag1", "temp_avg_lag2", "temp_avg_roll3", "rain_lag1", "rainfall"]].head(10)
print(check)
print(df["temp_avg"].corr(df["temp_avg_lag1"]))
print(df["temp_avg"].corr(df["target_temp_avg_next"]))
import xgboost as xgb
xgb_temp = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            reg_alpha=1, reg_lambda=1, random_state=42, n_jobs=-1)
xgb_temp.fit(X_train, y_temp_train)
pred_temp_xgb = xgb_temp.predict(X_test)
rmse_temp_xgb = np.sqrt(mean_squared_error(y_temp_test, pred_temp_xgb))
print("XGB temp RMSE:", rmse_temp_xgb)
print("XGB temp R2:", r2_score(y_temp_test, pred_temp_xgb))
print("XGB temp Skill Score:", 1 - rmse_temp_xgb / rmse_temp_base)
xgb_rain = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             reg_alpha=1, reg_lambda=1, random_state=42, n_jobs=-1)
xgb_rain.fit(X_train, y_rain_train)
pred_rain_xgb = xgb_rain.predict(X_test)
acc_rain_xgb = accuracy_score(y_rain_test, pred_rain_xgb)
print("XGB rain Accuracy:", acc_rain_xgb)
print("XGB rain confusion matrix:")
print(confusion_matrix(y_rain_test, pred_rain_xgb))
print("XGB rain Skill Score:", (acc_rain_xgb - acc_rain_base) / (1 - acc_rain_base))
import lightgbm as lgb
lgb_temp = lgb.LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             reg_alpha=1, reg_lambda=1, random_state=42, n_jobs=-1, verbose=-1)
lgb_temp.fit(X_train, y_temp_train)
pred_temp_lgb = lgb_temp.predict(X_test)
rmse_temp_lgb = np.sqrt(mean_squared_error(y_temp_test, pred_temp_lgb))
print("LGB temp RMSE:", rmse_temp_lgb)
print("LGB temp R2:", r2_score(y_temp_test, pred_temp_lgb))
print("LGB temp Skill Score:", 1 - rmse_temp_lgb / rmse_temp_base)
lgb_rain = lgb.LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8,
                              reg_alpha=1, reg_lambda=1, random_state=42, n_jobs=-1, verbose=-1)
lgb_rain.fit(X_train, y_rain_train)
pred_rain_lgb = lgb_rain.predict(X_test)
acc_rain_lgb = accuracy_score(y_rain_test, pred_rain_lgb)
print("LGB rain Accuracy:", acc_rain_lgb)
print("LGB rain confusion matrix:")
print(confusion_matrix(y_rain_test, pred_rain_lgb))
print("LGB rain Skill Score:", (acc_rain_lgb - acc_rain_base) / (1 - acc_rain_base))
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
svr_temp = SVR(kernel="rbf", C=10, epsilon=0.1)
svr_temp.fit(X_train_sc, y_temp_train)
pred_temp_svr = svr_temp.predict(X_test_sc)
rmse_temp_svr = np.sqrt(mean_squared_error(y_temp_test, pred_temp_svr))
print("SVR temp RMSE:", rmse_temp_svr)
print("SVR temp R2:", r2_score(y_temp_test, pred_temp_svr))
print("SVR temp Skill Score:", 1 - rmse_temp_svr / rmse_temp_base)

# Export forecasts from the fitted objects above, including the validation split.
if __name__ == "__main__":
    import hashlib
    import json
    from tempfile import TemporaryDirectory
    from zipfile import ZIP_DEFLATED, ZipFile

    held = df.loc[df["split"].isin(["val", "test"])]
    x_held = held[feature_cols]
    forecasts = held[["date", "split"]].copy()
    forecasts["b_rain_baseline"] = held["rain_lag1"]
    forecasts["b_temp_baseline"] = held["temp_avg"]
    for name, estimator, original in [
        ("LR", lr_rain, pred_rain_lr), ("RF", rf_rain, pred_rain_rf),
        ("XGBoost", xgb_rain, pred_rain_xgb), ("LightGBM", lgb_rain, pred_rain_lgb),
    ]:
        forecasts["p_" + name] = estimator.predict_proba(x_held)[:, 1]
        forecasts["b_label_" + name] = estimator.predict(x_held)
        np.testing.assert_array_equal(forecasts.loc[test.index, "b_label_" + name], original)
    for name, estimator, original in [
        ("LR", lr_temp, pred_temp_lr), ("RF", rf_temp, pred_temp_rf),
        ("XGBoost", xgb_temp, pred_temp_xgb), ("LightGBM", lgb_temp, pred_temp_lgb),
        ("SVR", svr_temp, pred_temp_svr),
    ]:
        inputs = scaler.transform(x_held) if name == "SVR" else x_held
        forecasts["t_" + name] = estimator.predict(inputs)
        np.testing.assert_allclose(forecasts.loc[test.index, "t_" + name], original)

    metadata = {"data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(), "horizon": horizon,
                "features": feature_cols, "train": len(train), "val": len(val), "test": len(test)}
    handoff = ROOT / ("b_handoff.zip" if horizon == 1 else f"b_handoff_h{horizon}.zip")
    with TemporaryDirectory(dir=ROOT) as staging_dir:
        staging = Path(staging_dir)
        xgb_rain.save_model(staging / "rain_xgboost.ubj")
        with ZipFile(staging / handoff.name, "w", ZIP_DEFLATED) as package:
            package.writestr("manifest.json", json.dumps(metadata, indent=2))
            package.writestr("predictions.csv", forecasts.to_csv(index=False))
            package.writestr("rf_temperature_importance.csv", imp.rename("importance").rename_axis("feature").to_csv())
            package.write(staging / "rain_xgboost.ubj", "rain_xgboost.ubj")
        (staging / handoff.name).replace(handoff)
    print(f"Saved B's {horizon}-day forecasts and attribution inputs:", handoff)
