"""Shared date alignment, scoring, policy evaluation and model attribution."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score, mean_absolute_error,
    precision_score, r2_score, recall_score, roc_auc_score, root_mean_squared_error,
)
from xgboost import DMatrix


ROOT = Path(__file__).resolve().parent
FEATURES = ["temp_max", "temp_min", "temp_avg", "humidity", "pressure", "wind_speed",
            "rainfall", "temp_avg_lag1", "temp_avg_lag2", "humidity_lag1",
            "pressure_lag1", "rainfall_lag1", "temp_avg_roll3", "rain_lag1",
            "month", "wind_dir_sin", "wind_dir_cos"]
GRID = np.arange(20, 81, 5) / 100


def read_weather(path):
    """Read daily observations and check alignment against the supplied labels."""
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("Observation dates must be unique and sorted in ascending order.")
    if not df.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Observation dates must be consecutive to check next-day labels.")
    if df.split.loc[df.split.ne(df.split.shift())].tolist() != ["train", "val", "test"]:
        raise ValueError("Expected consecutive train, val, and test periods in that order.")
    if df[FEATURES + ["target_rain_next", "target_temp_avg_next"]].isna().any().any():
        raise ValueError("A feature or a required next-day target contains missing values.")
    # The main rain label is binary at 1 mm. rainfall_lag1 stores millimeters;
    # rain_lag1 stores the previous day's binary rain status.
    wet = df.rainfall.ge(1).astype(int)
    np.testing.assert_array_equal(wet.iloc[1:], df.target_rain_next.iloc[:-1])
    np.testing.assert_allclose(df.temp_avg.iloc[1:], df.target_temp_avg_next.iloc[:-1])
    np.testing.assert_array_equal(wet.iloc[:-1], df.rain_lag1.iloc[1:])
    return df


def horizon_data(df, h):
    """Pair each issue date with observations exactly h days later in the same split."""
    future = df.index + pd.Timedelta(days=h)
    frame = df.copy()
    frame["target_date"] = future
    obs = df.reindex(future)
    frame["rain"] = obs.rainfall.ge(1).to_numpy(int)
    frame["temp"] = obs.temp_avg.to_numpy()
    frame["wet_today"] = frame.rainfall.ge(1).astype(int)
    return frame.loc[df.split.to_numpy() == obs.split.to_numpy()].copy()


def metrics(frame):
    result = []
    for (h, split), g in frame.groupby(["h", "split"]):
        base_rmse = root_mean_squared_error(g.temp, g.t_Persistence)
        base_acc = accuracy_score(g.rain, g.p_Persistence)
        for col in g:
            if col.startswith("p_"):
                p = g[col]
                pred = p.ge(0.5)
                tn, fp, fn, tp = confusion_matrix(g.rain, pred, labels=[0, 1]).ravel()
                acc = accuracy_score(g.rain, pred)
                row = dict(task="rain", accuracy=acc, precision=precision_score(g.rain, pred, zero_division=0),
                           recall=recall_score(g.rain, pred, zero_division=0),
                           f1=f1_score(g.rain, pred, zero_division=0), auc=roc_auc_score(g.rain, p),
                           brier=brier_score_loss(g.rain, p), skill=(acc-base_acc)/(1-base_acc),
                           tn=tn, fp=fp, fn=fn, tp=tp)
            elif col.startswith("t_"):
                rmse = root_mean_squared_error(g.temp, g[col])
                row = dict(task="temp", rmse=rmse, mae=mean_absolute_error(g.temp, g[col]),
                           r2=r2_score(g.temp, g[col]), skill=1-rmse/base_rmse)
            else:
                continue
            result.append(dict(h=h, split=split, n=len(g), model=col[2:], **row))
    return pd.DataFrame(result)


def cost(y, decision):
    return 2 * ((y == 1) & (decision == 0)).astype(int) + ((y == 0) & (decision == 1)).astype(int)


def threshold(y, p):
    # Break cost ties by distance from 0.5, then by the higher threshold.
    return min(GRID, key=lambda t: (cost(y, p >= t).sum(), round(abs(t-0.5), 3), -t))


def paired_interval(loss_diff):
    # Resample paired seven-day circular blocks and report the cost difference per 100 days.
    rng = np.random.default_rng(2026)
    n = len(loss_diff)
    starts = rng.integers(0, n, (3000, (n+6)//7))
    indices = ((starts[:, :, None] + np.arange(7)) % n).reshape(3000, -1)[:, :n]
    return np.quantile(loss_diff[indices].mean(axis=1) * 100, [0.025, 0.975])


def transition_experiment(day1, name):
    val = day1.query("split == 'val'")
    test = day1.query("split == 'test'").copy()
    prob = "p_" + name
    fixed = threshold(val.rain, val[prob])
    state_thr = {int(wet): threshold(g.rain, g[prob]) for wet, g in val.groupby("wet_today")}
    test["transition"] = np.select(
        [(test.wet_today == a) & (test.rain == b) for a, b in [(0, 0), (0, 1), (1, 0)]],
        ["Dry to dry", "Dry to wet", "Wet to dry"], default="Wet to wet")
    rules = {"Persistence": test.wet_today, "Default 0.50": test[prob].ge(0.5),
             "Single threshold": test[prob].ge(fixed),
             "State-specific thresholds": test[prob].ge(test.wet_today.map(state_thr))}
    base_loss = cost(test.rain, rules["Single threshold"])
    summary, slices = [], []
    for policy, decision in rules.items():
        test[policy] = decision.astype(int)
        tn, fp, fn, tp = confusion_matrix(test.rain, decision, labels=[0, 1]).ravel()
        losses = cost(test.rain, decision)
        diff = (losses - base_loss).to_numpy()
        lo, hi = paired_interval(diff)
        summary.append(dict(model=name, policy=policy, tn=tn, fp=fp, fn=fn, tp=tp,
                            total_cost=int(losses.sum()), cost_per100=100*losses.mean(),
                            diff_per100=100*diff.mean(), ci_low=lo, ci_high=hi))
        for label, g in test.groupby("transition"):
            correct = (g[policy] == g.rain).sum()
            slices.append(dict(policy=policy, transition=label, n=len(g), correct=correct, rate=correct/len(g)))
    return (pd.DataFrame(summary), pd.DataFrame(slices), test,
            {"single": fixed, "dry": state_thr[0], "wet": state_thr[1]})


def attribution(xgb, rf_importance, df, test):
    x = df.loc[test.index, FEATURES]
    matrix = DMatrix(x)
    booster = xgb.get_booster()
    phi = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
    margin = booster.predict(matrix, output_margin=True)
    np.testing.assert_allclose(phi.sum(axis=1), margin, atol=2e-5)
    np.testing.assert_allclose(1/(1+np.exp(-margin)), test.p_XGBoost, atol=2e-6)
    shap = pd.DataFrame(phi[:, :-1], index=x.index, columns=FEATURES)
    importance = pd.DataFrame({"feature": FEATURES, "xgb_rain_mean_abs_shap": shap.abs().mean().values,
                               "rf_temp_impurity_importance": rf_importance})
    shap["base_log_odds"] = phi[:, -1]
    shap["p_XGBoost"] = test.p_XGBoost
    return shap, importance
