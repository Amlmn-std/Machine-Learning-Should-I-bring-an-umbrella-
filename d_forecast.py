"""Person D: build the horizon 1-7 forecast table that feeds the 7-day card.

B's handoff ships h = 1, 3, 7. For those horizons this script **uses B's own
numbers** from the zips, so the card can never disagree with the report. For
h = 2, 4, 5, 6 (which B's script cannot produce) it refits the two models C
selected - rain: random forest by validation Brier, temperature: SVR by
validation RMSE - with B's hyper-parameters, and reports how far the refit
drifts from B at the horizons where both exist.

Version note: a refit of the same model on a different scikit-learn build can
move probabilities by ~1e-3. That is a warning, not a failure, because those
horizons are overwritten with B's values anyway.
"""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from evaluation_utils import FEATURES, ROOT, horizon_data, read_weather

DATA = ROOT / "data" / "zhuhai_weather.csv"
OUT = ROOT / "d_assets"
HORIZONS = range(1, 8)
B_FILES = {1: "b_handoff.zip", 3: "b_handoff_h3.zip", 7: "b_handoff_h7.zip"}
THRESHOLD = 0.35


def frame_for(df, h):
    """h = 1 reuses A's next-day labels exactly like B's script; longer leads are
    re-paired inside each split so a forecast never crosses train/val/test."""
    if h == 1:
        return df.assign(rain=df.target_rain_next, temp=df.target_temp_avg_next,
                         wet_today=df.rainfall.ge(1).astype(int))
    return horizon_data(df, h)


def fit_horizon(df, h):
    frame = frame_for(df, h)
    train = frame[frame.split == "train"]
    rain = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rain.fit(train[FEATURES], train["rain"])
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURES])
    temp = SVR(kernel="rbf", C=10, epsilon=0.1)
    temp.fit(x_train, train["temp"])
    held = frame[frame.split.isin(["val", "test"])].copy()
    held["h"] = h
    held["p_rain"] = rain.predict_proba(held[FEATURES])[:, 1]
    held["t_temp"] = temp.predict(scaler.transform(held[FEATURES]))
    held["target_date"] = held.index + pd.Timedelta(days=h)
    return held[["h", "split", "target_date", "p_rain", "t_temp", "rain", "temp", "wet_today"]]


def adopt_b(table):
    """Overwrite h = 1/3/7 with B's saved forecasts and report the refit drift."""
    worst = 0.0
    for h, name in B_FILES.items():
        path = ROOT / name
        if not path.exists():
            print(f"!! {name} missing - h={h} keeps D's refit; ask B for the file.")
            continue
        with ZipFile(path) as package:
            b = pd.read_csv(package.open("predictions.csv"), parse_dates=["date"], index_col="date")
        rows = table[table.h == h].copy()
        rows.index = rows.target_date - pd.Timedelta(days=h)
        common = rows.index.intersection(b.index)
        drift = max(np.abs(rows.loc[common, "p_rain"].to_numpy() - b.loc[common, "p_RF"].to_numpy()).max(),
                    np.abs(rows.loc[common, "t_temp"].to_numpy() - b.loc[common, "t_SVR"].to_numpy()).max())
        worst = max(worst, drift)
        # B is the authority at the horizons B produced.
        lookups = b.loc[common, ["p_RF", "t_SVR"]]
        target = table.h == h
        keys = (table.loc[target, "target_date"] - pd.Timedelta(days=h))
        table.loc[target, "p_rain"] = keys.map(lookups.p_RF).to_numpy(dtype=float)
        table.loc[target, "t_temp"] = keys.map(lookups.t_SVR).to_numpy(dtype=float)
        print(f"h={h}: took B's forecasts for {len(common)} issue dates, refit drift {drift:.2e}")
    print(f"Max refit drift at h=1/3/7: {worst:.2e} "
          f"({'OK' if worst < 1e-6 else 'cross-version drift, B values used'})")


def main():
    df = read_weather(DATA)
    table = pd.concat([fit_horizon(df, h) for h in HORIZONS])
    adopt_b(table)
    if table[["p_rain", "t_temp"]].isna().any().any():
        raise SystemExit("Some horizons have no forecast: B's zip is missing and the refit left holes.")
    test = table[table.split == "test"].copy()
    test["issue_date"] = test.target_date - pd.to_timedelta(test.h, unit="D")
    test["decision"] = (test.p_rain >= THRESHOLD).astype(int)   # C's single threshold from validation
    test["hit"] = (test.decision == test.rain).astype(int)
    OUT.mkdir(exist_ok=True)
    test.sort_values(["issue_date", "h"]).to_csv(OUT / "seven_day_forecasts.csv",
                                                 index=False, float_format="%.6f")
    print(f"Saved {len(test)} rows for {test.issue_date.nunique()} issue dates -> {OUT / 'seven_day_forecasts.csv'}")


if __name__ == "__main__":
    main()
