"""Compare B's saved forecasts at one, three and seven days. No model is refitted."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from evaluation_utils import FEATURES, ROOT, attribution, horizon_data, metrics, read_weather, transition_experiment
from figures import make_horizon_figure, make_next_day_figures, setup


def read_forecasts(weather, digest, handoff, h):
    if not handoff.is_file():
        raise FileNotFoundError(f"Missing {handoff.name}. Run: python run_b.py --horizon {h}")
    with ZipFile(handoff) as package:
        manifest = json.loads(package.read("manifest.json"))
        if digest != manifest["data_sha256"] or manifest.get("horizon", 1) != h:
            raise ValueError("B's forecasts and C's observations must use the same input file.")
        if manifest["features"] != FEATURES:
            raise ValueError("The attribution feature order differs from B's training order.")
        with package.open("predictions.csv") as src:
            pred = pd.read_csv(src, parse_dates=["date"], index_col="date", float_precision="round_trip")
    if h == 1:
        aligned = weather.assign(rain=weather.target_rain_next, temp=weather.target_temp_avg_next)
    else:
        aligned = horizon_data(weather, h)
    audit = []
    for split, rows in aligned.groupby("split"):
        if len(rows) != manifest[split]:
            raise ValueError(f"Inconsistent {split} row count for horizon {h}.")
        audit.append(dict(h=h, split=split, n=len(rows), rain_days=int(rows.rain.sum()),
                          issue_start=rows.index.min(), issue_end=rows.index.max(),
                          target_start=rows.index.min()+pd.Timedelta(days=h),
                          target_end=rows.index.max()+pd.Timedelta(days=h)))
    hold = aligned.loc[aligned.split.isin(["val", "test"])]
    pd.testing.assert_index_equal(pred.index, hold.index)
    np.testing.assert_array_equal(pred.split, hold.split)
    np.testing.assert_array_equal(pred.b_rain_baseline, hold.rain_lag1)
    np.testing.assert_allclose(pred.b_temp_baseline, hold.temp_avg)
    pred["h"] = h
    pred["target_date"] = pred.index + pd.Timedelta(days=h)
    pred["rain"] = hold.rain
    pred["temp"] = hold.temp
    pred["wet_today"] = hold.rainfall.ge(1).astype(int)
    pred["p_Persistence"] = pred.wet_today
    pred["t_Persistence"] = pred.b_temp_baseline
    return pred, audit


def evaluate_handoff(data_path, handoff, out):
    weather = read_weather(data_path)
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    pred, audit = read_forecasts(weather, digest, handoff, 1)
    all_forecasts = [pred]
    for h in (3, 7):
        package = handoff.with_name(f"{handoff.stem}_h{h}.zip")
        extra, rows = read_forecasts(weather, digest, package, h)
        all_forecasts.append(extra)
        audit.extend(rows)
    forecasts = pd.concat(all_forecasts)
    test_sets = [frame.index[frame.split.eq("test")] for frame in all_forecasts]
    dates = test_sets[0].intersection(test_sets[1]).intersection(test_sets[2])
    common = metrics(forecasts.loc[forecasts.split.eq("test") & forecasts.index.isin(dates)])
    with ZipFile(handoff) as package:
        with package.open("rf_temperature_importance.csv") as src:
            rf_importance = pd.read_csv(src, index_col="feature").loc[FEATURES, "importance"]
        xgb = XGBClassifier()
        xgb.load_model(bytearray(package.read("rain_xgboost.ubj")))
    scores = metrics(pred)
    val = scores.query("split == 'val' and model != 'Persistence'")
    rain_model = val.loc[val.brier.idxmin(), "model"]
    temp_model = val.loc[val.rmse.idxmin(), "model"]
    comparison = []
    for name in val.loc[val.task.eq("rain"), "model"]:
        costs, groups, decisions, cutoffs = transition_experiment(pred, name)
        counts = groups.pivot(index="policy", columns="transition", values="correct")
        comparison.append(costs.set_index("policy").join(counts)
                          .assign(single=cutoffs["single"], dry=cutoffs["dry"], wet=cutoffs["wet"])
                          .drop(index="Persistence").reset_index())
        if name == rain_model:
            policies, transitions, daily, thresholds = costs, groups, decisions, cutoffs
    test = pred.query("split == 'test'")
    shap, importance = attribution(xgb, rf_importance.to_numpy(), weather, test)
    choices = pd.DataFrame([dict(rain_model=rain_model, temp_model=temp_model, **thresholds)])

    # B's native labels preserve each estimator's tie rule. C uses p >= 0.50
    # in the comparison table and today's rain status as its persistence baseline.
    native = {"B lagged baseline": test.b_rain_baseline, "Today persistence": test.wet_today}
    for col in test.filter(like="b_label_"):
        native[col.removeprefix("b_label_")] = test[col]
    native_accuracy = pd.DataFrame([
        dict(model=name, n=len(test), correct=int((label == test.rain).sum()),
             accuracy=(label == test.rain).mean()) for name, label in native.items()
    ])
    out.mkdir(parents=True, exist_ok=True)
    for name, table, index in [
        ("scores", scores, False), ("b_native_accuracy", native_accuracy, False),
        ("predictions", forecasts, True), ("split_audit", pd.DataFrame(audit), False),
        ("horizon_common", common, False),
        ("policy_choice", choices, False), ("policy_cost", policies, False),
        ("threshold_comparison", pd.concat(comparison, ignore_index=True), False),
        ("transition_scores", transitions, False), ("transition_predictions", daily, True),
        ("shap_daily", shap, True), ("feature_importance", importance, False),
    ]:
        table.to_csv(out / f"{name}.csv", index=index, encoding="utf-8-sig", float_format="%.9g")
    setup()
    make_horizon_figure(out, common, rain_model, temp_model)
    make_next_day_figures(out, importance, shap, weather, daily, transitions)
    print(f"Evaluated {len(test)} next-day tests and {len(dates)} common multi-horizon issue dates.")
    print(choices.to_string(index=False))
    print(policies.to_string(index=False))
    print(transitions.query("transition == 'Dry to wet'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "zhuhai_weather.csv")
    parser.add_argument("--handoff", type=Path, default=ROOT / "b_handoff.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "b_evaluation")
    args = parser.parse_args()
    evaluate_handoff(args.data, args.handoff, args.out)


if __name__ == "__main__":
    main()
