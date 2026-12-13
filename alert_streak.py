"""Reproduce the consecutive-alert and always-carry comparisons from C's daily output."""
from itertools import groupby
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    folder = ROOT / "b_evaluation"
    daily = pd.read_csv(folder / "transition_predictions.csv", parse_dates=["target_date"])
    policy = pd.read_csv(folder / "policy_choice.csv").iloc[0]
    daily = daily.sort_values("target_date").reset_index(drop=True)
    if not daily.target_date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("The streak calculation requires consecutive target dates.")
    alerts = daily[f"p_{policy.rain_model}"].ge(policy.single)
    runs = alerts.ne(alerts.shift()).cumsum()
    if not alerts.any():
        print("No alerts during the test period.")
        return
    longest = runs[alerts].value_counts().idxmax()
    window = daily.loc[runs.eq(longest)]
    rain = daily.rain.eq(1)
    misses = (rain & ~alerts).sum()
    false_alarms = (~rain & alerts).sum()
    print(f"Longest alert streak: {len(window)} days, {window.target_date.min().date()} to {window.target_date.max().date()}.")
    print(f"Wet days: {window.rain.sum()}. Dry days: {len(window) - window.rain.sum()}.")
    print(f"Wet spells: {sum(1 for value, _ in groupby(window.rain) if value == 1)}.")
    print(f"All test days: alerts={alerts.sum()}, misses={misses}, false alarms={false_alarms}.")
    print(f"Always carry: {(~rain).sum()} points. Model: {2 * misses + false_alarms} points.")


if __name__ == "__main__":
    main()
