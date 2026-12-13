# Should I Pack an Umbrella?

Cost-sensitive short-range rain and temperature forecasting for Zhuhai. DS 4023 Machine Learning, Group 19, BNU–HKBU.

A resident who reads "70% chance of rain tomorrow" still has to decide whether to carry an umbrella. This project treats that decision, not the forecast, as the object of study: five years of daily Zhuhai weather (1,823 issue days, November 2021 – November 2026) feed four probabilistic rain models and five temperature models, which are then converted into a daily umbrella instruction under an explicit 2:1 cost matrix and scored in cost units against the trivial policies.

The full write-up is `Group19_Report.pdf` in the submission archive (9 pages, IEEE conference format).

## Quick start

```sh
git clone https://github.com/Amlmn-std/Machine-Learning-Should-I-bring-an-umbrella-.git
cd Machine-Learning-Should-I-bring-an-umbrella-
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then:

```sh
python -m pip install -r requirements.txt
python run_all.py --check     # verify the shipped outputs
python run_all.py --demo      # open the interactive umbrella card
```

Python 3.14 is the tested runtime. No API credentials and no fresh download are needed: the cleaned table and the fitted-model handoffs are both in the repository.

The demo card is a retrospective replay. Dates in the sidebar are forecast *issue* dates; the default rain cutoff is 0.35.

## Reproducing the paper

```sh
python audit_observations.py   # split, lags, wind transform, next-day target
cd b_evaluation && python season_value.py   # Table IV and Fig. 4, dry vs wet season cost
cd ..
python evaluate_b.py           # scores, calibration, cost curves, attribution
python alert_streak.py         # the 104-day alert run
python run_all.py              # multi-horizon table and the remaining figures
```

To refit rather than replay:

```sh
python run_b.py --horizon 1
python run_b.py --horizon 3
python run_b.py --horizon 7
python evaluate_b.py
python run_all.py
```

Use the shipped `data/zhuhai_weather.csv` byte-for-byte when evaluating the supplied handoffs; the handoffs record hashes of the cleaned input.

## Layout

```
data/zhuhai_weather.csv   cleaned daily observations, features, targets, split label
audit_observations.py     submission checks (split, lags, transforms, targets)
a_baseline.py             original baseline comparison
run_b.py                  horizon-aware training and forecast export
b_handoff*.zip            predictions, feature manifest and attribution inputs, h = 1/3/7
evaluate_b.py             alignment, proper scores, calibration, cost and uncertainty
evaluation_utils.py       shared metrics and bootstrap helpers
figures.py                paper figures
b_evaluation/season_value.py    season-split decision value (Table IV, Fig. 4)
alert_streak.py           104-day run and the always-carry comparison
d_forecast.py, d_viz.py, app_d.py, run_all.py   multi-day outlook, charts, Streamlit demo
b_evaluation/, d_assets/, d_figures/            shipped reference outputs
```

## Data

Retrieved from the [Open-Meteo Historical Weather API](https://open-meteo.com), which serves a blend of reanalysis and numerical model output rather than station gauge records. The extract spans 13 November 2021 to 13 November 2026 (1,826 daily records). Three opening days are consumed by the two-day lags and the three-day mean and the final day serves only as a target, leaving 1,823 issue days from 16 November 2021 to 12 November 2026. A day counts as wet at 1 mm of daily rainfall.

Because the inputs are analyses rather than gauge observations, day-to-day persistence is smoother than it would be in the field, and every model here — including the baselines — is flattered by that smoothing.

The raw API response and the collection script were not retained; the cleaned table is the reproducible starting point, and `audit_observations.py` verifies its internal consistency before any model is fitted.
