"""Check the team's delivered daily data and independently reconstruct feature columns."""
from math import pi

import numpy as np

from evaluation_utils import ROOT, read_weather


def main():
    weather = read_weather(ROOT / "data" / "zhuhai_weather.csv")
    for field, lag in (("temp_avg", 1), ("temp_avg", 2), ("humidity", 1),
                       ("pressure", 1), ("rainfall", 1)):
        expected = weather[field].shift(lag)
        np.testing.assert_allclose(weather[f"{field}_lag{lag}"].iloc[lag:], expected.iloc[lag:])
    expected_roll = weather.temp_avg.rolling(3).mean()
    np.testing.assert_allclose(weather.temp_avg_roll3.iloc[2:], expected_roll.iloc[2:])
    np.testing.assert_array_equal(weather.month, weather.index.month)
    angle = weather.wind_dir * pi / 180
    np.testing.assert_allclose(weather.wind_dir_sin, np.sin(angle), atol=1e-8)
    np.testing.assert_allclose(weather.wind_dir_cos, np.cos(angle), atol=1e-8)
    np.testing.assert_array_equal(weather.target_rain_next_trace.iloc[:-1],
                                  weather.rainfall.iloc[1:].gt(0).astype(int))
    print("Daily dates, feature values and all observable next-day targets verified.")
    print(weather.groupby("split", sort=False).target_rain_next.agg(["count", "sum"]))


if __name__ == "__main__":
    main()
