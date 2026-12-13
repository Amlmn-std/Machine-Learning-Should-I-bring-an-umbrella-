from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABEL = dict(temp_max="Maximum temperature", temp_min="Minimum temperature",
             temp_avg="Mean temperature", humidity="Mean humidity", pressure="Pressure",
             wind_speed="Wind speed", rainfall="Rainfall", temp_avg_lag1="Mean temp. (1 day ago)",
             temp_avg_lag2="Mean temp. (2 days ago)", humidity_lag1="Humidity (1 day ago)",
             pressure_lag1="Pressure (1 day ago)", rainfall_lag1="Rainfall (1 day ago)",
             temp_avg_roll3="3-day mean temperature", rain_lag1="Rain status (1 day ago)",
             month="Month", wind_dir_sin="Wind direction (sine)", wind_dir_cos="Wind direction (cosine)")
INK, TEAL, BRICK, GRAY = "#19394C", "#007E78", "#B25538", "#657B87"


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BDCED2", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": GRAY, "ytick.color": INK, "font.size": 11,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)


def make_figures(out, common, rain_name, temp_name, importance, shap, weather, cases, slices):
    setup()
    folder = Path(out) / "figures"
    folder.mkdir(exist_ok=True)
    make_horizon_figure(folder, common, rain_name, temp_name)
    make_next_day_figures(folder, importance, shap, weather, cases, slices)


def make_horizon_figure(folder, common, rain_name, temp_name):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
    for ax, name, metric, unit in zip(axes, [rain_name, temp_name], ["auc", "rmse"],
                                      ["Rain AUC (higher is better)", "Mean temperature RMSE (\N{DEGREE SIGN}C)"]):
        for model, label, color, style in [(name, name, TEAL, "-"), ("Persistence", "Persistence", GRAY, "--")]:
            g = common[(common.model == model) & common[metric].notna()].sort_values("h")
            ax.plot(g.h, g[metric], marker="o", color=color, ls=style, lw=2.4, label=label)
        ax.set(xticks=[1, 3, 7], xlabel="Forecast horizon (days)", ylabel=unit)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
    save(fig, folder/"horizons.png")


def make_next_day_figures(folder, importance, shap, weather, cases, slices):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, key, caption in zip(axes, ["xgb_rain_mean_abs_shap", "rf_temp_impurity_importance"],
                                ["Next-day rain (XGBoost)", "Next-day mean temperature (RF)"]):
        top = importance.nlargest(6, key).sort_values(key)
        ax.barh([LABEL[f] for f in top.feature], top[key], color=TEAL if ax == axes[0] else INK)
        ax.set_title(caption, loc="left", fontsize=13)
        ax.set_xlabel("Mean absolute SHAP value (log odds)" if ax == axes[0] else "Share of impurity decrease")
        ax.grid(axis="x", alpha=.2)
    save(fig, folder/"importance.png")

    groups = ["Dry to dry", "Dry to wet", "Wet to dry", "Wet to wet"]
    policies = ["Persistence", "Default 0.50", "Single threshold", "State-specific thresholds"]
    fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
    matrix = slices.pivot(index="policy", columns="transition", values="rate").loc[policies, groups]
    counts = slices.pivot(index="policy", columns="transition", values="correct").loc[policies, groups]
    n = slices.groupby("transition").n.first()
    ax.imshow(matrix, vmin=0, vmax=1, cmap="GnBu", aspect="auto")
    for i, name in enumerate(policies):
        for j, g in enumerate(groups):
            r = matrix.loc[name, g]
            ax.text(j, i, f"{counts.loc[name,g]}/{n[g]}  ({r:.0%})", ha="center", va="center",
                    color="white" if r > .68 else INK, fontsize=11)
    ax.set(xticks=range(4), xticklabels=groups, yticks=range(4), yticklabels=policies)
    ax.tick_params(length=0)
    save(fig, folder/"transitions.png")

    # Select the first observed dry-to-wet transition, regardless of the prediction.
    day = cases.index[cases.transition.eq("Dry to wet")][0]
    row = shap.loc[day]
    values = row[list(LABEL)].astype(float)
    order = values.abs().nlargest(6).index.tolist()
    labels = [LABEL[k] + f"  ({weather.at[day,k]:g})" for k in order]
    effects = [values[k] for k in order]
    labels.append(f"Other {len(values) - len(order)} features combined")
    effects.append(values.drop(order).sum())
    fig, ax = plt.subplots(figsize=(8.9, 3.6), layout="constrained")
    ys = np.arange(len(labels))
    ax.barh(ys, effects, color=[TEAL if v >= 0 else BRICK for v in effects])
    ax.set(yticks=ys, yticklabels=labels, xlabel="Contribution to next-day rain prediction (log odds)")
    ax.invert_yaxis()
    ax.axvline(0, lw=.8, color=GRAY)
    ax.set_title(f"Issued {day:%Y-%m-%d}   |   Base log odds {row.base_log_odds:.2f}   |   Rain probability {row.p_XGBoost:.1%}",
                 loc="left", fontsize=12)
    for i, v in enumerate(effects):
        ax.annotate(f"{v:+.2f}", (v, i), xytext=(4 if v >= 0 else -4,0),
                    textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=9)
    ax.margins(x=.22)
    save(fig, folder/"shap_case.png")
