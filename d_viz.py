"""Person D: the visual set for the 'demo and practical value' section.

Inputs are other people's artefacts - C's evaluation tables (b_evaluation/) and
D's own horizon table (d_assets/). Nothing is refitted here, so the figures and
the app always quote the same numbers as C's report tables.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score

import matplotlib.dates as mdates

from figures import BRICK, GRAY, INK, TEAL, save, setup

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "b_evaluation"
ASSETS = ROOT / "d_assets"
OUT = ROOT / "d_figures"
THRESHOLD = 0.35
MODELS = ["LR", "RF", "XGBoost", "LightGBM"]


def load():
    pred = pd.read_csv(EVAL / "predictions.csv", parse_dates=["date", "target_date"], index_col="date")
    seven = pd.read_csv(ASSETS / "seven_day_forecasts.csv", parse_dates=["issue_date", "target_date"])
    choices = pd.read_csv(EVAL / "policy_choice.csv").iloc[0]
    cut = (pd.read_csv(EVAL / "threshold_comparison.csv")
           .query("policy == 'Single threshold'").set_index("model")["single"].to_dict())
    weather = pd.read_csv(ROOT / "data" / "zhuhai_weather.csv", parse_dates=["date"])
    return pred, seven, choices, cut, weather


def reliability(pred, folder):
    """Left: do the probabilities mean what they say. Right: where the model
    actually puts its probabilities, wet days versus dry days."""
    test = pred.query("split == 'test' and h == 1")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls=":", color=GRAY, lw=1.4, label="Perfect calibration")
    for name, color, marker in zip(MODELS, [GRAY, TEAL, INK, BRICK], ["o", "o", "s", "^"]):
        p, y = test["p_" + name], test.rain
        bins = pd.cut(p, [0, .2, .4, .6, .8, 1.0001], include_lowest=True)
        g = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).agg(mean_p=("p", "mean"), wet=("y", "mean"), n=("y", "size"))
        g = g[g.n >= 5]
        ax.plot(g.mean_p, g.wet, marker=marker, color=color, lw=1.8, ms=5, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Forecast rain probability", ylabel="Observed rain frequency")
    ax.set_title("Calibration, next-day rain", loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(alpha=.2)

    ax = axes[1]
    p, y = test["p_RF"], test.rain
    common = dict(bins=np.arange(0, 1.05, 0.05), alpha=.85)
    ax.hist(p[y == 0], **common, color=GRAY, label="Dry days (obs.)")
    ax.hist(p[y == 1], **common, color=TEAL, label="Wet days (obs.)")
    ax.axvline(THRESHOLD, color=BRICK, lw=2)
    ax.annotate(f"operating threshold {THRESHOLD:.2f}", (THRESHOLD, ax.get_ylim()[1] * .93),
                xytext=(6, 0), textcoords="offset points", color=BRICK, fontsize=9)
    ax.set(xlabel="Forecast rain probability (RF)", ylabel="Days")
    ax.set_title("Probability distribution, next day", loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    save(fig, folder / "probability_calibration.png")


def confusion(pred, cut, folder):
    """Same matrix as before, but each model is judged at its own cut-off, not at 0.50."""
    test = pred.query("split == 'test' and h == 1")
    frame = {"Persistence": (test.wet_today, .50)}
    frame.update({name: (test["p_" + name], cut[name]) for name in MODELS})
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 3.2), layout="constrained")
    for ax, (name, (score, thr)) in zip(axes, frame.items()):
        xn = score.ge(thr)
        yn = test.rain.astype(bool)
        counts = np.array([[int((~xn & ~yn).sum()), int((xn & ~yn).sum())],
                           [int((~xn & yn).sum()), int((xn & yn).sum())]])
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="GnBu", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{counts[a, b]}\n{share[a, b]:.0%}", ha="center", va="center", fontsize=13,
                        color="white" if share[a, b] > .6 else INK)
        ax.set(xticks=[0, 1], xticklabels=["No rain", "Rain"], yticks=[0, 1], yticklabels=["No rain", "Rain"],
               xlabel="Forecast", ylabel="Observed" if name == "Persistence" else None)
        ax.tick_params(length=0)
        acc = (counts[0, 0] + counts[1, 1]) / counts.sum()
        thr_note = "wet-today rule" if name == "Persistence" else f"thr {thr:.2f}"
        ax.set_title(f"{name} · {thr_note}\nacc {acc:.0%} · missed rain {counts[1, 0]}", fontsize=11, loc="left")
    fig.suptitle("Next-day rain, each model at the cut-off C chose for it (cells are day counts, rows 100%)",
                 x=.02, ha="left", fontsize=12.5)
    save(fig, folder / "confusion_matrices.png")


def timeline(pred, folder):
    """The 'probability curve': same day, three lead times, against what happened."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.4), layout="constrained", sharex=True)
    for ax, h in zip(axes, (1, 3, 7)):
        g = pred.query("split == 'test' and h == @h").sort_index()
        dates, p = g.index, g.p_RF
        ax.fill_between(dates, 0, 1, where=g.rain.eq(1), color="#E8EEF0", step="mid", lw=0)
        ax.plot(dates, p, color=TEAL, lw=1.5)
        ax.axhline(THRESHOLD, color=BRICK, lw=1.2, ls="--")
        missed = g[(g.p_RF < THRESHOLD) & g.rain.eq(1)]
        ax.scatter(missed.index, missed.p_RF, s=12, color=BRICK, zorder=3)
        auc = roc_auc_score(g.rain, p)
        ax.set(ylim=(0, 1.05), ylabel=f"D+{h}\nrain prob.")
        ax.set_title(f"Lead {h} day · AUC {auc:.2f}", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.18)
    axes[-1].set_xlabel("Target date (test period, shaded = observed rain, dots = missed rain days)")
    fig.suptitle("Rain probability curve at three lead times (RF)", x=.02, ha="left", fontsize=13)
    fig.autofmt_xdate()
    save(fig, folder / "probability_timeline.png")


def threshold_cost(pred, cut, folder):
    """What the cut-off costs: two missed rain days are charged as four false alarms.

    One curve per model; the dot is the cut-off C picked on validation for that model.
    """
    test = pred.query("split == 'test' and h == 1")
    grid = np.round(np.arange(.10, .901, .01), 2)
    fig, ax = plt.subplots(figsize=(9.6, 3.4), layout="constrained")
    for name, col, color, lw in [("Persistence", "wet_today", GRAY, 1.5), ("LR", "p_LR", BRICK, 1.4),
                                 ("RF", "p_RF", TEAL, 2.4), ("XGBoost", "p_XGBoost", INK, 1.4),
                                 ("LightGBM", "p_LightGBM", "#8FB0BE", 1.4)]:
        cost = [100 * (2 * ((test.rain == 1) & ~test[col].ge(t)).sum()
                       + ((test.rain == 0) & test[col].ge(t)).sum()) / len(test) for t in grid]
        ax.plot(grid, cost, color=color, lw=lw, label=name)
        if name != "Persistence":
            thr = cut[name]
            off = {"LR": (10, -26), "LightGBM": (14, 18), "XGBoost": (-46, 16), "RF": (12, -24)}[name]
            at = 100 * (2 * ((test.rain == 1) & ~test[col].ge(thr)).sum()
                        + ((test.rain == 0) & test[col].ge(thr)).sum()) / len(test)
            ax.scatter([thr], [at], s=42, color=color, zorder=3, edgecolor="white", lw=.8)
            ax.annotate(f"{name} {thr:.2f}", (thr, at), textcoords="offset points", xytext=off,
                        fontsize=9, color=color, weight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=.7, shrinkA=0, shrinkB=3))
    ax.set(xlabel="threshold on P(rain)", ylabel="decision cost per 100 days", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=.2)
    save(fig, folder / "threshold_cost.png")


def temperature(pred, seven, weather, folder):
    """The half of the job the task matrix left out: SVR, the temperature model C selected."""
    test = pred.query("split == 'test' and h == 1").sort_values("target_date")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.15, 1.7]})

    ax = axes[0]
    lo = min(test["temp"].min(), test["t_SVR"].min()) - 1
    hi = max(test["temp"].max(), test["t_SVR"].max()) + 1
    ax.plot([lo, hi], [lo, hi], ls=":", color=GRAY, lw=1.2, label="Perfect forecast")
    ax.scatter(test["temp"], test["t_SVR"], s=13, color=TEAL, alpha=.75, lw=0)
    err = test["t_SVR"] - test["temp"]
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Observed temperature (°C, next day)",
           ylabel="SVR forecast (°C)", title="Temperature, lead 1 day")
    ax.text(.04, .93, f"MAE {err.abs().mean():.2f} °C   RMSE {np.sqrt((err ** 2).mean()):.2f} °C",
            transform=ax.transAxes, fontsize=10, color=INK, va="top")
    ax.legend(frameon=False, loc="lower right", fontsize=9)

    ax = axes[1]
    rows = []
    for h, grp in seven.groupby("h"):
        base = weather.set_index("date")["temp_avg"].reindex(grp.issue_date).to_numpy()
        rows.append((h, np.abs(grp.t_temp - grp.temp).mean(), np.sqrt(((grp.t_temp - grp.temp) ** 2).mean()),
                     np.abs(base - grp.temp).mean(), np.sqrt(((base - grp.temp) ** 2).mean())))
    tab = pd.DataFrame(rows, columns=["h", "svr_mae", "svr_rmse", "base_mae", "base_rmse"]).set_index("h")
    ax.plot(tab.index, tab.svr_mae, "-o", color=TEAL, lw=1.8, ms=4, label="SVR · MAE")
    ax.plot(tab.index, tab.base_mae, "--o", color=GRAY, lw=1.4, ms=3.5, label="Today's temp · MAE")
    ax.plot(tab.index, tab.svr_rmse, "-s", color=INK, lw=1.2, ms=3.5, alpha=.85, label="SVR · RMSE")
    ax.set(xlabel="Lead time (days)", ylabel="Error (°C)", title="Temperature error by lead time",
           xticks=range(1, 8))
    ax.legend(frameon=False, fontsize=9)

    ax = axes[2]
    ax.plot(test["target_date"], test["temp"], color=INK, lw=1.1, label="Observed")
    ax.plot(test["target_date"], test["t_SVR"], color=TEAL, lw=1.5, label="SVR forecast")
    big = err.abs() > 2
    ax.scatter(test["target_date"][big], test["t_SVR"][big], s=16, color=BRICK, zorder=3,
               label="Error > 2 °C")
    ax.set(xlabel="Target date (test period)", ylabel="Temperature (°C)",
           title="Forecast against observation")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left")

    fig.suptitle("The temperature half of the job: SVR, selected by C, and its honest error",
                 fontsize=12, color=INK, x=.02, ha="left")
    save(fig, folder / "temperature_skill.png")
    tab.round(2).to_csv(ASSETS / "temperature_by_horizon.csv")
    return tab


def policy_confusion(folder):
    """RF under the 0.50 default and under C's policies: the cut-off is the decision."""
    trans = pd.read_csv(EVAL / "transition_predictions.csv")
    pol = pd.read_csv(EVAL / "policy_cost.csv")
    keep = ["Default 0.50", "Single threshold", "State-specific thresholds"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), layout="constrained", sharey=True)
    for ax, policy in zip(axes, keep):
        hit = trans[policy].to_numpy()
        obs = trans["rain"].to_numpy()
        tn = int(((obs == 0) & (hit == 0)).sum()); fp = int(((obs == 0) & (hit == 1)).sum())
        fn = int(((obs == 1) & (hit == 0)).sum()); tp = int(((obs == 1) & (hit == 1)).sum())
        cells = np.array([[tn, fp], [fn, tp]])
        ax.imshow(cells, cmap="Blues", vmin=0)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{cells[a, b]}", ha="center", va="center", fontsize=15,
                        color="white" if cells[a, b] > cells.max() * .6 else INK)
        row = pol[(pol.model == "RF") & (pol.policy == policy)]
        cost = float(row.cost_per100.iloc[0]) if len(row) else float("nan")
        ax.set(xticks=[0, 1], xticklabels=["No rain", "Rain"], yticks=[0, 1],
               yticklabels=["No rain", "Rain"] if ax is axes[0] else ["", ""],
               xlabel="Forecast", title=f"{policy}\ncost {cost:.1f} per 100 days · missed rain {fn}")
    axes[0].set_ylabel("Observed")
    fig.suptitle("Same model, three operating policies: the cut-off is the decision",
                 fontsize=12, color=INK, x=.02, ha="left")
    save(fig, folder / "confusion_policy.png")


def card(seven, folder, issue=None):
    issue = issue or seven.groupby("issue_date").h.count().loc[lambda s: s == 7].index.max()
    g = seven[seven.issue_date.eq(issue)].sort_values("h")
    fig, ax = plt.subplots(figsize=(12.6, 4.45), layout="constrained")
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=ax.transAxes, boxstyle="round,pad=0.02,rounding_size=0.03",
                                facecolor="#FDFCF8", edgecolor="#D9E2E5", lw=1.4, zorder=0))
    ax.text(.03, .90, "ZHUHAI  ·  7-DAY RAIN OUTLOOK", fontsize=17, color=INK, weight="bold", transform=ax.transAxes)
    ax.text(.03, .825, f"Issued {issue:%Y-%m-%d}   ·   rain: random forest   ·   temperature: SVR   ·   "
                       f"umbrella when P(rain) ≥ {THRESHOLD:.2f}", fontsize=9.5, color=GRAY, transform=ax.transAxes)
    n = len(g)
    width = .92 / n
    for i, (_, r) in enumerate(g.iterrows()):
        x = .035 + i * width
        wet = r.decision == 1
        ax.add_patch(FancyBboxPatch((x + .004, .30), width - .012, .40, transform=ax.transAxes,
                                    boxstyle="round,pad=0.006,rounding_size=0.015",
                                    facecolor="#E9F4F3" if wet else "#F3F4F4",
                                    edgecolor=TEAL if wet else "#DDE3E4", lw=1.2, zorder=1))
        ax.text(x + width / 2, .655, f"{r.target_date:%a}", fontsize=11, color=INK, ha="center", transform=ax.transAxes)
        ax.text(x + width / 2, .605, f"{r.target_date:%m/%d}", fontsize=9, color=GRAY, ha="center", transform=ax.transAxes)
        ax.text(x + width / 2, .50, f"{r.p_rain:.0%}", fontsize=17, color=TEAL if wet else INK, weight="bold",
                ha="center", transform=ax.transAxes)
        ax.text(x + width / 2, .445, "P(rain)", fontsize=8, color=GRAY, ha="center", transform=ax.transAxes)
        # probability bar
        ax.add_patch(FancyBboxPatch((x + .012, .375), width - .028, .028, transform=ax.transAxes,
                                    boxstyle="round,pad=0.001,rounding_size=0.01", facecolor="#E3E8E9", lw=0, zorder=2))
        ax.add_patch(FancyBboxPatch((x + .012, .375), (width - .028) * min(r.p_rain, 1), .028, transform=ax.transAxes,
                                    boxstyle="round,pad=0.001,rounding_size=0.01",
                                    facecolor=TEAL if wet else GRAY, lw=0, zorder=3))
        ax.text(x + width / 2, .335, f"UMBRELLA" if wet else "no umbrella", fontsize=8.5,
                color=TEAL if wet else GRAY, ha="center", transform=ax.transAxes, weight="bold")
        ax.text(x + width / 2, .248, f"{r.t_temp:.0f}°C", fontsize=10.5, color=INK, ha="center", transform=ax.transAxes)
        dd = r.t_temp - r.temp
        dd = 0.0 if abs(dd) < 0.05 else dd
        ax.text(x + width / 2, .222, f"obs. {r.temp:.0f}°C · Δ{dd:+.1f}", fontsize=7.4,
                color=GRAY, ha="center", transform=ax.transAxes)
        obs = "rain" if r.rain == 1 else "dry"
        ax.text(x + width / 2, .196, f"obs. {obs} · {'hit' if r.hit else 'miss'}", fontsize=8.5,
                color=TEAL if r.hit else BRICK, ha="center", transform=ax.transAxes)
    ax.text(.03, .095, "Forecast card powered by the horizon models from B and the threshold from C; "
                      "the two bottom rows (observed temperature, observed rain) are offline verification, "
                      "not part of the live card.",
            fontsize=8.5, color=GRAY, transform=ax.transAxes)
    save(fig, folder / "seven_day_card.png")


def main():
    setup()
    OUT.mkdir(exist_ok=True)
    pred, seven, choices, cut, weather = load()
    reliability(pred, OUT)
    confusion(pred, cut, OUT)
    timeline(pred, OUT)
    threshold_cost(pred, cut, OUT)
    card(seven, OUT)
    temperature(pred, seven, weather, OUT)
    policy_confusion(OUT)
    print("Figures written to", OUT)
    print(choices.to_string())


if __name__ == "__main__":
    main()
