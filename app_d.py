"""Person D: Streamlit demo. Reads B's forecasts and C's evaluation tables only -
no model is fitted when the app starts, so the demo can never disagree with the
report and it opens in about a second.

Run:  streamlit run app_d.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "b_evaluation"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MODELS = {"Random forest": "RF", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Logistic regression": "LR"}

st.set_page_config(page_title="Zhuhai rain outlook", page_icon="🌧", layout="wide")


@st.cache_data
def load():
    pred = pd.read_csv(EVAL / "predictions.csv", parse_dates=["date"], index_col="date")
    seven = pd.read_csv(ROOT / "d_assets" / "seven_day_forecasts.csv",
                        parse_dates=["issue_date", "target_date"])
    weather = pd.read_csv(ROOT / "data" / "zhuhai_weather.csv", parse_dates=["date"])
    return pred, seven, weather


pred, seven, weather = load()
pred_all = pred   # kept intact: the probability tab rebinds the name 'pred' to a boolean mask
test = pred.query("split == 'test'")

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def md_table(frame):
    head = "| " + " | ".join(str(c) for c in frame.columns) + " |\n|" + "---|" * len(frame.columns) + "\n"
    body = "\n".join("| " + " | ".join(f"{v}" for v in row) + " |" for row in frame.itertuples(index=False))
    return head + body


def prob_figure(frame, col, threshold, lead):
    from figures import INK, GRAY, TEAL, setup
    setup()
    fig, ax = plt.subplots(figsize=(10.4, 3.4), layout="constrained")
    ax.fill_between(frame.index, 0, 1, where=frame.rain.eq(1), color="#EAF1F2", step="mid", lw=0, label="observed rain")
    ax.step(frame.index, frame[col], where="mid", lw=1.6, color=TEAL, label="P(rain)")
    ax.axhline(threshold, color="#B25538", ls="--", lw=1.3, label=f"threshold {threshold:.2f}")
    missed = frame[(frame[col] < threshold) & frame.rain.eq(1)]
    ax.scatter(missed.index, missed[col], s=26, color="#B25538", zorder=3, label="missed rain day")
    ax.set(ylim=(0, 1.03), ylabel="P(rain)")
    ax.set_title(f"Lead time {lead} day · test period", loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=4, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.14))
    ax.grid(axis="y", alpha=.18)
    return fig


def cost_figure(frame, threshold):
    from figures import INK, TEAL, setup
    setup()
    curve = cost_curve(frame)
    fig, ax = plt.subplots(figsize=(9.4, 3.0), layout="constrained")
    for name, g in curve.groupby("model"):
        ax.plot(g.threshold, g.cost, lw=2 if name == "Random forest" else 1.4,
                color=TEAL if name == "Random forest" else None, label=name)
    ax.axvline(threshold, color="#B25538", lw=1.4, ls="--")
    ax.set(xlabel="threshold on P(rain)", ylabel="cost per 100 days", ylim=(0, None))
    ax.set_title("Cost of the operating threshold (missing rain costs 2× a false alarm)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=.2)
    return fig


def temp_figure(seven, pred, weather):
    from figures import GRAY, INK, TEAL, setup
    setup()
    mae = seven.groupby("h").apply(
        lambda g: (g.t_temp - g.temp).abs().mean(), include_groups=False)
    today = weather.set_index(weather.date.dt.normalize()).temp_avg
    repeat = seven.issue_date.dt.normalize().map(today)
    base = (repeat - seven.temp).abs().groupby(seven.h).mean()
    fig, ax = plt.subplots(figsize=(9.4, 3.2), layout="constrained")
    ax.plot(mae.index, mae.values, marker="o", ms=5, lw=2.2, color=TEAL, label="SVR · MAE")
    ax.plot(base.index, base.values, marker="o", ms=6, ls="none", color=GRAY,
            label="Today's temperature · MAE")
    ax.set(xlabel="Lead time (days)", ylabel="Mean absolute error (°C)", xticks=list(range(1, 8)))
    ax.set_title("Temperature error grows with lead time", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.18)
    return fig


def auc(frame, col):
    return roc_auc_score(frame.rain, frame[col]) if len(frame) else float("nan")


def scores(y, pred):
    tn = int((~pred & ~y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tp = int((pred & y).sum())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0))


def cost_curve(frame):
    rows = []
    for t in [round(float(x), 2) for x in np.arange(0.2, 0.81, 0.02)]:
        for name, col in [(n, "p_" + c) for n, c in MODELS.items()] + [("Persistence", "wet_today")]:
            pred = frame[col].ge(t)
            y = frame.rain
            rows.append(dict(threshold=t, model=name,
                             cost=100 * (2 * ((y == 1) & ~pred).sum() + ((y == 0) & pred).sum()) / len(frame)))
    return pd.DataFrame(rows)



st.title("Zhuhai · short-range rain outlook")
st.caption("Traditional machine learning on five years of daily observations · "
           "demo built on the forecasts of the modelling and evaluation sections")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Controls")
    threshold = st.slider("Umbrella threshold · P(rain) ≥", 0.10, 0.90, 0.35, 0.01)
    model_label = st.selectbox("Probability model", list(MODELS), index=0)
    model = MODELS[model_label]
    full_dates = seven.groupby("issue_date").h.count().loc[lambda s: s == 7].index
    issue = st.select_slider("Issue date", options=full_dates, value=full_dates.max(),
                             format_func=lambda d: d.strftime("%Y-%m-%d"))
    st.divider()
    st.caption("Threshold default 0.35 comes from the evaluation section's validation search; "
               "move it and every chart below reacts.")


def hit_color(wet):
    return "#007E78" if wet else "#7C8B93"


def card_html(frame, threshold):
    cols = []
    for _, r in frame.iterrows():
        wet = r.p_rain >= threshold
        dd = r.t_temp - r.temp
        dd = 0.0 if abs(dd) < 0.05 else dd
        day = DAYS[r.target_date.weekday()]
        bg = "#E9F4F3" if wet else "#F4F5F5"
        border = "#007E78" if wet else "#DEE4E6"
        word = "UMBRELLA" if wet else "no umbrella"
        cols.append(f"""
        <div style="flex:1;background:{bg};border:1.5px solid {border};border-radius:14px;
                    padding:14px 10px;text-align:center;margin:0 4px;">
          <div style="font-size:15px;color:#19394C;font-weight:600">{day}</div>
          <div style="font-size:12px;color:#657B87">{r.target_date:%m/%d}</div>
          <div style="font-size:30px;font-weight:700;color:{hit_color(wet)};margin:10px 0 2px">{r.p_rain:.0%}</div>
          <div style="font-size:11px;color:#657B87;letter-spacing:.06em">P(RAIN)</div>
          <div style="height:6px;background:#E2E7E8;border-radius:3px;margin:10px 6px 6px">
            <div style="height:6px;width:{min(r.p_rain, 1) * 100:.0f}%;background:{hit_color(wet)};border-radius:3px"></div>
          </div>
          <div style="font-size:12px;font-weight:700;color:{hit_color(wet)};margin:8px 0 6px">{word}</div>
          <div style="font-size:16px;color:#19394C">{r.t_temp:.0f}°C</div>
          <div style="font-size:11px;color:#657B87;margin-top:2px">obs. {r.temp:.0f}°C · Δ{dd:+.1f}</div>
          <div style="font-size:11px;color:#657B87;margin-top:4px">obs. {'rain' if r.rain == 1 else 'dry'}
            · <span style="color:{'#007E78' if r.decision == r.rain else '#B25538'}">
            {'hit' if r.hit else 'miss'}</span></div>
        </div>""")
    return f"<div style='display:flex;flex-wrap:nowrap'>{''.join(cols)}</div>"


tab_card, tab_prob, tab_conf, tab_temp, tab_why, tab_data = st.tabs(
    ["7-day card", "Probability curve", "Confusion matrix", "Temperature",
     "Why it is useful", "Data & protocol"])

# ---------------------------------------------------------------- 7-day card
with tab_card:
    st.subheader(f"Forecast issued {issue:%Y-%m-%d}")
    frame = seven.query("issue_date == @issue").sort_values("h")
    frame["decision"] = frame.p_rain.ge(threshold).astype(int)
    frame["hit"] = frame.decision.eq(frame.rain)
    st.markdown(card_html(frame, threshold), unsafe_allow_html=True)
    agree = (frame.decision == frame.rain).mean()
    st.caption(f"Umbrella advice match on this card: {agree:.0%} of {len(frame)} days "
               f"· one missed rain day costs 2× one false alarm (cost weights from the evaluation section).")
    if len(frame) < 7:
        st.info("Only the last few issue dates cannot reach lead time 7 because the observations end in "
                "November 2026; the card shows whatever horizons exist for that date.")
    with st.expander("Numbers behind the card"):
        shown = frame[["h", "target_date", "p_rain", "t_temp", "decision", "rain", "temp", "hit"]].copy()
        shown["target_date"] = shown.target_date.dt.strftime("%m/%d")
        shown["p_rain"] = shown.p_rain.map(lambda v: f"{v:.0%}")
        shown["t_temp"] = shown.t_temp.map(lambda v: f"{v:.1f}")
        st.markdown(md_table(shown.rename(columns={"h": "lead (day)", "p_rain": "P(rain)",
                                                  "t_temp": "temp forecast", "decision": "umbrella",
                                                  "rain": "rain obs.", "temp": "temp obs.", "hit": "correct"})))

# ---------------------------------------------------------------- probability curve
with tab_prob:
    st.subheader("How the probability behaves as the forecast looks further ahead")
    lead = st.radio("Lead time", [1, 3, 7], horizontal=True,
                    format_func=lambda h: f"D+{h}")
    g = test.query("h == @lead").sort_index()
    left, right = st.columns([2.4, 1])
    with left:
        st.pyplot(prob_figure(g, "p_" + model, threshold, lead))
    with right:
        pred = g["p_" + model].ge(threshold)
        row = scores(g.rain, pred)
        st.metric("AUC", f"{auc(g, 'p_' + model):.2f}")
        st.metric("Days the umbrella advice was right", f"{row['accuracy']:.0%}")
        st.metric("Missed rain days", row["fn"], help="costs 2× a false alarm in the evaluation section's cost")
        st.metric("False alarms", row["fp"])
        st.caption("Pale blue bands are observed rain days. Skill decays with lead time, which is exactly why "
                   "the card never claims a confident week-2 outlook.")

# ---------------------------------------------------------------- confusion matrix
with tab_conf:
    st.subheader(f"Day counts at the current cut-off (P ≥ {threshold:.2f})")
    one = test.query("h == 1")
    rows = []
    for label, col in MODELS.items():
        rows.append(dict(model=label, auc=auc(one, "p_" + col),
                         **scores(one.rain, one["p_" + col].ge(threshold))))
    rows.append(dict(model="Persistence (today's weather)", auc=auc(one, "wet_today"),
                     **scores(one.rain, one.wet_today.ge(threshold))))
    table = pd.DataFrame(rows)
    cols = st.columns(3)
    for i, row in table.iterrows():
        with cols[i % 3]:
            st.markdown(f"**{row.model}**")
            st.markdown(f"accuracy **{row.accuracy:.0%}** · F1 **{row.f1:.2f}** · AUC **{row.auc:.2f}**")
            grid = pd.DataFrame([["obs. no rain", row.tn, row.fp], ["obs. rain", row.fn, row.tp]],
                                columns=["", "forecast no rain", "forecast rain"])
            st.markdown(md_table(grid))
            st.caption(f"missed rain days {row.fn} · false alarms {row.fp}")
    st.divider()
    st.markdown("**Cost of the operating threshold** — missing a rain day is charged twice a false alarm")
    st.pyplot(cost_figure(one, threshold))
    st.caption("Cost falls to a minimum well below 0.50 and then climbs steeply: past roughly 0.45 the penalty "
               "for missed rain days dominates the saving on false alarms. The evaluation section picks that "
               "minimum on the validation split, not on the test "
               "split, which is why the default sits at 0.35 rather than at the test-set optimum.")

# ---------------------------------------------------------------- temperature
with tab_temp:
    st.subheader("The other half of the outlook: mean temperature, predicted by SVR")
    one = seven.query("h == 1")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("D+1 mean absolute error", f"{(one.t_temp - one.temp).abs().mean():.2f} °C")
    col_b.metric("D+1 RMSE", f"{np.sqrt(((one.t_temp - one.temp) ** 2).mean()):.2f} °C")
    col_c.metric("D+7 mean absolute error", f"{(seven.query('h == 7').t_temp - seven.query('h == 7').temp).abs().mean():.2f} °C")
    st.pyplot(temp_figure(seven, pred_all, weather))
    st.caption("Repeating today's temperature is hard to beat for the first three days: 0.74 against 0.84 "
               "one day out, 1.29 against 1.43 at day three. From day four SVR takes over (1.44 against 1.51) "
               "and the gap widens to 1.46 against 1.68 at day seven - which is the horizon the card actually needs.")
    st.markdown("""
- Only **two targets** exist in this project: next-day rain (a probability) and mean temperature (a number).
  Humidity, pressure, wind and rainfall enter as **inputs**, never as targets.
- Rain uses four classifiers (LR, random forest, XGBoost, LightGBM); temperature uses five regressors
  (the same four plus SVR). Persistence is the shared reference line for both.
""")

# ---------------------------------------------------------------- why useful
with tab_why:
    st.subheader("Why this is worth showing")
    a, b = st.columns([1.1, 1])
    with a:
        if (EVAL / "shap_case.png").exists():
            st.image(str(EVAL / "shap_case.png"), caption="One dry-to-wet transition explained feature by feature")
    with b:
        st.markdown("""
- The card turns a probability into an **action** (bring an umbrella or not), so the model's
  behaviour is visible to someone who does not read AUC tables.
- One slider exposes the **precision/recall trade-off**, which is the honest way to discuss a
  classifier whose positive rate is 70% in the test period.
- The same artefacts drive the card and the report tables, so **slide and paper cannot disagree**.
""")
    card_path = ROOT / "d_figures" / "seven_day_card.png"
    if card_path.exists():
        st.image(str(card_path), caption="Static version of the card, used as a backup if the live app fails")

# ---------------------------------------------------------------- data & protocol
with tab_data:
    st.subheader("What the demo is standing on")
    audit = pd.read_csv(EVAL / "split_audit.csv")
    for col in ["issue_start", "issue_end", "target_start", "target_end"]:
        audit[col] = audit[col].map(lambda v: str(v)[:10])
    st.markdown(md_table(audit))
    st.markdown("""
- One row per day, 2021-11-16 → 2026-11-12, no gaps; train / validation / test are **consecutive
  time blocks**, never shuffled.
- Next-day labels are A's, the multi-horizon re-pairing is B's, the threshold and the metrics are C's.
- This app only **reads** their CSV/ZIP outputs; deleting the prediction files does not change any
  model, it only breaks the demo (by design, so nothing silently refits).
""")
