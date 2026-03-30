"""
Vercel serverless entry point — Flask app.
Serves the dashboard HTML and JSON API endpoints for the Bayesian model.

Routes:
    GET  /              → dashboard HTML
    POST /api/run       → run model, return all chart JSON + metrics
    POST /api/journey   → compute posterior chain for a custom channel sequence
    POST /api/upload    → run model on uploaded GA4 CSV
"""

import io
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from flask import Flask, jsonify, render_template, request

warnings.filterwarnings("ignore")

# ── resolve sibling module ────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bayesian_attribution as ba
from bayesian_attribution import (
    DEFAULT_BUDGET,
    PRIOR_CONVERSION_RATE,
    add_traditional_credits,
    channel_attribution_report,
    compute_bayesian_credits,
    generate_synthetic_data,
    likelihood_summary,
    load_from_csv,
    roi_simulation,
)

app = Flask(__name__, template_folder="templates")

# ── colour palette (mirrors dashboard.py) ────────────────────
C = {
    "bayesian":    "#534AB7",
    "last_click":  "#E24B4A",
    "first_click": "#0F6E56",
    "linear":      "#BA7517",
    "time_decay":  "#1E90C8",
    "positive":    "#1D9E75",
    "negative":    "#E24B4A",
    "neutral":     "#888780",
}

MODEL_COLS = [
    ("bayesian_credit_pct",    "Bayesian",    C["bayesian"]),
    ("last_click_credit_pct",  "Last-Click",  C["last_click"]),
    ("first_click_credit_pct", "First-Click", C["first_click"]),
    ("linear_credit_pct",      "Linear",      C["linear"]),
    ("time_decay_credit_pct",  "Time-Decay",  C["time_decay"]),
]


def _fig(fig):
    """Serialise a Plotly figure to a JSON-safe dict."""
    return json.loads(pio.to_json(fig))


def _build_payload(raw_df, journey_df, report, lr_summ, roi, prior_rate, budget):
    """Build the full API response: metrics + all chart dicts + table data."""

    # ── metrics ────────────────────────────────────────────
    n_users   = journey_df["user_pseudo_id"].nunique()
    n_conv    = journey_df[journey_df["user_converted"] == 1]["user_pseudo_id"].nunique()
    conv_rate = n_conv / max(n_users, 1) * 100
    n_touches = len(journey_df)

    # ── Tab 1 — Overview ───────────────────────────────────
    ch_counts = journey_df.groupby("channel").size().reset_index(name="touches")
    fig_donut = px.pie(ch_counts, names="channel", values="touches", hole=0.45,
                       color_discrete_sequence=px.colors.qualitative.Bold)
    fig_donut.update_traces(textposition="outside", textinfo="label+percent")
    fig_donut.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))

    lc = (journey_df.drop_duplicates("user_pseudo_id")["total_touches"]
          .value_counts().sort_index().reset_index())
    lc.columns = ["touches", "users"]
    fig_jlen = px.bar(lc, x="touches", y="users",
                      color_discrete_sequence=[C["bayesian"]],
                      labels={"touches": "Touchpoints in journey", "users": "Users"})
    fig_jlen.update_layout(margin=dict(t=10, b=10))

    cbc = (journey_df.drop_duplicates("user_pseudo_id")
           .groupby("channel")["user_converted"]
           .agg(["sum", "count"])
           .rename(columns={"sum": "converters", "count": "users"})
           .reset_index())
    cbc["conv_rate_pct"] = (cbc["converters"] / cbc["users"] * 100).round(2)
    cbc = cbc.sort_values("conv_rate_pct", ascending=True)
    fig_cvch = px.bar(cbc, x="conv_rate_pct", y="channel", orientation="h",
                      text="conv_rate_pct", color="conv_rate_pct",
                      color_continuous_scale=[[0, "#e8e3ff"], [1, C["bayesian"]]],
                      labels={"conv_rate_pct": "Conversion rate (%)", "channel": ""})
    fig_cvch.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_cvch.update_layout(coloraxis_showscale=False, margin=dict(t=10))

    # ── Tab 2 — Attribution ────────────────────────────────
    fig_attr = go.Figure()
    for col, label, color in MODEL_COLS:
        if col in report.columns:
            fig_attr.add_trace(go.Bar(
                name=label, x=report["channel"],
                y=report[col].fillna(0), marker_color=color,
                text=report[col].fillna(0).round(1).astype(str) + "%",
                textposition="outside",
            ))
    fig_attr.update_layout(
        barmode="group", yaxis_title="% of total credit",
        legend=dict(orientation="h", y=1.1, x=0),
        margin=dict(t=60, b=10), height=420,
    )

    delta_df = report[["channel"]].copy()
    delta_df["delta_pp"] = (
        report["bayesian_credit_pct"].fillna(0) -
        report["last_click_credit_pct"].fillna(0)
    ).round(2)
    delta_df["bar_color"] = delta_df["delta_pp"].apply(
        lambda d: C["positive"] if d > 3 else (C["negative"] if d < -3 else C["neutral"])
    )
    delta_df = delta_df.sort_values("delta_pp")
    fig_delta = go.Figure(go.Bar(
        x=delta_df["delta_pp"], y=delta_df["channel"], orientation="h",
        marker_color=delta_df["bar_color"].tolist(),
        text=[f"{'+' if d >= 0 else ''}{d:.1f} pp" for d in delta_df["delta_pp"]],
        textposition="outside",
    ))
    fig_delta.add_vline(x=0, line_color=C["neutral"], line_width=1)
    fig_delta.update_layout(xaxis_title="Bayesian − Last-Click (pp)",
                             margin=dict(t=10), height=350)

    # ── Tab 3 — Channel analysis ───────────────────────────
    lr_plot = lr_summ.sort_values("likelihood_ratio", ascending=True)
    fig_lr = px.bar(lr_plot, x="likelihood_ratio", y="channel", orientation="h",
                    color="likelihood_ratio",
                    color_continuous_scale=[[0, "#fce4e4"], [0.5, "#e8e3ff"], [1, C["bayesian"]]],
                    text=lr_plot["likelihood_ratio"].round(2),
                    labels={"likelihood_ratio": "Likelihood ratio (LR)", "channel": ""})
    fig_lr.add_vline(x=1.0, line_dash="dash", line_color=C["neutral"],
                     annotation_text="LR = 1 (neutral)")
    fig_lr.update_traces(textposition="outside")
    fig_lr.update_layout(coloraxis_showscale=False, margin=dict(t=10), height=350)

    max_val = max(lr_summ["p_channel_given_convert"].max(),
                  lr_summ["p_channel_given_no_convert"].max()) * 1.1
    fig_scatter = px.scatter(
        lr_summ, x="p_channel_given_no_convert", y="p_channel_given_convert",
        text="channel", size=[20] * len(lr_summ), color="woe",
        color_continuous_scale="RdYlGn",
        labels={"p_channel_given_no_convert": "P(channel | non-converter)",
                "p_channel_given_convert":    "P(channel | converter)", "woe": "WoE"},
    )
    fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                          line=dict(dash="dot", color=C["neutral"]))
    fig_scatter.update_traces(textposition="top center")
    fig_scatter.update_layout(margin=dict(t=10), height=350)

    woe_df = lr_summ.sort_values("woe", ascending=True)
    fig_woe = go.Figure(go.Bar(
        x=woe_df["woe"].round(3), y=woe_df["channel"], orientation="h",
        marker_color=[C["positive"] if w >= 0 else C["negative"] for w in woe_df["woe"]],
        text=woe_df["woe"].round(3), textposition="outside",
    ))
    fig_woe.add_vline(x=0, line_color=C["neutral"], line_width=1)
    fig_woe.update_layout(xaxis_title="Weight of Evidence (ln LR)",
                           margin=dict(t=10), height=320, showlegend=False)

    # ── Tab 4 — ROI ────────────────────────────────────────
    roi_plot = roi.melt(
        id_vars="channel",
        value_vars=["bayesian_conv", "lastclick_conv"],
        var_name="model", value_name="conversions",
    )
    roi_plot["model"] = roi_plot["model"].map(
        {"bayesian_conv": "Bayesian", "lastclick_conv": "Last-Click"})
    fig_roi = px.bar(roi_plot, x="channel", y="conversions", color="model",
                     barmode="group",
                     color_discrete_map={"Bayesian": C["bayesian"], "Last-Click": C["last_click"]},
                     labels={"conversions": "Projected conversions", "channel": ""})
    fig_roi.update_layout(legend_title="", margin=dict(t=10), height=380)

    roi_s = roi.sort_values("conv_delta")
    fig_uplift = go.Figure(go.Bar(
        x=roi_s["conv_delta"], y=roi_s["channel"], orientation="h",
        marker_color=[C["positive"] if d >= 0 else C["negative"] for d in roi_s["conv_delta"]],
        text=[f"{'+' if d >= 0 else ''}{d:.1f}" for d in roi_s["conv_delta"]],
        textposition="outside",
    ))
    fig_uplift.add_vline(x=0, line_color=C["neutral"], line_width=1)
    fig_uplift.update_layout(xaxis_title="Conversion delta (Bayesian − Last-Click)",
                              margin=dict(t=10), height=380)

    return {
        "metrics": {
            "n_users":     n_users,
            "n_conv":      n_conv,
            "conv_rate":   round(conv_rate, 2),
            "n_touches":   n_touches,
            "avg_touches": round(n_touches / max(n_users, 1), 1),
            "total_budget":   sum(budget.values()),
            "total_b_conv":   round(roi["bayesian_conv"].sum(), 1),
            "total_lc_conv":  round(roi["lastclick_conv"].sum(), 1),
            "total_delta":    round(roi["conv_delta"].sum(), 1),
        },
        "charts": {
            "donut":       _fig(fig_donut),
            "jlen":        _fig(fig_jlen),
            "cvch":        _fig(fig_cvch),
            "attr":        _fig(fig_attr),
            "delta":       _fig(fig_delta),
            "lr":          _fig(fig_lr),
            "scatter":     _fig(fig_scatter),
            "woe":         _fig(fig_woe),
            "roi":         _fig(fig_roi),
            "uplift":      _fig(fig_uplift),
        },
        "tables": {
            "attr": report[
                ["channel"] + [c for c, *_ in MODEL_COLS if c in report.columns]
            ].round(2).to_dict("records"),
            "iv": lr_summ[["channel", "likelihood_ratio", "woe", "iv", "iv_band"]]
                  .round(4).to_dict("records"),
            "roi": roi[["channel", "monthly_spend", "bayesian_credit_pct",
                         "lastclick_credit_pct", "bayesian_conv",
                         "lastclick_conv", "conv_delta"]]
                   .round(2).to_dict("records"),
        },
        "channels": sorted(journey_df["channel"].unique().tolist()),
        "lr_map":   lr_summ.set_index("channel")[
                        ["p_channel_given_convert", "p_channel_given_no_convert"]
                    ].to_dict("index"),
        "prior_rate": prior_rate,
        # CSV exports (base64 would be overkill — just send raw CSV text)
        "csv": {
            "attribution": report.to_csv(index=False),
            "lr":          lr_summ.to_csv(index=False),
            "journey":     journey_df.to_csv(index=False),
        },
    }


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        default_budget=DEFAULT_BUDGET,
        default_prior=round(PRIOR_CONVERSION_RATE * 100, 1),
    )


@app.route("/api/run", methods=["POST"])
def run():
    data       = request.json or {}
    n_users    = int(data.get("n_users", 500))
    prior_rate = float(data.get("prior", PRIOR_CONVERSION_RATE))
    budget     = data.get("budget", DEFAULT_BUDGET)

    ba.PRIOR_CONVERSION_RATE = prior_rate
    raw_df     = generate_synthetic_data(n_users=n_users)
    journey_df = compute_bayesian_credits(raw_df)
    journey_df = add_traditional_credits(journey_df)
    report     = channel_attribution_report(journey_df)
    lr_summ    = likelihood_summary(raw_df)
    roi        = roi_simulation(report, budget)

    return jsonify(_build_payload(raw_df, journey_df, report, lr_summ, roi, prior_rate, budget))


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    prior_rate = float(request.form.get("prior", PRIOR_CONVERSION_RATE))
    budget     = json.loads(request.form.get("budget", json.dumps(DEFAULT_BUDGET)))

    f       = request.files["file"]
    tmp     = f"/tmp/{f.filename}"
    f.save(tmp)

    ba.PRIOR_CONVERSION_RATE = prior_rate
    raw_df     = load_from_csv(tmp)
    journey_df = compute_bayesian_credits(raw_df)
    journey_df = add_traditional_credits(journey_df)
    report     = channel_attribution_report(journey_df)
    lr_summ    = likelihood_summary(raw_df)
    roi        = roi_simulation(report, budget)

    return jsonify(_build_payload(raw_df, journey_df, report, lr_summ, roi, prior_rate, budget))


@app.route("/api/journey", methods=["POST"])
def journey_explorer():
    data       = request.json or {}
    seq        = data.get("seq", [])
    prior_rate = float(data.get("prior", PRIOR_CONVERSION_RATE))
    lr_map     = data.get("lr_map", {})

    p     = prior_rate
    steps = [{"touch": 0, "channel": "Prior", "posterior": round(p * 100, 3)}]
    for i, ch in enumerate(seq, 1):
        row = lr_map.get(ch, {"p_channel_given_convert": 0.5,
                               "p_channel_given_no_convert": 0.5})
        p   = ba.bayesian_update(p, row["p_channel_given_convert"],
                                 row["p_channel_given_no_convert"])
        steps.append({"touch": i, "channel": ch, "posterior": round(p * 100, 3)})

    df  = pd.DataFrame(steps)
    fig = px.line(df, x="touch", y="posterior", markers=True, text="channel",
                  labels={"touch": "Touchpoint", "posterior": "P(convert) %"})
    fig.add_hline(y=prior_rate * 100, line_dash="dot", line_color=C["neutral"],
                  annotation_text=f"Prior {prior_rate*100:.1f}%")
    fig.update_traces(textposition="top center", line_color=C["bayesian"])
    fig.update_layout(margin=dict(t=10), height=300)

    return jsonify({"chart": _fig(fig)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
