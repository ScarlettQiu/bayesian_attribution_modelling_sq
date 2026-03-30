"""
Bayesian Attribution Dashboard
===============================
Streamlit + Plotly dashboard for the Bayesian attribution model.

Run:
    streamlit run dashboard.py

Install dependencies:
    pip install streamlit plotly pandas numpy
"""

import io
import math
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# Import model functions from the sibling module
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

# ─────────────────────────────────────────────────────────────
#  THEME PALETTE
# ─────────────────────────────────────────────────────────────
COLORS = {
    "bayesian":   "#534AB7",
    "last_click": "#E24B4A",
    "first_click":"#0F6E56",
    "linear":     "#BA7517",
    "time_decay": "#1E90C8",
    "positive":   "#1D9E75",
    "negative":   "#E24B4A",
    "neutral":    "#888780",
}

MODEL_COLS = [
    ("bayesian_credit_pct",    "Bayesian",    COLORS["bayesian"]),
    ("last_click_credit_pct",  "Last-Click",  COLORS["last_click"]),
    ("first_click_credit_pct", "First-Click", COLORS["first_click"]),
    ("linear_credit_pct",      "Linear",      COLORS["linear"]),
    ("time_decay_credit_pct",  "Time-Decay",  COLORS["time_decay"]),
]


# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bayesian Attribution",
    page_icon="📊",
    layout="wide",
)

st.title("Bayesian Multi-Touch Attribution")
st.caption("GA4 channel attribution · Bayesian vs traditional models · ROI simulation")


# ─────────────────────────────────────────────────────────────
#  SIDEBAR — DATA SOURCE + CONFIG
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Data source")
    source = st.radio(
        "Choose input",
        ["Synthetic data", "Upload CSV"],
        index=0,
    )

    csv_file = None
    n_users  = 2000
    if source == "Synthetic data":
        n_users = st.slider("Synthetic users", 500, 10_000, 2_000, step=500)
    else:
        csv_file = st.file_uploader(
            "GA4 event-level CSV",
            type=["csv"],
            help="BigQuery GA4 export: one row per event. "
                 "Needs user_pseudo_id, event_timestamp, event_name, "
                 "traffic_source.medium/source/name.",
        )

    st.divider()
    st.header("Model config")
    prior = st.slider(
        "Prior conversion rate (%)",
        min_value=0.1, max_value=20.0,
        value=PRIOR_CONVERSION_RATE * 100,
        step=0.1,
        format="%.1f%%",
    )

    st.divider()
    st.header("Monthly budget ($)")
    budget = {}
    for ch, default in DEFAULT_BUDGET.items():
        budget[ch] = st.number_input(ch, min_value=0, value=default, step=500)

    run = st.button("Run model", type="primary", use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  RUN MODEL  (cached by inputs)
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Running Bayesian model…")
def run_model(source_key, n_users, prior_rate, budget_frozen):
    # Patch the module-level prior used inside compute_bayesian_credits
    import bayesian_attribution as ba
    ba.PRIOR_CONVERSION_RATE = prior_rate

    if source_key == "synthetic":
        raw_df = generate_synthetic_data(n_users=n_users)
    else:
        raw_df = st.session_state["raw_df"]

    journey_df = compute_bayesian_credits(raw_df)
    journey_df = add_traditional_credits(journey_df)
    report     = channel_attribution_report(journey_df)
    lr_summ    = likelihood_summary(raw_df)
    roi        = roi_simulation(report, dict(budget_frozen))

    return raw_df, journey_df, report, lr_summ, roi


# ─────────────────────────────────────────────────────────────
#  TRIGGER
# ─────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state["results"] = None

if run or st.session_state["results"] is None:
    if source == "Upload CSV":
        if csv_file is None:
            st.warning("Please upload a CSV file first.")
            st.stop()
        # Read once, store in session so cache key stays stable
        raw_bytes = csv_file.read()
        tmp = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
        st.session_state["raw_df"] = tmp
        source_key = "csv"
    else:
        source_key = "synthetic"

    prior_rate = prior / 100.0
    results = run_model(source_key, n_users, prior_rate, tuple(sorted(budget.items())))
    st.session_state["results"] = results

raw_df, journey_df, report, lr_summ, roi = st.session_state["results"]


# ─────────────────────────────────────────────────────────────
#  HELPER
# ─────────────────────────────────────────────────────────────
def metric_card(label, value, delta=None, delta_color="normal"):
    st.metric(label, value, delta=delta, delta_color=delta_color)


# ─────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Attribution models",
    "Channel analysis",
    "ROI simulation",
])


# ══════════════════════════════════════════════════════════════
#  TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════
with tab1:
    n_users_total = journey_df["user_pseudo_id"].nunique()
    n_conv        = journey_df[journey_df["user_converted"] == 1]["user_pseudo_id"].nunique()
    conv_rate     = n_conv / max(n_users_total, 1) * 100
    n_touches     = len(journey_df)
    avg_touches   = n_touches / max(n_users_total, 1)
    total_rev     = journey_df[journey_df["user_converted"] == 1].drop_duplicates("user_pseudo_id")["total_revenue"].sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: metric_card("Users (≥2 touches)", f"{n_users_total:,}")
    with c2: metric_card("Converters", f"{n_conv:,}")
    with c3: metric_card("Conversion rate", f"{conv_rate:.2f}%")
    with c4: metric_card("Touchpoints", f"{n_touches:,}")
    with c5: metric_card("Avg touches / user", f"{avg_touches:.1f}")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Channel mix — all touchpoints")
        ch_counts = journey_df.groupby("channel").size().reset_index(name="touches")
        fig = px.pie(
            ch_counts,
            names="channel",
            values="touches",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig.update_traces(textposition="outside", textinfo="label+percent")
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Journey length distribution")
        length_counts = (
            journey_df.drop_duplicates("user_pseudo_id")["total_touches"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        length_counts.columns = ["touches", "users"]
        fig2 = px.bar(
            length_counts,
            x="touches",
            y="users",
            color_discrete_sequence=[COLORS["bayesian"]],
            labels={"touches": "Touchpoints in journey", "users": "Users"},
        )
        fig2.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Conversion rate by channel (% of users who converted)")
    conv_by_ch = (
        journey_df.drop_duplicates("user_pseudo_id")
        .groupby("channel")["user_converted"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "converters", "count": "users"})
        .reset_index()
    )
    conv_by_ch["conv_rate_pct"] = (conv_by_ch["converters"] / conv_by_ch["users"] * 100).round(2)
    conv_by_ch = conv_by_ch.sort_values("conv_rate_pct", ascending=True)
    fig3 = px.bar(
        conv_by_ch,
        x="conv_rate_pct",
        y="channel",
        orientation="h",
        text="conv_rate_pct",
        labels={"conv_rate_pct": "Conversion rate (%)", "channel": ""},
        color="conv_rate_pct",
        color_continuous_scale=[[0, "#e8e3ff"], [1, COLORS["bayesian"]]],
    )
    fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig3.update_layout(coloraxis_showscale=False, margin=dict(t=10))
    st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  TAB 2 — ATTRIBUTION MODELS
# ══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Attribution credit (%) by model and channel")

    # Grouped bar chart
    fig = go.Figure()
    for col, label, color in MODEL_COLS:
        if col in report.columns:
            fig.add_trace(go.Bar(
                name=label,
                x=report["channel"],
                y=report[col].fillna(0),
                marker_color=color,
                text=report[col].fillna(0).round(1).astype(str) + "%",
                textposition="outside",
            ))
    fig.update_layout(
        barmode="group",
        yaxis_title="% of total credit",
        xaxis_title="",
        legend=dict(orientation="h", y=1.1, x=0),
        margin=dict(t=60, b=10),
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Bayesian vs Last-Click delta (percentage points)")

    delta_df = report[["channel"]].copy()
    delta_df["delta_pp"] = (
        report["bayesian_credit_pct"].fillna(0) -
        report["last_click_credit_pct"].fillna(0)
    ).round(2)
    delta_df["label"] = delta_df["delta_pp"].apply(
        lambda d: f"+{d:.1f} pp" if d >= 0 else f"{d:.1f} pp"
    )
    delta_df["color"] = delta_df["delta_pp"].apply(
        lambda d: COLORS["positive"] if d > 3 else (COLORS["negative"] if d < -3 else COLORS["neutral"])
    )
    delta_df = delta_df.sort_values("delta_pp")

    fig2 = go.Figure(go.Bar(
        x=delta_df["delta_pp"],
        y=delta_df["channel"],
        orientation="h",
        marker_color=delta_df["color"],
        text=delta_df["label"],
        textposition="outside",
    ))
    fig2.add_vline(x=0, line_color="#888780", line_width=1)
    fig2.update_layout(
        xaxis_title="Bayesian − Last-Click (pp)",
        yaxis_title="",
        margin=dict(t=10),
        height=350,
    )
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Full attribution table"):
        display_cols = ["channel"] + [col for col, *_ in MODEL_COLS if col in report.columns]
        st.dataframe(
            report[display_cols].style.format({c: "{:.1f}%" for c, *_ in MODEL_COLS if c in report.columns}),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════
#  TAB 3 — CHANNEL ANALYSIS
# ══════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Likelihood ratios and information value")

    col1, col2 = st.columns([3, 2])

    with col1:
        # LR bar chart
        lr_plot = lr_summ.sort_values("likelihood_ratio", ascending=True)
        fig = px.bar(
            lr_plot,
            x="likelihood_ratio",
            y="channel",
            orientation="h",
            color="likelihood_ratio",
            color_continuous_scale=[[0, "#fce4e4"], [0.5, "#e8e3ff"], [1, COLORS["bayesian"]]],
            text=lr_plot["likelihood_ratio"].round(2),
            labels={"likelihood_ratio": "Likelihood ratio (LR)", "channel": ""},
        )
        fig.add_vline(x=1.0, line_dash="dash", line_color="#888780", annotation_text="LR = 1 (neutral)")
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, margin=dict(t=10), height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # P(ch|convert) vs P(ch|no-convert) scatter
        fig2 = px.scatter(
            lr_summ,
            x="p_channel_given_no_convert",
            y="p_channel_given_convert",
            text="channel",
            size=[20] * len(lr_summ),
            color="woe",
            color_continuous_scale="RdYlGn",
            labels={
                "p_channel_given_no_convert": "P(channel | non-converter)",
                "p_channel_given_convert":    "P(channel | converter)",
                "woe": "WoE",
            },
        )
        max_val = max(
            lr_summ["p_channel_given_convert"].max(),
            lr_summ["p_channel_given_no_convert"].max(),
        ) * 1.1
        fig2.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                       line=dict(dash="dot", color="#888780"))
        fig2.update_traces(textposition="top center")
        fig2.update_layout(margin=dict(t=10), height=350)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.subheader("Weight of Evidence and Information Value")

    woe_df = lr_summ.sort_values("woe", ascending=True)
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        name="WoE",
        x=woe_df["woe"].round(3),
        y=woe_df["channel"],
        orientation="h",
        marker_color=[COLORS["positive"] if w >= 0 else COLORS["negative"] for w in woe_df["woe"]],
        text=woe_df["woe"].round(3),
        textposition="outside",
    ))
    fig3.add_vline(x=0, line_color="#888780", line_width=1)
    fig3.update_layout(
        xaxis_title="Weight of Evidence (ln LR)",
        yaxis_title="",
        margin=dict(t=10),
        height=320,
        showlegend=False,
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Information Value summary")
    iv_cols = ["channel", "likelihood_ratio", "woe", "iv", "iv_band"]
    iv_display = lr_summ[iv_cols].copy()
    iv_display.columns = ["Channel", "LR", "WoE", "IV", "Strength"]

    def _iv_color(val):
        return {
            "Strong":  "background-color:#d4edda",
            "Medium":  "background-color:#fff3cd",
            "Weak":    "background-color:#fde9d9",
            "Useless": "background-color:#f8d7da",
        }.get(val, "")

    st.dataframe(
        iv_display.style
            .format({"LR": "{:.3f}", "WoE": "{:.3f}", "IV": "{:.4f}"})
            .applymap(_iv_color, subset=["Strength"]),
        use_container_width=True,
    )

    st.subheader("Posterior conversion probability — journey explorer")
    st.caption("Select a channel sequence to see how the Bayesian posterior evolves.")

    channels_available = sorted(journey_df["channel"].unique().tolist())
    seq = st.multiselect(
        "Build a journey (left to right = chronological)",
        channels_available,
        default=channels_available[:3] if len(channels_available) >= 3 else channels_available,
    )

    if seq:
        import bayesian_attribution as ba
        prior_rate = prior / 100.0
        p = prior_rate
        steps = [{"touch": 0, "channel": "Prior", "posterior": p}]
        lr_map = lr_summ.set_index("channel")[["p_channel_given_convert", "p_channel_given_no_convert"]].to_dict("index")
        for i, ch in enumerate(seq, 1):
            row = lr_map.get(ch, {"p_channel_given_convert": 0.5, "p_channel_given_no_convert": 0.5})
            p = ba.bayesian_update(p, row["p_channel_given_convert"], row["p_channel_given_no_convert"])
            steps.append({"touch": i, "channel": ch, "posterior": round(p * 100, 3)})

        steps_df = pd.DataFrame(steps)
        fig4 = px.line(
            steps_df, x="touch", y="posterior",
            markers=True,
            text="channel",
            labels={"touch": "Touchpoint", "posterior": "P(convert) %"},
        )
        fig4.add_hline(y=prior_rate * 100, line_dash="dot", line_color="#888780",
                       annotation_text=f"Prior {prior_rate*100:.1f}%")
        fig4.update_traces(textposition="top center", line_color=COLORS["bayesian"])
        fig4.update_layout(margin=dict(t=10), height=300)
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  TAB 4 — ROI SIMULATION
# ══════════════════════════════════════════════════════════════
with tab4:
    total_budget_val = sum(budget.values())
    total_b_conv  = roi["bayesian_conv"].sum()
    total_lc_conv = roi["lastclick_conv"].sum()
    total_delta   = roi["conv_delta"].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total monthly budget", f"${total_budget_val:,.0f}")
    with c2: metric_card("Bayesian conv/month", f"{total_b_conv:.1f}")
    with c3: metric_card("Last-click conv/month", f"{total_lc_conv:.1f}")
    with c4: metric_card(
        "Uplift (Bayesian vs LC)",
        f"{'+' if total_delta >= 0 else ''}{total_delta:.1f}",
        delta_color="normal" if total_delta >= 0 else "inverse",
    )

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Projected conversions by channel")
        roi_plot = roi.melt(
            id_vars="channel",
            value_vars=["bayesian_conv", "lastclick_conv"],
            var_name="model",
            value_name="conversions",
        )
        roi_plot["model"] = roi_plot["model"].map({
            "bayesian_conv": "Bayesian",
            "lastclick_conv": "Last-Click",
        })
        fig = px.bar(
            roi_plot,
            x="channel",
            y="conversions",
            color="model",
            barmode="group",
            color_discrete_map={"Bayesian": COLORS["bayesian"], "Last-Click": COLORS["last_click"]},
            labels={"conversions": "Projected conversions", "channel": ""},
        )
        fig.update_layout(legend_title="", margin=dict(t=10), height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Bayesian uplift over last-click")
        roi_sorted = roi.sort_values("conv_delta")
        bar_colors = [
            COLORS["positive"] if d >= 0 else COLORS["negative"]
            for d in roi_sorted["conv_delta"]
        ]
        fig2 = go.Figure(go.Bar(
            x=roi_sorted["conv_delta"],
            y=roi_sorted["channel"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{'+' if d >= 0 else ''}{d:.1f}" for d in roi_sorted["conv_delta"]],
            textposition="outside",
        ))
        fig2.add_vline(x=0, line_color="#888780", line_width=1)
        fig2.update_layout(
            xaxis_title="Conversion delta (Bayesian − Last-Click)",
            yaxis_title="",
            margin=dict(t=10),
            height=380,
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Budget allocation table")
    roi_table = roi[["channel", "monthly_spend", "bayesian_credit_pct",
                      "lastclick_credit_pct", "bayesian_conv", "lastclick_conv", "conv_delta"]].copy()
    roi_table.columns = ["Channel", "Spend ($)", "Bayesian %", "LastClick %",
                         "Bayes conv", "LC conv", "Delta"]
    st.dataframe(
        roi_table.style.format({
            "Spend ($)": "${:,.0f}",
            "Bayesian %": "{:.1f}%",
            "LastClick %": "{:.1f}%",
            "Bayes conv": "{:.1f}",
            "LC conv": "{:.1f}",
            "Delta": "{:+.1f}",
        }).bar(subset=["Delta"], color=[COLORS["negative"], COLORS["positive"]]),
        use_container_width=True,
    )

    st.subheader("Download results")
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        st.download_button(
            "Channel attribution report",
            data=report.to_csv(index=False),
            file_name="channel_attribution_report.csv",
            mime="text/csv",
        )
    with col_dl2:
        st.download_button(
            "Likelihood ratios",
            data=lr_summ.to_csv(index=False),
            file_name="likelihood_ratios.csv",
            mime="text/csv",
        )
    with col_dl3:
        st.download_button(
            "Journey-level credits",
            data=journey_df.to_csv(index=False),
            file_name="journey_level_credits.csv",
            mime="text/csv",
        )
