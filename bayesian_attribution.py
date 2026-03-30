"""
Bayesian Attribution Model — GA4 / BigQuery
============================================
Reads the journey table produced by ga4_bayesian_attribution.sql
and computes per-channel Bayesian credit, compares against
traditional models, and outputs a budget reallocation report.

Requirements:
    pip install pandas numpy matplotlib seaborn google-cloud-bigquery

Usage:
    # Option A — run against real BigQuery data
    python bayesian_attribution.py --bq --project your-project --dataset your_dataset

    # Option B — use the bundled synthetic data (no GCP needed)
    python bayesian_attribution.py --synthetic

    # Option C — load a local GA4 CSV export (e.g. Kaggle ga4-obfuscated-sample-ecommerce)
    python bayesian_attribution.py --csv path/to/ga4_events.csv

    Expected CSV columns (GA4 BigQuery export format):
        user_pseudo_id, event_timestamp (microseconds), event_name,
        traffic_source.medium  (or traffic_source_medium),
        traffic_source.source  (or traffic_source_source),
        traffic_source.name    (or traffic_source_name),
        event_params           (JSON string, or ga_session_id as separate column),
        event_value_in_usd     (optional; used for purchase revenue)
"""

import argparse
import math
import warnings
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────

# Base conversion rate for the site (prior probability of conversion).
# Set this from your GA4 overall conversion rate.
PRIOR_CONVERSION_RATE = 0.032          # 3.2%

# Posterior threshold above which we flag a session as "high intent"
HIGH_INTENT_THRESHOLD = 0.15

# Attribution models to compare
ATTRIBUTION_MODELS = ["last_click", "first_click", "linear", "time_decay", "bayesian"]

# Monthly budget per channel (used for ROI simulation)
DEFAULT_BUDGET = {
    "Paid Search":    8_000,
    "Display":        5_000,
    "Email":          3_000,
    "Retargeting":    6_000,
    "Paid Social":    4_000,
    "Organic Search": 0,
    "Direct":         0,
    "Other":          1_000,
}


# ─────────────────────────────────────────────────────────────
#  SYNTHETIC DATA GENERATOR
#  Mirrors the schema of the BigQuery SQL output
# ─────────────────────────────────────────────────────────────

def generate_synthetic_data(n_users: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic GA4 journey dataset.
    Each row = one touchpoint for one user session.
    """
    rng = np.random.default_rng(seed)

    # Channel definitions: (p_given_convert, p_given_no_convert, avg_cpm)
    channels = {
        "Display":        (0.38, 0.14),
        "Paid Search":    (0.55, 0.20),
        "Paid Social":    (0.42, 0.19),
        "Email":          (0.60, 0.17),
        "Retargeting":    (0.68, 0.22),
        "Organic Search": (0.45, 0.25),
        "Direct":         (0.30, 0.28),
    }
    channel_names = list(channels.keys())

    # Conversion probability per channel sequence (simplified)
    # Real model uses the Bayesian chain; here we use channel mix to set outcome
    rows = []
    for uid in range(n_users):
        n_touches = rng.integers(1, 6)
        touch_channels = rng.choice(channel_names, size=n_touches, replace=True,
                                    p=[0.15, 0.20, 0.15, 0.15, 0.18, 0.10, 0.07])

        # Compute Bayesian posterior along journey to set conversion probability
        p = PRIOR_CONVERSION_RATE
        for ch in touch_channels:
            pc, pnc = channels[ch]
            num = pc * p
            den = pc * p + pnc * (1 - p)
            p = num / den if den > 0 else p

        converted = int(rng.random() < p)
        revenue = float(rng.lognormal(mean=4.5, sigma=0.8)) if converted else 0.0

        for pos, ch in enumerate(touch_channels):
            pc, pnc = channels[ch]
            lr = pc / pnc if pnc > 0 else 1.0
            rows.append({
                "user_pseudo_id":          f"user_{uid:06d}",
                "touch_position":          pos + 1,
                "total_touches":           n_touches,
                "channel":                 ch,
                "days_since_first_touch":  float(pos * rng.integers(0, 4)),
                "session_converted":       int(pos == n_touches - 1 and converted),
                "user_converted":          converted,
                "total_revenue":           revenue,
                "likelihood_ratio":        round(lr, 4),
                "p_channel_given_convert": pc,
                "p_channel_given_no_convert": pnc,
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
#  BQ LOADER
# ─────────────────────────────────────────────────────────────

def load_from_bigquery(project: str, dataset: str) -> pd.DataFrame:
    """
    Pulls the journey table from BigQuery.
    Requires google-cloud-bigquery and application default credentials.
        gcloud auth application-default login
    """
    from google.cloud import bigquery  # lazy import

    client = bigquery.Client(project=project)
    query = f"""
        SELECT *
        FROM `{project}.{dataset}.bayesian_attribution_journeys`
        ORDER BY user_pseudo_id, touch_position
    """
    print(f"Loading journey data from BigQuery ({project}.{dataset})...")
    df = client.query(query).to_dataframe()
    print(f"  Loaded {len(df):,} rows for {df['user_pseudo_id'].nunique():,} users.")
    return df


# ─────────────────────────────────────────────────────────────
#  CSV LOADER (Kaggle / local GA4 BigQuery export)
#  Replicates the SQL ETL logic in pandas so no BQ needed.
# ─────────────────────────────────────────────────────────────

def _map_channel(medium: str, source: str, name: str) -> str:
    """Channel grouping — mirrors the CASE statement in GA4_SQL.sql."""
    medium = str(medium).lower().strip() if pd.notna(medium) else ""
    source = str(source).lower().strip() if pd.notna(source) else ""
    name   = str(name).lower().strip()   if pd.notna(name)   else ""

    if medium == "cpc" and source in ("google", "bing", "yahoo"):
        return "Paid Search"
    if medium == "cpc":
        return "Paid Social"
    if medium == "organic":
        return "Organic Search"
    if medium == "email":
        return "Email"
    if medium == "referral":
        return "Referral"
    if medium in ("display", "banner", "cpm"):
        return "Display"
    if medium == "social":
        return "Organic Social"
    if "retarget" in name:
        return "Retargeting"
    if medium in ("(none)", "") and source in ("(direct)", ""):
        return "Direct"
    return "Other"


def _extract_param(params_json: str, key: str, value_type: str = "string_value"):
    """
    Extracts a single value from a JSON-encoded event_params array.
    GA4 BigQuery exports event_params as:
      [{"key":"ga_session_id","value":{"int_value":123,...}}, ...]
    """
    import json
    try:
        params = json.loads(params_json)
        for p in params:
            if p.get("key") == key:
                return p.get("value", {}).get(value_type)
    except Exception:
        pass
    return None


def load_from_csv(filepath: str) -> pd.DataFrame:
    """
    Loads a GA4 event-level CSV (e.g. Kaggle ga4-obfuscated-sample-ecommerce)
    and transforms it into the journey-level DataFrame expected by the model.

    The function auto-detects common column name variants produced by
    BigQuery CSV exports (dot notation vs underscore notation, JSON
    event_params vs pre-expanded session_id column).
    """
    print(f"[INFO] Loading CSV: {filepath}")
    df = pd.read_csv(filepath, low_memory=False)
    print(f"  Loaded {len(df):,} rows, {df['event_name'].nunique() if 'event_name' in df.columns else '?'} distinct event types.")

    # ── Normalise column names: dots → underscores ──────────
    df.columns = [c.replace(".", "_") for c in df.columns]

    # ── traffic_source fields ────────────────────────────────
    def _col(candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    med_col  = _col(["traffic_source_medium", "medium"])
    src_col  = _col(["traffic_source_source", "source"])
    name_col = _col(["traffic_source_name",   "campaign"])

    df["_medium"] = df[med_col].fillna("(none)") if med_col else "(none)"
    df["_source"] = df[src_col].fillna("(direct)") if src_col else "(direct)"
    df["_name"]   = df[name_col].fillna("") if name_col else ""

    # ── session_id ───────────────────────────────────────────
    sid_col = _col(["ga_session_id", "session_id"])
    if sid_col:
        df["_session_id"] = df[sid_col].astype(str)
    elif "event_params" in df.columns:
        # Extract from JSON event_params (int_value key = ga_session_id)
        print("  Extracting ga_session_id from event_params JSON (this may take a moment)...")
        df["_session_id"] = df["event_params"].apply(
            lambda x: str(_extract_param(x, "ga_session_id", "int_value") or "")
        )
    else:
        # Fallback: bucket by user + 30-min windows
        print("  [WARN] No session_id column found — approximating sessions by 30-min windows.")
        df["_session_id"] = (
            df["user_pseudo_id"].astype(str) + "_" +
            (pd.to_numeric(df["event_timestamp"], errors="coerce") // 1_800_000_000).astype(str)
        )

    # ── revenue ──────────────────────────────────────────────
    rev_col = _col(["event_value_in_usd", "purchase_revenue", "revenue"])
    if rev_col:
        df["_revenue"] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0.0)
    else:
        df["_revenue"] = 0.0

    # ── filter to relevant events ────────────────────────────
    relevant = {"session_start", "page_view", "purchase", "add_to_cart", "begin_checkout"}
    if "event_name" in df.columns:
        df = df[df["event_name"].isin(relevant)].copy()

    # ── channel per row ──────────────────────────────────────
    df["channel"] = [
        _map_channel(m, s, n)
        for m, s, n in zip(df["_medium"], df["_source"], df["_name"])
    ]

    # ── session-level aggregation ────────────────────────────
    session_df = (
        df.groupby(["user_pseudo_id", "_session_id", "channel"])
        .agg(
            session_start_ts=("event_timestamp", "min"),
            converted       =("event_name",      lambda x: int("purchase" in x.values)),
            revenue         =("_revenue",         "sum"),
        )
        .reset_index()
        .rename(columns={"_session_id": "session_id"})
    )
    # microseconds → seconds
    session_df["session_start_ts"] = session_df["session_start_ts"] / 1_000_000

    # ── user-level conversion ────────────────────────────────
    user_conv = (
        session_df.groupby("user_pseudo_id")
        .agg(user_converted=("converted", "max"),
             total_revenue  =("revenue",   "sum"))
        .reset_index()
    )
    session_df = session_df.merge(user_conv, on="user_pseudo_id")

    # ── ordered journey ──────────────────────────────────────
    session_df = session_df.sort_values(["user_pseudo_id", "session_start_ts"]).reset_index(drop=True)
    session_df["touch_position"] = (
        session_df.groupby("user_pseudo_id").cumcount() + 1
    )
    session_df["total_touches"] = (
        session_df.groupby("user_pseudo_id")["touch_position"].transform("max")
    )
    first_ts = session_df.groupby("user_pseudo_id")["session_start_ts"].transform("min")
    session_df["days_since_first_touch"] = (
        (session_df["session_start_ts"] - first_ts) / 86400.0
    )

    # ── filter: ≥ 2 touches (mirrors SQL WHERE clause) ───────
    session_df = session_df[session_df["total_touches"] >= 2].reset_index(drop=True)

    # ── likelihood ratios ────────────────────────────────────
    total_conv    = session_df[session_df["user_converted"] == 1]["user_pseudo_id"].nunique()
    total_nonconv = session_df[session_df["user_converted"] == 0]["user_pseudo_id"].nunique()

    ch_conv    = (session_df[session_df["user_converted"] == 1]
                  .groupby("channel")["user_pseudo_id"].nunique()
                  .rename("converters_touched"))
    ch_nonconv = (session_df[session_df["user_converted"] == 0]
                  .groupby("channel")["user_pseudo_id"].nunique()
                  .rename("non_converters_touched"))

    lr_df = pd.concat([ch_conv, ch_nonconv], axis=1).fillna(0).reset_index()
    lr_df["p_channel_given_convert"]    = lr_df["converters_touched"]    / max(total_conv, 1)
    lr_df["p_channel_given_no_convert"] = lr_df["non_converters_touched"] / max(total_nonconv, 1)
    lr_df["likelihood_ratio"] = (
        lr_df["p_channel_given_convert"] /
        lr_df["p_channel_given_no_convert"].replace(0, np.nan)
    ).fillna(0).round(4)

    # ── merge likelihood ratios into journey ─────────────────
    session_df = session_df.merge(
        lr_df[["channel", "likelihood_ratio",
               "p_channel_given_convert", "p_channel_given_no_convert"]],
        on="channel", how="left"
    )
    # Default for channels with no non-converter exposure
    session_df["likelihood_ratio"]          = session_df["likelihood_ratio"].fillna(1.0)
    session_df["p_channel_given_convert"]   = session_df["p_channel_given_convert"].fillna(0.0)
    session_df["p_channel_given_no_convert"]= session_df["p_channel_given_no_convert"].fillna(0.0)

    n_users = session_df["user_pseudo_id"].nunique()
    n_conv  = session_df[session_df["user_converted"] == 1]["user_pseudo_id"].nunique()
    print(f"  Journey table: {len(session_df):,} touchpoints, "
          f"{n_users:,} users, {n_conv:,} converters ({n_conv/max(n_users,1)*100:.1f}%).")
    return session_df


# ─────────────────────────────────────────────────────────────
#  CORE: BAYESIAN UPDATER
# ─────────────────────────────────────────────────────────────

def bayesian_update(prior: float, p_given_convert: float,
                    p_given_no_convert: float) -> float:
    """
    Single Bayesian update step.

    P(convert | channel) = P(channel | convert) * P(convert)
                           ─────────────────────────────────
                                    P(channel)

    Where P(channel) = P(channel|convert)*P(convert)
                     + P(channel|no_convert)*(1 - P(convert))
    """
    numerator   = p_given_convert * prior
    denominator = (p_given_convert * prior +
                   p_given_no_convert * (1.0 - prior))
    if denominator == 0:
        return prior
    return numerator / denominator


def compute_bayesian_credits(journey_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each user journey, run the Bayesian update chain and
    assign credit to each touchpoint proportional to the
    probability lift it created.

    Returns a DataFrame with one row per touchpoint + credit columns.
    """
    records = []

    for _, group in journey_df.groupby("user_pseudo_id"):
        group = group.sort_values("touch_position").reset_index(drop=True)

        p = PRIOR_CONVERSION_RATE
        touches = []

        for _, row in group.iterrows():
            prev_p = p
            p_new  = bayesian_update(p,
                                     row["p_channel_given_convert"],
                                     row["p_channel_given_no_convert"])
            delta  = max(0.0, p_new - prev_p)   # credit = positive lift only
            touches.append({
                **row.to_dict(),
                "prior_at_touch":    prev_p,
                "posterior_at_touch": p_new,
                "probability_lift":  delta,
            })
            p = p_new

        # Normalise credits within the journey so they sum to 1
        total_lift = sum(t["probability_lift"] for t in touches) or 1.0
        for t in touches:
            t["bayesian_credit"] = t["probability_lift"] / total_lift

        records.extend(touches)

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
#  TRADITIONAL ATTRIBUTION MODELS
# ─────────────────────────────────────────────────────────────

def last_click_credits(group: pd.DataFrame) -> pd.Series:
    credit = pd.Series(0.0, index=group.index)
    credit.iloc[-1] = 1.0
    return credit


def first_click_credits(group: pd.DataFrame) -> pd.Series:
    credit = pd.Series(0.0, index=group.index)
    credit.iloc[0] = 1.0
    return credit


def linear_credits(group: pd.DataFrame) -> pd.Series:
    n = len(group)
    return pd.Series(1.0 / n, index=group.index)


def time_decay_credits(group: pd.DataFrame) -> pd.Series:
    """Exponential decay — most recent touch gets highest weight."""
    positions = group["touch_position"].values
    max_pos   = positions.max()
    weights   = np.power(2.0, (positions - max_pos) / 7.0)   # 7-day half-life
    weights   = weights / weights.sum()
    return pd.Series(weights, index=group.index)


def add_traditional_credits(df: pd.DataFrame) -> pd.DataFrame:
    """Adds last_click, first_click, linear, time_decay credit columns."""
    result = df.copy()
    for col in ["last_click_credit", "first_click_credit",
                "linear_credit", "time_decay_credit"]:
        result[col] = 0.0

    for _, group in result.groupby("user_pseudo_id"):
        idx = group.index
        result.loc[idx, "last_click_credit"]  = last_click_credits(group).values
        result.loc[idx, "first_click_credit"] = first_click_credits(group).values
        result.loc[idx, "linear_credit"]      = linear_credits(group).values
        result.loc[idx, "time_decay_credit"]  = time_decay_credits(group).values

    return result


# ─────────────────────────────────────────────────────────────
#  AGGREGATION: CHANNEL-LEVEL REPORT
# ─────────────────────────────────────────────────────────────

def channel_attribution_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates per-touchpoint credits to channel level.
    Only converting journeys contribute attribution credit.
    """
    converting = df[df["user_converted"] == 1].copy()

    agg = converting.groupby("channel").agg(
        converting_touches   = ("bayesian_credit",      "count"),
        bayesian_credit      = ("bayesian_credit",      "sum"),
        last_click_credit    = ("last_click_credit",    "sum"),
        first_click_credit   = ("first_click_credit",   "sum"),
        linear_credit        = ("linear_credit",        "sum"),
        time_decay_credit    = ("time_decay_credit",    "sum"),
        total_revenue        = ("total_revenue",        "mean"),   # per user
        avg_lift             = ("probability_lift",     "mean"),
        avg_lr               = ("likelihood_ratio",     "mean"),
    ).reset_index()

    # Normalise each model's credits to sum to 100%
    for col in ["bayesian_credit", "last_click_credit",
                "first_click_credit", "linear_credit", "time_decay_credit"]:
        total = agg[col].sum()
        if total > 0:
            agg[col + "_pct"] = (agg[col] / total * 100).round(2)

    return agg.sort_values("bayesian_credit_pct", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
#  LIKELIHOOD RATIO SUMMARY
# ─────────────────────────────────────────────────────────────

def likelihood_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Channel-level likelihood ratios and information values."""
    summary = (df.drop_duplicates(subset=["channel"])
               [["channel", "likelihood_ratio",
                 "p_channel_given_convert", "p_channel_given_no_convert"]]
               .copy())

    summary["woe"] = summary["likelihood_ratio"].apply(
        lambda lr: math.log(lr) if lr > 0 else 0.0)

    summary["iv"] = (
        (summary["p_channel_given_convert"] - summary["p_channel_given_no_convert"])
        * summary["woe"]
    )

    summary["iv_band"] = summary["iv"].apply(lambda iv: (
        "Strong"  if abs(iv) >= 0.30 else
        "Medium"  if abs(iv) >= 0.10 else
        "Weak"    if abs(iv) >= 0.02 else
        "Useless"
    ))

    return summary.sort_values("likelihood_ratio", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
#  ROI SIMULATION
# ─────────────────────────────────────────────────────────────

def roi_simulation(report: pd.DataFrame,
                   budget: Optional[dict] = None) -> pd.DataFrame:
    """
    Simulates projected conversions under Bayesian vs last-click
    budget allocation assumptions.

    Bayesian model: allocate budget proportional to bayesian_credit_pct.
    Last-click model: allocate budget proportional to last_click_credit_pct.
    """
    if budget is None:
        budget = DEFAULT_BUDGET

    total_budget = sum(budget.values())

    rows = []
    for _, row in report.iterrows():
        ch = row["channel"]
        spend = budget.get(ch, 0)
        b_share = row.get("bayesian_credit_pct", 0) / 100
        lc_share = row.get("last_click_credit_pct", 0) / 100

        # Projected conversions: simplified linear model
        # In production, use channel-specific CPA estimates
        base_cpa = 45.0   # average cost per acquisition
        b_conv   = (spend * b_share * total_budget / total_budget) / base_cpa if spend > 0 else 0
        lc_conv  = (spend * lc_share * total_budget / total_budget) / base_cpa if spend > 0 else 0

        rows.append({
            "channel":              ch,
            "monthly_spend":        spend,
            "bayesian_credit_pct":  row.get("bayesian_credit_pct", 0),
            "lastclick_credit_pct": row.get("last_click_credit_pct", 0),
            "bayesian_conv":        round(b_conv, 1),
            "lastclick_conv":       round(lc_conv, 1),
            "conv_delta":           round(b_conv - lc_conv, 1),
        })

    return pd.DataFrame(rows).sort_values("bayesian_conv", ascending=False)


# ─────────────────────────────────────────────────────────────
#  REPORT PRINTER
# ─────────────────────────────────────────────────────────────

def print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_report(df: pd.DataFrame, lr: pd.DataFrame,
                 roi: pd.DataFrame, journey_df: pd.DataFrame) -> None:

    print_section("DATASET OVERVIEW")
    n_users    = journey_df["user_pseudo_id"].nunique()
    n_conv     = journey_df[journey_df["user_converted"]==1]["user_pseudo_id"].nunique()
    conv_rate  = n_conv / n_users * 100
    print(f"  Total users:        {n_users:>8,}")
    print(f"  Converted users:    {n_conv:>8,}  ({conv_rate:.2f}%)")
    print(f"  Total touchpoints:  {len(journey_df):>8,}")
    print(f"  Prior used:         {PRIOR_CONVERSION_RATE*100:.1f}%")

    print_section("LIKELIHOOD RATIOS BY CHANNEL")
    print(f"  {'Channel':<18} {'LR':>6}  {'P(ch|D)':>8}  {'P(ch|ND)':>9}  {'WoE':>6}  {'IV':>6}  {'Strength'}")
    print(f"  {'-'*75}")
    for _, r in lr.iterrows():
        print(f"  {r['channel']:<18} {r['likelihood_ratio']:>6.2f}  "
              f"{r['p_channel_given_convert']:>8.3f}  "
              f"{r['p_channel_given_no_convert']:>9.3f}  "
              f"{r['woe']:>6.3f}  {r['iv']:>6.3f}  {r['iv_band']}")

    print_section("ATTRIBUTION COMPARISON  (% of total credit)")
    header = f"  {'Channel':<18} {'Bayesian':>9} {'LastClk':>9} {'FirstClk':>9} {'Linear':>9} {'TimeDecay':>10}"
    print(header)
    print(f"  {'-'*68}")
    for _, r in df.iterrows():
        print(f"  {r['channel']:<18}"
              f" {r.get('bayesian_credit_pct',0):>8.1f}%"
              f" {r.get('last_click_credit_pct',0):>8.1f}%"
              f" {r.get('first_click_credit_pct',0):>8.1f}%"
              f" {r.get('linear_credit_pct',0):>8.1f}%"
              f" {r.get('time_decay_credit_pct',0):>9.1f}%")

    print_section("KEY INSIGHT: LAST-CLICK BIAS")
    for _, r in df.iterrows():
        delta = r.get("bayesian_credit_pct", 0) - r.get("last_click_credit_pct", 0)
        direction = "OVER-credited" if delta < -3 else ("UNDER-credited" if delta > 3 else "fair")
        if abs(delta) > 3:
            print(f"  {r['channel']:<18}  {direction}  by {abs(delta):.1f}pp under last-click")

    print_section("ROI SIMULATION  (Bayesian vs Last-Click budget allocation)")
    print(f"  {'Channel':<18} {'Spend':>8}  {'Bayes Conv':>11}  {'LC Conv':>8}  {'Delta':>7}")
    print(f"  {'-'*58}")
    for _, r in roi.iterrows():
        sign = "+" if r["conv_delta"] >= 0 else ""
        print(f"  {r['channel']:<18}"
              f" ${r['monthly_spend']:>7,.0f}"
              f"  {r['bayesian_conv']:>10.1f}"
              f"  {r['lastclick_conv']:>7.1f}"
              f"  {sign}{r['conv_delta']:>6.1f}")
    total_delta = roi["conv_delta"].sum()
    sign = "+" if total_delta >= 0 else ""
    print(f"\n  Bayesian reallocation projected uplift: {sign}{total_delta:.1f} conversions/month")


# ─────────────────────────────────────────────────────────────
#  OPTIONAL: MATPLOTLIB CHARTS
# ─────────────────────────────────────────────────────────────

def plot_results(report: pd.DataFrame, roi: pd.DataFrame) -> None:
    """Generates two charts: attribution comparison + ROI delta."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[INFO] matplotlib not installed — skipping charts.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Bayesian Attribution — GA4 Analysis", fontsize=13, fontweight="bold")

    # Chart 1: Attribution model comparison
    ax = axes[0]
    models    = ["bayesian_credit_pct", "last_click_credit_pct",
                 "linear_credit_pct",   "time_decay_credit_pct"]
    labels    = ["Bayesian", "Last-click", "Linear", "Time-decay"]
    colors    = ["#534AB7", "#888780", "#0F6E56", "#BA7517"]
    channels  = report["channel"].tolist()
    x         = np.arange(len(channels))
    width     = 0.2

    for i, (model, label, color) in enumerate(zip(models, labels, colors)):
        vals = report[model].fillna(0).tolist()
        ax.bar(x + i * width, vals, width, label=label, color=color, alpha=0.85)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(channels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("% of total credit", fontsize=10)
    ax.set_title("Attribution by model", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Chart 2: Bayesian vs last-click conversion delta
    ax2 = axes[1]
    bar_colors = ["#1D9E75" if d >= 0 else "#E24B4A" for d in roi["conv_delta"]]
    ax2.barh(roi["channel"], roi["conv_delta"], color=bar_colors, alpha=0.85)
    ax2.axvline(0, color="#888780", linewidth=0.8)
    ax2.set_xlabel("Conversion delta (Bayesian − Last-click)", fontsize=10)
    ax2.set_title("Where Bayesian reallocation gains/loses", fontsize=11)
    ax2.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("bayesian_attribution_report.png", dpi=150, bbox_inches="tight")
    print("\n[INFO] Chart saved to bayesian_attribution_report.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Bayesian Attribution Model — GA4")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data (no GCP needed)")
    parser.add_argument("--bq",        action="store_true",
                        help="Load from BigQuery")
    parser.add_argument("--csv",       type=str, default="",
                        help="Path to local GA4 event-level CSV (e.g. Kaggle export)")
    parser.add_argument("--project",   type=str, default="",
                        help="GCP project ID (--bq only)")
    parser.add_argument("--dataset",   type=str, default="",
                        help="BigQuery dataset name (--bq only)")
    parser.add_argument("--n-users",   type=int, default=2000,
                        help="Number of synthetic users (default 2000)")
    parser.add_argument("--plot",      action="store_true",
                        help="Generate matplotlib charts")
    args = parser.parse_args()

    # ── Load data ──────────────────────────────────────────
    if args.bq:
        if not args.project or not args.dataset:
            raise ValueError("--project and --dataset required with --bq")
        raw_df = load_from_bigquery(args.project, args.dataset)
    elif args.csv:
        raw_df = load_from_csv(args.csv)
    else:
        print(f"[INFO] Generating synthetic GA4 data ({args.n_users} users)...")
        raw_df = generate_synthetic_data(n_users=args.n_users)
        print(f"  Generated {len(raw_df):,} touchpoint rows.")

    # ── Bayesian credit chain ───────────────────────────────
    print("[INFO] Running Bayesian update chain...")
    journey_df = compute_bayesian_credits(raw_df)

    # ── Traditional models ──────────────────────────────────
    print("[INFO] Computing traditional attribution credits...")
    journey_df = add_traditional_credits(journey_df)

    # ── Aggregate ───────────────────────────────────────────
    print("[INFO] Aggregating channel-level reports...")
    report  = channel_attribution_report(journey_df)
    lr_summ = likelihood_summary(raw_df)
    roi     = roi_simulation(report)

    # ── Print ────────────────────────────────────────────────
    print_report(report, lr_summ, roi, journey_df)

    # ── Optional charts ──────────────────────────────────────
    if args.plot:
        plot_results(report, roi)

    # ── Export CSVs ──────────────────────────────────────────
    report.to_csv("channel_attribution_report.csv", index=False)
    journey_df.to_csv("journey_level_credits.csv", index=False)
    lr_summ.to_csv("likelihood_ratios.csv", index=False)
    print("\n[INFO] Exported:")
    print("       channel_attribution_report.csv")
    print("       journey_level_credits.csv")
    print("       likelihood_ratios.csv")


if __name__ == "__main__":
    main()
