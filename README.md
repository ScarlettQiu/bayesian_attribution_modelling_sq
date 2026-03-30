# Bayesian Attribution Model — GA4 / BigQuery

A production-ready Bayesian marketing attribution pipeline that reads GA4 event data from BigQuery, computes per-channel conversion probability lifts, and compares them against traditional attribution models (last-click, first-click, linear, time-decay).

**Live dashboard →** [bayesianattributionmodelling-ltawomj5acneyx7j5qpuar.streamlit.app](https://bayesianattributionmodelling-ltawomj5acneyx7j5qpuar.streamlit.app/)

---

## Dashboard walkthrough

The interactive dashboard is built with Streamlit and Plotly. It has a **sidebar** for controls and **four tabs** for analysis.

### Sidebar — Controls

| Control | Description |
|---|---|
| **Data source** | Toggle between synthetic data (no files needed) or upload a real GA4 CSV export (e.g. Kaggle) |
| **Synthetic users** | Slider from 500–10,000 simulated users when using synthetic mode |
| **Prior conversion rate** | The baseline probability any user converts before seeing any marketing (default 3.2%). This is the starting point for every Bayesian update chain |
| **Monthly budget** | Per-channel spend inputs used exclusively in the ROI simulation tab |
| **Run model** | Triggers the full pipeline. Results are cached — re-running with the same inputs is instant |

---

### Tab 1 — Overview

A high-level snapshot of the dataset before any attribution modelling.

**KPI metrics (5 cards)**

| Metric | What it means |
|---|---|
| Users (≥2 touches) | Only users with at least 2 touchpoints are included — single-touch journeys don't benefit from multi-touch attribution |
| Converters | Users who completed at least one purchase |
| Conversion rate | Converters ÷ total users |
| Touchpoints | Total rows in the journey table |
| Avg touches / user | How complex journeys are on average |

**Channel mix donut** — share of all touchpoints by channel. A channel with a large slice here but low attribution credit in Tab 2 is an awareness channel that touches many users but rarely closes deals.

**Journey length distribution** — how many users have journeys of length 2, 3, 4, 5+. A heavily right-skewed distribution means last-click and Bayesian will agree more; a spread distribution means multi-touch models matter more.

**Conversion rate by channel** — for each channel, what % of users who touched it ultimately converted. This is raw correlation, not attribution — channels that appear late in journeys (e.g. Retargeting) will look strong here even if they didn't cause the conversion.

---

### Tab 2 — Attribution models

The core output — how much credit each model assigns to each channel.

**Grouped bar chart — all 5 models side by side**

Each group of bars is one channel; the five bars within each group are:

| Model | Colour | Logic |
|---|---|---|
| Bayesian | Purple | Credit proportional to actual probability lift at each touchpoint |
| Last-Click | Red | 100% credit to the final touchpoint |
| First-Click | Green | 100% credit to the first touchpoint |
| Linear | Amber | Equal credit split across all touchpoints |
| Time-Decay | Blue | Exponential weighting toward recent touches (7-day half-life) |

**Bayesian vs Last-Click delta chart** — isolates the most important comparison. Each bar shows the percentage-point difference (Bayesian − Last-Click):

- **Green** (delta > +3 pp) — channels Bayesian credits more. Typically upper-funnel channels like Display and Email that warm up users but rarely get the final click.
- **Red** (delta < −3 pp) — channels last-click over-credits. Typically Retargeting and brand Paid Search, which intercept users already likely to convert.
- **Grey** — within ±3 pp, considered neutral.

**Full attribution table** (expandable) — raw percentages for all 5 models, useful for precise comparison or export.

---

### Tab 3 — Channel analysis

Digs into the statistical foundations of the Bayesian model.

**Likelihood ratio bar chart**

The Likelihood Ratio (LR) = P(channel | converter) ÷ P(channel | non-converter). It answers: *"How much more likely is a converting user to have touched this channel than a non-converting user?"*

- LR > 1 → positively associated with conversion
- LR = 1 → neutral (channel appears equally in both groups)
- LR < 1 → more common among non-converters

**P(channel | converter) vs P(channel | non-converter) scatter**

Each dot is a channel. Dots above the diagonal line (LR = 1) are good channels — converting users touch them more. Dot colour represents Weight of Evidence (green = positive signal, red = negative).

**Weight of Evidence (WoE) bar chart**

WoE = ln(LR). The log-scale version of the likelihood ratio, symmetric around zero:
- Positive (green) — channel is predictive of conversion
- Negative (red) — channel is predictive of non-conversion

**Information Value (IV) summary table**

IV quantifies overall predictive power for each channel:

| IV range | Strength |
|---|---|
| ≥ 0.30 | Strong (green) |
| 0.10–0.29 | Medium (yellow) |
| 0.02–0.09 | Weak (orange) |
| < 0.02 | Useless (red) |

**Journey posterior explorer (interactive)**

Pick a sequence of channels in chronological order. The line chart shows how the conversion probability evolves step by step, starting from the prior. For example, Display → Email → Retargeting might show: 3.2% → 7% → 15% → 32%. The dotted line marks the prior. This is the most useful tool for building intuition about the model and explaining it to stakeholders.

---

### Tab 4 — ROI Simulation

Translates attribution credit into a budget decision: *"If we reallocated spend according to what Bayesian says rather than last-click, how many more conversions would we get?"*

**KPI metrics (4 cards)**
- Total monthly budget across all channels
- Projected conversions/month under Bayesian allocation
- Projected conversions/month under Last-Click allocation
- Net uplift — green if Bayesian outperforms

**Projected conversions by channel** — grouped bar comparing Bayesian vs Last-Click projected conversions per channel. Calculation: projected conversions = (spend × model credit share) ÷ average CPA ($45 default).

**Bayesian uplift waterfall** — per-channel delta (Bayesian − Last-Click). Green = under-invested under last-click; red = over-invested. This directly tells you where to reallocate budget.

**Budget allocation table** — full table with spend, credit percentages, projected conversions under both models, and delta with inline colour bars.

**Download buttons** — three CSV exports:
- `channel_attribution_report.csv` — channel-level credit comparison across all models
- `likelihood_ratios.csv` — LR, WoE, IV per channel for model validation
- `journey_level_credits.csv` — one row per touchpoint with Bayesian credit and posterior at each step

---

## Why Bayesian attribution?

Traditional models assign credit using arbitrary rules — last-click gives 100% to the final touchpoint, systematically over-crediting retargeting and brand search while starving awareness channels like Display and Email. Bayesian attribution measures the actual probability lift each channel creates at each step of the customer journey, giving credit proportional to genuine causal contribution.

```
Prior → [Display] → [Email] → [Retargeting] → Convert
 3.2%      7.1%      14.8%       31.4%          ✓

Credit:    +3.9pp    +7.7pp     +16.6pp
           (14%)     (28%)       (58%)     ← Bayesian
             0%        0%        100%      ← Last-click
```

---

## Repository structure

```
├── bayesian_attribution.py       # Main Python pipeline
├── dashboard.py                  # Streamlit interactive dashboard
├── GA4_SQL.sql                   # BigQuery SQL — journey extraction
├── requirements.txt              # Python dependencies
├── .streamlit/config.toml        # Streamlit theme config
└── README.md
```

**Output files** (generated on run):

```
├── channel_attribution_report.csv   # Channel-level credit comparison
├── journey_level_credits.csv        # Row-per-touchpoint with all model credits
├── likelihood_ratios.csv            # LR, WoE, IV per channel
└── bayesian_attribution_report.png  # Charts (requires --plot)
```

---

## Requirements

```bash
pip install pandas numpy matplotlib google-cloud-bigquery
```

Python 3.8+ required. `google-cloud-bigquery` is only needed for the `--bq` mode.

---

## Quick start

**Interactive dashboard (no install needed):**

Open the live app: [bayesianattributionmodelling-ltawomj5acneyx7j5qpuar.streamlit.app](https://bayesianattributionmodelling-ltawomj5acneyx7j5qpuar.streamlit.app/)

**Run the dashboard locally:**

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

**Command-line — no GCP account needed (synthetic data):**

```bash
python bayesian_attribution.py --synthetic
```

**Command-line — local GA4 CSV (e.g. Kaggle export):**

```bash
python bayesian_attribution.py --csv path/to/ga4_events.csv
```

**With charts:**

```bash
python bayesian_attribution.py --synthetic --plot
```

**Against real GA4 BigQuery data:**

```bash
# Authenticate first
gcloud auth application-default login

# Run pipeline
python bayesian_attribution.py \
  --bq \
  --project your-gcp-project \
  --dataset your_ga4_dataset \
  --plot
```

**Larger synthetic cohort:**

```bash
python bayesian_attribution.py --synthetic --n-users 10000 --plot
```

---

## Command-line flags

| Flag | Type | Default | Description |
|---|---|---|---|
| `--synthetic` | bool | false | Use built-in synthetic GA4 data |
| `--csv` | str | — | Path to local GA4 event-level CSV |
| `--bq` | bool | false | Load from BigQuery |
| `--project` | str | — | GCP project ID (required with `--bq`) |
| `--dataset` | str | — | BigQuery dataset name (required with `--bq`) |
| `--n-users` | int | 2000 | Synthetic user count |
| `--plot` | bool | false | Generate and save matplotlib charts |

---

## BigQuery setup

### Step 1 — Enable GA4 BigQuery export

In GA4 Admin → BigQuery Linking, enable the raw export. This populates a dataset with daily `events_YYYYMMDD` tables.

### Step 2 — Run the SQL

Open `ga4_bayesian_attribution.sql`, replace the two placeholders at the top, and run in BigQuery:

```sql
-- Replace these:
FROM `your_project.your_dataset.events_*`
```

The SQL produces two outputs:

- **Journey table** — one row per session touchpoint, ordered chronologically per user, with likelihood ratios pre-computed from your actual conversion data.
- **Likelihood ratio table** (comment out the first SELECT, uncomment the second) — channel-level LR, Weight of Evidence, and Information Value for model validation.

### Step 3 — Save the result as a table

```sql
-- In BigQuery console: Save results → BigQuery table
-- Name it: your_project.your_dataset.bayesian_attribution_journeys
```

The Python script reads this table by default when `--bq` is used.

---

## How the model works

### 1. Prior

The model starts from the site's baseline conversion rate — `PRIOR_CONVERSION_RATE` in the config (default 3.2%). Set this from GA4: Total conversions / Total sessions.

### 2. Bayesian update at each touchpoint

For each channel in a user's journey, the model applies:

```
P(convert | channel) = P(channel | convert) × P(convert)
                       ─────────────────────────────────
                                 P(channel)
```

Where `P(channel)` (the denominator) is computed via the law of total probability:

```
P(channel) = P(channel|convert) × P(convert)
           + P(channel|no-convert) × (1 − P(convert))
```

The likelihoods `P(channel|convert)` and `P(channel|no-convert)` are estimated from historical GA4 data by the SQL query.

### 3. Credit assignment

At each touchpoint, credit = the positive probability lift created:

```
credit_t = max(0, posterior_t − prior_t)
```

Credits are normalised within each journey so they sum to 1.0. Channels that push probability down get zero credit (not negative).

### 4. Aggregation

Credits are summed across all converting journeys, then normalised to percentages for comparison across models.

---

## Configuration

Edit the constants at the top of `bayesian_attribution.py`:

```python
# Your site's overall conversion rate — get from GA4
PRIOR_CONVERSION_RATE = 0.032          # 3.2%

# Posterior threshold for "high intent" flagging
HIGH_INTENT_THRESHOLD = 0.15

# Monthly budget per channel for ROI simulation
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
```

---

## Using individual functions in a notebook

Every function is importable independently:

```python
from bayesian_attribution import (
    bayesian_update,
    compute_bayesian_credits,
    channel_attribution_report,
    likelihood_summary,
)
import pandas as pd

# Load your own DataFrame
df = pd.read_csv("my_journey_data.csv")

# Run just the Bayesian chain
journey_df = compute_bayesian_credits(df)

# Single update step
prior = 0.032
posterior = bayesian_update(
    prior=prior,
    p_given_convert=0.60,     # P(email | converted)
    p_given_no_convert=0.17   # P(email | not converted)
)
print(f"Prior: {prior:.1%}  →  Posterior: {posterior:.1%}")
# Prior: 3.2%  →  Posterior: 11.1%
```

---

## Input data schema

Whether loading from BigQuery or providing your own CSV, the DataFrame must contain these columns:

| Column | Type | Description |
|---|---|---|
| `user_pseudo_id` | str | Unique user identifier |
| `touch_position` | int | Position in journey (1 = first touch) |
| `total_touches` | int | Total touchpoints for this user |
| `channel` | str | Marketing channel name |
| `days_since_first_touch` | float | Days elapsed since first touch |
| `session_converted` | int | 1 if this session was a conversion session |
| `user_converted` | int | 1 if this user ever converted |
| `total_revenue` | float | Revenue if converted, else 0.0 |
| `likelihood_ratio` | float | P(channel\|convert) / P(channel\|no-convert) |
| `p_channel_given_convert` | float | P(channel \| converted user) |
| `p_channel_given_no_convert` | float | P(channel \| non-converting user) |

---

## Output: attribution comparison

Sample console output:

```
============================================================
  ATTRIBUTION COMPARISON  (% of total credit)
============================================================
  Channel            Bayesian  LastClk  FirstClk   Linear  TimeDecay
  ────────────────────────────────────────────────────────────────────
  Email               28.4%     0.0%    12.1%      18.6%     14.3%
  Retargeting         24.1%    68.3%    11.4%      17.9%     38.2%
  Paid Search         21.8%    19.7%    33.6%      20.4%     22.1%
  Display             14.6%     0.0%    28.8%      21.5%      9.7%
  Paid Social         11.1%    12.0%    14.1%      21.6%     15.7%

============================================================
  KEY INSIGHT: LAST-CLICK BIAS
============================================================
  Email               UNDER-credited  by 28.4pp under last-click
  Display             UNDER-credited  by 14.6pp under last-click
  Retargeting         OVER-credited   by 44.2pp under last-click
```

---

## Extending the model

**Add your own channel likelihoods** — replace the hardcoded values in `channels` dict inside `generate_synthetic_data()` with values from your SQL output.

**Add negative credit** — change `delta = max(0.0, p_new - prev_p)` to `delta = p_new - prev_p` to allow channels with LR < 1 to carry negative credit.

**Integrate with a live ad platform** — pipe `channel_attribution_report.csv` into a Google Ads or Meta Ads budget optimiser using their respective APIs.

**Recalibrate periodically** — likelihood ratios estimated during one economic period may not hold in another. Re-run the SQL quarterly and update `PRIOR_CONVERSION_RATE` to match current site performance.

---

## Related concepts

- [Bayes' theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem)
- [Law of total probability](https://en.wikipedia.org/wiki/Law_of_total_probability)
- [Weight of Evidence / Information Value](https://www.listendata.com/2015/03/weight-of-evidence-woe-and-information.html)
- [Shapley value attribution](https://en.wikipedia.org/wiki/Shapley_value) — an alternative game-theoretic approach
- [GA4 BigQuery export schema](https://support.google.com/analytics/answer/7029846)

---

## License

MIT License — free to use, modify, and distribute with attribution.
