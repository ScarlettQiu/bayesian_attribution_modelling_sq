-- ============================================================
--  GA4 → BigQuery: Customer Journey Extraction
--  for Bayesian Attribution Modelling
--
--  Prerequisites:
--    - GA4 BigQuery export enabled
--    - Replace `your_project.your_dataset` with your project
--    - Replace date range as needed
--
--  Output: one row per session touchpoint, ordered by
--          user × session time, ready for Python attribution
-- ============================================================


-- ─────────────────────────────────────────────────────────────
--  STEP 1 — Raw session-level channel touches
--  One row per session per user, with channel and outcome
-- ─────────────────────────────────────────────────────────────
WITH raw_sessions AS (
  SELECT
    user_pseudo_id,

    -- Session identifier (GA4 uses event_params for session_id)
    (SELECT value.int_value
     FROM UNNEST(event_params)
     WHERE key = 'ga_session_id')                          AS session_id,

    -- Session start timestamp (microseconds → seconds)
    MIN(event_timestamp) / 1000000                         AS session_start_ts,

    -- Channel grouping from traffic source
    CASE
      WHEN traffic_source.medium = 'cpc'
       AND LOWER(traffic_source.source) IN ('google','bing','yahoo')
        THEN 'Paid Search'
      WHEN traffic_source.medium = 'cpc'
        THEN 'Paid Social'
      WHEN traffic_source.medium = 'organic'
        THEN 'Organic Search'
      WHEN traffic_source.medium = 'email'
        THEN 'Email'
      WHEN traffic_source.medium = 'referral'
        THEN 'Referral'
      WHEN traffic_source.medium IN ('display','banner','cpm')
        THEN 'Display'
      WHEN traffic_source.medium = 'social'
        THEN 'Organic Social'
      WHEN LOWER(traffic_source.name) LIKE '%retarget%'
        THEN 'Retargeting'
      WHEN traffic_source.medium = '(none)'
       AND traffic_source.source = '(direct)'
        THEN 'Direct'
      ELSE 'Other'
    END                                                    AS channel,

    -- Did this session contain a purchase event?
    MAX(CASE WHEN event_name = 'purchase' THEN 1 ELSE 0 END) AS converted,

    -- Revenue if converted
    SUM(CASE
      WHEN event_name = 'purchase'
      THEN (SELECT value.double_value
            FROM UNNEST(event_params)
            WHERE key = 'value')
      ELSE 0
    END)                                                   AS revenue

  FROM `your_project.your_dataset.events_*`

  -- Date range filter — use _TABLE_SUFFIX for partition pruning
  WHERE _TABLE_SUFFIX BETWEEN '20240101' AND '20241231'
    AND event_name IN (
      'session_start',
      'page_view',
      'purchase',
      'add_to_cart',
      'begin_checkout'
    )

  GROUP BY
    user_pseudo_id,
    session_id,
    traffic_source.medium,
    traffic_source.source,
    traffic_source.name
),


-- ─────────────────────────────────────────────────────────────
--  STEP 2 — User-level conversion flag
--  Mark all sessions for a user if they ever converted
-- ─────────────────────────────────────────────────────────────
user_conversions AS (
  SELECT
    user_pseudo_id,
    MAX(converted)    AS user_converted,
    SUM(revenue)      AS total_revenue
  FROM raw_sessions
  GROUP BY user_pseudo_id
),


-- ─────────────────────────────────────────────────────────────
--  STEP 3 — Ordered journey with position index
--  Sessions ranked chronologically per user
-- ─────────────────────────────────────────────────────────────
ordered_journey AS (
  SELECT
    r.user_pseudo_id,
    r.session_id,
    r.channel,
    r.session_start_ts,
    r.converted                                            AS session_converted,
    u.user_converted,
    u.total_revenue,

    -- Position in journey (1 = first touch)
    ROW_NUMBER() OVER (
      PARTITION BY r.user_pseudo_id
      ORDER BY r.session_start_ts ASC
    )                                                      AS touch_position,

    -- Total number of touches for this user
    COUNT(*) OVER (
      PARTITION BY r.user_pseudo_id
    )                                                      AS total_touches,

    -- Days from first touch to this touch
    (r.session_start_ts - MIN(r.session_start_ts) OVER (
      PARTITION BY r.user_pseudo_id
      ORDER BY r.session_start_ts ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
    )) / 86400.0                                           AS days_since_first_touch

  FROM raw_sessions r
  JOIN user_conversions u USING (user_pseudo_id)
),


-- ─────────────────────────────────────────────────────────────
--  STEP 4 — Channel likelihood table
--  P(channel | converted) and P(channel | not converted)
--  Used directly by the Python Bayesian model
-- ─────────────────────────────────────────────────────────────
channel_likelihoods AS (
  SELECT
    channel,
    COUNT(DISTINCT user_pseudo_id)                         AS total_users,

    -- Users who converted and touched this channel
    COUNT(DISTINCT CASE
      WHEN user_converted = 1 THEN user_pseudo_id
    END)                                                   AS converters_touched,

    -- Users who did NOT convert and touched this channel
    COUNT(DISTINCT CASE
      WHEN user_converted = 0 THEN user_pseudo_id
    END)                                                   AS non_converters_touched,

    -- Total converters in dataset (for rate calculation)
    (SELECT COUNT(DISTINCT user_pseudo_id)
     FROM ordered_journey
     WHERE user_converted = 1)                             AS total_converters,

    -- Total non-converters in dataset
    (SELECT COUNT(DISTINCT user_pseudo_id)
     FROM ordered_journey
     WHERE user_converted = 0)                             AS total_non_converters

  FROM ordered_journey
  GROUP BY channel
),

likelihood_ratios AS (
  SELECT
    channel,
    total_users,
    converters_touched,
    non_converters_touched,

    -- P(channel touch | converted)
    SAFE_DIVIDE(converters_touched, total_converters)      AS p_channel_given_convert,

    -- P(channel touch | not converted)
    SAFE_DIVIDE(non_converters_touched, total_non_converters) AS p_channel_given_no_convert,

    -- Likelihood ratio = key input to Bayesian model
    SAFE_DIVIDE(
      SAFE_DIVIDE(converters_touched, total_converters),
      SAFE_DIVIDE(non_converters_touched, total_non_converters)
    )                                                      AS likelihood_ratio,

    -- Weight of Evidence (log of LR) — used in WoE/scorecard models
    LN(SAFE_DIVIDE(
      SAFE_DIVIDE(converters_touched, total_converters),
      SAFE_DIVIDE(non_converters_touched, total_non_converters)
    ))                                                     AS weight_of_evidence,

    -- Information Value contribution
    (
      SAFE_DIVIDE(converters_touched, total_converters) -
      SAFE_DIVIDE(non_converters_touched, total_non_converters)
    ) * LN(SAFE_DIVIDE(
      SAFE_DIVIDE(converters_touched, total_converters),
      SAFE_DIVIDE(non_converters_touched, total_non_converters)
    ))                                                     AS information_value

  FROM channel_likelihoods
)


-- ─────────────────────────────────────────────────────────────
--  FINAL OUTPUT A — Journey table (feed into Python)
--  One row per user×touch, ordered chronologically
-- ─────────────────────────────────────────────────────────────
SELECT
  j.user_pseudo_id,
  j.session_id,
  j.touch_position,
  j.total_touches,
  j.channel,
  j.days_since_first_touch,
  j.session_converted,
  j.user_converted,
  j.total_revenue,
  lr.likelihood_ratio,
  lr.weight_of_evidence,
  lr.p_channel_given_convert,
  lr.p_channel_given_no_convert

FROM ordered_journey j
LEFT JOIN likelihood_ratios lr USING (channel)

-- Only include users with at least 2 touches (single-touch journeys
-- don't benefit from multi-touch attribution)
WHERE j.total_touches >= 2

ORDER BY
  j.user_pseudo_id,
  j.touch_position;


-- ─────────────────────────────────────────────────────────────
--  FINAL OUTPUT B — Likelihood ratio table (reference)
--  Export this separately for use as model inputs
-- ─────────────────────────────────────────────────────────────
/*
SELECT
  channel,
  total_users,
  converters_touched,
  non_converters_touched,
  ROUND(p_channel_given_convert, 4)    AS p_given_convert,
  ROUND(p_channel_given_no_convert, 4) AS p_given_no_convert,
  ROUND(likelihood_ratio, 4)           AS likelihood_ratio,
  ROUND(weight_of_evidence, 4)         AS woe,
  ROUND(information_value, 4)          AS iv,
  CASE
    WHEN ABS(information_value) < 0.02  THEN 'Useless'
    WHEN ABS(information_value) < 0.10  THEN 'Weak'
    WHEN ABS(information_value) < 0.30  THEN 'Medium'
    ELSE 'Strong'
  END                                  AS iv_band
FROM likelihood_ratios
ORDER BY likelihood_ratio DESC;
*/
