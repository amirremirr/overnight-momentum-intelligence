# OMI learning framework

OMI should get better from its own results without chasing noise. The scanner
finds and scores stocks; a separate learning layer measures what works. Production
rules change rarely, only on evidence, and every change is versioned.

## Stages

| Stage | What it does | Status |
|---|---|---|
| 1. Observe | Record every scan: all examined stocks (including rejected ones, with the stage and reason), scan-time features, scores, classifications, news assessment, market regime, strategy version, then the next-session outcome | **Built** |
| 2. Evaluate | Every 5 trading days: which factors, categories, filters and regimes go with better or worse outcomes; report only | **Built** |
| 3. Research | Turn "worth investigating" findings into challenger strategies; compare champion vs challenger on the same historical opportunities with walk-forward tests | Later, once enough history exists |
| 4. Adapt | Promote a challenger automatically only if it passes predefined tests; keep every version; roll back on deterioration | Later |

## Rhythm

- **Daily:** collect observations and outcomes. Strategy settings never change.
- **Every 5 trading days:** evaluation report (Telegram + workbook). The normal result is "Insufficient evidence. No strategy change recommended."
- **Every 10+ trading days (Stage 3+):** consider a controlled change, only if a finding has been "worth investigating" in consecutive reports and passes the challenger test.

The calendar triggers a review. It never forces a change.

## Strategy versions

- The active strategy is every setting in `config/config.yaml` except `schedule`, `notify`, `alerts`, `review` and `observation`.
- `strategy.version` names it. A frozen copy lives in `config/strategy_versions/v<version>.yaml` (write one with `python -m omi freeze-strategy --note "why"`). Frozen files are never edited.
- Every run stores the version, a hash of the settings and the git commit. If a strategy setting is edited without bumping the version, runs are labelled `<version>+modified` and the evaluator leaves them out, so results from different rules never mix.
- To change the strategy: edit the settings, bump `strategy.version` (e.g. 1.0 -> 1.1), freeze it, and record the reason in the note.

## Runs, reruns and completeness

- **Every run-level table is keyed by `run_id`:** `observations`, `obs_outcomes`, `candidates`, `outcomes` (the intraday simulation), `market` and `followups`. A second scan of the same day, for example with a different configuration, is stored alongside the first and never replaces it. Each morning check records its own run and the scan run it checked (`scan_run_id`).
- **Every run is simulated.** Intraday outcomes are computed for every successful final run, sharing the price data fetched for that date, so any two runs can be compared later.
- **One scan per date counts.** Readers that need "the" result of a day (the evaluator, the morning check, the weekly scorecard, the Excel `latest_scan` sheet) use the latest successful run with data for that date, so reruns are kept but never double-counted. Pass a `run_id` to read any other run.
- **Outcomes are completed stock by stock.** A run stays pending until every observation has an outcome. If a stock's price data is missing it is retried on later runs. After `review.outcome_grace_days` (3) past the next close it gets a terminal `missing_data` row, which never enters the statistics and is counted in the report's health line.

## What is recorded (knowable at scan time only)

`observations` (one row per stock per scan):
- **Which stocks:** every stock the scan analysed, plus every stock in the broad band (0-20% up, price >= $2, >= $2M traded at scan time) even if the pre-filter rejected it.
- **Funnel:** `stage` reached (prefilter, history, intraday, range, profile, scored) and `reject_reason`. Reasons: pct_below_band, pct_above_band, price_below_min, low_dollar_volume_today, deep_dive_cap, insufficient_history, low_avg_dollar_volume, no_intraday_data, pct_out_of_range, no_company_profile, or "veto: ...".
- **Scan-time features:** the snapshot move, spread and dollar volume; for analysed stocks also relative volume, VWAP distance, range position, RSI, ATR, move in ATRs and gap history.
- **Decision:** verdict, score, momentum type, category, catalyst, strategy version, regime.

`obs_outcomes` (filled after the next session closes, from daily bars):
- **Prices:** entry at the scan day's official close, then the next open gap, best case (high, MFE), worst case (low, MAE) and close-to-close.
- **Net:** close-to-close after estimated spread and slippage.
- **Excess:** net minus SPY's move the same day. This is the evaluator's main measure.

`outcomes` (scored stocks only, from 5-minute bars):
- **Holding simulation:** the full overnight path with the +0.5%/+1% targets and the -1.5% stop, including after-hours and premarket, net returns, and a regular-session-only comparison.
- **Fixed horizon:** the return one hour after the next open.

## How the evaluator judges evidence

- **New versus cumulative.** Each report states two things separately: what is new since the previous report (sessions, observations, results by verdict for those sessions) and the full history the statistics are computed on (all sessions of the current strategy version). The workbook marks them with `NEW_` and `ALL_` sheet prefixes. Findings are cumulative by design: five sessions alone can't establish anything.

- **Days, not stocks, are the unit of evidence.** Stocks on the same day share one market shock. Factors use the daily rank correlation with the outcome (IC), averaged over days. Groups and filters use the daily difference against the rest.
- **The bar for "worth investigating":**
  - at least 60 observations and 10 distinct trading days;
  - |t| at least 2.5;
  - the same direction in the first and second half of the history.

  Anything else is labelled "insufficient" or "noise".
- **Only the current version counts.** Findings use data from the current strategy version only.
- **Filters are checked too.** Rejected groups are compared with scored stocks, which shows whether a filter throws away better opportunities. That avoids learning only from stocks the strategy already likes.

## Rules for any future change (Stage 3+)

1. Never change settings because of one or two trades.
2. One parameter family at a time.
3. Challenger and champion are compared on the same historical opportunities.
4. Chronological walk-forward testing only; no random splits.
5. Judge net return, downside (MAE, worst case) and how often opportunities occur, not hit rate alone.
6. Require consistency across trading days and market regimes.
7. Limit the size and frequency of changes.
8. Keep every version; roll back automatically if the live results deteriorate.
9. "Insufficient evidence, no change" is a normal and frequent answer.

The learning layer never edits Python code. It may only propose values for the settings that already exist.
