# Overnight Momentum Intelligence (OMI)

A scheduled scanner for US stocks that are up 2-8% near the close. Every trading day it:

1. **Scans the market (15:40 ET).** Checks every active US stock, keeps the ones up 2-8% with enough liquidity, scores each one on the six-layer scorecard and sends a ranked Telegram report. The report has Candidates, Watch only and Avoid sections, each with the reason, the news headline with its source and timestamp, the risks, the 0.5% and 1% levels, and the stock's typical overnight gap.
2. **Sends an early alert (14:45 ET).** You get a message only if something already scores very high.
3. **Checks the morning (09:10 ET).** Looks at premarket prices for last night's picks, new headlines, earnings today, and how the previous day's picks actually did.
4. **Tracks outcomes (16:50 ET).** Takes every Candidate, Watch and Avoid name from the day before and simulates "enter at the close, sell at +0.5% or +1%, stop at -1.5%, otherwise exit at the next close". The holding window covers the whole night: after-hours, the next day's premarket, then the regular session. Each result records when the exit happened. A regular-session-only result is stored next to it for comparison. Extended-hours bars with less than 2,000 shares can't trigger an exit. Returns are stored both gross and net of spread, slippage and commission, and exits outside regular hours pay a wider spread. Every Friday it sends a scorecard so you can see whether the scores actually separate winners from losers.

Ankara times are 8 hours later in winter and 7 hours later in summer. The program handles daylight saving, holidays and early closes itself.

It is a decision-support tool. It never places orders.

## How it decides

| Layer | Weight | What it measures |
|---|---|---|
| Price momentum | 25% | Momentum type (gradual / news repricing / late spike / exhaustion), VWAP, position in the day's range, last-hour drift, stretch vs ATR |
| Volume & liquidity | 20% | Relative volume at this time of day (vs the last 10 sessions), dollar volume, spread |
| News & catalyst | 20% | Fresh headline since yesterday's close, classified by rules (earnings beat, contract, upgrade, FDA, M&A, dilution...) |
| Market & sector | 15% | SPY/QQQ, the stock's sector ETF, VIXY |
| Tomorrow's risk | 10% | Earnings in the overnight window, macro events from `config/events.yaml`, overbought RSI, small cap |
| Execution | 10% | Spread and the size of this stock's historical overnight gaps |

**Missing data is treated as uncertain, not neutral.** A missing relative volume, spread or gap history scores below the midpoint, not at it, and each stock gets a data-confidence label (High / Medium / Low). Low means a critical input is missing (earnings calendar, spread or relative volume) or two important ones are. A Low-confidence stock can't be a Candidate: at most it goes on the Watch list, with the missing inputs named.

**Spread uses the current quote first.** On the free plan the current quote is IEX's own book, which can only be as wide as the real national spread or wider. If IEX looks too wide but the national spread 15 minutes earlier was fine, the stock is flagged "spread uncertain" instead of being vetoed.

**Earnings headlines are resolved by direction.** A beat or raised guidance is positive. A miss, a guidance cut or a warning is negative. A headline with both, like "beats but cuts outlook", is mixed. Results with no direction words are "unclear". A positive headline can't hide a fresh negative one: the conflict caps the catalyst score and is named in the report.

**Optional AI news check (OpenAI, well under $1 a month).** If the `OPENAI_API_KEY` secret is set, every scored stock's chosen headline goes to `gpt-5.6-luna`, along with up to two other fresh headlines per stock, in batches of 30. The overnight headlines of last night's picks are also checked in the morning follow-up. For each headline the model answers three questions: is it really about this company, is it good, bad, mixed or neutral for the stock, and how big is the news? The rules engine stays in charge:
- the model can reject a headline as being about another company, which also cancels any veto that headline caused;
- it can downgrade or dispute what the rules read;
- it can flag bad news the rules missed, including a material negative item behind a positive headline (that caps the catalyst score);
- it can raise an unexplained item to a catalyst score of 3 at most, and the "how big" rating can only lower a score, never raise one.

Answers are cached per headline, so the early scan, the final scan and reruns never pay twice for the same headline. Spend is tracked against a hard monthly budget ($1 by default, in `config.yaml` under `llm_check`). Above 80% of the budget the check falls back to one headline for the top 12 stocks; at 100% it stops. If the key is missing or a call fails, the scan runs on rules alone and says so.

**Hard vetoes go to Avoid whatever the score is:** earnings before the next open, a dilution headline, being an acquisition target (the price is pinned), a spread wider than 60 bps, thin dollar volume, or an exhaustion spike. Highly correlated picks are flagged as "same bet". Catalysts come only from real headlines with their publication time. Nothing is generated by AI.

## Setup (about 20 minutes)

### 1. Get the API keys (all free)

- **Alpaca** (prices, bars, news, market calendar). Sign up at alpaca.markets, open the **Paper Trading** dashboard and generate an API key and secret. The free market-data plan comes with it.
- **Finnhub** (company size, industry, earnings calendar). Sign up at finnhub.io and copy the API key.
- **Telegram bot.** In Telegram, message **@BotFather**, send `/newbot` and copy the token. Then send any message to your new bot and open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser. The number at `"chat":{"id": ...}` is your chat ID.

### 2. Create the GitHub repository

Create a **private** repository and push this folder to it (`main` branch). Under **Settings > Secrets and variables > Actions > New repository secret**, add:

| Secret | Required |
|---|---|
| `ALPACA_API_KEY`, `ALPACA_API_SECRET` | yes |
| `FINNHUB_API_KEY` | strongly recommended (without it: no earnings vetoes, no sector or size data) |
| `OPENAI_API_KEY` | optional: enables the AI news check |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | yes |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `EMAIL_TO` | only for email (and set `notify.email: true`) |

Under **Settings > Actions > General > Workflow permissions**, choose **Read and write permissions**. The workflow needs this to save the database.

### 3. Test it

In **Actions > OMI daily > Run workflow**:
1. Choose `test-telegram` and confirm the message arrives.
2. Choose `final` with force on. This runs a full scan right away. During US market hours you get today's report. Outside market hours the scan still runs on the most recent session data.

After that, the schedule runs by itself on weekdays.

### Run locally (optional)

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m omi demo        # synthetic data, no keys, shows the report format
cp .env.example .env                      # fill in keys
PYTHONPATH=src python -m omi scan --mode final --force --dry-run   # prints instead of sending
python -m pytest -q
```

## Report cards (JPG)

The closing scan and the morning check also arrive as one image in Telegram, sent before the text report. The closing card shows:
- the market strip and leading and lagging sectors;
- each candidate with its score, key numbers, six score bars, why it qualifies, the news, the AI check, the risks and the price levels;
- the watch and avoid lists, and the next-session calendar.

The morning card shows the premarket gaps, alerts and how the previous picks did. The image is drawn in a temporary folder on the GitHub runner, sent, and deleted. It is never committed, pushed to the data branch or kept as an artifact. In `config.yaml`, `notify.image` and `notify.text` switch each part on or off (`text: false` sends the image only).

## Learning framework (observe, evaluate, then maybe change)

Strategy v1.0 is frozen in `config/strategy_versions/v1.0.yaml`. Every scan records every stock it examined, including the ones it rejected and why. After the next session it records what each of them did. Every 5 trading days an evaluation report arrives in Telegram with a workbook. It shows whether the score ranks stocks, which factors, categories and filters go with better or worse results (net of costs, relative to SPY) and how strong the evidence is. It changes nothing: the normal conclusion is "Insufficient evidence. No strategy change recommended." Details, and the rules for future changes, are in [docs/ADAPTIVE_FRAMEWORK.md](docs/ADAPTIVE_FRAMEWORK.md).

## Where the data lives

- The SQLite database (`runs`, `candidates`, `outcomes`, `followups`, `profiles`) is saved to the **`omi-data` branch** after every run. That branch is overwritten each time, so `main` stays small. The same branch holds **`omi_history.xlsx`**, which you can download from GitHub at any time.
- The final report attaches the Excel file in Telegram, and each workflow run also keeps it as a 30-day artifact.

## Configuration (`config/config.yaml`)

Everything adjustable is in this file: the 2-8% window, liquidity floors, scoring weights and thresholds, targets/stop, the watchlist (symbols always evaluated), and the industry-to-sector-ETF map. Add CPI, jobs-report and PCE dates to `config/events.yaml` (FOMC 2026-27 is pre-filled).

## Limits you should know about

- **Free data is 15 minutes delayed for full-market volume.** The 15:40 ET scan sees volume and bars through about 15:25. Last prices and quotes come from the real-time IEX feed. A second, real-time IEX price pass catches stocks that moved into the 2-8% range in the last 15 minutes. Their volume data still lags, though, and IEX is a single exchange, so this is not a real-time all-exchange scan. Alpaca Algo Trader Plus ($99/month) removes the delay: set `data.alpaca_plan: paid`.
- **Extended-hours results are approximate.** Premarket and after-hours fills depend on thin liquidity. The volume floor and the wider-spread cost assumption reduce the problem but don't remove it. Compare the full-window and regular-session hit rates in the weekly scorecard.
- **Premarket prices in the morning check are IEX trades only.** They can be thin or missing for smaller names.
- **There is no automatic economic calendar.** Finnhub charges for it. Keep `events.yaml` updated, or the "macro risk" layer will only see FOMC days.
- **VIXY and TLT stand in for the VIX and Treasury yields.** The free feeds do not include indices.
- **GitHub cron can run late.** Each job has a backup trigger and a time window, and a run that lands after the close becomes a "post-close scan". It is fine for a daily report and not suitable for minute-level timing.
- **The weights are a starting hypothesis.** The weekly scorecard is how you find out whether they work. After 2-3 months, check whether Candidates beat Watch and Avoid on hit rate and average return. If they do not, change the weights.
- **Actions minutes:** about 12 short triggers per weekday, roughly 300-500 minutes a month. That fits inside the free 2,000 minutes for private repositories.

## Layout

```
config/            config.yaml, events.yaml
src/omi/data/      alpaca.py, finnhub.py, demo.py (synthetic market), models.py
src/omi/analysis/  technical.py, catalysts.py, classify.py, scoring.py
src/omi/           scan.py, tracking.py (outcomes + morning check), storage.py, export.py, cli.py
src/omi/notify/    report.py, telegram.py, email.py
scripts/           data_branch.sh (database persistence)
.github/workflows/ omi.yml (schedule), tests.yml
tests/             unit tests + end-to-end pipeline test on the synthetic market
```
