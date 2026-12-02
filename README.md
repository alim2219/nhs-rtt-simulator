# Can the NHS get waiting times back to 18 weeks?

An interactive simulator of the NHS England referral to treatment (RTT) waiting list. Pull the levers (referrals, capacity, productivity, the independent sector, strikes, winters and who gets treated first) and watch the list and the 18-week standard respond over the next 4½ years. It plays like a game, with levels, a par, a ghost of your last run and a win/lose verdict. Underneath is a model calibrated to every month of official data since October 2015 and tested against what actually happened.

**Try it online: [nhs-rtt-simulator.onrender.com](https://nhs-rtt-simulator.onrender.com)**

*The live app runs on Render's free plan, so the first visit after a quiet spell can take up to a minute while the server wakes up. After that it responds in a second or two.*

Portfolio project. Not an official NHS England or government product.

## What it finds (data to September 2026)

| Scenario | Within 18 weeks, March 2029 | Waiting list, March 2029 |
|---|---|---|
| Status quo: recent trends continue | **64%** (80% range 60 to 67%) | 8.0 million (now 7.4 million) |
| Severe winter every year | 63% | 8.0 million |
| 15 strike days a year (at 2025-26 intensity) | 64% | 8.0 million |
| Productivity 3% a year instead of 2% | 65% | 7.5 million |
| Return to 2015-16 priorities | 68% | 8.1 million |

1. **On current trends the 92% standard is missed by a wide margin.** Referrals are growing 3.2% a year and treatment about 2.3%, so the list edges up to about 8 million and the 18-week share stays in the mid-60s. The interim target of 70% by March 2027 is also missed.
2. **Hitting 92% by March 2029 on capacity alone needs about 14% a year capacity growth** on top of 2% productivity: 16.5% more treatment every year for two and a half years. That is about double the fastest year since 2008 (8.1% in 2022/23), and the list would have to fall to about 1.6 million. Even at that "par", the chance of making it is only about even.
3. **Who is treated first matters as much as how many.** The 2025-26 rise in the 18-week share came from treating longer waiters sooner, not from a shorter list. Returning to the 2015-16 pattern, when trusts aimed to treat patients before they passed 18 weeks, adds about 4 points at no cost. It also lowers the capacity growth needed for 92% to about 11.7% a year, with a list of about 3 million.
4. **Winters and strikes at recent intensity cost under a point each by 2029.** They matter month to month, but not for the 2029 outcome.

These are scenarios, not forecasts. The "Can you trust this model?" tab explains how good the model is, and where it falls short.

## Using the app

- **Levels 1 to 5** are preset scenarios. Level 4 asks the solver for the smallest capacity growth that hits the target. Level 5 changes priorities first, then asks the same question.
- **Levers** update the chart as soon as you let go. **Play** replays the next 4½ years month by month.
- **Find par** gives the smallest change to one lever that reaches 92% by March 2029, holding the others.
- The **shaded range** and the **chance of 92% on time** come from how far off the model's own past forecasts were.
- **Show the numbers** gives every monthly value as a table.

## How it works, briefly

The waiting list is treated as a queue tracked week by week across 105 bands of time waited (0 to 104+ weeks), exactly as NHS England publishes it. Each week, new referrals join, everyone ages a week, and three things take people off: admitted treatment, other clock stops (treated in outpatients, discharged or not treated), and removals never reported as a clock stop. Treatment is set by capacity. Who gets treated follows priority curves measured from the data. Every flow balances exactly, and tests enforce it.

Full method, equations and the evidence behind each choice: [METHODOLOGY.md](METHODOLOGY.md). Sources: [SOURCES.md](SOURCES.md). The original plan and what changed during the build: [PLAN.md](PLAN.md).

## Data

All official statistics, published under the Open Government Licence v3.0:

- NHS England RTT waiting times: the national time series and all 132 monthly full extracts (October 2015 to September 2026). The pipeline reproduces the published England waiting list and 18-week share **exactly in every month**.
- NHS England's Medium Term Planning Framework, for the targets (92% by March 2029, 70% by March 2027) and the 2% productivity ambition.
- NHS England industrial action data: 27 rounds from December 2022 to April 2026.
- GOV.UK bank holidays and the NHS Organisation Data Service, for working days and provider types.

## Running it

Needs [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically).

```powershell
uv sync
```

```powershell
uv run python -m rtt_sim.app
```

Then open http://localhost:8050. The processed data is committed, so the app runs without downloading anything. To rebuild everything from the publishers' websites (about 0.45 GB of downloads, then calibration and backtests):

```powershell
uv run python -m rtt_sim.pipeline all
```

Tests and lint:

```powershell
uv run pytest
```

```powershell
uv run ruff check src tests
```

For a production server: `gunicorn rtt_sim.app.main:server`. The live site deploys from `render.yaml` on every push to `main`.

## Project layout

```
src/rtt_sim/
  pipeline/   download, parse (four NHS file layouts), validate with pandera, write parquet;
              calibrate and backtest (`python -m rtt_sim.pipeline all`)
  analysis/   pure model code, no I/O: weekly engine, calendar maths, calibration,
              scenarios, solver, backtests, uncertainty
  app/        Plotly Dash: layout, callbacks, figures, wording
config/       levers, preset levels, strike calendar, published estimates
data/         raw downloads (not committed) and processed parquet (committed)
tests/        62 tests: flow conservation, a daily reference model, synthetic recovery, data contracts
```

## Engineering notes

- **Pipeline and app are separate.** The app reads only `data/processed`. The model code in `analysis/` is pure, and a test fails if it imports I/O or app libraries.
- **Validation fails loudly.** Pandera schemas check every table, including the published flow identity and month continuity. One NHS file labels February 2024 as text (`'* Feb-24'`), which would otherwise silently drop the month.
- **Meaningful tests**, not coverage padding:
  - exact flow conservation, every week;
  - non-negativity under random inputs (property-based);
  - an analytical steady state;
  - agreement with a slow day-by-day reference model;
  - recovery of known parameters from synthetic data;
  - solver monotonicity;
  - data contracts against the published figures.
- **Fast enough to play, even on a small server.** A 4½-year projection takes about 25 ms locally. The solver needs only six to ten projections. The answers for Levels 4 and 5 are worked out when the model is built, so they appear instantly.

## Limitations

The simulator pools England into one queue, so it is optimistic about the capacity needed. Demand does not react to waits. Priorities follow one of two measured patterns. The "Assumptions and limitations" tab lists the rest in plain English.
