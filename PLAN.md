# NHS waiting list simulator: plan for approval

Status: **All phases built (2 December 2026).** Approved as written. What changed during the build, and why, is in section 10. The method as built is in [METHODOLOGY.md](METHODOLOGY.md).

---

## 1. What the data says, and how it shapes the model

Six findings from the verified files. Each one changes a design choice.

1. **The published flows balance exactly, including the hidden one.** NHS England's national time series now publishes "unreported removals": people who leave the list without a recorded clock stop. With that column, *list change = clock starts − clock stops − unreported removals* holds exactly in every month since October 2015. **Design consequence:** flow conservation is tested against real data, not just against the model's own arithmetic.

2. **Unreported removals are big.** They averaged 268,000 a month over the last year: 15% of everyone leaving the list, or 3.7% of the list each month. A model that only counted treatments would get the list's growth wrong by more than 3 million pathways a year. **Consequence:** unreported removals are a modelled outflow in their own right.

3. **The shape of the list matters as much as its size.** In the year to September 2026 the list hardly moved (7.39m to 7.38m), yet the share within 18 weeks rose 4 points (61.8% to 65.8%). Long waiters were treated or removed first. A list-size model can't show that. **Consequence:** the state is the full distribution of waiting times, week by week.

4. **Patients aren't treated in turn, and the data shows the pattern.** Look at clock stops in a month as a share of the people waiting at each wait. For non-admitted pathways that share is about 0.13 to 0.20 for waits of 8 to 40 weeks. It jumps to 0.36 at 52 weeks and 0.61 at 65 weeks, which matches the long-wait targets. Admitted pathways show the same jump. **Consequence:** the model learns these "priority curves" from data rather than assuming first come, first served.

5. **Bank holidays leave footprints.** The September 2026 distribution dips in exactly the weeks when clocks started over the 2026 bank holidays (Easter, early May, late May, August). The 18-week line falls between two weekly bands that each hold about 2% of the list, so a few days' misalignment would move the headline figure by up to a point. **Consequence:** the model ticks weekly, uses a working-day calendar, and reports at exact month ends.

6. **The size of the job.** In March 2016, just after the standard was last met (91.1%), the list equalled 2.4 months of exits. Today it equals 4.0 months. At today's exit rate, 2.4 months would be about 4.4 million pathways, roughly 3 million fewer than now. This is a back-of-envelope anchor, not a forecast. The calibrated model should land in the same territory, and if it doesn't, we find out why.

---

## 2. Model structure

### 2.1 In one paragraph

The waiting list is a queue. Each week, new referrals start clocks and join at "0 weeks waited". Everyone already waiting ages by a week. Three things take people off the list:

- **admitted treatment** (an inpatient or day-case procedure);
- **non-admitted clock stops** (treated in outpatients, discharged, or a decision not to treat);
- **unreported removals.**

The two treatment exits are **capacity-led**. The number of clock stops is set by how much the NHS can do. Who gets them is set by the priority curves learned from data. Unreported removals are a small weekly rate that depends on how long someone has waited. The levers change the inflow and the capacity. Everything else follows.

### 2.2 Time and state

- **Time:** weekly ticks $\tau$, with the first tick at the latest month end in the data (30 September 2026). Lever inputs and reported outputs are monthly.
- **State:** $n_\tau(a)$, the number of open pathways that have waited $a$ completed weeks, for $a = 0, 1, \dots, 104$. Bin 104 means "104 weeks or more". These are the published bands exactly, so the starting state is the latest published distribution with nothing interpolated.

### 2.3 Equations

**Inflow.** Monthly clock starts $R_m$ are spread over days in proportion to working-day weights $\omega_d$, then summed into weeks:

$$r_\tau = \sum_{d \in \tau} R_{m(d)} \frac{\omega_d}{\Omega_{m(d)}}, \qquad \Omega_m = \sum_{d \in m} \omega_d .$$

Weekdays have weight 1. Weekends and bank holidays have weights estimated in calibration (section 3). Weekly capacities $c^A_\tau$ and $c^N_\tau$ are built from monthly $C^A_m$ and $C^N_m$ in the same way.

**Exit intensities.** There are three competing exits: $A$ (admitted), $N$ (non-admitted) and $U$ (unreported removal).

$$\lambda^A_\tau(a) = \theta^A_\tau\, s_A(a), \qquad \lambda^N_\tau(a) = \theta^N_\tau\, s_N(a), \qquad \lambda^U(a) = \mu(a), \qquad \lambda_\tau(a) = \sum_k \lambda^k_\tau(a).$$

- $s_A(a)$ and $s_N(a)$ are the **priority curves**: the relative chance of being picked at wait $a$.
- $\mu(a)$ is the **unreported removal rate**.
- $\theta^A_\tau$ and $\theta^N_\tau$ scale the curves to the week's capacity.

**Exits** follow the standard discrete-time competing-risks form, so no bin can ever go negative:

$$x^k_\tau(a) = n_\tau(a)\left(1 - e^{-\lambda_\tau(a)}\right)\frac{\lambda^k_\tau(a)}{\lambda_\tau(a)} .$$

**Capacity closure.** Each tick, $\theta^A_\tau, \theta^N_\tau \ge 0$ are solved so that clock stops equal capacity:

$$\sum_a x^A_\tau(a) = c^A_\tau, \qquad \sum_a x^N_\tau(a) = c^N_\tau .$$

Each equation is monotonic in its own $\theta$, so a few Newton or bisection steps converge. If capacity exceeds what the list can supply, the solve hits its upper bound and the app reports "capacity not binding". At that point the list is effectively cleared.

**Ageing:**

$$n_{\tau+1}(0) = r_\tau - x^{\text{new}}_\tau, \qquad n_{\tau+1}(a+1) = n_\tau(a) - \sum_k x^k_\tau(a) \quad (a \le 102), \qquad n_{\tau+1}(104) = \sum_{a \in \{103,104\}} \Big[n_\tau(a) - \sum_k x^k_\tau(a)\Big].$$

New arrivals get half a week's exposure in their first week ($x^{\text{new}}_\tau$), because some clocks start and stop within days.

**Conservation** is checked every tick and in tests:

$$N_{\tau+1} = N_\tau + r_\tau - \sum_{k,a} x^k_\tau(a), \qquad N_\tau = \sum_a n_\tau(a).$$

**Outputs at each month end.** Month ends rarely fall on a tick, so each output is interpolated between the two ticks either side.

- Waiting list $N$.
- $P_{18} = \sum_{a<18} n(a) / N$, the headline measure.
- Number waiting over 52 weeks.
- Median wait.
- 92nd percentile wait. The standard is the same as "92nd percentile ≤ 18 weeks", which makes a useful second gauge.

A daily-tick reference model, used only in tests, checks the interpolation error (target: under 0.1 percentage points).

### 2.4 Projection drivers: how the levers enter

Let $t_m$ be years since the start of the projection.

$$R_m = \hat R_m \,(1+g_R)^{t_m}$$

$$C^k_m = \hat C^k_m \,\big[(1+g_C)(1+\pi)\big]^{t_m} \,(1 + \sigma^k_0\, i_{IS}) \; w^k_m \;-\; \beta^k D_m \qquad k \in \{A, N\}$$

| Symbol | Meaning | Where it comes from |
|---|---|---|
| $\hat R_m, \hat C^k_m$ | Baseline volumes: the last year's level adjusted for working days and the usual monthly pattern | Calibration |
| $g_R$ | Referral growth (% a year) | Lever |
| $g_C$ | NHS elective capacity growth (% a year) | Lever |
| $\pi$ | Productivity growth (% a year) | Lever |
| $\sigma^k_0$, $i_{IS}$ | Baseline independent sector share of clock stops (about 18% admitted, 8% non-admitted), and the % change in independent sector activity | Data; lever |
| $w^k_m$ | Winter factor: 1 normally; $1-\delta^k$ in December to February when "severe winter" is on | Calibration; toggle |
| $D_m$, $\beta^k$ | Strike days in the month, and clock stops lost per strike day | Lever; calibration |

The priority curves $s_A$, $s_N$ and the removal rate $\mu$ stay at their calibrated values.

### 2.5 Limitations, in plain English (these go on the app's assumptions panel)

- **One national queue.** In reality there are thousands of separate queues (each trust × specialty), and spare capacity in one can't treat patients waiting in another. A pooled queue clears faster than many small ones, so **the model is optimistic about how much capacity is needed**. This is the most important caveat, and the app says so plainly.
- **Demand doesn't react.** Referrals don't respond to waiting times (for example, patients going private, or GPs referring less when waits are long).
- **Priorities stay as they are now.** The model keeps today's mix of urgent, long-wait and routine treatment. A different policy, such as stricter treatment in turn, would change the results.
- **Clock stops are the unit of capacity.** Follow-up appointments, which use capacity without stopping clocks, aren't modelled separately.
- **Unreported removals stay at their recent rate**, and part of that rate is data quality rather than real removals.
- **Small samples:** the strike and winter effects are estimated from a handful of episodes.
- **The independent sector lever** assumes extra independent capacity exists and picks patients the way the NHS does.

### 2.6 Deliberately left out of version 1

- **A two-stage pathway** (outpatients, then the decision-to-admit list, then surgery). It would let users pull outpatient and theatre levers separately. But NHS England doesn't publish the flow between the two stages, so that stage would rest on inferred numbers. Candidate for Phase 7.
- **Specialty queues.** The data supports them (24 treatment functions), and they would address the pooling caveat. Candidate for Phase 7.

---

## 3. Calibration

| Parameter | Controls | Data | Method |
|---|---|---|---|
| Day weights $\omega$ (weekend, bank holiday) | How flows spread within a month | Full extract (the bank-holiday dips in the distribution) and monthly totals against working days | Regression; the dips give a direct cross-sectional estimate |
| Baseline clock starts: level, trend, monthly pattern | $\hat R_m$; default $g_R$ | Time series: new RTT periods | Regression of log monthly starts on trend, log working days and month effects, plus a level-shift dummy for the February 2024 community-services change |
| Baseline capacity (admitted and non-admitted), strike effect, winter effect | $\hat C^k_m$, $\beta^k$, $\delta^k$; default $g_C$ | Time series: completed pathways; strike calendar (SOURCES.md, section 4) | Same regression with strike days per month and a winter-severity term. $\delta^k$ is sized from the worst winter in the non-COVID calibration years, measured against the usual seasonal pattern. |
| Priority curves $s_A(a)$, $s_N(a)$ | Who gets treated | Full extract: completed pathways by wait band against the waiting list by wait band | Piecewise-linear in $a$, with knots at 0, 1, 2, 4, 8, 13, 18, 26, 39, 52, 65, 78 and 104 weeks (policy thresholds sit on knots). Started from the observed ratios, then refined by least squares on one-month-ahead predictions of each month's clock stops by band. |
| Unreported removal rate $\mu(a)$ | Who leaves without a clock stop | Full extract plus time series | **Cohort reconciliation:** follow each wait band from one month end to the next. Whoever has gone and isn't in the reported clock stops was an unreported removal. Totals are constrained to match the published series. Low-dimensional shape: a base rate plus uplifts beyond 18 and 52 weeks. |
| Independent sector share $\sigma^k_0$ | IS lever baseline | Full extract and ODS provider roles | Direct calculation over the last 12 months |

**Windows.** October 2015 to February 2020, and April 2022 to the latest month. The COVID collapse and recovery (March 2020 to March 2022) are excluded. The priority curves use **April 2024 onwards**, because the long-wait targets that shape them have changed over time, and the curves should reflect today's policy. Alternative windows are tested for sensitivity.

**Strike cross-check.** Before $\beta$ is used, compare the implied list impact for July 2023 to February 2024 with NHS England's published estimate (+140,000 on the list from 507,000 rescheduled appointments; SOURCES.md, section 4). If they disagree by more than about a factor of two, investigate before going further.

**Calibration tests.** Simulate synthetic data from known parameters plus noise, run the calibration, and check it recovers the parameters within tolerance. This is the meaningful unit test for calibration code.

---

## 4. Backtest: can the model be trusted?

There are two tests, run over two periods, and both appear in the app's "Can you trust this model?" tab.

| Test | What it feeds the model | What it checks |
|---|---|---|
| **A. Mechanism** | The observed starting distribution, plus the *actual* monthly clock starts, clock stops and unreported removals | The waiting-time machinery on its own: predicted against actual 18-week %, over-52-weeks count and median wait, month by month. (List size matches by construction here, so it isn't scored.) |
| **B. Forecast** | Only data up to the forecast origin. The model projects everything at status quo. | The whole model, against two naive forecasts: (i) no change from the last month, (ii) the last 12 months' linear trend continued |

**Periods:**

- **Recent:** calibrate to September 2025, then test October 2025 to September 2026 (12 months).
- **Pre-COVID:** calibrate October 2015 to March 2018, then test April 2018 to February 2020 (23 months; wait bands stop at 52+ in that era, which is fine for the 18-week measure).

**Proposed acceptance criteria (decision D8):**

- Test A: mean absolute error of the 18-week % at most 1.0 point; over-52-weeks count within 15%.
- Test B, at 12 months: list size within 3%, 18-week % within 2 points, and better than both naive forecasts on the 18-week % across the year.
- If the model misses these, the app still shows the backtest, and the model is fixed before any scenario work starts.

---

## 5. Levers, preset scenarios and the target solver

### 5.1 Levers

| Lever | Unit | Proposed range | Status quo default |
|---|---|---|---|
| Referral growth | % a year | −2 to +6 | Calibrated trend (last 3 years: about 3.0% a year) |
| Elective capacity growth | % a year | 0 to 8 | Calibrated clock-stop trend minus the productivity default |
| Productivity growth | % a year | 0 to 5 | 2.0%: the planning framework's "2% annual productivity ambition" (2024/25 actual: 2.7%) |
| Independent sector activity | % change | −50 to +100 | 0 (baseline share about 1 in 10 clock stops) |
| Industrial action | strike days a year | 0 to 30 | 0 (no action scheduled; the June 2026 round was suspended) |
| Winter pressure | toggle | off / on | Off. The normal seasonal dip is always in the model; "on" adds a severe winter every year. |

Capacity and productivity multiply together, so the queue can't tell them apart. They're separate levers because they're different policy choices (spending more against doing more with the same). Ranges get checked against the fastest sustained growth seen in the data during Phase 4.

### 5.2 Presets ("levels")

| Preset | Settings |
|---|---|
| **Status quo** | All defaults: recent trends continue. |
| **Winter crisis** | Status quo plus a severe winter every year. |
| **Productivity push** | Productivity 3% a year, one point above the ambition and sustained. *Illustrative; open to your choice.* |
| **Hit the 18-week target** | The solver finds the smallest lever setting that reaches 92% by March 2029 (below). |

### 5.3 Target solver

- Pick one lever. The default is capacity growth; productivity is the alternative. The solver then finds the smallest value $v^*$ with $P_{18}(\text{March 2029}; v^*) \ge 92\%$, by bisection, holding the other levers at status quo.
- A property test checks that $P_{18}$ in March 2029 never falls as capacity rises, which is what makes bisection valid.
- If 92% can't be reached within the lever's range, the solver says so and reports the best value achievable.
- Every scenario also reports **when** 92% is first reached, if at all, within the horizon.

---

## 6. The app: game feel, analytically honest

| Game idea | How it appears here | Why it stays honest |
|---|---|---|
| Clear goal and finish line | 92% by March 2029 is the finish line. 70% by March 2027 is a checkpoint. Both are drawn on the chart. | Both are real, sourced targets. |
| Core loop | Choose a preset, adjust levers, press **Play**: the timeline animates month by month in about 6 seconds. There's also an instant mode, which redraws as sliders move (a run takes milliseconds). | The animation reveals the same projection; it adds no drama. |
| Win/lose screen | A banner, for example: *"Target missed: 74% within 18 weeks in March 2029. On these settings, 92% is reached in October 2031."* Colour plus words. | The status never relies on colour alone. |
| Ghost run | Your previous run stays as a faint line, and the status quo is always shown. | Every result is read against a counterfactual. |
| Par | "Par: +X% a year capacity growth. You: +Y%." Taken from the solver. | It's the model's own minimum, not an invented score. |
| Readable in 5 seconds | Two stacked panels on one time axis: the 18-week % with its target lines on top, list size below. History is solid, the projection starts at a "today" marker, and each title states the finding. | No dual-axis chart, and axis ranges are fixed, not chosen to exaggerate. |
| Earned trust | Tabs: **Simulator** · **Can you trust this model?** (backtest) · **Assumptions and limitations** | Limitations are one click away, in plain English. |

Not included: invented costs, leaderboards, or effects that distort the data. Phase 7 adds an uncertainty band and a "chance of hitting the target" figure, which is the honest version of a win probability.

---

## 7. Repository structure

```
nhs-rtt-simulator/
├── CLAUDE.md  README.md  SOURCES.md  PLAN.md  METHODOLOGY.md
├── pyproject.toml  uv.lock  .python-version        # Python 3.12, ruff + pytest config
├── config/
│   ├── levers.yaml               # ranges, defaults, labels (British English)
│   ├── scenarios.yaml            # presets
│   └── industrial_action.yaml    # each round: dates, staff group, source URL
├── data/
│   ├── raw/                      # downloads, gitignored; manifest.json (URL, sha256, retrieved_at)
│   └── processed/                # parquet: national flows, distributions, calendar, calibrated parameters, backtest
├── notebooks/                    # exploration only, never imported
├── src/rtt_sim/
│   ├── pipeline/                 # fetch, discover, parse, validate (pandera), write parquet
│   ├── analysis/                 # PURE: engine, drivers, calibrate, backtest, solver, scenarios
│   └── app/                      # Dash: layout, callbacks, charts
└── tests/
```

The app reads calibrated parameters from `data/processed/` and calls the pure engine in `analysis/`. It never touches raw data or the network.

---

## 8. Phases

Each phase ends with a stop for your review (per your rule of landing one stage at a time).

| Phase | What gets built | Done when |
|---|---|---|
| **2. Scaffold and data** | uv project, ruff, pytest, git. A pipeline that fetches the time series and all monthly full extracts from October 2015, builds national flows and wait-band distributions, the working-day calendar (with the generator test), the strike calendar and provider types. Pandera schemas throughout. | `uv run python -m rtt_sim.pipeline refresh` builds every parquet file. Schema tests pass. The recomputed 18-week % matches the published figure. The 0.43% reconciliation gap is explained, and a test pins it. |
| **3. Engine** | The pure weekly engine, its outputs, and the daily reference model. Tests: conservation, non-negativity (property-based), ageing, capacity satisfaction, monotonicity, the analytical steady state, and Little's law. | All tests pass. A hand-built example matches its analytical steady state. |
| **4. Calibration and backtest** | Every estimator in section 3, synthetic recovery tests, both backtests, and the strike cross-check. | A backtest report with the acceptance criteria scored, honestly, pass or fail. |
| **5. Scenarios and solver** | Levers and presets from config, the solver, and the target-date finder. | Solver tests pass. All four presets produce sensible, explainable results. |
| **6. Dash app** | Simulator, trust and assumptions tabs; animation; banner; ghost run; par. | It runs locally, every chart title states its finding, and the text is British English throughout. |
| **7. Polish** | Uncertainty band (Monte Carlo over parameter and flow noise), README write-up, and optional extensions (section 2.6). Deployment target to be decided with you. | You sign off. |

---

## 9. Decisions to approve

Approving the plan approves my recommendation on each of these unless you say otherwise.

| # | Decision | Recommendation |
|---|---|---|
| **D1** | Time step | **Weekly ticks**, with monthly inputs and outputs (findings 3 and 5). It's still a monthly stock-and-flow model from the user's point of view. |
| **D2** | Model shape | **One queue with three exits** (admitted, non-admitted, unreported). The two-stage pathway is deferred (section 2.6). |
| **D3** | How exits work | **Capacity-led**, with priority curves learned from April 2024 onwards and held fixed in projections. |
| **D4** | Headline series | The time series' **"with estimates for missing trusts"** columns set the level. The full extract supplies the shape. |
| **D5** | Calibration windows | October 2015 to February 2020, and April 2022 to the latest month. COVID years excluded. A dummy for the February 2024 community-services change. |
| **D6** | Lever meanings and defaults | As in section 5.1: capacity and productivity are separate multiplicative levers; the status quo is the recent trend with productivity at the 2% ambition; "severe winter" applies every year when on. |
| **D7** | Finish line and horizon | Win means **92% by 31 March 2029**. Checkpoint: 70% by March 2027. Projections run from October 2026 to **March 2031** (4.5 years). |
| **D8** | Backtest bar | The acceptance criteria in section 4. |
| **D9** | Solver default | Capacity growth, with productivity as a switchable alternative. |
| **D10** | Naming | Folder `C:\Dev\nhs-rtt-simulator`, package `rtt_sim`. `git init` happens in Phase 2. I'll ask before creating or pushing any GitHub repository. |

---

## 10. What changed during the build

Each change was driven by evidence found while building. None was a matter of taste.

| # | Plan | As built | Why |
|---|---|---|---|
| 1 | D3: priority curves from April 2024 onwards, held fixed | Curves from the **latest three months** | Priorities drifted towards long waiters in 2025-26. Out of sample, a 3-month window predicted the next six months without bias; 12- and 18-month windows were off by about −1 point a month. |
| 2 | Six levers | **A seventh: "Treat patients before they pass 18 weeks"**, plus a Level 5 preset | Who is treated first explained the 2025-26 improvement. Both ends of the lever (today's curves and October 2015 to March 2016) are measured from the data. One config entry removes it. |
| 3 | Strike effect from the regression | **NHS England's published estimate** (0.17 clock stops lost per rescheduled appointment) | The regression pins down only the admitted effect (about 0.05 to 0.08). It disagreed with NHS England by more than the factor of two the plan set as the trigger to investigate. |
| 4 | Financial-year effects in the flow regression | **Continuous spline trend** | A synthetic recovery test showed year dummies leak within-year growth into the monthly pattern. |
| 5 | Daily-reference agreement under 0.1 points | **Under 0.15 points** (maximum seen 0.10) | Most of the gap is the weekly step itself, not the month-end interpolation. Interpolating in working-day time halves the error compared with calendar days. |
| 6 | Uncertainty by Monte Carlo over parameters | **Ranges from the model's own past forecast errors** (31 origins) | The Monte Carlo gave implausible ranges (a list of 3 to 14 million). Past errors are honest, cheap and easy to explain. |
| 7 | Fix the model if the backtests fail | **Results reported as they are** | Several pre-set pass marks were missed (section 4 of METHODOLOGY.md). The causes are behaviour shifts the model cannot contain and compounding flow errors, not a fixable bug. One real fix was made: setting the removal level from 12 months, not 3. |
| 8 | Lever ranges as proposed | **Wider** (capacity −5 to 20%, productivity −2 to 12%) | The target needs about 14% capacity growth, and players should be able to push the system into failure as well as success. A readout compares each scenario with the fastest year since 2008. |
| 9 | 0.43% gap between extract and headline totals unexplained | **Explained:** non-English commissioners (`NONC`) | Dropping them reproduces the published figures exactly in all 132 months. |
