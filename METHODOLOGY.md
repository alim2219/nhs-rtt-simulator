# Methodology

How the simulator works, how it was calibrated and tested, and the evidence behind each choice. All figures are from the calibration to September 2026 unless stated.

---

## 1. The model

### State and time

- **State:** $n_\tau(a)$, the number of open RTT pathways that have waited $a$ completed weeks, for $a = 0..104$. Band 104 is "104 weeks or more". These are NHS England's published bands, so the starting state is the published September 2026 distribution, with nothing interpolated. The extracts cover only trusts that submitted, so their shape is scaled to the headline total "with estimates for missing trusts".
- **Time:** weekly ticks from 30 September 2026. Lever inputs and reported outputs are monthly.

### Inflow

Monthly clock starts $R_m$ are spread over days in proportion to day weights $\omega_d$ (weekday 1, with weekend and bank-holiday weights estimated), then summed into weeks:

$$r_\tau = \sum_{d \in \tau} R_{m(d)}\, \omega_d / \Omega_{m(d)}, \qquad \Omega_m = \sum_{d \in m} \omega_d.$$

Weekly capacities for admitted and non-admitted clock stops are built the same way.

### Exits: three competing risks

| Exit | Intensity at wait $a$ |
|---|---|
| Admitted (A) | $\theta^A_\tau s_A(a)$ |
| Non-admitted (N) | $\theta^N_\tau s_N(a)$ |
| Unreported removal (U) | $\mu(a)$ |

The priority curves $s_A$ and $s_N$ are defined by the wait band **at the moment of exit**, which is how NHS England reports completed pathways. A cohort that starts a week in band $a$ spends it moving into band $a+1$, so in that week it feels the average $\tfrac12[s(a) + s(a+1)]$. With total intensity $\lambda = \lambda^A + \lambda^N + \lambda^U$:

$$x^k_\tau(a) = n_\tau(a)\,\bigl(1 - e^{-\lambda_\tau(a)}\bigr)\,\lambda^k_\tau(a) / \lambda_\tau(a),$$

so no band can go negative. New arrivals are exposed for half a week.

**Capacity closure.** Each week, $\theta^A_\tau$ and $\theta^N_\tau$ are solved by damped Newton iteration (analytic Jacobian) so that clock stops equal capacity. Treatment is capacity-led, and the priority curves decide who receives it. When the backtests replay history, unreported removals become a third targeted stream, driven to their published monthly totals. If capacity exceeds 90% of everyone exposed in a week, it is not binding: the list is effectively cleared and the unused capacity is recorded.

### Ageing and conservation

Survivors move up one band; the top band keeps its own survivors. The list changes by exactly $r_\tau - \sum_{k,a} x^k_\tau(a)$ every week, and a test enforces it.

### Month-end outputs

Month ends rarely fall on a tick, so counts are interpolated between the ticks either side **in working-day time**. Referrals arrive mostly on weekdays, so the share of a band that crosses into the next in $d$ days is that week's share of activity on those days, not $d/7$. A slow day-by-day reference model in the tests shows that this:

- halves the month-end error in the 18-week share (about 0.10 points, against 0.19 using calendar days);
- keeps the weekly engine within 0.15 points of the daily model overall.

Outputs: the waiting list, the share within 18 weeks (bands 0 to 17, which reproduces the published figure exactly), the number over 52 weeks, and the median and 92nd percentile waits (interpolated within bands, as NHS England does).

---

## 2. Calibration

All parameters come from code (`analysis/calibrate.py`) using data up to a chosen month. Backtests re-run it with earlier end months.

### Flows: seasonality, working days, trend

For each of clock starts, admitted and non-admitted clock stops:

$$\log y_m = \text{spline trend}_m + \text{month effect}_{\text{month}(m)} + \log \Omega_m(w) - \beta\, \frac{\text{rescheduled}_m}{\bar y_m} + \varepsilon_m.$$

- **Trend:** a linear spline with a knot every April, fitted separately before and after COVID (March 2020 to March 2022 excluded). An earlier version used financial-year dummies. A synthetic recovery test showed this leaked within-year growth into the monthly pattern, by about ±1.5%, because year dummies plus month dummies are collinear with a straight-line trend. The continuous spline fixes it.
- **Day weights** come from a grid search. Easter moving between March and April, and months with 8 to 10 weekend days, identify them. Weekends carry 5 to 15% of a weekday's activity; bank holidays carry almost none.
- **Status quo trend:** growth of the working-day and seasonally adjusted daily rate over the last 36 months. Referrals +3.2% a year, admitted clock stops +0.6%, non-admitted +2.7%.
- **Severe winter:** the worst December-to-February residual among non-COVID winters, 1.7% for admitted and 1.0% for non-admitted.
- **R²:** 0.94 to 0.97.

### Strikes

The regression's strike term pins down the admitted effect at about 0.05 to 0.08 clock stops lost per rescheduled appointment, across four specifications. The non-admitted effect cannot be distinguished from noise (standard error about 0.07).

The lever therefore uses NHS England's published analysis: strikes between July 2023 and February 2024 added 140,000 to the list. Dividing by NHS England's own rescheduling returns for those months (827,000 appointments) gives 0.17 clock stops lost per rescheduled appointment. The press release quotes 507,000 rescheduled, which would give 0.28. We use the larger denominator, so the smaller effect. A strike day reschedules about 8,300 appointments, the 2025-26 average. Source and quote: `config/external_estimates.yaml`.

### Priority curves (who gets treated)

$$\hat s_k(a) \propto \frac{\sum_m c^k_m(a)}{\sum_m \tfrac12\,[n_{m-1}(a) + n_m(a)]},$$

that is, clock stops by band over the average number waiting in that band. Long-wait bands with few people are pooled (60 to 69, 70 to 77, 78+). A synthetic test recovers known curves within 10% wherever they are smooth; a step blurs across the two bands either side.

**Window: the latest three months.** Priorities drifted in 2024-26. Between 2024 and 2026, the monthly non-admitted clock-stop rate rose for long waits:

| Weeks waited | 2024 | 2026 |
|---|---|---|
| 18 to 26 | 0.10 | 0.13 |
| 26 to 52 | 0.12 | 0.16 |
| 52+ | 0.29 | about 0.4 |

The admitted rate for 52+ rose from 0.13 to 0.23. Rates in the first weeks edged down. Out of sample, curves from the three months to March 2026 predicted April to September 2026 without bias (mean one-month error +0.02 points). Curves from 12 or 18 months were biased by −0.9 to −1.0 points a month.

**Historic curves.** The priorities lever blends towards curves measured from October 2015 to March 2016, when the standard was last met. Their admitted curve climbs steeply just before 18 weeks (about 2.0 at week 16 and 2.8 at week 17, against about 0.6 today), the signature of the targets of that era. Both ends of the lever are data.

### Unreported removals

- **Shape:** piecewise constant over 0-4, 4-13, 13-18, 18-26, 26-52 and 52+ weeks. It is fitted by replaying each recent month from its published starting distribution with the actual flows, and matching the next month's published distribution (least squares on band shares; RMS error about 0.1 points per band).
- **Level:** set so that, run with a fixed intensity over the last 12 months of replays, the model reproduces the published removals. Using 12 months rather than 3 stops one validation push (March 2026) from setting it.

### Independent sector share

Providers are classified through NHS Organisation Data Service roles (`RO172`/`RO176`). Over the last year, the independent sector delivered 16% of admitted and 7% of non-admitted clock stops.

---

## 3. Scenarios and levers

$$R_m = \hat R_m (1+g_R)^{t}, \qquad C^k_m = \hat C^k_m\,(1+g^k)^t \left[\frac{(1+g_C)(1+\pi)}{(1+g_{C,0})(1+\pi_0)}\right]^t (1 + \sigma^k_0 i_{IS})\, w^k_m - \text{strike loss}^k_m.$$

- **Status quo:** each flow continues on its own trend. Productivity is set at NHS England's 2% ambition, and capacity at whatever reproduces the combined clock-stop trend (0.3% a year).
- **Capacity and productivity** multiply, so the queue cannot tell them apart. They are separate levers because they are different policy choices.
- **Strike days** come in rounds of up to five days, spread through each year.
- **A severe winter** removes the calibrated shortfall every December to February.
- **Priorities** blend the engine's curves.
- **The solver** finds the smallest value of one lever that gives 92% in March 2029, by bracketing the target between the ends of the lever's range and closing in with the Illinois method (a safeguarded false position). That takes six to ten projections. It returns the low end of the final bracket that still reaches 92%, and it checks that every point it evaluated is consistent with the outcome rising with the lever.

---

## 4. Testing the model

### Backtests

Each backtest starts from a past month using only data available then. The pass marks were set in PLAN.md before testing and have not been moved.

| Check | From Mar 2018 | From Sep 2025 | From Mar 2026 |
|---|---|---|---|
| Mechanics: 18-week share within 1 point on average | 1.38, fail | 2.58, fail | **0.43, pass** |
| Mechanics: over-52-week count within 15% | fail (tiny counts) | 59%, fail | **5%, pass** |
| Forecast: list within 3% at the end | 3.5%, fail | 3.9%, fail | 3.9%, fail |
| Forecast: 18-week share within 2 points at the end | **0.0, pass** | 4.0, fail | **1.2, pass** |
| Forecast beats both naive forecasts on the 18-week share | **pass** | fail | fail |

**What this means:**

- The waiting-time mechanics work while priorities are stable, and miss when they shift. The September 2025 origin falls just before the shift towards long waiters ahead of the March 2026 interim target.
- List forecasts end 3.5 to 4% off, about as good as naive forecasts. The list is the small difference between two flows of about 21 million a year each, so a 1% flow error moves it 3 to 5%.

### Ranges from past forecast errors

The status quo forecast was rerun from 31 past origins: every two months from December 2016 to February 2019, and from December 2022 to September 2025. Each used only data available then. A power law $\text{sd}(h) = a h^b$ was fitted to the root-mean-square error at each horizon $h = 1..12$ months:

| | At 12 months | Growth with horizon |
|---|---|---|
| Waiting list | 8% | almost linear, $b = 0.93$ |
| 18-week share | 1.7 points | $b = 0.46$ |

The 80% range is ±1.28 sd around any scenario. The "chance of 92% on time" is $1 - \Phi\bigl((0.92 - p)/\text{sd}(h)\bigr)$, which makes a scenario exactly at par an even chance.

An earlier Monte Carlo over parameters was dropped. It treated referral and treatment trends as independent and gave implausible ranges (a list of 3 to 14 million by 2029).

### Unit tests

62 tests cover:

- exact conservation and non-negativity (property-based);
- ageing, capacity use and monotonicity;
- an analytical steady state and Little's law;
- the daily reference model;
- calibration recovery on synthetic data;
- the solver;
- the data contracts (exact reconciliation with published figures in all 132 months, the bank-holiday rules against the GOV.UK feed for 2021 to 2029);
- the app's wording and figures.

---

## 5. Limitations

- **One national queue.** Real capacity cannot move freely between thousands of trust and specialty queues, so the model understates the capacity needed.
- **Demand does not respond to waits.**
- **Priorities:** only today's and 2015-16 patterns are available. Strict treatment in turn is not modelled.
- **Capacity is measured in clock stops.** Follow-ups are not modelled separately.
- **Unreported removals** stay at their recent rate, and partly reflect data quality.
- **Strike and winter effects** rest on a handful of episodes. The strike lever uses NHS England's estimate, which is larger than our own.
- **The independent sector lever** assumes the capacity exists and is used as the NHS uses its own.
