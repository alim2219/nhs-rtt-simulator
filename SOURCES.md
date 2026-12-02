# Sources

Every dataset and target the simulator uses is listed here. Each was checked on **2 December 2026**: the page loaded, the file downloaded and opened, and the figures quoted were read from the file itself.

All sources are published under the **Open Government Licence v3.0** (OGL), which allows reuse with attribution. The licence statement was checked on each publisher's site: the NHS England statistics and industrial action pages, the GOV.UK footer, and the NHS Organisation Data Service page ("ODS data is published under Open Government Licence").

---

## 1. RTT national time series: the calibration backbone

| Field | Detail |
|---|---|
| Publisher | NHS England (Accredited Official Statistics) |
| Landing page | https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/ |
| Year page (current) | https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/rtt-data-2026-27/ |
| File | "RTT Overview Timeseries Including Estimates for Missing Trusts" (xlsx, 143 KB, one sheet `Full Time Series`). Latest verified: [Sep26 file](https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/11/RTT-Overview-Timeseries-Including-Estimates-for-Missing-Trusts-Sep26-XLS-140K-ojyW5x.xlsx) |
| Coverage | England, commissioner basis, monthly from April 2007 to September 2026 |
| Licence | OGL v3.0 |
| Update frequency | Monthly. A month's data appears about six weeks after it ends (September 2026 data was published in November 2026). Past months are revised about every six months; December 2025 and March 2026 were revised on 9 July 2026. |

**Columns the model needs.** All are available "with estimates for missing data", which fills gaps where a trust didn't submit:

| Flow or stock | Column group | From |
|---|---|---|
| Waiting list (stock) | Incomplete RTT pathways: `Total waiting (mil)` (holds whole numbers despite the name) | Aug 2007 |
| 18-week performance | Incomplete: `% within 18 weeks`, plus `92nd percentile (weeks)` | Aug 2007 |
| Long waits | Incomplete: `No. > 52 / 65 / 78 / 104 weeks` | > 104 weeks from Apr 2021 |
| Clock starts (inflow) | `New RTT periods` | **Oct 2015** |
| Clock stops (outflow) | `Completed admitted (unadjusted)` and `Completed non-admitted`: `No. of pathways (all)` | Aug 2007 |
| Unreported removals (outflow) | `Derived unreported completed pathways and removals` | Oct 2015 |

**Flow identity verified.** With the "with estimates" columns, the change in the list equals clock starts − completed pathways − unreported removals in every month from November 2015 to September 2026. The largest residual was about 10⁻⁹ pathways. This is by construction: footnote 12 says unreported removals are *derived* as the balancing item. Two consequences:

- The model's conservation tests can be checked against published data, not only against the model itself.
- Unreported removals are a residual. They include genuine removals (validation, patients no longer needing treatment) and data-quality effects (clock stops reported late, unreported additions). NHS England is running a data-quality improvement cycle on them in summer and autumn 2026 ([developments page](https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/statistical-work-areas-referral-to-treatment-rtt-waiting-times-developments/)).

**Latest values (September 2026, with estimates for missing trusts)**

| Measure | Value |
|---|---|
| Waiting list | 7,375,866 pathways (peak 7,768,573 in September 2023) |
| Within 18 weeks | 65.8% (median wait 12.2 weeks; 92nd percentile 37.7 weeks, against a standard of 18) |
| Over 52 weeks | 116,353 (1.6% of the list) |
| Last 12 months (Oct 2025 to Sep 2026), monthly averages | Clock starts 1.83m. Exits 1.83m: admitted clock stops 307,000, non-admitted clock stops 1.26m, unreported removals 268,000. |
| Interim target | March 2026 was 65.3%, so the 65% milestone was met. |
| When 92% was last met | February 2016 on the reported basis (92.1%); September 2015 on the "with estimates" basis (92.3%). |

**Caveats the pipeline must handle**

- The February 2024 row's month cell is the text `'* Feb-24'`, not a date. A naive date filter silently drops that month and breaks the flow identity for it.
- From February 2024, community service pathways are no longer reported in RTT (footnote 11). This causes a level shift, so calibration needs a dummy for it.
- April 2013: consultant-led sexual health services left RTT (footnote 9). This is before our calibration window.
- Clock-start data begins in October 2015, so the model's full flow balance can't be calibrated before then.
- The sheet ends with footnotes and placeholder rows for future months up to March 2027. The parser must drop both.

---

## 2. RTT monthly full extract: the waiting-time distribution

| Field | Detail |
|---|---|
| Publisher | NHS England (Accredited Official Statistics) |
| Where | Each financial-year page (`rtt-data-YYYY-YY/`), link text "Full CSV data file <Mon><YY>" (sometimes with "revised") |
| Latest verified | [Full CSV data file Sep26](https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/11/Full-CSV-data-file-Sep26-ZIP-3M-ojyW5x.zip): a 3.5 MB zip holding one 83 MB CSV, `20260930-RTT-September-2026-full-extract.csv` |
| Structure | 183,346 rows × 121 columns. One row per provider × commissioner × treatment function × part type. Part types: `Part_1A` (completed admitted), `Part_1B` (completed non-admitted), `Part_2` (incomplete), `Part_2A` (incomplete with a decision to admit), `Part_3` (new RTT periods, total only, no wait bands). Treatment function `C_999` is the all-specialty total. |
| Wait bands | 105 one-week bands: `Gt 00 To 01 Weeks SUM 1` … `Gt 103 To 104 Weeks SUM 1`, then `Gt 104 Weeks SUM 1`. Before April 2021 the top band is 52+ weeks. |
| History | Full CSV files are on every year page from 2015-16 to 2026-27. Checked: 2015-16, 2016-17, 2019-20, 2022-23 and 2026-27. Each is 2 to 4 MB zipped, so October 2015 to September 2026 is about 132 files and about 0.45 GB. Raw files stay out of git. |
| Licence and frequency | OGL v3.0. Monthly, same day as the time series. |

**Checks done on the September 2026 file**

- Summing bands 0 to 17 of the national incomplete distribution gives 65.85% within 18 weeks, matching the published figure. So "within 18 weeks" means the first 18 one-week bands.
- **Reconciliation (solved in Phase 2):** the national incomplete total in this file is 7,104,965, 0.43% above the published England figure of 7,074,324. The difference is exactly the rows with commissioner code `NONC` (pathways commissioned outside England). The [RTT user guidance](https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/rtt-statistics-user-guidance/) says "NONC pathways are excluded from all published outputs apart from the raw data CSV file". With them filtered out, the pipeline reproduces the published England waiting list and 18-week share **exactly in all 132 months** from October 2015 to September 2026 (`data/processed/reconciliation.parquet`, enforced by a test).
- **Four layouts.** 2015-16 files start with a multi-line quoted preamble and use `RTT Part Name` with upper-case codes; they carry only parts 1A, 1B and 2 (no decision-to-admit list or clock starts). The July 2016 file alone puts the function code in a column called `Treatment Function Name` and drops the trailing " 1" from band names. Later files use `RTT Part Type`, sometimes behind a byte-order mark. The parser finds the header by its content and handles all four.
- **Bank-holiday footprints.** The incomplete distribution dips in exactly the bands whose clock-start week contained a 2026 bank holiday: 4 to 5 weeks (31 August), 18 to 19 weeks (25 May), 21 to 22 weeks (4 May) and 25 to 26 weeks (Good Friday and Easter Monday, the deepest dip: 65,000 against about 100,000 in the neighbouring bands). Holiday dates were checked against the GOV.UK feed in section 5.

---

## 3. Targets

| Target | Value | Deadline | Source |
|---|---|---|---|
| Constitutional standard | **92%** of patients waiting 18 weeks or less | End of 2028/29 (31 March 2029) | NHS England, [Medium Term Planning Framework 2026/27 to 2028/29](https://www.england.nhs.uk/long-read/medium-term-planning-framework-delivering-change-together-2026-27-to-2028-29/) (October 2025): "deliver 92% 18-week referral to treatment by the end of 2028/29" |
| Interim (2026/27) | **70%** nationally. Each trust improves by at least 7 percentage points or reaches 65%, whichever is greater. | March 2027 | Same framework, success measures table |
| Productivity ambition | "the 2% annual productivity ambition, as a minimum". The framework adds: "In 2024/25, acute hospital productivity grew by 2.7%". | Annual | Same framework |
| Earlier interim (passed) | 65% | March 2026 | 2025/26 planning guidance. Met: 65.3%. |

The framework sets no number for the size of the waiting list. The simulator's win condition is therefore the 18-week percentage. List size is shown, but not scored against an invented target.

---

## 4. Industrial action

| Field | Detail |
|---|---|
| Publisher | NHS England |
| Page | https://www.england.nhs.uk/publication/preparedness-for-potential-industrial-action-in-the-nhs/ ("information resources ... during 2024, 2025 and 2026") |
| Files | One workbook per round of action, each with sheets `Workforce` (staff absent, by day) and `Rescheduled` (elective inpatient procedures and outpatient appointments rescheduled, by day), for England, regions and trusts. Rounds with files: January 2024, February 2024, June to July 2024, July 2025, November 2025, December 2025, April 2026. Latest verified: [workforce-and-rescheduled-sitrep-may-26.xlsx](https://www.england.nhs.uk/wp-content/uploads/2022/11/workforce-and-rescheduled-sitrep-may-26.xlsx) (49 KB, published 14 May 2026, covering 7 to 12 April 2026) |
| 2022 and 2023 rounds | NHS England press releases, letters and long-reads, plus the per-round workbooks, which are still live at `england.nhs.uk/wp-content/uploads/2022/11/...`. Older pages are linked from the National Archives copy of the publication page. |
| Compiled calendar | `config/industrial_action.yaml`: 27 rounds from December 2022 to April 2026, each with dates, scope (national or local), rescheduled activity, a source URL and the data workbook URL. Joint action by consultants and junior doctors in September and October 2023 is merged into one row each, so their totals are not double-counted. Ambulance-only strikes are excluded. Summed workbook totals match NHS England's own running totals (for example 1,015,067 by September 2023), so no round from 2022 to 2024 is missing. |
| Latest status | A round on 7 to 13 April 2026 went ahead. The round planned for 15 to 19 June 2026 was suspended on 13 June 2026 while the BMA balloted members on a deal ([NHS England update](https://www.england.nhs.uk/long-read/update-on-planned-bma-resident-doctor-industrial-action-13-june-2026/)). I have **not** checked the ballot result. |
| Licence and frequency | OGL v3.0. Published after each round. |

**What we use it for:** the strike calendar (days of action per month) and a cross-check on the model's estimate of clock stops lost per strike day.

**Independent benchmark for that estimate:** a [GOV.UK press release](https://www.gov.uk/government/news/half-a-million-appointments-and-operations-saved-by-ending-resident-doctor-strikes) (3 April 2025) says 507,000 appointments and operations were rescheduled between July 2023 and February 2024, and that "NHS England analysis" showed this added 140,000 to the waiting list.

**Caveats:** rescheduled counts include follow-up appointments, which don't stop RTT clocks. Some trusts submitted nil returns, especially in 2023. The counts are a ceiling on lost clock stops, not a measure of them.

---

## 5. Working-day calendar

| Field | Detail |
|---|---|
| Publisher | GOV.UK (Government Digital Service) |
| URL | https://www.gov.uk/bank-holidays.json (JSON, 20 KB; division `england-and-wales`) |
| Coverage | 1 January 2021 to 26 December 2029 |
| Licence and frequency | OGL v3.0. Updated when holidays are announced. |
| Use | Spreads monthly flows across days and weeks, and explains the bank-holiday dips in section 2. |

**Gap:** calibration needs 2015 to 2020, and the projection runs to 2031. Outside the feed's range, the pipeline generates holidays from the standard England and Wales rules, plus the one special case before 2021 (VE Day, moved to 8 May 2020). A test checks that the generator matches the GOV.UK feed exactly for 2021 to 2029, after excluding the listed one-off days (2022 Platinum Jubilee, 2022 State Funeral, 2023 Coronation).

---

## 6. Provider type: independent sector share

| Field | Detail |
|---|---|
| Publisher | NHS England, Organisation Data Service (ODS) |
| API | `https://directory.spineservices.nhs.uk/ORD/2-0-0/organisations/<code>` (JSON). Role codes come from `.../ORD/2-0-0/roles`. |
| Verified | `NT204` (Nuffield Health, Brentwood Hospital) returns primary role `RO176`, "INDEPENDENT SECTOR H/C PROVIDER SITE". Other relevant roles: `RO172` independent sector healthcare provider, `RO197` NHS trust, `RO57` foundation trust. |
| Licence | OGL ("ODS data is published under Open Government Licence and is therefore available for all to use", [ODS page](https://digital.nhs.uk/services/organisation-data-service)) |
| Use | Labels each provider in the full extract as NHS or independent sector, which gives the baseline independent sector share for that lever. |

**Classification (Phase 2).** Of the 691 provider codes in the extracts since October 2015, codes starting with "R" are NHS trusts (no lookup needed). The rest were looked up in ODS: 478 have an independent sector role (`RO172`/`RO176`), and 3 have neither role. ODS gives non-NHS community providers such as social enterprises the independent sector role too, so "independent sector" here means "non-NHS provider". Over October 2025 to September 2026, independent providers delivered about 10% of reported clock stops.

---

## Considered and not used (for now)

| Source | Why not |
|---|---|
| Waiting List Minimum Data Set (WLMDS) weekly management information ([page](https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/wlmds/)) | Management information, "subject to less validation than the monthly official RTT statistics". It could support weekly calibration later. |
| Trust-level and specialty breakdowns (in the full extract) | The model is national. Specialty queues are a possible extension (PLAN.md, section 2.6). |
| RTT interactive dashboard | A presentation of the same figures; no extra data. |
| Recovery of elective activity management information | Not examined in Phase 1. It might help separate capacity from productivity later. |
