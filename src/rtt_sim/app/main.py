"""The Dash app: layout and callbacks.

Run locally with ``uv run python -m rtt_sim.app``. For a WSGI server, use
``rtt_sim.app.main:server``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from dash import (
    ALL,
    Dash,
    Input,
    Output,
    State,
    clientside_callback,
    ctx,
    dash_table,
    dcc,
    html,
    no_update,
)

from rtt_sim.analysis.scenario import first_month_reaching, project, share_at
from rtt_sim.analysis.solver import SEARCH_RANGES, solve
from rtt_sim.analysis.uncertainty import range_around
from rtt_sim.app import data, figures, text
from rtt_sim.config import (
    CHECKPOINT_DATE,
    CHECKPOINT_SHARE,
    HORIZON_END,
    TARGET_DATE,
    TARGET_SHARE,
)

DEADLINE = pd.Timestamp(TARGET_DATE)
CHECKPOINT = pd.Timestamp(CHECKPOINT_DATE)
HORIZON = pd.Timestamp(HORIZON_END)
PAR_LABELS = {
    "capacity_growth": "NHS elective capacity growth",
    "productivity_growth": "Productivity growth",
    "independent_sector_change": "Independent sector activity",
    "prioritisation": "Treating patients before 18 weeks",
}


# --------------------------------------------------------------------------- helpers


def fastest_year_growth() -> tuple[float, str]:
    """Fastest growth in total clock stops in a financial year since 2008, outside COVID."""
    h = data.load_history()
    stops = (h["completed_admitted"] + h["completed_nonadmitted"]).dropna()
    fy = np.where(stops.index.month >= 4, stops.index.year, stops.index.year - 1)
    totals = stops.groupby(fy).agg(["sum", "size"])
    totals = totals[totals["size"] == 12]["sum"]
    growth = totals.pct_change().drop(index=[2020, 2021], errors="ignore").dropna()
    year = int(growth.idxmax())
    return float(growth.max()), f"{year}/{(year + 1) % 100:02d}"


def _lever_control(spec: data.LeverSpec, value: Any) -> html.Div:
    if spec.is_toggle:
        control = dcc.Checklist(
            id={"type": "lever", "key": spec.key},
            options=[{"label": " " + spec.label, "value": "on"}],
            value=["on"] if value else [],
            className="toggle",
        )
        label = html.Div()
    else:
        marks = {spec.min: f"{spec.min:g}", spec.max: f"{spec.max:g}"}
        if spec.min < 0 < spec.max:
            marks[0] = "0"
        control = dcc.Slider(
            id={"type": "lever", "key": spec.key},
            min=spec.min,
            max=spec.max,
            step=spec.step,
            value=value,
            marks=marks,
            tooltip={"placement": "bottom", "always_visible": False},
            updatemode="mouseup",
        )
        label = html.Div(
            [
                html.Span(spec.label, className="lever-label"),
                html.Span(id={"type": "lever-value", "key": spec.key}, className="lever-value"),
            ],
            className="lever-head",
        )
    return html.Div([label, control, html.P(spec.help, className="lever-help")], className="lever")


def _controls(ctx_: Any) -> html.Div:
    values = data.default_display(ctx_)
    groups: dict[str, list] = {}
    for spec in data.lever_specs():
        groups.setdefault(spec.group, []).append(_lever_control(spec, values[spec.key]))
    best, year = fastest_year_growth()
    blocks = []
    for name, items in groups.items():
        extra = []
        if name == "Capacity":
            extra = [
                html.P(
                    id="stops-readout",
                    className="readout",
                    **{"data-fastest": f"{best:.4f}", "data-year": year},
                )
            ]
        blocks.append(html.Fieldset([html.Legend(name), *items, *extra], className="group"))
    return html.Div(
        [
            html.Div(
                [
                    html.Button("▶ Play the next 4½ years", id="play", className="btn primary"),
                    html.Button("Reset to status quo", id="reset", className="btn"),
                ],
                className="buttons",
            ),
            *blocks,
            html.Fieldset(
                [
                    html.Legend("Find par"),
                    html.P(
                        "The smallest change to one lever that reaches 92% by March 2029, "
                        "holding the others where they are.",
                        className="lever-help",
                    ),
                    dcc.Dropdown(
                        id="par-lever",
                        value="capacity_growth",
                        clearable=False,
                        options=[{"label": v, "value": k} for k, v in PAR_LABELS.items()],
                    ),
                    html.Button("Find par", id="find-par", className="btn"),
                    dcc.Loading(
                        html.Div(id="par-result", className="par-result"),
                        type="dot",
                        color=figures.BLUE,
                    ),
                ],
                className="group",
            ),
        ],
        className="controls",
    )


def _tile(id_: str, label: str) -> html.Div:
    return html.Div(
        [
            html.Div(label, className="tile-label"),
            html.Div(id=id_, className="tile-value"),
            html.Div(id=id_ + "-note", className="tile-note"),
        ],
        className="tile",
    )


def _levels() -> html.Div:
    cards = []
    for p in data.presets():
        cards.append(
            html.Button(
                [
                    html.Div(f"Level {p.level}", className="level-num"),
                    html.Div(p.title, className="level-title"),
                    html.Div(p.blurb, className="level-blurb"),
                ],
                id={"type": "preset", "key": p.key},
                className="level-card",
                n_clicks=0,
            )
        )
    return html.Div(cards, className="levels")


def _simulator(ctx_: Any) -> html.Div:
    return html.Div(
        [
            _levels(),
            html.Div(
                [
                    _controls(ctx_),
                    html.Div(
                        [
                            html.Div(
                                id="banner",
                                className="banner",
                                role="status",
                                **{"aria-live": "polite"},
                            ),
                            html.Div(
                                [
                                    _tile("tile-share", "Within 18 weeks, March 2029"),
                                    _tile("tile-list", "Waiting list, March 2029"),
                                    _tile("tile-hit", "92% first reached"),
                                    _tile("tile-long", "Waiting over a year, March 2029"),
                                    _tile("tile-chance", "Chance of 92% on time"),
                                ],
                                className="tiles",
                            ),
                            dcc.Graph(
                                id="main-chart",
                                config={
                                    "displaylogo": False,
                                    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                                },
                            ),
                            html.Details(
                                [html.Summary("Show the numbers"), html.Div(id="numbers")],
                                className="numbers",
                            ),
                        ],
                        className="results",
                    ),
                ],
                className="sim-grid",
            ),
            dcc.Store(id="full-figure"),
            dcc.Store(id="frame-months"),
            dcc.Store(id="last-run"),
            dcc.Store(id="ghost"),
            dcc.Interval(id="anim", interval=90, disabled=True, n_intervals=0),
        ]
    )


def _trust() -> html.Div:
    tables, scores = data.load_backtests()
    em = data.error_model()
    origins = list(dict.fromkeys(tables["origin"]))
    s = scores.pivot(index="metric", columns="origin", values="value")
    checks = [
        (
            "pass:mechanism_p18",
            "Waiting-time mechanics: 18-week share within 1 point on average",
            "mechanism_p18_mae_pp",
            "{:.2f} points",
        ),
        (
            "pass:mechanism_over52",
            "Waiting-time mechanics: over-52-week count within 15%",
            "mechanism_over52_rel",
            "{:.0%}",
        ),
        (
            "pass:forecast_list_12m",
            "Forecast: waiting list within 3% at the end of the test",
            "forecast_list_rel_12m",
            "{:.1%}",
        ),
        (
            "pass:forecast_p18_12m",
            "Forecast: 18-week share within 2 points at the end",
            "forecast_p18_pp_12m",
            "{:.1f} points",
        ),
        (
            "pass:forecast_beats_naive_p18",
            "Forecast beats both naive forecasts on the 18-week share",
            "forecast_p18_mae_pp",
            "{:.2f} points",
        ),
    ]
    header = [html.Th("Check (pass mark set before testing)")] + [
        html.Th(pd.Timestamp(o).strftime("From %b %Y")) for o in origins
    ]
    rows = []
    for key, label, metric, fmt in checks:
        cells = [html.Td(label)]
        for o in origins:
            ok = bool(s.loc[key, o])
            cells.append(
                html.Td(
                    [
                        html.Span("✓ Pass" if ok else "✗ Fail", className="pass" if ok else "fail"),
                        html.Span(" " + fmt.format(s.loc[metric, o]), className="muted"),
                    ]
                )
            )
        rows.append(html.Tr(cells))
    return html.Div(
        [
            html.H2(
                "The model reproduces waiting times well while NHS priorities stay put, "
                "and misses when they shift"
            ),
            dcc.Markdown(TRUST_TEXT, className="prose"),
            html.Table([html.Thead(html.Tr(header)), html.Tbody(rows)], className="scores"),
            dcc.Graph(
                figure=figures.backtest_figure(tables, origins), config={"displaylogo": False}
            ),
            dcc.Markdown(
                TRUST_NOTES.format(
                    n_origins=em.origins,
                    list12=float(em.list_sd(12)),
                    share12=100 * float(em.share_sd(12)),
                ),
                className="prose",
            ),
        ],
        className="panel",
    )


TRUST_TEXT = """
Each test starts the model from a past month, using **only data available then**, and
compares what it says with what actually happened. The pass marks were written down in the
project plan before any test was run, and they have not been moved.

- **Waiting-time mechanics:** the model is given the actual monthly referrals, treatments and
  removals, so the list size is right by construction. This tests whether it gets the *shape*
  of waits right: who is still waiting, and for how long.
- **Forecast:** the model projects everything itself at the status quo (with strikes as they
  actually happened), against two naive forecasts: no change, and a straight-line trend.
"""

TRUST_NOTES = """
**What the tests show**

1. **From March 2026, under today's priorities, the mechanics pass:** the 18-week share is
   within half a point and long waits within 5%.
2. **From September 2025 they fail.** In the six months before the March 2026 interim target,
   the NHS moved treatment towards people who had waited longer. The 18-week share rose almost
   4 points while the list barely moved. A model calibrated on earlier behaviour could not
   foresee that. This is why the simulator uses the latest three months of priorities.
3. **List forecasts end 3.5 to 4% off in these three tests**, about as good as the naive
   forecasts. The list is the small difference between two large flows (about 21 million
   referrals and 21 million exits a year), so a 1% error in either moves it by 3 to 5%.
4. **The 2018 long-wait figure (346%) looks worse than it is:** fewer than 3,000 people waited
   over a year then, so a few thousand too many is a huge percentage. Since 2024 the same check
   passes.

**Where the shaded range comes from.** The model's status quo forecast was rerun from
{n_origins} past months (2016 to 2019 and 2022 to 2025), each using only data available
then. After a year, the waiting list was off by {list12:.0%} and the 18-week share by
{share12:.1f} points (root mean square). The range on the simulator widens with the
horizon at the same rate as those errors did, and the "chance of 92% on time" comes from
the same errors. A scenario that only just reaches par has about an even chance.

**How to read the simulator, then:** it shows how the list and waits respond to the levers,
under today's way of prioritising patients. It is a tool for comparing choices, not a point
forecast. Treat differences between scenarios as more reliable than any single number.
"""


def _assumptions(ctx_: Any) -> html.Div:
    cal = ctx_.calibration
    f = cal.fits
    sq = ctx_.status_quo()
    best, year = fastest_year_growth()
    rows = [
        (
            "Referral growth (status quo)",
            f"{f['starts'].trend_growth:.1%} a year",
            "Trend in clock starts over the last 36 months",
        ),
        (
            "Admitted treatment growth (status quo)",
            f"{f['admitted'].trend_growth:.1%} a year",
            "Trend over the last 36 months",
        ),
        (
            "Outpatient-type clock stop growth (status quo)",
            f"{f['nonadmitted'].trend_growth:.1%} a year",
            "Trend over the last 36 months",
        ),
        (
            "Capacity growth (status quo)",
            f"{sq.capacity_growth:.1%} a year",
            "Set so capacity and productivity together reproduce the clock-stop trend",
        ),
        (
            "Productivity growth (status quo)",
            f"{sq.productivity_growth:.1%} a year",
            "NHS England's minimum ambition (Medium Term Planning Framework)",
        ),
        (
            "Independent sector share of clock stops",
            f"{cal.independent_share['admitted']:.0%} admitted, "
            f"{cal.independent_share['nonadmitted']:.0%} outpatient-type",
            "Last 12 months, providers classified by the NHS Organisation Data Service",
        ),
        (
            "Treatment lost per appointment rescheduled by a strike",
            f"{ctx_.strike_loss_per_rescheduled:.2f}",
            "NHS England's estimate that strikes added 140,000 to the list (Jul 2023 to Feb 2024)",
        ),
        (
            "Appointments rescheduled per strike day",
            f"{cal.rescheduled_per_strike_day:,.0f}",
            "Average of the 2025-26 resident doctors' strikes",
        ),
        (
            "Severe winter shortfall",
            f"{f['admitted'].winter_shortfall:.1%} admitted, "
            f"{f['nonadmitted'].winter_shortfall:.1%} outpatient-type",
            "Worst December to February since 2015, outside COVID, against a normal winter",
        ),
        (
            "Fastest clock-stop growth in a year since 2008",
            f"{best:.1%} ({year})",
            "For judging whether a scenario is realistic",
        ),
        (
            "Priorities (who gets treated first)",
            f"The three months to {cal.train_end:%B %Y}",
            "Treatment rates by weeks waited, held at their latest pattern",
        ),
        (
            "Priorities when the standard was met",
            "October 2015 to March 2016",
            "The 100% end of the priorities lever",
        ),
    ]
    table = html.Table(
        [
            html.Thead(html.Tr([html.Th("Assumption"), html.Th("Value"), html.Th("Basis")])),
            html.Tbody([html.Tr([html.Td(a), html.Td(v), html.Td(b)]) for a, v, b in rows]),
        ],
        className="scores",
    )
    return html.Div(
        [
            html.H2("The simulator rests on a few clear assumptions"),
            dcc.Markdown(ASSUMPTIONS_TEXT, className="prose"),
            table,
            dcc.Markdown(LIMITS_TEXT, className="prose"),
        ],
        className="panel",
    )


ASSUMPTIONS_TEXT = """
**How it works.** The waiting list is a queue. Each week, new referrals join it, everyone
already waiting gets a week older, and three things take people off: treatment in hospital,
other clock stops (treated in outpatients, discharged, or a decision not to treat), and
removals that are never reported as a clock stop. How many are treated is set by NHS capacity.
Who is treated first follows the pattern seen in the data. The model tracks every week of
waiting from 0 to 104, so it can say how many are waiting under 18 weeks, not only how many
are waiting.

Every number below comes from the calibration code or a published source.
"""

LIMITS_TEXT = """
**Limitations, in plain English**

- **One national queue.** In reality there are thousands of separate queues (each hospital
  and specialty), and spare capacity in one cannot treat patients in another. So **the
  simulator is optimistic about how much capacity is needed.** This is the most important
  caveat.
- **Demand does not react** to waiting times. In reality some patients go private and some
  referrals are not made when waits are long.
- **Priorities follow one of two measured patterns.** The priorities lever blends today's
  pattern with the 2015-16 one. Other ways of prioritising, such as strict treatment in turn,
  are not modelled. The 2025-26 improvement came partly from a shift in priorities.
- **Capacity is counted in clock stops.** Follow-up appointments, which use capacity without
  stopping clocks, are not modelled separately.
- **Unreported removals stay at their recent rate.** Part of that rate reflects data quality
  rather than patients really leaving the list.
- **Strike and winter effects come from a handful of episodes.** Our own regression finds a
  smaller strike effect than NHS England's (about 0.05 to 0.08 hospital treatments lost per
  rescheduled appointment), so the simulator uses the published, larger figure.
- **The independent sector lever** assumes the extra capacity exists and is used the way the
  NHS uses its own.
"""


def _about() -> html.Div:
    rounds = data.load_rounds()
    meta = pd.read_parquet(data.PROCESSED_DIR / "model_meta.parquet").iloc[0]
    return html.Div(
        [
            html.H2("Built entirely from official statistics"),
            dcc.Markdown(
                ABOUT_TEXT.format(
                    train_end=pd.Timestamp(meta["train_end"]).strftime("%B %Y"),
                    built=meta["built"],
                    rounds=len(rounds),
                ),
                className="prose",
            ),
        ],
        className="panel",
    )


ABOUT_TEXT = """
- **Waiting list and flows:** NHS England, Referral to Treatment waiting times statistics
  (Accredited Official Statistics), monthly from October 2015 to **{train_end}**: the national
  time series, and all 132 monthly full extracts for the distribution of waits. The pipeline
  reproduces the published England figures exactly in every month.
- **Targets:** NHS England, Medium Term Planning Framework 2026/27 to 2028/29: 92% within
  18 weeks by March 2029, with an interim 70% by March 2027.
- **Strikes:** {rounds} rounds of industrial action from December 2022 to April 2026, from NHS
  England's published data on rescheduled activity.
- **Bank holidays:** GOV.UK. **Provider types:** NHS Organisation Data Service.

All data is published under the Open Government Licence v3.0. Model built {built}. Full source
list, with links, in `SOURCES.md`; method in `METHODOLOGY.md`.
"""


def build_layout() -> html.Div:
    """The whole page."""
    ctx_ = data.load_context()
    return html.Div(
        [
            html.Header(
                [
                    html.H1("Can the NHS get waiting times back to 18 weeks?"),
                    html.P(
                        "Pull the levers and watch the waiting list respond over the next "
                        "4½ years. A simulator of the NHS England referral to treatment "
                        "waiting list, calibrated to official statistics to "
                        f"{ctx_.calibration.train_end:%B %Y}.",
                        className="lede",
                    ),
                ],
                className="header",
            ),
            dcc.Tabs(
                [
                    dcc.Tab(_simulator(ctx_), label="Simulator", value="sim"),
                    dcc.Tab(_trust(), label="Can you trust this model?", value="trust"),
                    dcc.Tab(
                        _assumptions(ctx_), label="Assumptions and limitations", value="assumptions"
                    ),
                    dcc.Tab(_about(), label="About the data", value="about"),
                ],
                value="sim",
                className="tabs",
            ),
            html.Footer(
                "Portfolio project. Not an official NHS England or government product.",
                className="footer",
            ),
        ],
        className="page",
    )


# --------------------------------------------------------------------------- callbacks


def _values_from_inputs(values: list[Any], ids: list[dict]) -> dict[str, Any]:
    out = {}
    for v, i in zip(values, ids, strict=True):
        out[i["key"]] = bool(v) if isinstance(v, list) else v
    return out


def register_callbacks(app: Dash) -> None:
    """Wire up the interactions."""

    @app.callback(
        Output({"type": "lever", "key": ALL}, "value"),
        Output("par-result", "children", allow_duplicate=True),
        Input({"type": "preset", "key": ALL}, "n_clicks"),
        Input("reset", "n_clicks"),
        State({"type": "lever", "key": ALL}, "id"),
        prevent_initial_call=True,
    )
    def apply_preset(_clicks, _reset, ids):
        ctx_ = data.load_context()
        trig = ctx.triggered_id
        key = trig["key"] if isinstance(trig, dict) else "status_quo"
        preset = next(p for p in data.presets() if p.key == key)
        values = data.preset_display(ctx_, preset)
        par = no_update
        if preset.solve:
            res = data.preset_solutions().get(preset.key)
            if res is None:  # not precomputed for this calibration: solve now
                lo, hi = SEARCH_RANGES[preset.solve]
                res = solve(
                    ctx_,
                    data.levers_from_display(values),
                    preset.solve,
                    TARGET_SHARE,
                    DEADLINE,
                    lo,
                    hi,
                )
            if res.reachable and res.value is not None:
                spec = next(s for s in data.lever_specs() if s.key == preset.solve)
                shown = math.ceil(100 * res.value / spec.step) * spec.step
                values[preset.solve] = min(shown, spec.max)
                par = _par_text(preset.solve, res)
        out = []
        for i in ids:
            v = values[i["key"]]
            out.append((["on"] if v else []) if i["key"] == "severe_winter" else v)
        return out, par

    @app.callback(
        Output("main-chart", "figure"),
        Output("full-figure", "data"),
        Output("frame-months", "data"),
        Output("banner", "children"),
        Output("banner", "className"),
        Output("tile-share", "children"),
        Output("tile-share-note", "children"),
        Output("tile-list", "children"),
        Output("tile-list-note", "children"),
        Output("tile-hit", "children"),
        Output("tile-hit-note", "children"),
        Output("tile-long", "children"),
        Output("tile-long-note", "children"),
        Output("tile-chance", "children"),
        Output("tile-chance-note", "children"),
        Output("numbers", "children"),
        Output("last-run", "data"),
        Output("ghost", "data"),
        Output({"type": "lever-value", "key": ALL}, "children"),
        Output("stops-readout", "children"),
        Input({"type": "lever", "key": ALL}, "value"),
        State({"type": "lever", "key": ALL}, "id"),
        State({"type": "lever-value", "key": ALL}, "id"),
        State("last-run", "data"),
        State("ghost", "data"),
    )
    def run_scenario(values, ids, value_ids, last_run, ghost):
        ctx_ = data.load_context()
        shown = _values_from_inputs(values, ids)
        levers = data.levers_from_display(shown)
        pr = project(ctx_, [levers])
        scen, base = pr.frame(0), data.status_quo_projection()
        hist = data.load_history()

        share = float(share_at(pr, DEADLINE)[0])
        hit = first_month_reaching(pr, TARGET_SHARE, 0)
        v = text.verdict(share, hit, DEADLINE, HORIZON, TARGET_SHARE)
        at = scen.loc[DEADLINE]
        now = hist["waiting_list"].iloc[-1]
        titles = (
            text.share_title(share, hit, TARGET_SHARE),
            text.list_title(now, at["waiting_list"]),
        )

        changed = last_run is not None and last_run.get("levers") != shown
        new_ghost = last_run if changed else ghost
        ghost_df = pd.DataFrame(new_ghost["frame"]).set_index("month_end") if new_ghost else None
        if ghost_df is not None:
            ghost_df.index = pd.to_datetime(ghost_df.index)

        rng = range_around(
            scen, data.error_model(), ctx_.calibration.train_end, DEADLINE, TARGET_SHARE
        )
        fig = figures.projection_figure(
            hist,
            scen,
            base,
            ghost_df,
            rng,
            TARGET_SHARE,
            DEADLINE,
            CHECKPOINT_SHARE,
            CHECKPOINT,
            titles,
        )
        months = [hist.index[-1].isoformat()] + [m.isoformat() for m in scen.index]

        checkpoint = float(share_at(pr, CHECKPOINT)[0])
        banner = [
            html.Span(v.icon, className="banner-icon", **{"aria-hidden": "true"}),
            html.Div(
                [
                    html.Div(v.headline, className="banner-head"),
                    html.Div(v.detail, className="banner-detail"),
                    html.Div(
                        text.checkpoint_line(checkpoint, CHECKPOINT_SHARE),
                        className="banner-detail",
                    ),
                ]
            ),
        ]
        sq_share = float(base.loc[DEADLINE, "within_18w_share"])
        delta = 100 * (share - sq_share)
        share_note = (
            "Same as status quo" if abs(delta) < 0.05 else f"{delta:+.1f} points against status quo"
        )
        list_note = f"Now {text.millions(now)}"
        hit_value = text.month_name(hit) if hit is not None else "Not by 2031"
        hit_note = (
            "On time"
            if hit is not None and hit <= DEADLINE
            else "After the deadline"
            if hit is not None
            else "Keep pulling levers"
        )
        long_now = hist["over_52w"].iloc[-1]

        frame = scen.reset_index()
        frame["month_end"] = frame["month_end"].astype(str)
        run = {
            "levers": shown,
            "frame": frame[["month_end", "within_18w_share", "waiting_list"]].to_dict("list"),
        }

        readouts = [_readout(shown[i["key"]], i["key"]) for i in value_ids]
        growth = (1 + levers.capacity_growth) * (1 + levers.productivity_growth) - 1
        best, year = fastest_year_growth()
        readout = (
            f"Together: treatment capacity grows {growth:.1%} a year. "
            f"The fastest year since 2008 was {best:.1%} ({year})."
        )

        return (
            fig,
            fig.to_plotly_json(),
            months,
            banner,
            f"banner {v.status}",
            f"{share:.0%}",
            share_note,
            text.millions(at["waiting_list"]),
            list_note,
            hit_value,
            hit_note,
            f"{at['over_52w']:,.0f}",
            f"Now {long_now:,.0f}",
            _chance(rng.chance_of_target),
            "From past forecast errors",
            _numbers_table(scen),
            run,
            new_ghost,
            readouts,
            readout,
        )

    @app.callback(
        Output("par-result", "children"),
        Input("find-par", "n_clicks"),
        State("par-lever", "value"),
        State({"type": "lever", "key": ALL}, "value"),
        State({"type": "lever", "key": ALL}, "id"),
        prevent_initial_call=True,
    )
    def find_par(_n, lever, values, ids):
        ctx_ = data.load_context()
        levers = data.levers_from_display(_values_from_inputs(values, ids))
        lo, hi = SEARCH_RANGES[lever]
        return _par_text(lever, solve(ctx_, levers, lever, TARGET_SHARE, DEADLINE, lo, hi))

    clientside_callback(
        """
        function(n) {
            if (!n) { return [window.dash_clientside.no_update, window.dash_clientside.no_update]; }
            return [0, false];
        }
        """,
        Output("anim", "n_intervals"),
        Output("anim", "disabled"),
        Input("play", "n_clicks"),
        prevent_initial_call=True,
    )

    clientside_callback(
        """
        function(k, full, months) {
            const nu = window.dash_clientside.no_update;
            if (!full || !months) { return [nu, true]; }
            const i = Math.min(k, months.length - 1);
            const cutoff = months[i];
            const fig = JSON.parse(JSON.stringify(full));
            fig.data.forEach(function(t) {
                if (t.meta === 'projection' && t.x) {
                    const keep = t.x.map(function(x) { return String(x) <= cutoff; });
                    t.x = t.x.filter(function(_, j) { return keep[j]; });
                    t.y = t.y.filter(function(_, j) { return keep[j]; });
                }
            });
            if (i < months.length - 1) {
                fig.layout.annotations = (fig.layout.annotations || []).filter(function(a) {
                    return !(a.text && a.text.indexOf('<b>') === 0);
                });
            }
            return [fig, i >= months.length - 1];
        }
        """,
        Output("main-chart", "figure", allow_duplicate=True),
        Output("anim", "disabled", allow_duplicate=True),
        Input("anim", "n_intervals"),
        State("full-figure", "data"),
        State("frame-months", "data"),
        prevent_initial_call=True,
    )


def _chance(p: float) -> str:
    if p < 0.01:
        return "Under 1%"
    if p > 0.99:
        return "Over 99%"
    return f"{p:.0%}"


def _readout(value: float, key: str) -> str:
    spec = next(s for s in data.lever_specs() if s.key == key)
    if spec.unit == "% change":
        return f"{value:+g}%"
    if spec.unit == "% a year":
        return f"{value:g}% a year"
    if spec.unit == "%":
        return f"{value:g}%"
    return f"{value:g} {spec.unit}"


def _par_text(lever: str, res: Any) -> list:
    label = PAR_LABELS[lever]
    if not res.reachable:
        unit = "%" if lever != "independent_sector_change" else "% more"
        return [
            html.Strong("Out of reach with this lever alone. "),
            f"Even at {100 * res.best_value:.0f}{unit}, the 18-week share reaches only "
            f"{res.share_at_deadline:.0%} by March 2029.",
        ]
    if lever == "independent_sector_change":
        return [
            html.Strong(f"Par: {100 * res.value:+.0f}% independent sector activity"),
            f" reaches {res.share_at_deadline:.0%} by March 2029.",
        ]
    if lever == "prioritisation":
        return [
            html.Strong(f"Par: {100 * res.value:.0f}% of the way to 2015-16 priorities"),
            f" reaches {res.share_at_deadline:.0%} by March 2029.",
        ]
    return [
        html.Strong(f"Par: {label} of {100 * res.value:.1f}% a year"),
        f" reaches {res.share_at_deadline:.0%} by March 2029.",
    ]


def _numbers_table(scen: pd.DataFrame) -> dash_table.DataTable:
    t = scen.reset_index()
    rows = [
        {
            "Month": m.strftime("%b %Y"),
            "Within 18 weeks": f"{s:.1%}",
            "Waiting list": f"{w:,.0f}",
            "Over 52 weeks": f"{o:,.0f}",
            "Median wait (weeks)": f"{md:.1f}",
            "Referrals": f"{st:,.0f}",
            "Treated or discharged": f"{a + n:,.0f}",
        }
        for m, s, w, o, md, st, a, n in zip(
            t["month_end"],
            t["within_18w_share"],
            t["waiting_list"],
            t["over_52w"],
            t["median_wait"],
            t["starts"],
            t["admitted"],
            t["nonadmitted"],
            strict=True,
        )
    ]
    return dash_table.DataTable(
        data=rows,
        columns=[{"name": c, "id": c} for c in rows[0]],
        page_size=12,
        style_as_list_view=True,
        style_header={"fontWeight": "600", "backgroundColor": figures.SURFACE},
        style_cell={
            "fontFamily": figures.FONT,
            "padding": "6px 10px",
            "textAlign": "right",
            "fontVariantNumeric": "tabular-nums",
        },
        style_cell_conditional=[{"if": {"column_id": "Month"}, "textAlign": "left"}],
    )


def create_app() -> Dash:
    """Build the Dash app."""
    app = Dash(__name__, title="NHS waiting list simulator", suppress_callback_exceptions=False)
    app.layout = build_layout
    register_callbacks(app)
    return app


app = create_app()
server = app.server
