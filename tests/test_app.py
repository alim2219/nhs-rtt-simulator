"""App tests: wording, figures and layout (no browser needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from rtt_sim.app import text
from rtt_sim.config import PROCESSED_DIR

DEADLINE = pd.Timestamp("2029-03-31")
HORIZON = pd.Timestamp("2031-03-31")


def test_verdict_wording() -> None:
    win = text.verdict(0.93, pd.Timestamp("2028-09-30"), DEADLINE, HORIZON, 0.92)
    assert win.status == "good" and "6 months early" in win.detail
    late = text.verdict(0.85, pd.Timestamp("2030-03-31"), DEADLINE, HORIZON, 0.92)
    assert late.status == "warning" and "12 months late" in late.headline
    lose = text.verdict(0.64, None, DEADLINE, HORIZON, 0.92)
    assert lose.status == "critical" and lose.icon == "✗" and "64%" in lose.headline


def test_titles_state_the_finding() -> None:
    assert text.list_title(7.4e6, 8.0e6) == "The waiting list grows to 8.0 million by March 2029"
    assert text.list_title(7.4e6, 4.0e6).startswith("The waiting list falls")
    assert "Only 64%" in text.share_title(0.64, None, 0.92)


@pytest.mark.skipif(not (PROCESSED_DIR / "parameters.parquet").exists(), reason="model not built")
def test_layout_and_main_figure_build() -> None:
    from rtt_sim.analysis.scenario import project
    from rtt_sim.app import data, figures
    from rtt_sim.app.main import build_layout

    assert build_layout() is not None
    ctx = data.load_context()
    pr = project(ctx, [ctx.status_quo()])
    fig = figures.projection_figure(
        data.load_history(),
        pr.frame(),
        pr.frame(),
        None,
        None,
        0.92,
        DEADLINE,
        0.70,
        pd.Timestamp("2027-03-31"),
        ("a", "b"),
    )
    animated = [t for t in fig.data if t.meta == "projection"]
    assert len(animated) == 2
    assert all(isinstance(t.y, tuple | list) for t in animated)  # plain lists, sliceable in JS
