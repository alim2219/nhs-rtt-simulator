# NHS waiting list simulator

Portfolio project for a No10 Data Science (10DS) application. An interactive stock-and-flow simulator of the NHS England referral to treatment (RTT) waiting list: users change levers and watch the list and the 18-week percentage respond over 3 to 5 years. It should feel like a well-designed game and stay analytically sound.

**State:** Phase 1 (sources and plan) is done. Read [PLAN.md](PLAN.md) before doing anything else. Build only the phase the owner has approved, and stop at that phase's "done when" line for review.

# Project standards

- Python 3.12, managed with uv. Plotly Dash for UI.
- Structure: src/<package>/ (pipeline, analysis, app), tests/, data/raw, data/processed, notebooks/ (exploration only).
- Pipeline code is separate from app code. App reads only from data/processed (parquet).
- Validate every dataset with pandera schemas. Fail loudly on bad data.
- Type hints, docstrings, ruff for lint and format, pytest for tests. Aim for meaningful tests, not coverage padding.
- Never invent data sources or URLs. Find the official source, verify it works, record it in SOURCES.md with publisher, URL, licence and update frequency.
- British English in all UI text and docs.
- Audience is senior civil servants and ministers: charts must be clean, titled with the finding (not the metric), and readable in 5 seconds.
- Before large changes, propose a plan and wait for approval.

# Project-specific rules

- Model logic lives in `src/rtt_sim/analysis/`. It is pure Python: no file or network I/O, no Dash imports. A test enforces this.
- Every model change keeps the flow-conservation tests passing: list change = clock starts − clock stops − unreported removals, exactly.
- Parameters come from calibration code, never typed in by hand. The calibration step writes them to `data/processed/`.
- Every number shown in the app traces back to a source in SOURCES.md or a calibrated parameter.
