"""Project paths and constants shared by the pipeline and the app.

This module holds no logic, so the pure model code can import its constants
(for example the target values) without pulling in any I/O.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

#: First month with clock-start (new RTT period) data, so the full flow balance exists.
FIRST_FLOW_MONTH = date(2015, 10, 1)

#: Number of one-week wait bands published from April 2021: 0-1 ... 103-104, then 104+.
N_BANDS = 105

#: Before April 2021 the top band is "52 weeks or more", giving 53 bands.
N_BANDS_PRE_2021 = 53

#: The constitutional standard: share of incomplete pathways waiting 18 weeks or less.
TARGET_SHARE = 0.92
TARGET_DATE = date(2029, 3, 31)

#: Interim 2026/27 national target (Medium Term Planning Framework, October 2025).
CHECKPOINT_SHARE = 0.70
CHECKPOINT_DATE = date(2027, 3, 31)

#: Projection horizon end (last month end simulated).
HORIZON_END = date(2031, 3, 31)

#: Identifies this pipeline to the publishers' web servers.
USER_AGENT = "nhs-rtt-simulator data pipeline (open-source research project)"
