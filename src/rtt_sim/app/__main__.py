"""Run the app locally: ``uv run python -m rtt_sim.app [--port 8050]``."""

from __future__ import annotations

import argparse
import os

from rtt_sim.app.main import app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m rtt_sim.app")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8050")))
    args = parser.parse_args()
    app.run(debug=False, port=args.port)
