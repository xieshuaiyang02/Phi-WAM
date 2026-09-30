#!/usr/bin/env python3
"""Compatibility entry point for the canonical Phi-WAM RoboTwin converter."""

import runpy
from pathlib import Path


if __name__ == "__main__":
    canonical = Path(__file__).resolve().parents[3] / "experiments" / "robot" / "robotwin" / "process_robotwin_data.py"
    runpy.run_path(str(canonical), run_name="__main__")
