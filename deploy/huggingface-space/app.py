"""Hugging Face Space entry point: runs the unchanged ``scripts/app.py`` from this folder."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
runpy.run_path(str(ROOT / "scripts" / "app.py"), run_name="__main__")
