"""TBRGS GUI. Run from Assignment_2B: streamlit run gui/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the folder holding Assignment_2B, for `Assignment_2B.core` imports

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    try:
        from ui import render
    finally:
        sys.path.pop(0)
    render()
