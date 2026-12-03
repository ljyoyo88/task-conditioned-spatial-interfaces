"""Make the archived evaluation launchers importable by the unit tests.

The launchers lived at the repository root during the experiments; they now
sit in evaluation/launchers/ but are otherwise unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "evaluation" / "launchers"))
