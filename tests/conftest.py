"""Makes every part of the project importable in the tests (pytest reads this file first)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = ["DR_Classification", os.path.join("DR_Classification", "training"), "Quality_Gate", "Explainability",
           "Backend_API", "experiments", "tests"]
for folder in reversed(FOLDERS):
    path = os.path.join(ROOT, folder)
    if path not in sys.path:
        sys.path.insert(0, path)
