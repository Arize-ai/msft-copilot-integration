"""Kept so existing instructions keep working; the script is now ``import_file.py``.

It exports to every configured target (Dynatrace, Arize AX, generic OTLP), not only Arize.
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("import_file.py")), run_name="__main__")
