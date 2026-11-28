"""Location of the optional Markdown report that some scripts update.

Several plotting and analysis scripts can write a section into a Markdown report and copy
their figures next to it. The report is optional: by default it is ``report/report.md`` in
the repository, and the environment variables ``THESIS_REPORT`` and ``THESIS_REPORT_IMAGES``
move it elsewhere. When the report file does not exist the scripts still write their figures
and tables under ``experiments/`` and skip the report update.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(os.environ.get("THESIS_REPORT", ROOT / "report" / "report.md"))
REPORT_IMAGES = Path(os.environ.get("THESIS_REPORT_IMAGES", REPORT.parent / "img"))


def report_enabled() -> bool:
    """Whether the Markdown report exists and can be updated."""
    return REPORT.is_file()


def copy_to_report(path: Path, name: str | None = None) -> Path | None:
    """Copy a figure next to the report, if the report image folder exists."""
    if not REPORT_IMAGES.is_dir():
        return None
    target = REPORT_IMAGES / (name or Path(path).name)
    shutil.copy2(path, target)
    return target
