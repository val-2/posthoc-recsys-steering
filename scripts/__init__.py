"""Thesis experiment scripts, grouped by role.

Run every script from the repository root as a module, for example
``python -m scripts.steering.run_mmr_baseline``.
"""

from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def script_path(name: str) -> Path:
    """Return the path of a script from its file name, whatever its folder."""
    return next(SCRIPTS.glob(f"*/{name}"))
