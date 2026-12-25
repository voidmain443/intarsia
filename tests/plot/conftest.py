"""Collection rules for ``tests/plot``."""

from __future__ import annotations

# A script for mypy, not a test module (``test_pieces.py`` runs mypy on it). pytest runs
# with ``--doctest-modules`` and would import every ``.py`` file here, also where the
# optional packages that the script names are not installed.
collect_ignore = ["typed_drawings.py"]
