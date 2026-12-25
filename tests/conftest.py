"""Shared test configuration (shared file: do not edit from module work).

Hypothesis runs derandomized so the suite is deterministic; set
``HYPOTHESIS_PROFILE=thorough`` for a longer randomized run.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

settings.register_profile(
    "default",
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("thorough", max_examples=1000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
