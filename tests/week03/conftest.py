from __future__ import annotations

from pathlib import Path

import pytest
from week03_support import FIXTURE_DIR


@pytest.fixture
def fixture_dir() -> Path:
    """The committed Week 03 fixtures folder."""
    return FIXTURE_DIR
