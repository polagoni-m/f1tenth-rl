"""Test setup: swap the F1TENTH simulator for the lightweight fake in fake_f110.py.

This must run before any module in src/ is imported, because f110_wrapper.py
imports `gym` and `f110_gym` at module level.
"""

import os
from pathlib import Path

import pytest

import fake_f110

os.environ.setdefault("MPLBACKEND", "Agg")
fake_f110.install()

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root():
    return REPO
