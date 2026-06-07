import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from rss_detector import rss_statistic
from detection_metrics import empirical_threshold


def test_rss_statistic_basic():
    rx = np.ones(64, dtype=complex)
    stat = rss_statistic(rx)
    assert stat > 0


def test_rss_statistic_noise():
    rng = np.random.default_rng(42)
    rx = rng.normal(0, 1, 128) + 1j * rng.normal(0, 1, 128)
    stat = rss_statistic(rx)
    assert stat > 0
    assert np.isfinite(stat)


def test_rss_statistic_zero():
    rx = np.zeros(64, dtype=complex)
    stat = rss_statistic(rx)
    assert stat == 0.0
