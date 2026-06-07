import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from detection_metrics import (
    empirical_threshold,
    detection_probability,
    pd_at_pfa,
    roc_curve,
    roc_auc,
    clopper_pearson_ci,
)


def test_empirical_threshold_basic():
    h0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    gamma = empirical_threshold(h0, p_fa=0.2)
    assert gamma > 0


def test_detection_probability():
    h1 = np.array([10.0, 20.0, 30.0])
    pd = detection_probability(h1, gamma=5.0)
    assert 0 <= pd <= 1


def test_pd_at_pfa():
    rng = np.random.default_rng(42)
    h0 = rng.exponential(scale=1, size=2000)
    h1 = rng.exponential(scale=2, size=2000)
    pd = pd_at_pfa(h0, h1, p_fa=0.05)
    assert 0 <= pd <= 1


def test_roc_curve():
    rng = np.random.default_rng(42)
    h0 = rng.exponential(scale=1, size=2000)
    h1 = rng.exponential(scale=2, size=2000)
    pfa_vals, pd_vals = roc_curve(h0, h1, n_points=16)
    assert len(pfa_vals) == len(pd_vals) == 16


def test_roc_auc():
    rng = np.random.default_rng(42)
    h0 = rng.exponential(scale=1, size=2000)
    h1 = rng.exponential(scale=3, size=2000)
    auc = roc_auc(h0, h1)
    assert 0.5 <= auc <= 1.0


def test_clopper_pearson_ci():
    lo, hi = clopper_pearson_ci(k=90, n=100, alpha=0.05)
    assert lo < hi
    assert lo <= 0.9 <= hi
