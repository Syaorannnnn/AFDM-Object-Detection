"""
P10-Janus-v1 T3: OFDM delay spectrum detector unit tests.
Tests delay_spectrum, delay_spectrum_peak, gumbel_threshold,
and mean_plus_k_sigma_threshold.
"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from ofdm_detector import (
    delay_spectrum,
    delay_spectrum_peak,
    gumbel_threshold,
    mean_plus_k_sigma_threshold,
)


def test_delay_spectrum_shape():
    n_sc = 64
    X = np.ones(n_sc, dtype=complex)
    Y = np.ones(n_sc, dtype=complex)
    dly = delay_spectrum(Y, X)
    assert len(dly) == n_sc


def test_delay_spectrum_peak():
    n_sc = 64
    X = np.ones(n_sc, dtype=complex)
    Y = np.ones(n_sc, dtype=complex)
    peak = delay_spectrum_peak(Y, X)
    assert isinstance(peak, float) or isinstance(peak, np.floating)


def test_gumbel_threshold_basic():
    rng = np.random.default_rng(42)
    h0 = rng.exponential(scale=1.0, size=5000)
    gamma = gumbel_threshold(h0, p_fa=1e-2)
    assert gamma > 0
    assert np.isfinite(gamma)


def test_mean_plus_k_sigma_threshold():
    h0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    gamma = mean_plus_k_sigma_threshold(h0, k=3)
    assert gamma > np.mean(h0)
