import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from afdm_detector import daft_peak, daft_cfar_threshold


def test_daft_peak_no_target():
    n_sc = 64
    y = np.zeros(n_sc, dtype=complex)
    idx, peak = daft_peak(y, pilot_idx=0, guard=2)
    assert isinstance(idx, (int, np.integer))
    assert isinstance(peak, (float, np.floating))
    assert peak >= 0


def test_daft_peak_with_peak():
    n_sc = 64
    y = np.zeros(n_sc, dtype=complex)
    y[10] = 1.0 + 1.0j
    idx, peak = daft_peak(y, pilot_idx=0, guard=2)
    assert peak > 0


def test_daft_cfar_threshold_empirical():
    rng = np.random.default_rng(42)
    h0 = rng.exponential(scale=1.0, size=5000)
    gamma = daft_cfar_threshold(stat_h0_samples=h0, p_fa=1e-2)
    assert gamma > 0
    assert np.isfinite(gamma)
