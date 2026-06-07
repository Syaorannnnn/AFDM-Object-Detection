import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from ofdm_waveform import ofdm_modulate, ofdm_demodulate, estimate_cfr


def test_ofdm_modulate_demodulate_roundtrip():
    n_sc = 64
    cp_len = 8
    symbols = np.ones(n_sc, dtype=complex)
    tx = ofdm_modulate(symbols, cp_len)
    assert len(tx) == n_sc + cp_len

    rx = ofdm_modulate(symbols, cp_len)
    rx[0] += 0.1
    Y = ofdm_demodulate(rx, n_sc, cp_len)
    assert len(Y) == n_sc


def test_estimate_cfr_shape():
    n_sc = 64
    X = np.ones(n_sc, dtype=complex)
    Y = np.ones(n_sc, dtype=complex)
    H = estimate_cfr(Y, X)
    assert len(H) == n_sc


def test_ofdm_demodulate_identity():
    n_sc = 64
    cp_len = 8
    X = np.ones(n_sc, dtype=complex)
    tx = ofdm_modulate(X, cp_len)
    Y = ofdm_demodulate(tx, n_sc, cp_len)
    assert np.allclose(np.abs(Y), np.abs(X), atol=1e-10)
