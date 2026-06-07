"""Tests for afdm_waveform.py -- AFDM DAFT/IDAFT tx/rx chain with CPP."""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from afdm_waveform import afdm_chirp_params, daft_matrix, afdm_modulate, afdm_demodulate


def test_afdm_chirp_params_basic():
    c1, c2 = afdm_chirp_params(64, max_doppler=200.0, doppler_guard=20.0)
    assert np.isfinite(c1)
    assert np.isfinite(c2)


def test_daft_matrix_shape():
    n_sc = 64
    A = daft_matrix(n_sc, c1=0.5, c2=0.3)
    assert A.shape == (n_sc, n_sc)


def test_daft_matrix_unitary():
    n_sc = 32
    A = daft_matrix(n_sc, c1=0.5, c2=0.3)
    I = A.conj().T @ A
    assert np.allclose(I, np.eye(n_sc), atol=1e-10)


def test_afdm_modulate_demodulate_roundtrip():
    n_sc = 64
    cpp_len = 8
    c1, c2 = afdm_chirp_params(n_sc, max_doppler=200.0, doppler_guard=20.0)
    X = np.ones(n_sc, dtype=complex)
    tx = afdm_modulate(X, c1, c2, cpp_len)
    assert len(tx) == n_sc + cpp_len

    Y = afdm_demodulate(tx, n_sc, c1, c2, cpp_len)
    assert len(Y) == n_sc
